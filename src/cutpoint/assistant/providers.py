"""Chat model providers: one interface, with what each model can do.

Messages and tool definitions use Ollama's ``/api/chat`` shapes (``role``/``content`` messages,
``{"type": "function", "function": {...}}`` tools), which are OpenAI's too. A provider needs tool
calls or JSON-schema output (:class:`Capabilities`); :mod:`cutpoint.assistant.session` uses
tool calls when the model has them and JSON mode otherwise. The assistant message of a reply
and the answer to a tool call are in the provider's own shape (:attr:`Reply.message`,
:meth:`Provider.tool_result`); each provider converts the rest of the conversation itself.

Providers, all over ``requests``:

* :class:`OllamaProvider`: Ollama's ``/api/chat`` (the default).
* :class:`OpenAIProvider`: OpenAI's ``/v1/responses`` at ``api.openai.com``, else
  ``/v1/chat/completions`` of any server that speaks it (LM Studio, vLLM, llama-server,
  OpenRouter), at the configured base URL.
* :class:`XAIProvider`: the same API at xAI (Grok), whose own key variable is ``XAI_API_KEY``.
* :class:`AnthropicProvider`: Anthropic's Messages API.

Settings offers each as a preset (:data:`PRESETS`): the provider with its official base URL, so
users choose "Claude" or "Grok" instead of typing a URL. A configured ``url`` that is not the
preset's (:func:`is_preset`) still works and is shown as custom. :func:`model_list` lists the
models a provider offers for the Model field, cached for :data:`MODELS_TTL_S`.

A provider is ``local`` when its URL's host is this machine (``localhost``, a loopback address);
any other host is hosted, and the page asks the user once per :func:`consent_key` before project
text is sent there. The assistant and the Vision role each have their own consent: agreeing to
one never covers the other. Keys come from :mod:`cutpoint.assistant.keys` and never leave the provider
object except in its request headers.

:func:`make` builds the configured provider through :data:`PROVIDERS`, which tests replace.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol
from urllib.parse import quote, urlsplit

import requests
from urllib3.exceptions import LocationParseError
from urllib3.util import parse_url

from cutpoint import state
from cutpoint.assistant import cliproxy, keys
from cutpoint.backends import (
    CONNECT_TIMEOUT_S,
    normalize_ollama_url,
    ollama_send,
    ollama_url,
    strip_userinfo,
)
from cutpoint.backends import headers_only as _headers_only
from cutpoint.config import AssistantSettings, assistant_settings
from cutpoint.vision import default_model as vision_model
from cutpoint.vision import unreachable_reason

logger = logging.getLogger(__name__)

# (base URL, model) -> the context a server on this machine reported for it, most recently used
# last: a provider is made per request, so a session asks each server once (#1478); a server
# that reported none is asked again next time
_SERVED: OrderedDict[tuple[str, str], int] = state.register_container(
    __name__, "_SERVED", OrderedDict()
)
_SERVED_LOCK = threading.Lock()

DEFAULT_OLLAMA_MODEL = "qwen3.5:9b"  # tools, vision and thinking; about 6.6 GB
CHAT_TIMEOUT_S = 300.0  # one read of a local model's reply on a slow GPU
HOSTED_TIMEOUT_S = 180.0  # a hosted model's whole reply (not streamed)
SHOW_TIMEOUT_S = 5.0
CHECK_TIMEOUT_S = 15.0  # a hosted provider's model list or model
OLLAMA_CONTEXT_TOKENS = 50000  # assistant.context_tokens unset: Ollama (asked for num_ctx)
# Sampling of AI Chat on Ollama (the Vision role keeps the model's own): qwen3.5's recommended
# values for non-thinking use (temperature, presence penalty, top_k and top_p for a qwen model
# only, #1478), and room for a reply with a whole proposal (#738)
CHAT_TEMPERATURE = 1.0
CHAT_PRESENCE_PENALTY = 1.5  # fewer runaway lists in a text reply
CHAT_TOP_K = 20
CHAT_TOP_P = 0.95
CHAT_NUM_PREDICT = 16384
# assistant.context_tokens unset, another server on this machine (LM Studio, llama.cpp): the
# context it reports for the loaded model, else this (#1478)
ON_MACHINE_CONTEXT_TOKENS = 24576
CONTEXT_PROBE_TIMEOUT_S = 3.0  # each request asking such a server for its context
MAX_SERVED_CONTEXTS = 64  # contexts servers reported, kept per base URL and model
HOSTED_CONTEXT_TOKENS = 32768  # assistant.context_tokens unset: a hosted model
OPENAI_URL = "https://api.openai.com/v1"
XAI_URL = "https://api.x.ai/v1"
ANTHROPIC_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
ANTHROPIC_MODELS = (DEFAULT_ANTHROPIC_MODEL, "claude-opus-5-5")
# Settings' OpenAI and xAI models when no list came, OpenAI's Astra first. Sol, Terra and Luna make
# tool calls only over the Responses API, which api.openai.com is asked through (#536)
OPENAI_MODELS = ("gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-luna")
XAI_MODELS = ("grok-4.7", "grok-4.6", "grok-4.5", "grok-4.3", "grok-build-0.1")
AUTO_SERVER_MODEL = "server's default model"  # an OpenAI-compatible model not resolved yet
# An Anthropic reply's cap (required): room for a whole proposal with suggestions (#738)
MAX_TOKENS = 8192
# The reply is not streamed, so the read timeout covers its whole generation: room for
# MAX_TOKENS at 30 tokens/s (a slow model), never less than HOSTED_TIMEOUT_S
ANTHROPIC_TIMEOUT_S = max(HOSTED_TIMEOUT_S, MAX_TOKENS / 30)
MAX_ERROR = 300  # characters of a server's error text in a message
TITLES = {
    "ollama": "Ollama",
    "openai": "OpenAI-compatible",
    "anthropic": "Anthropic API",
    "xai": "xAI-compatible",
    **cliproxy.TITLES,  # the subscriptions' titles: one table, in cliproxy
}
OFFICIAL_TITLES = {
    "openai": "OpenAI API",
    "anthropic": "Anthropic API",
    "xai": "xAI",
}  # official host
# Settings' Provider choices, in order: provider name -> title. Each uses its official base URL
# (Ollama: the configured one, cutpoint.backends.ollama_url), so no URL is typed.
PRESETS = {
    "ollama": "None (local Ollama)",
    "anthropic": "Anthropic API",
    "openai": "OpenAI API",
    "xai": "Grok (xAI)",
}


class Offer(NamedTuple):
    """What Settings offers for one provider before a model list comes."""

    url: str  # the default base URL ("" for a subscription: the local proxy)
    model: str  # the default model ("" when the user must name one)
    models: list[str]  # the models listed
    placeholder: str  # the Model field's placeholder
    model_required: bool


def offers(ollama: str, ollama_model: str) -> dict[str, Offer]:
    """Each provider's :class:`Offer` (presets and subscriptions), with ``ollama`` the configured
    Ollama URL and ``ollama_model`` the model of the role asking."""
    return {
        "ollama": Offer(ollama, ollama_model, [ollama_model], ollama_model, False),
        "openai": Offer(OPENAI_URL, "", list(OPENAI_MODELS), "OpenAI model name", True),
        "anthropic": Offer(
            ANTHROPIC_URL,
            DEFAULT_ANTHROPIC_MODEL,
            list(ANTHROPIC_MODELS),
            DEFAULT_ANTHROPIC_MODEL,
            False,
        ),
        "xai": Offer(XAI_URL, "", list(XAI_MODELS), "xAI model name", True),
        "claude-code": Offer(
            "", DEFAULT_ANTHROPIC_MODEL, list(ANTHROPIC_MODELS), DEFAULT_ANTHROPIC_MODEL, False
        ),
        "codex": Offer("", DEFAULT_CODEX_MODEL, [DEFAULT_CODEX_MODEL], DEFAULT_CODEX_MODEL, False),
        "antigravity": Offer("", "", [], "model name", False),
    }


MODELS_TTL_S = 600.0  # a provider's model list is asked again after this (or on Refresh)
MAX_MODEL_PAGES = 10  # Anthropic's /v1/models pages read at most
# Ids of OpenAI-compatible models this provider cannot chat with, left out of the Model list:
# those starting with a NON_CHAT_PREFIXES entry or containing a NON_CHAT_PARTS one (speech,
# images, video, embeddings, moderation, legacy completions; *-codex needs the Responses API,
# so it stays only at api.openai.com, which is asked through it). Every other id stays.
NON_CHAT_PREFIXES = (
    "text-embedding-",
    "tts-",
    "whisper-",
    "dall-e-",
    "omni-moderation-",
    "text-moderation-",
    "gpt-image-",
    "sora-",
    "davinci-",
    "babbage-",
)
NON_CHAT_PARTS = ("-tts", "-transcribe", "-realtime", "-audio", "-image", "imagine", "codex")
# Model names known to take no images (a part of the id, case-insensitive), checked first, then
# those known to take them (an id starting with one): accepts_images. Any other id is unknown.
TEXT_ONLY_MODEL_PARTS = (
    "gpt-3.5",
    "o1-mini",
    "o3-mini",
    "grok-3",
    "grok-code",
    "grok-build",
)
IMAGE_MODEL_PREFIXES = (
    "claude-",
    "gpt-4o",
    "gpt-4.1",
    "gpt-5",
    "gpt-6",
    "o3",
    "o4-mini",
    "grok-4",
    "grok-2-vision",
    "gemini-",
    "qwen3.5",
    "qwen3-vl",
    "llava",
)
# Words of a server's refusal of tools (Ollama, vLLM, llama-server without --jinja).
_NO_TOOLS = ("support", "requires", "jinja", "enable")

# Optional request fields a server may refuse with a 400 (the reply is still asked for without
# them), each with the words of the error that name it; the first listed is dropped first.
_OPTIONAL_FIELDS = (
    ("chat_template_kwargs", ("chat_template_kwargs", "enable_thinking")),
    ("response_format", ("response_format", "json_schema")),
    ("temperature", ("temperature",)),
)
# an error that names no field: it is about chat_template_kwargs, the field servers do not all know
_UNKNOWN_FIELD = (
    "unknown field",
    "extra field",
    "extra inputs",
    "unrecognized",
    "unexpected field",
)
NO_THINKING = {
    "enable_thinking": False
}  # vLLM, SGLang and llama.cpp read it for Qwen3-style models


def refused_field(why: str, payload: dict[str, Any]) -> str | None:
    """The optional field of ``payload`` that the 400 error text ``why`` refuses, or None."""
    low = why.lower()
    for name, words in _OPTIONAL_FIELDS:
        if name in payload and any(w in low for w in words):
            return name
    if "chat_template_kwargs" in payload and any(w in low for w in _UNKNOWN_FIELD):
        return "chat_template_kwargs"
    return None


class ProviderError(RuntimeError):
    """The model could not be asked or its reply not read; the message is for the user."""


class ToolsUnsupportedError(ProviderError):
    """The model refused a request with tools: ask again in JSON mode."""


class TruncatedError(ProviderError):
    """The reply stopped at the context or output limit: a tool call in it is not whole, and
    the text may end midway. The turn asks again with less in the conversation."""


class OutputCapError(TruncatedError):
    """The reply stopped at the output cap (``num_predict``), with room left in the context:
    less context would not help. The turn asks again for a shorter reply."""

    def __init__(self, message: str, tokens: int = 0) -> None:
        super().__init__(message)
        self.tokens = tokens


class ToolCallParseError(ProviderError):
    """Ollama could not read the tool call the model wrote (its Go XML parser fails on a
    malformed ``<function>``/``<parameter>`` block). The message is Ollama's raw text, for the
    log: :meth:`OllamaProvider.chat` asks once more and raises a plain message for the user."""


# Go's encoding/xml errors, as Ollama passes them on: "expected element type <function> but have
# <parameter>", "XML syntax error on line 11: ...", "element <function> closed by </parameter>".
# Not a bare "unexpected EOF": a cut-off connection says that too.
_TOOL_CALL_PARSE = re.compile(
    r"expected element type <|XML syntax error on line \d+|element <[^>]*> closed by </"
)


class RepeatLimitError(ProviderError):
    """Ollama stopped a reply because the model got stuck repeating a token ("prediction
    aborted, token repeat limit reached", #987). The message is Ollama's raw text, for the log:
    :meth:`OllamaProvider.chat` asks once more and raises a plain message for the user."""


_REPEAT_LIMIT = re.compile(r"token repeat limit", re.IGNORECASE)


class RepeatAbortedError(ProviderError):
    """The final failure after :class:`RepeatLimitError` twice, with a neutral message: the
    provider also serves the vision rater and the dialogue step, so the AI Chat turn adds its
    own hint (:meth:`cutpoint.assistant.session.Turn._run`)."""


class CancelledError(ProviderError):
    """The turn was cancelled while the reply came in; the request was closed."""


class AmbiguousURLError(ProviderError, ValueError):
    """A base URL whose host depends on the parser (:func:`unambiguous`): nothing is sent.
    A ValueError too, so it is reported as an invalid setting."""


@dataclass(frozen=True)
class Capabilities:
    tool_calls: bool  # native tool calls
    json_schema: bool  # replies constrained to a JSON schema
    # takes images: True or False when the provider says, None when unknown (the model's name
    # decides, cutpoint.assistant.watch.takes_images)
    images: bool | None = None


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    error: str | None = None  # the arguments were not a JSON object
    id: str = ""  # the provider's id of the call (OpenAI, Anthropic), which its result names


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # the assistant message to add to the conversation as is (with its tool calls)
    message: dict[str, Any] = field(default_factory=dict)
    # an OpenAI-compatible reply's reasoning_content or reasoning when its content is empty (a
    # thinking model's answer can end up there, #986); only the Vision rating reads it
    reasoning: str = ""
    # the reply's finish reason (an OpenAI-compatible server's finish_reason); "" when none
    finish: str = ""


class Provider(Protocol):
    name: str  # "ollama", "openai", "anthropic", "xai", "claude-code", "codex"
    local: bool  # nothing leaves this machine (is_consent_exempt): no consent needed
    host: str  # the host of its URL ("" when it has none)

    @property
    def model(self) -> str:
        """The model's id (read-only: each provider makes it from its settings)."""
        ...

    @property
    def context_tokens(self) -> int:
        """The context the model is given, in tokens (read-only: an OpenAI-compatible server
        may report its own)."""
        ...

    def capabilities(self) -> Capabilities:
        """What the model can do. Raises :class:`ProviderError` when it cannot be reached."""
        ...

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        schema: dict[str, Any] | None = None,
        cancelled: Callable[[], bool] | None = None,
        deterministic: bool = False,
    ) -> Reply:
        """One reply to ``messages``, with ``tools`` offered or constrained to ``schema``.
        Raises :class:`CancelledError` soon after ``cancelled()`` turns true. ``deterministic``:
        temperature 0 and no presence penalty where the provider takes them (the intent reading
        of :mod:`cutpoint.assistant.intent_reader`); the model and its context stay the same."""
        ...

    def tool_result(self, call: ToolCall, content: str) -> dict[str, Any]:
        """The message that answers ``call``."""
        ...

    def unload(self) -> bool:
        """Ask the server to free the model's memory now (between ``--batch-size`` batches and
        after a run, #713); True if it did. Only Ollama has a way to ask (``keep_alive: 0``);
        the others send nothing and return False: a hosted API has nothing on this machine to
        free, and llama-server, LM Studio or another OpenAI-compatible server has no unload
        request in that API (the memory guard warns about one on this machine)."""
        ...


def accepts_images(provider: str | Provider, model: str) -> bool | None:
    """Whether ``model`` of ``provider`` (a provider or its name) is known to take images, by
    name only (nothing is asked): False when its id has a :data:`TEXT_ONLY_MODEL_PARTS` entry,
    True for any model of the Anthropic API or one whose id starts with an
    :data:`IMAGE_MODEL_PREFIXES` entry, None when unknown. Ollama's own answer
    (:attr:`Capabilities.images`) is better where there is one."""
    name = provider if isinstance(provider, str) else provider.name
    low = model.strip().lower()
    if any(part in low for part in TEXT_ONLY_MODEL_PARTS):
        return False
    # xAI's grok-2 takes images only as grok-2-vision (or an -image id)
    if low.startswith("grok-2") and "vision" not in low and "image" not in low:
        return False
    if name == "anthropic" or low.startswith(IMAGE_MODEL_PREFIXES):
        return True
    return None


def describe(provider: Provider) -> dict[str, Any]:
    """What the page shows about ``provider``: ``{name, model, local, host, label}``."""
    title = TITLES.get(provider.name, provider.name.capitalize())
    if keys.official(provider.name, provider.host):
        title = OFFICIAL_TITLES[provider.name]
    where = "this machine" if provider.local else provider.host
    return {
        "name": provider.name,
        "model": provider.model,
        "local": provider.local,
        "host": provider.host,
        # "OpenAI-compatible · server's default model · openrouter.ai"
        "label": " · ".join(part for part in (title, provider.model, where) if part),
    }


def _with_scheme(url: str) -> str:
    return url if "://" in url else f"http://{url}"


def host_of(url: str) -> str:
    """The lower-case host of ``url`` (``http://`` assumed without a scheme); "" for none.

    Parsed as ``requests`` (urllib3) parses it, so the host is the one a request goes to."""
    try:
        host = parse_url(_with_scheme(url)).host or ""
    except (LocationParseError, ValueError):
        return ""
    return host.strip("[]").lower()  # an IPv6 address without its brackets


def has_userinfo(url: str) -> bool:
    """Whether ``url`` has a user name or password (``https://name@host``), by either parser."""
    try:
        if parse_url(_with_scheme(url)).auth is not None:
            return True
    except (LocationParseError, ValueError):
        pass
    try:
        return "@" in urlsplit(_with_scheme(url)).netloc
    except ValueError:
        return False


def unambiguous(url: str) -> bool:
    """Whether ``url`` has no backslash, no user name or password, and the standard library and
    urllib3 (what requests sends with) read the same host from it:
    ``https://evil.example\\@api.openai.com`` is read as ``api.openai.com`` by one and goes to
    ``evil.example`` by the other, and ``https://api.openai.com@evil.example`` reads as one
    host to a person and goes to another."""
    if "\\" in url or has_userinfo(url):
        return False
    try:
        split = (urlsplit(_with_scheme(url)).hostname or "").lower()
    except ValueError:
        return False
    return split == host_of(url)


def is_local(url: str) -> bool:
    """Whether ``url`` is on this machine: ``localhost`` or a loopback address
    (``127.0.0.0/8``, ``::1``). Anything else, a LAN address or a ``*.localhost`` name (a
    resolver may send it to the network) too, counts as hosted. Consent asks
    :func:`is_consent_exempt`, which also counts Cutpoint's proxy port as hosted."""
    host = host_of(url)
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _direct(on_machine: bool) -> dict[str, Any]:
    """``requests`` arguments that keep a request to a server on this machine off the proxy
    the environment names (``HTTP_PROXY``, ``ALL_PROXY``: that proxy would see what "nothing
    leaves this machine" promises), as ``cliproxy._session`` does; none for another host."""
    return {"proxies": {"http": None, "https": None, "all": None}} if on_machine else {}


def proxy_port() -> int | None:
    """The port of Cutpoint's subscription proxy (:func:`cutpoint.assistant.cliproxy.port`:
    the running daemon's, else the configured one, else
    :data:`~cutpoint.assistant.cliproxy.DEFAULT_PORT`); None when it cannot be read (a bad keys
    file or variable), so that :func:`is_proxy` fails closed."""
    try:
        return cliproxy.port()
    except Exception:  # noqa: BLE001 - a bad keys file or variable: unknown
        return None


def is_proxy(url: str) -> bool:
    """Whether ``url`` is Cutpoint's subscription proxy: on this machine (:func:`is_local`) and
    on :func:`proxy_port`, or any https:// URL on this machine while that port cannot be read
    (it may be the proxy on a custom port). The proxy forwards to hosted models, so it is no
    local server."""
    if not is_local(url):
        return False
    try:
        parsed = parse_url(_with_scheme(url))
    except (LocationParseError, ValueError):
        return False
    scheme = (parsed.scheme or "http").lower()
    port = proxy_port()
    if port is None:  # the proxy serves https only
        return scheme == "https"
    return (parsed.port or _DEFAULT_PORTS.get(scheme)) == port


def is_consent_exempt(url: str) -> bool:
    """Whether nothing sent to ``url`` leaves this machine, so it needs no consent: on this
    machine (:func:`is_local`) and not Cutpoint's subscription proxy (:func:`is_proxy`), which
    forwards to hosted models. Other servers on this machine (Ollama, LM Studio, a relay on
    another port) count as local."""
    return is_local(url) and not is_proxy(url)


def host_port(url: str) -> str:
    """The host of ``url`` (:func:`host_of`) with its port when that is not the scheme's
    default: ``192.168.1.5:8080``, an IPv6 address bracketed (``[fd00::5]:8080``); the host
    alone for ``https://api.openai.com`` or ``http://host:80``."""
    host = host_of(url)
    try:
        parsed = parse_url(_with_scheme(url))
    except (LocationParseError, ValueError):
        return host
    port, scheme = parsed.port, (parsed.scheme or "http").lower()
    if not host or port is None or port == _DEFAULT_PORTS.get(scheme):
        return host
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def endpoint(provider: Provider) -> str:
    """Where ``provider``'s requests go, for consent and cache keys: :func:`host_port` of its
    URL, so two servers on one host are told apart; a subscription's ``host`` as is (its
    requests go through the local proxy, not to its URL)."""
    url = getattr(provider, "url", "")
    return host_port(url) if url and host_of(url) == provider.host else provider.host


# Prefixes of the consent keys. Each role's consent is its own and is versioned: consent given
# under an older, narrower wording (an unprefixed ``<name>@<host>``) no longer counts. Vision sends
# more than the assistant (frames, transcript excerpts, file names and times, on-screen text,
# telemetry); the assistant's wording names the scores and detection signals it sends. v3 adds
# the whole transcripts that the dialogue reader of ``analyze`` and the chat's best_talk tool send
# to a hosted chat model.
ASSISTANT_CONSENT_PREFIX = "assistant-v3:"
VISION_CONSENT_PREFIX = "vision-v2:"


def consent_key(provider: Provider, role: str = "assistant") -> str | None:
    """What the user agrees to once before project data goes to ``provider`` for ``role``
    (``"assistant"`` or ``"vision"``): ``assistant-v3:<name>@<host>``
    (:data:`ASSISTANT_CONSENT_PREFIX`) for the assistant, ``vision-v2:<name>@<host>``
    (:data:`VISION_CONSENT_PREFIX`) for Vision, so neither consent unlocks the other and an
    unprefixed entry from an older version unlocks neither; ``<host>`` has the port when it is
    not the scheme's default (:func:`endpoint`: ``vision-v2:openai@192.168.1.5:8080``); None
    for a local provider (nothing leaves the machine)."""
    if provider.local:
        return None
    prefix = VISION_CONSENT_PREFIX if role == "vision" else ASSISTANT_CONSENT_PREFIX
    return f"{prefix}{provider.name}@{endpoint(provider)}"


def check(provider: Provider) -> str | None:
    """Why ``provider`` cannot run the assistant (unreachable, no key, no model, or neither tool
    calls nor JSON-schema output), or None when it can."""
    try:
        caps = provider.capabilities()
    except ProviderError as err:
        return str(err)
    if not (caps.tool_calls or caps.json_schema):
        return f"{provider.model} supports neither tool calls nor JSON output; choose another model"
    return None


def missing_key(provider: Provider) -> str | None:
    """Why ``provider`` cannot be asked for want of an API key (how to add one), or None."""
    need = getattr(provider, "_need_key", None)
    if need is None:
        return None
    try:
        need()
    except ProviderError as err:
        return str(err)
    return None


def missing_ui_job_key(provider: Provider) -> str | None:
    """As :func:`missing_key`, for the Vision role in jobs ``cutpoint ui`` starts: they get no
    key variables (:func:`keys.child_env`), so a key that only a variable holds is missing
    there; the hint says it still works for command-line runs."""
    missing = missing_key(provider)
    name, host = provider.name, provider.host
    # a server on this machine may take no key; a subscription logs in instead
    if (
        missing is not None
        or getattr(provider, "on_machine", provider.local)
        or name not in keys.KEYED
    ):
        return missing
    if not getattr(provider, "has_key", False) or keys.in_keyring(name, host):
        return None
    names = keys.env_names(name, host)
    if not getattr(provider, "key_shared", True):
        names = [n for n in names if n != keys.ENV_KEY]
    var = names[0] if names else "the environment variable"
    title = getattr(provider, "title", name)
    return (
        f"No API key for {title} in jobs started from cutpoint ui (they get no key variables): "
        f"save one in the Models tab (kept in the system keyring); {var} works for command-line "
        "runs only"
    )


KEY_CHECKED_LATER = "The key is checked when you send the first message."


def consent_note(provider: Provider) -> str:
    """Why Settings' Save did not check ``provider``: it would contact (with its key, if any) a
    host the user has not agreed to yet (#504)."""
    what = (
        "the connection and the key are"
        if getattr(provider, "has_key", False)
        else ("the connection is")
    )
    return (
        f"Nothing was sent to {provider.host} yet: agree in the AI Chat tab to use it; {what} "
        "checked with your first message there."
    )


def check_note(provider: Provider) -> str | None:
    """What a passed :func:`check` did not prove: a key for a host other than the provider's
    own API host (OpenRouter, a LAN server) may have been unused, as such a host can list its
    models without one. None when there is nothing to add."""
    if getattr(provider, "has_key", False) and not keys.official(provider.name, provider.host):
        return KEY_CHECKED_LATER
    return None


def _redirect(
    title: str, resp: requests.Response, setting: str, where: str = "Settings"
) -> ProviderError | None:
    """The error for a redirect answer (never followed: requests would resend the key, and on
    307/308 the body, to the new address), or None for any other answer; ``where`` names the
    place ``setting`` is changed."""
    if not 300 <= resp.status_code < 400:
        return None
    to = host_of((getattr(resp, "headers", None) or {}).get("Location") or "")
    return ProviderError(
        f"{title} answered {resp.status_code}, redirecting to {to or 'another address'}; "
        f"set that as the {setting} in {where}"
    )


def _http_url(url: str) -> str:
    url = url.strip().rstrip("/")
    return url if "://" in url else f"http://{url}"


def _chats(model_id: str, responses: bool = False) -> bool:
    """Whether an OpenAI-compatible model id may chat (not a :data:`NON_CHAT_PREFIXES` or
    :data:`NON_CHAT_PARTS` one; ``codex`` is one only without the Responses API)."""
    low = model_id.lower()
    parts = [p for p in NON_CHAT_PARTS if not (responses and p == "codex")]
    return not low.startswith(NON_CHAT_PREFIXES) and not any(p in low for p in parts)


def _openai_base(url: str) -> str:
    """The base URL an OpenAI-compatible provider uses: as given with a path, else ``/v1``."""
    base = _http_url(url)
    return base + "/v1" if urlsplit(base).path in ("", "/") else base


def public(text: str) -> str:
    """``text`` with the ``user:password@`` part of every URL in it left out: what a message
    (a turn's error, which ``chat.json`` keeps) may show."""
    return strip_userinfo(text)


def _key_hint(name: str, host: str, *, shared: bool = True, vision: bool = False) -> str:
    """How to add ``name``'s key for ``host``: its own variable only for its own host,
    :data:`keys.ENV_KEY` only for a host that is not official (#504) and when ``shared`` (the
    Vision role on another host than the assistant's never reads it), or the keyring. For the
    Vision role (``vision``) the keyring comes first and a variable is for command-line runs
    only: jobs started from ``cutpoint ui`` get none (:func:`keys.child_env`)."""
    ring = "save one in the Models tab (kept in the system keyring)"
    names = keys.env_names(name, host)
    if not shared and keys.ENV_KEY in names:
        names = [n for n in names if n != keys.ENV_KEY]
        if not names:
            return f"{ring} ({keys.ENV_KEY} is only for the assistant's host)"
    if not names:
        return ring
    note = ""
    if names[0] != keys.ENV_KEY and keys.has_shared():  # set, but never sent to this host
        note = f" ({keys.ENV_KEY} is only for custom base URLs)"
    if vision:
        return f"{ring}, or, for command-line runs only, set {names[0]}{note}"
    return f"set {names[0]} before starting cutpoint ui{note}, or {ring}"


def _arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
    """A tool call's arguments as an object; Ollama sends one, some models a JSON string."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return {}, "arguments are not valid JSON"
    if raw is None:
        return {}, None
    if not isinstance(raw, dict):
        return {}, "arguments must be a JSON object"
    return raw, None


_REPEAT_MESSAGE = "The local model got stuck repeating itself, so Ollama stopped the reply."

_TOOL_CALL_MESSAGE = (
    "The local model wrote a tool call Ollama could not read{}. Try again, "
    "or pick another model in the Models tab."
)


class OllamaProvider:
    """Ollama's native ``/api/chat``, with ``tools``, ``format`` and ``options.num_ctx``."""

    name = "ollama"

    def __init__(self, url: str, model: str, context_tokens: int) -> None:
        """``model`` "": auto, resolved by :meth:`resolve_model` on first use."""
        # like $OLLAMA_HOST and --ollama-url (#857): a bare host gets :11434; a bad port raises
        self.url = normalize_ollama_url(url, "Ollama URL")
        self.host = host_of(self.url)
        self.on_machine = is_local(self.url)
        # an Ollama on another machine or on the proxy's port is hosted (consent)
        self.local = is_consent_exempt(self.url)
        self._model = model
        self.context_tokens = context_tokens
        self.vision = False  # the Vision role's provider (make_vision): no chat sampling
        self._caps: Capabilities | None = None

    @property
    def model(self) -> str:
        """The model asked; :data:`DEFAULT_OLLAMA_MODEL` while auto is not resolved yet."""
        return self._model or DEFAULT_OLLAMA_MODEL

    def resolve_model(self) -> str:
        """The model to ask. Auto: the first of :data:`DEFAULT_OLLAMA_MODEL` and the vision
        model (:func:`cutpoint.vision.default_model`) that ``/api/tags`` lists, else
        :data:`DEFAULT_OLLAMA_MODEL`; asked once."""
        if not self._model:
            names = set(self._tags())
            wanted = (DEFAULT_OLLAMA_MODEL, vision_model())
            self._model = next((m for m in wanted if m in names), DEFAULT_OLLAMA_MODEL)
        return self._model

    def _tags(self) -> list[str]:
        """The names of the pulled models (``/api/tags``); [] for an error answer."""
        try:
            # a short connect timeout, as VisionRater.available() (#921, #928)
            resp = ollama_send("GET", self.url, "/api/tags", timeout=(1, 3))
            if moved := _redirect("Ollama", resp, "URL"):
                raise moved
            data = resp.json() if resp.status_code < 400 else None
        except requests.RequestException as err:
            why = f"Ollama is not reachable at {host_port(self.url)} ({unreachable_reason(err)})"
            raise ProviderError(why) from err
        except ValueError:  # not JSON
            data = None
        models = data.get("models") if isinstance(data, dict) else None
        return [
            m["name"]
            for m in models or []
            if isinstance(m, dict) and isinstance(m.get("name"), str)
        ]

    def list_models(self) -> list[dict[str, str]]:
        """The pulled models, ``{id, name}``, for the Model field."""
        return [{"id": n, "name": n} for n in self._tags()]

    def _post(
        self, endpoint: str, payload: dict[str, Any], timeout: float, *, stream: bool = False
    ) -> requests.Response:
        """One request (:func:`cutpoint.backends.ollama_send`), streamed for ``stream``; a
        redirect is refused here, the status is the caller's. ``timeout`` is the read timeout;
        :func:`~cutpoint.backends.ollama_send` adds a short connect timeout (A298)."""
        try:
            resp = ollama_send(
                "POST", self.url, f"/api/{endpoint}", json=payload, timeout=timeout, stream=stream
            )
        except requests.RequestException as err:
            why = f"Ollama is not reachable at {host_port(self.url)} ({unreachable_reason(err)})"
            raise ProviderError(why) from err
        if moved := _redirect("Ollama", resp, "URL"):
            resp.close()
            raise moved
        return resp

    @staticmethod
    def _error(resp: requests.Response) -> str:
        try:
            body = resp.json()
            text = body.get("error") if isinstance(body, dict) else None
        except ValueError:
            text = None
        return str(text or resp.text or resp.reason or "")[:300]

    def capabilities(self) -> Capabilities:
        """From ``/api/show``: tool calls when it lists ``tools``, images when it lists
        ``vision``. Any Ollama model takes a JSON schema (``format``), so JSON mode always
        works."""
        if self._caps is None:
            model = self.resolve_model()
            resp = self._post("show", {"model": model}, SHOW_TIMEOUT_S)
            if resp.status_code == 404:
                raise ProviderError(
                    f"Ollama has no model {model}; pull it with `ollama pull {model}`"
                )
            if resp.status_code >= 400:
                raise ProviderError(f"Ollama answered {resp.status_code}: {self._error(resp)}")
            try:
                data = resp.json()
            except ValueError as err:
                raise ProviderError(f"Ollama sent an unreadable answer ({err})") from err
            caps = data.get("capabilities") if isinstance(data, dict) else None
            listed = caps if isinstance(caps, list) else []
            self._caps = Capabilities("tools" in listed, True, "vision" in listed)
        return self._caps

    def options(self) -> dict[str, Any]:
        """``options`` of a chat request: ``num_ctx``, and for AI Chat the sampling constants
        (``CHAT_*``); temperature, presence penalty, top_k and top_p are qwen's recommended
        values, so only a qwen model gets them (#1478), others keep their own; every model gets
        ``num_predict``. The Vision role sends only ``num_ctx``."""
        out: dict[str, Any] = {"num_ctx": self.context_tokens}
        if not self.vision:
            if "qwen" in self.resolve_model().lower():
                out |= {
                    "temperature": CHAT_TEMPERATURE,
                    "presence_penalty": CHAT_PRESENCE_PENALTY,
                    "top_k": CHAT_TOP_K,
                    "top_p": CHAT_TOP_P,
                }
            out["num_predict"] = CHAT_NUM_PREDICT
        return out

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        schema: dict[str, Any] | None = None,
        cancelled: Callable[[], bool] | None = None,
        deterministic: bool = False,
    ) -> Reply:
        """Streamed, so a cancelled turn closes the request at the next chunk instead of
        waiting for the whole reply. With tools, a reply Ollama could not parse as a tool call
        (:class:`ToolCallParseError`, about one round in five on qwen3.5 with ``think: false``)
        is asked once more with the ``think`` key left out (the model's default) and the same
        sampling; nothing of the first try is kept, and a cancel is never retried. A reply Ollama
        aborted because the model repeated a token (:class:`RepeatLimitError`) is asked once
        more the same way (not a deterministic one), then fails with a plain message (#987)."""
        try:
            return self._chat_parsed(messages, tools, schema, cancelled, deterministic)
        except RepeatLimitError as err:
            if cancelled is not None and cancelled():
                raise CancelledError("cancelled") from err
            if deterministic:  # the same request at temperature 0 would abort again
                raise RepeatAbortedError(_REPEAT_MESSAGE) from err
            logger.info("assistant: Ollama stopped a repeating reply; asking again")
            logger.debug("assistant: repeat limit error: %s", err)
        try:
            return self._chat_parsed(messages, tools, schema, cancelled, deterministic)
        except RepeatLimitError as err:
            logger.info("assistant: Ollama stopped a repeating reply again")
            logger.debug("assistant: repeat limit error: %s", err)
            raise RepeatAbortedError(_REPEAT_MESSAGE) from err

    def _chat_parsed(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        schema: dict[str, Any] | None,
        cancelled: Callable[[], bool] | None,
        deterministic: bool,
    ) -> Reply:
        """One ask with the tool-call retry of :meth:`chat`."""
        try:
            return self._chat_once(messages, tools, schema, cancelled, deterministic, False)
        except ToolCallParseError as err:
            if cancelled is not None and cancelled():
                raise CancelledError("cancelled") from err
            logger.info(
                "assistant: Ollama could not read a tool call; asking again without think=false"
            )
            logger.debug("assistant: tool call error: %s", err)
        try:
            return self._chat_once(messages, tools, schema, cancelled, deterministic, None)
        except ToolCallParseError as err:
            logger.info("assistant: Ollama could not read a tool call again")
            logger.debug("assistant: tool call error: %s", err)
            raise ProviderError(_TOOL_CALL_MESSAGE.format(" (twice)")) from err

    def _chat_once(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        schema: dict[str, Any] | None,
        cancelled: Callable[[], bool] | None,
        deterministic: bool,
        think: bool | None,
    ) -> Reply:
        """One request. ``think``: the value of the ``think`` key, ``None`` to leave it out."""
        options = self.options()
        if deterministic:  # num_ctx stays: no reload
            options["temperature"] = 0.0
            options.pop("presence_penalty", None)
        payload: dict[str, Any] = {
            "model": self.resolve_model(),
            "messages": [_ollama_message(m) for m in messages],
            "stream": True,
            "options": options,
        }
        if think is not None:  # False: a reply in seconds, not a reasoning trace in num_ctx
            payload["think"] = think
        if tools:
            payload["tools"] = tools
        if schema:
            payload["format"] = schema
        resp = self._post("chat", payload, CHAT_TIMEOUT_S, stream=True)
        try:
            if resp.status_code >= 400:
                why = self._error(resp)
                if tools and "does not support tools" in why:
                    raise ToolsUnsupportedError(why)
                if tools and _TOOL_CALL_PARSE.search(why):
                    raise ToolCallParseError(f"Ollama answered {resp.status_code}: {why}")
                if _REPEAT_LIMIT.search(why):
                    raise RepeatLimitError(f"Ollama answered {resp.status_code}: {why}")
                raise ProviderError(f"Ollama answered {resp.status_code}: {why}")
            text, raw_calls = self._read_stream(
                resp, cancelled, self.options().get("num_predict"), bool(tools)
            )
        finally:
            resp.close()
        calls = []
        for raw in raw_calls:
            fn = raw.get("function") if isinstance(raw, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                args, error = _arguments(fn.get("arguments"))
                calls.append(ToolCall(fn["name"], args, error))
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if raw_calls:
            message["tool_calls"] = raw_calls
        return Reply(text, calls, message)

    def _read_stream(
        self,
        resp: requests.Response,
        cancelled: Callable[[], bool] | None,
        num_predict: int | None = None,
        tools: bool = False,
    ) -> tuple[str, list[Any]]:
        """``(text, raw tool calls)`` of a streamed reply: one JSON object per line, each with
        a piece of ``message``, the last with ``done``."""
        parts: list[str] = []
        raw_calls: list[Any] = []
        got = False
        cut = False
        evaluated = prompt = 0
        try:
            for line in resp.iter_lines():
                if cancelled is not None and cancelled():
                    raise CancelledError("cancelled")
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except ValueError as err:
                    raise ProviderError(f"Ollama sent an unreadable answer ({err})") from err
                if not isinstance(chunk, dict):
                    raise ProviderError("Ollama sent an unreadable answer")
                if chunk.get("error"):
                    why = str(chunk["error"])[:300]
                    if tools and _TOOL_CALL_PARSE.search(why):
                        raise ToolCallParseError(f"Ollama: {why}")
                    if _REPEAT_LIMIT.search(why):
                        raise RepeatLimitError(f"Ollama: {why}")
                    raise ProviderError(f"Ollama: {why}")
                msg = chunk.get("message")
                if isinstance(msg, dict):
                    got = True
                    if isinstance(msg.get("content"), str):
                        parts.append(msg["content"])
                    if isinstance(msg.get("tool_calls"), list):
                        raw_calls += msg["tool_calls"]
                if chunk.get("done"):
                    cut = chunk.get("done_reason") == "length"
                    evaluated = int(chunk.get("eval_count") or 0)
                    prompt = int(chunk.get("prompt_eval_count") or 0)
                    break
        except requests.RequestException as err:
            raise ProviderError(f"Ollama stopped answering ({err})") from err
        if cut:  # the context or num_predict ran out: Ollama sends what it had, as if whole
            # num_predict: the reply used up its cap while the prompt and reply were well inside
            # the context, so less context would not help
            if (
                num_predict
                and evaluated >= num_predict
                and prompt + evaluated < self.context_tokens
            ):
                raise OutputCapError(
                    f"Ollama's reply was cut off at its limit of {num_predict} tokens", evaluated
                )
            raise TruncatedError("Ollama's reply was cut off at the end of the context")
        if not got:
            raise ProviderError("Ollama's answer has no message")
        return "".join(parts), raw_calls

    def tool_result(self, call: ToolCall, content: str) -> dict[str, Any]:
        return {"role": "tool", "tool_name": call.name, "content": content}

    def unload(self) -> bool:
        """``keep_alive: 0`` for the model (as :meth:`cutpoint.vision.VisionRater.unload`);
        nothing is sent while auto has not resolved one (no request asked for it)."""
        if not self._model:
            return False
        payload = {"model": self._model, "keep_alive": 0}
        try:
            resp = self._post("generate", payload, CONNECT_TIMEOUT_S)
        except ProviderError:
            return False
        resp.close()
        return resp.status_code < 400


def _ollama_message(m: dict[str, Any]) -> dict[str, Any]:
    """A message as ``/api/chat`` takes it: neutral text and image parts (``{"type": "image",
    "media_type", "data" (base64)}``, as the other providers get them) become ``content`` and
    ``images``; any other message as is."""
    content = m.get("content")
    if not isinstance(content, list):
        return m
    parts = [p for p in content if isinstance(p, dict)]
    text = "\n".join(str(p.get("text") or "") for p in parts if p.get("type") == "text")
    images = [str(p.get("data") or "") for p in parts if p.get("type") == "image"]
    out = {k: v for k, v in m.items() if k != "content"} | {"content": text}
    if images:
        out["images"] = images
    return out


class _HttpProvider:
    """What the OpenAI-compatible and Anthropic adapters share: URL, key, timeouts, errors."""

    name = ""

    def __init__(self, url: str, model: str, context_tokens: int, key: str | None) -> None:
        if not unambiguous(url):  # a hand-edited config.json: Settings refuses these
            raise AmbiguousURLError(
                f"{TITLES[self.name]}: the base URL {public(url)!r} has a backslash, a user "
                "name or password, or an unclear host; fix assistant.url in Settings"
            )
        self.url = url
        self.host = host_of(url)
        self.on_machine = is_local(url)  # timeouts, context and key rules
        self.local = is_consent_exempt(url)  # consent: the proxy's port is hosted
        self._model = model
        self._context_tokens = context_tokens  # 0: unset (context_tokens)
        self._key = key or None  # only ever sent in the request headers
        # False: keys.ENV_KEY is not read for this provider (the Vision role on another host)
        self.key_shared = True
        self.vision = False  # True: the Vision role (make_vision), whose key hints differ
        self.timeout = CHAT_TIMEOUT_S if self.on_machine else HOSTED_TIMEOUT_S
        self._caps: Capabilities | None = None

    def __repr__(self) -> str:  # never the key
        return f"{type(self).__name__}({public(self.url)!r}, {self._model!r})"

    @property
    def context_tokens(self) -> int:
        """``assistant.context_tokens``; unset: :meth:`_served_context` for a server on this
        machine, else :data:`ON_MACHINE_CONTEXT_TOKENS`, and :data:`HOSTED_CONTEXT_TOKENS` for
        a hosted one and the subscription proxy (:func:`is_proxy`). Read once per provider; a
        reported context is kept for the session (:meth:`_served`)."""
        if not self._context_tokens:
            # the subscription proxy fronts a hosted model: its context, never asked (#1478)
            here = self.on_machine and not is_proxy(self.url)
            served = self._served(self.url, self._model) if here else None
            fallback = ON_MACHINE_CONTEXT_TOKENS if here else HOSTED_CONTEXT_TOKENS
            self._context_tokens = served or fallback
        return self._context_tokens

    def _served(self, url: str, model: str) -> int | None:
        """:meth:`_served_context`, kept for the session per base URL and model."""
        key = (url, model)
        with _SERVED_LOCK:
            if (hit := _SERVED.get(key)) is not None:
                _SERVED.move_to_end(key)
                return hit
        found = self._served_context()
        if found:
            with _SERVED_LOCK:
                _SERVED[key] = found
                while len(_SERVED) > MAX_SERVED_CONTEXTS:
                    _SERVED.popitem(last=False)
        return found

    def _served_context(self) -> int | None:
        """The context the server reports for the loaded model; None: none reported."""
        return None

    @property
    def title(self) -> str:
        return TITLES[self.name]

    @property
    def model(self) -> str:
        return self._model

    @property
    def has_key(self) -> bool:
        """Whether a key is sent (never the key)."""
        return self._key is not None

    def _headers(self) -> dict[str, str]:
        raise NotImplementedError

    def unload(self) -> bool:
        """Nothing to ask (:meth:`Provider.unload`): no request is sent."""
        return False

    def _need_key(self) -> None:
        """A hosted server needs a key; a local one (LM Studio, llama-server) may not."""
        if self._key is None and not self.on_machine:
            hint = _key_hint(self.name, self.host, shared=self.key_shared, vision=self.vision)
            raise ProviderError(f"No API key for {self.title}: {hint}")

    def _send(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None,
        timeout: float,
    ) -> requests.Response:
        """One request. A key is never sent in clear text to another machine."""
        if self._key and not self.on_machine and urlsplit(url).scheme.lower() != "https":
            raise ProviderError(
                f"{self.title}: use an https:// base URL to send an API key "
                f"(it is not sent over http:// to {self.host})"
            )
        send = requests.post if method == "POST" else requests.get
        try:
            # never followed: requests would resend the key (and, on 307/308, the body) there
            resp = send(
                url,
                json=payload,
                headers=self._headers(),
                timeout=(CONNECT_TIMEOUT_S, timeout),
                allow_redirects=False,
                auth=_headers_only,
                **_direct(self.on_machine),
            )
        except requests.Timeout as err:
            raise ProviderError(f"{self.title} did not answer within {timeout:g} s") from err
        except requests.RequestException as err:
            why = keys.redact(
                public(f"{self.title} is not reachable at {host_port(self.url)} ({err})")
            )
            raise ProviderError(why) from err
        if moved := _redirect(self.title, resp, "base URL", "the Models tab"):
            raise moved
        return resp

    @staticmethod
    def _why(resp: requests.Response) -> str:
        """The error text of an answer: ``{"error": {"message"}}`` (OpenAI, Anthropic),
        ``{"error": "..."}``, else the body; keys redacted."""
        try:
            body = resp.json()
        except ValueError:
            body = None
        text: Any = None
        if isinstance(body, dict):
            err = body.get("error")
            text = err.get("message") if isinstance(err, dict) else err
            text = text or body.get("message") or body.get("detail")
        return keys.redact(str(text or resp.text or resp.reason or ""))[:MAX_ERROR]

    def _fail(self, resp: requests.Response, why: str | None = None) -> ProviderError:
        code = resp.status_code
        why = self._why(resp) if why is None else why
        if code in (401, 403):
            names = keys.env_names(self.name, self.host)
            if not self.key_shared:  # never read for this host (the Vision role)
                names = [n for n in names if n != keys.ENV_KEY]
            check = "".join(f"{n} or " for n in names) + "the key saved in the Models tab"
            if self.vision:  # UI jobs get no key variables: they use the keyring's only
                check = "the key saved in the Models tab" + "".join(
                    f" (or, for command-line runs, {n})" for n in names[:1]
                )
            return ProviderError(
                f"{self.title} rejected the API key ({code}: {why}); check {check}"
            )
        if code == 404:
            return ProviderError(
                f"{self.title} has no model {self.model} at {public(self.url)} (404: {why}); "
                "check the model and base URL in the Models tab"
            )
        if code == 429:
            return ProviderError(
                f"{self.title} is rate limiting or out of credit (429: {why}); try again later"
            )
        if code >= 500:
            return ProviderError(f"{self.title} answered {code}: {why}; try again later")
        return ProviderError(f"{self.title} answered {code}: {why}")

    def _read(self, resp: requests.Response) -> dict[str, Any]:
        try:
            data = resp.json()
        except ValueError as err:
            raise ProviderError(f"{self.title} sent an unreadable answer ({err})") from err
        if not isinstance(data, dict):
            raise ProviderError(f"{self.title} sent an unreadable answer")
        return data

    @staticmethod
    def _stop(cancelled: Callable[[], bool] | None) -> None:
        """A hosted reply is not streamed: a cancelled turn stops before and after it."""
        if cancelled is not None and cancelled():
            raise CancelledError("cancelled")


class OpenAIProvider(_HttpProvider):
    """OpenAI's ``/v1/responses`` at ``api.openai.com`` (its current models make tool calls only
    there, #536), else ``/v1/chat/completions`` for the servers that speak it (LM Studio, vLLM,
    llama-server, OpenRouter), with ``tools`` or a ``json_schema`` reply format.

    A base URL with a path (``https://host/api/v1``) is used as given; a bare host gets ``/v1``.
    ``model`` "": the server's only model (``/v1/models``), else an error listing them.
    """

    name = "openai"
    default_url = OPENAI_URL

    def __init__(self, url: str, model: str, context_tokens: int, key: str | None) -> None:
        super().__init__(_openai_base(url or self.default_url), model, context_tokens, key)
        self._no_schema = False  # the server refused response_format: later calls leave it out
        self._no_thinking = False  # the server refused chat_template_kwargs: same
        self._no_temperature = False  # the model refused temperature (deterministic): same

    @property
    def title(self) -> str:
        return "OpenAI API" if self.host == "api.openai.com" else f"OpenAI-compatible {self.host}"

    @property
    def model(self) -> str:
        return self._model or AUTO_SERVER_MODEL

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}"} if self._key else {}

    @property
    def responses(self) -> bool:
        """Whether the Responses API is used: OpenAI's own host only (xAI and compatible
        servers speak Chat Completions)."""
        return self.name == "openai" and keys.official("openai", self.host)

    @property
    def asks_no_thinking(self) -> bool:
        """Whether ``chat_template_kwargs`` is sent: OpenAI-compatible servers (``openai`` at a
        base URL other than an official host), not OpenAI's own host, xAI or the proxy."""
        return (
            self.name == "openai"
            and self.host.lower().rstrip(".") not in keys.OFFICIAL_HOST.values()
            and not self._no_thinking
        )

    def _served_context(self) -> int | None:
        """The context of the loaded model as the server on this machine reports it (#1478):
        LM Studio's ``GET /api/v1/models`` (``config.context_length`` of the model's loaded
        instance), else llama.cpp's ``GET /props`` (``default_generation_settings.n_ctx``, the
        context of one request). Only for a base URL ending in ``/v1``, whose root they are at.
        None when neither answers with one; logged."""
        if not self.url.endswith("/v1"):
            logger.info("assistant: %s: no context to ask for at this URL", self.title)
            return None
        root = self.url[: -len("/v1")]
        for ask in (self._lm_studio_context, self._llama_cpp_context):
            try:
                found = ask(root)
            except (ProviderError, ValueError, KeyError, TypeError, AttributeError) as err:
                logger.debug(
                    "assistant: %s: %s gave no context (%s)", self.title, ask.__name__, err
                )
                if isinstance(err.__cause__, requests.ConnectionError):
                    break  # not reachable: the other server's question would wait again
                continue
            if isinstance(found, int) and not isinstance(found, bool) and found > 0:
                logger.info("assistant: %s reports a context of %d tokens", self.title, found)
                return found
        logger.info(
            "assistant: %s reports no context for its model; assuming %d tokens "
            "(set context_tokens in Settings to change it)",
            self.title,
            ON_MACHINE_CONTEXT_TOKENS,
        )
        return None

    def _probe(self, url: str) -> dict[str, Any]:
        resp = self._send("GET", url, None, CONTEXT_PROBE_TIMEOUT_S)
        if resp.status_code >= 400:
            resp.close()
            raise ProviderError(f"HTTP {resp.status_code}")
        return self._read(resp)

    def _lm_studio_context(self, root: str) -> int | None:
        """LM Studio: the loaded instance of the model chosen (or the only one loaded)."""
        loaded = [
            (m.get("key"), inst)
            for m in self._probe(f"{root}/api/v1/models")["models"]
            for inst in m.get("loaded_instances") or []
        ]
        if self._model:  # the chosen model's instance; another model's context is not its
            pick = [i for key, i in loaded if self._model in (key, i.get("id"))]
        else:
            pick = [loaded[0][1]] if len(loaded) == 1 else []
        return pick[0]["config"]["context_length"] if pick else None

    def _llama_cpp_context(self, root: str) -> int | None:
        """llama.cpp's llama-server: the context of each of its slots."""
        return self._probe(f"{root}/props")["default_generation_settings"]["n_ctx"]

    def _models(self) -> list[str]:
        resp = self._send("GET", f"{self.url}/models", None, CHECK_TIMEOUT_S)
        if resp.status_code >= 400:
            raise self._fail(resp)
        rows = self._read(resp).get("data")
        return [r["id"] for r in rows or [] if isinstance(r, dict) and isinstance(r.get("id"), str)]

    def list_models(self) -> list[dict[str, str]]:
        """The chat models, ``{id, name}`` (the API gives no display name): every id but those
        starting with one of :data:`NON_CHAT_PREFIXES` or containing one of
        :data:`NON_CHAT_PARTS`."""
        self._need_key()
        ids = [i for i in self._models() if _chats(i, self.responses)]
        return [{"id": i, "name": i} for i in sorted(ids)]

    def resolve_model(self) -> str:
        if not self._model:
            self._need_key()
            ids = self._models()
            if len(ids) != 1:
                listed = f"; it lists {', '.join(ids[:8])}" if ids else ""
                raise ProviderError(f"Choose a model for {self.title} in the Models tab{listed}")
            self._model = ids[0]
        return self._model

    def capabilities(self) -> Capabilities:
        """Reached with the key (``/v1/models``) and a model chosen. Tool calls are assumed: a
        server that refuses them is asked again in JSON mode (:class:`ToolsUnsupportedError`)."""
        if self._caps is None:
            self._need_key()
            if self._model:
                self._models()  # reachable, and the key accepted
            else:
                self.resolve_model()
            self._caps = Capabilities(True, True)
        return self._caps

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        schema: dict[str, Any] | None = None,
        cancelled: Callable[[], bool] | None = None,
        deterministic: bool = False,
    ) -> Reply:
        self._need_key()
        if self.responses:
            endpoint, payload = "responses", self._responses_payload(messages, tools, schema)
        else:
            endpoint = "chat/completions"
            # image parts (Vision) as image_url data URLs
            wire = [_format_openai_message(m) for m in messages]
            payload = {"model": self.resolve_model(), "messages": wire}
            if tools:
                payload["tools"] = tools
            if schema and not self._no_schema:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "cutpoint_reply", "schema": schema},
                }
            if self.asks_no_thinking:
                payload["chat_template_kwargs"] = dict(NO_THINKING)
        if deterministic and not self._no_temperature:
            payload["temperature"] = 0
        self._stop(cancelled)
        resp = self._send("POST", f"{self.url}/{endpoint}", payload, self.timeout)
        self._stop(cancelled)
        for _ in _OPTIONAL_FIELDS:  # each optional field is dropped once, then remembered
            refused = (
                refused_field(self._why(resp), payload) if resp.status_code in (400, 422) else None
            )
            if refused is None:
                break
            # the prompt asks for JSON anyway; the caller still checks the reply
            logger.info("%s refused %s: asking without it", self.title, refused)
            if refused == "response_format":
                self._no_schema = True
            elif refused == "temperature":
                self._no_temperature = True
            else:
                self._no_thinking = True
            del payload[refused]
            resp = self._send("POST", f"{self.url}/{endpoint}", payload, self.timeout)
            self._stop(cancelled)
        if resp.status_code < 400:
            data = self._read(resp)
            return self._responses_reply(data) if self.responses else self._reply(data)
        why = self._why(resp)
        low = why.lower()
        if tools and "tool" in low and any(w in low for w in _NO_TOOLS):
            raise ToolsUnsupportedError(why)
        raise self._fail(resp, why)

    def _reply(self, data: dict[str, Any]) -> Reply:
        choices = data.get("choices")
        first = choices[0] if isinstance(choices, list) and choices else None
        msg = first.get("message") if isinstance(first, dict) else None
        if not isinstance(msg, dict):
            raise ProviderError(f"{self.title}'s answer has no message")
        content = msg.get("content")
        if isinstance(content, list):  # content parts
            content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
        text = content if isinstance(content, str) else ""
        reasoning = ""
        if not text.strip():  # a thinking model's answer may be in its reasoning field (#986)
            found = (msg.get(k) for k in ("reasoning_content", "reasoning"))
            reasoning = next((r for r in found if isinstance(r, str) and r.strip()), "")
        if isinstance(first, dict) and first.get("finish_reason") == "length":
            raise TruncatedError(f"{self.title}'s reply was cut off; try a simpler request")
        calls: list[ToolCall] = []
        raw_calls: list[dict[str, Any]] = []
        raw_list = msg.get("tool_calls")
        for n, raw in enumerate(raw_list if isinstance(raw_list, list) else [], 1):
            fn = raw.get("function") if isinstance(raw, dict) else None
            if not (isinstance(fn, dict) and isinstance(fn.get("name"), str)):
                continue
            rid = raw.get("id")
            cid = rid if isinstance(rid, str) and rid else f"call_{n}"
            args, error = _arguments(fn.get("arguments"))
            calls.append(ToolCall(fn["name"], args, error, cid))
            arguments = fn.get("arguments")
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments if arguments is not None else {})
            raw_calls.append(
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": fn["name"], "arguments": arguments},
                }
            )
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if raw_calls:
            message["tool_calls"] = raw_calls
        finish = first.get("finish_reason") if isinstance(first, dict) else None
        return Reply(text, calls, message, reasoning, finish if isinstance(finish, str) else "")

    def _responses_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        schema: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """A ``/v1/responses`` request, not stored: system messages as ``instructions``, the rest
        as input items; function tools flattened and non-strict, as Chat Completions takes them."""
        instructions: list[str] = []
        items: list[dict[str, Any]] = []
        for m in messages:
            role, content = m.get("role"), m.get("content")
            if "type" in m:  # a function_call_output (tool_result)
                items.append(m)
            elif role == "system":
                if isinstance(content, str) and content.strip():
                    instructions.append(content)
            elif role == "assistant" and isinstance(m.get("output"), list):
                items += m["output"]  # a reply's items as sent, reasoning and calls included
            elif role == "user" and isinstance(content, list):  # text and image parts
                parts = [_responses_part(p) for p in content if isinstance(p, dict)]
                items.append({"role": "user", "content": parts})
            elif role in ("user", "assistant") and isinstance(content, str) and content.strip():
                item = {"role": role, "content": content}
                if role == "assistant":  # an earlier reply: OpenAI asks for its phase
                    item["phase"] = "final_answer"
                items.append(item)
        # store false: OpenAI keeps no copy of the chat; its reasoning items then carry
        # encrypted_content by default, so they replay without include
        payload: dict[str, Any] = {"model": self.resolve_model(), "input": items, "store": False}
        if instructions:
            payload["instructions"] = "\n\n".join(instructions)
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters") or {"type": "object"},
                    "strict": False,
                }
                for t in tools
                if isinstance(fn := t.get("function"), dict)
            ]
        if schema:
            payload["text"] = {
                "format": {"type": "json_schema", "name": "cutpoint_reply", "schema": schema}
            }
        return payload

    def _responses_reply(self, data: dict[str, Any]) -> Reply:
        """A ``/v1/responses`` answer: the text of its ``message`` items and its
        ``function_call`` items. :attr:`Reply.message` keeps every output item for the next
        request, which sends them back as they came (reasoning items go back with the calls)."""
        output = data.get("output")
        if not isinstance(output, list):
            raise ProviderError(f"{self.title}'s answer has no output")
        if data.get("status") == "incomplete":  # a tool call cut off midway is not one to run
            details = data.get("incomplete_details")
            why = details.get("reason") if isinstance(details, dict) else None
            raise TruncatedError(
                f"{self.title}'s reply was cut off ({why or 'incomplete'}); try a simpler request"
            )
        texts: list[tuple[Any, str]] = []  # (phase, text) of each message item
        refused = False
        calls: list[ToolCall] = []
        items = [i for i in output if isinstance(i, dict) and isinstance(i.get("type"), str)]
        for item in items:
            if item["type"] == "message" and isinstance(item.get("content"), list):
                parts: list[str] = []
                for c in item["content"]:
                    if not isinstance(c, dict):
                        continue
                    if c.get("type") == "output_text" and isinstance(c.get("text"), str):
                        parts.append(c["text"])
                    refused = refused or c.get("type") == "refusal"
                if parts:
                    texts.append((item.get("phase"), "".join(parts)))
            elif item["type"] == "function_call" and isinstance(item.get("name"), str):
                args, error = _arguments(item.get("arguments"))
                calls.append(ToolCall(item["name"], args, error, str(item.get("call_id") or "")))
        final = [t for phase, t in texts if phase == "final_answer"]  # not the commentary
        text = "\n\n".join(final or [t for _, t in texts])
        if refused and not text and not calls:
            raise ProviderError(f"{self.title} declined this request")
        return Reply(text, calls, {"role": "assistant", "content": text, "output": items})

    def tool_result(self, call: ToolCall, content: str) -> dict[str, Any]:
        if self.responses:
            return {"type": "function_call_output", "call_id": call.id, "output": content}
        return {"role": "tool", "tool_call_id": call.id, "content": content}


class XAIProvider(OpenAIProvider):
    """xAI's (Grok's) OpenAI-compatible API at :data:`XAI_URL`, with its own key
    (``XAI_API_KEY`` or the keyring's ``xai`` entry, only for ``api.x.ai``)."""

    name = "xai"
    default_url = XAI_URL

    @property
    def title(self) -> str:
        return "xAI" if keys.official(self.name, self.host) else f"xAI-compatible {self.host}"


class AnthropicProvider(_HttpProvider):
    """Anthropic's Messages API (``/v1/messages``) with tool use.

    System messages become ``system``; consecutive messages of one role are merged, so the
    results of one reply's tool calls go back in one user message. A reply ``schema`` (without
    ``tools``) is enforced as a forced call of the tool :data:`SCHEMA_TOOL` whose input schema
    it is; its input is the reply's text, as JSON (#1639). A model that refuses forced tool use
    gets the schema as structured output (``output_config.format``) instead, in the stricter
    form :func:`structured_schema` makes, or none when it has no such form (#1733).
    """

    name = "anthropic"

    def __init__(self, url: str, model: str, context_tokens: int, key: str | None) -> None:
        super().__init__(_http_url(url or ANTHROPIC_URL), model, context_tokens, key)
        self._no_temperature = False  # the model refused temperature (deterministic): left out

    @property
    def model(self) -> str:
        return self._model or DEFAULT_ANTHROPIC_MODEL

    @property
    def _no_forced_tool(self) -> bool:
        """The model refused a forced tool_choice in this process: a schema goes as structured
        output (#1733). Kept per host and model, as the UI makes a provider per request."""
        with _NO_FORCED_TOOL_LOCK:
            return (self.host, self.model) in _NO_FORCED_TOOL

    def _refused_forced_tool(self) -> None:
        """Remember :attr:`_no_forced_tool`; logged once per host and model."""
        with _NO_FORCED_TOOL_LOCK:
            new = (self.host, self.model) not in _NO_FORCED_TOOL
            _NO_FORCED_TOOL.add((self.host, self.model))
        if new:
            logger.info(
                "%s: %s refuses forced tool use; using structured output instead",
                self.title,
                self.model,
            )

    def _headers(self) -> dict[str, str]:
        out = {"anthropic-version": ANTHROPIC_VERSION}
        if self._key:
            out["x-api-key"] = self._key
        return out

    def capabilities(self) -> Capabilities:
        """The model exists and the key is accepted (``/v1/models/<model>``); every Claude
        model has tool use (so a reply schema, as a forced tool call) and takes images."""
        if self._caps is None:
            self._need_key()
            url = f"{self.url}/v1/models/{quote(self.model, safe='')}"
            resp = self._send("GET", url, None, CHECK_TIMEOUT_S)
            if resp.status_code >= 400:
                raise self._fail(resp)
            self._caps = Capabilities(True, True, True)
        return self._caps

    def list_models(self) -> list[dict[str, str]]:
        """The models, ``{id, name}`` (``display_name``), from ``/v1/models``: every page
        (``has_more``, ``after_id``), at most :data:`MAX_MODEL_PAGES`."""
        self._need_key()
        out: list[dict[str, str]] = []
        after = ""
        for _ in range(MAX_MODEL_PAGES):
            url = f"{self.url}/v1/models?limit=1000"
            if after:
                url += f"&after_id={quote(after, safe='')}"
            resp = self._send("GET", url, None, CHECK_TIMEOUT_S)
            if resp.status_code >= 400:
                raise self._fail(resp)
            data = self._read(resp)
            rows = [
                r
                for r in data.get("data") or []
                if isinstance(r, dict) and isinstance(r.get("id"), str)
            ]
            for r in rows:
                name = r.get("display_name")
                out.append({"id": r["id"], "name": name if isinstance(name, str) else r["id"]})
            last = data.get("last_id")
            if data.get("has_more") is not True or not rows:
                break
            after = last if isinstance(last, str) and last else rows[-1]["id"]
        return out

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        schema: dict[str, Any] | None = None,
        cancelled: Callable[[], bool] | None = None,
        deterministic: bool = False,
    ) -> Reply:
        self._need_key()
        forced = bool(schema) and not tools  # the schema as a forced tool call
        system, wire = _anthropic_messages(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "messages": wire,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [
                {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters") or {"type": "object"},
                }
                for t in tools
                if isinstance(fn := t.get("function"), dict)
            ]
        elif forced and self._no_forced_tool:
            self._structured(payload, schema or {})
        elif forced:
            payload["tools"] = [
                {
                    "name": SCHEMA_TOOL,
                    "description": "Give your answer.",
                    "input_schema": schema,
                }
            ]
            payload["tool_choice"] = {"type": "tool", "name": SCHEMA_TOOL}
        if deterministic and not self._no_temperature:
            payload["temperature"] = 0
        self._stop(cancelled)
        timeout = max(self.timeout, ANTHROPIC_TIMEOUT_S)  # a whole MAX_TOKENS reply
        resp = self._send("POST", f"{self.url}/v1/messages", payload, timeout)
        self._stop(cancelled)
        # each refusal is learned once and its field dropped: at most two more requests
        for _ in range(2):
            if resp.status_code != 400:
                break
            why = self._why(resp)
            if refused_field(why, payload) == "temperature":
                logger.info("%s refused temperature: asking without it", self.title)
                self._no_temperature = True
                del payload["temperature"]
            elif "tool_choice" in payload and refuses_forced_tool(why):
                self._refused_forced_tool()
                del payload["tools"], payload["tool_choice"]
                self._structured(payload, schema or {})
            else:
                break
            resp = self._send("POST", f"{self.url}/v1/messages", payload, timeout)
            self._stop(cancelled)
        if resp.status_code >= 400:
            raise self._fail(resp)
        data = self._read(resp)
        stop = data.get("stop_reason")
        if stop == "max_tokens":  # a tool call cut off midway is not one to run
            # the output cap, not the context (that is a 400): less context would not help
            raise OutputCapError(
                f"{self.title}'s reply was cut off at its limit of {MAX_TOKENS} tokens", MAX_TOKENS
            )
        if stop == "refusal":
            raise ProviderError(f"{self.title} declined this request")
        content = data.get("content")
        if not isinstance(content, list):
            raise ProviderError(f"{self.title}'s answer has no content")
        parts: list[str] = []
        calls: list[ToolCall] = []
        blocks: list[dict[str, Any]] = []
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text" and isinstance(b.get("text"), str):
                parts.append(b["text"])
                blocks.append({"type": "text", "text": b["text"]})
            elif forced and b.get("type") == "tool_use" and b.get("name") == SCHEMA_TOOL:
                # the answer itself (any text before it left out), not a call to run
                answer = json.dumps(b.get("input"), ensure_ascii=False)
                parts, blocks = [answer], [{"type": "text", "text": answer}]
                break
            elif b.get("type") == "tool_use" and isinstance(b.get("name"), str):
                cid = str(b.get("id") or "")
                args, error = _arguments(b.get("input"))
                calls.append(ToolCall(b["name"], args, error, cid))
                blocks.append({"type": "tool_use", "id": cid, "name": b["name"], "input": args})
        if "format" in payload.get("output_config", {}) and parts:  # as the forced tool's
            try:
                answer = json.dumps(json.loads("".join(parts)), ensure_ascii=False)
            except ValueError:  # not JSON after all: the caller checks the text
                answer = None
            if answer is not None:
                parts, blocks = [answer], [{"type": "text", "text": answer}]
        return Reply("".join(parts), calls, {"role": "assistant", "content": blocks})

    @staticmethod
    def _structured(payload: dict[str, Any], schema: dict[str, Any]) -> None:
        """``schema`` as structured output in ``payload`` (``output_config.format``, merged
        into any ``output_config``); none when it has no form structured output takes: the
        prompt asks for the JSON and the caller checks the reply."""
        strict = structured_schema(schema)
        if strict is not None:
            config = payload.setdefault("output_config", {})
            config["format"] = {"type": "json_schema", "schema": strict}

    def tool_result(self, call: ToolCall, content: str) -> dict[str, Any]:
        block = {"type": "tool_result", "tool_use_id": call.id, "content": content}
        return {"role": "user", "content": [block]}


SCHEMA_TOOL = "cutpoint_reply"  # AnthropicProvider: the forced tool a reply schema is

# Words of a model's 400 refusal of a forced tool_choice ("tool_choice: type "tool" and "any"
# are not supported for this model"): the field and any of these (#1733).
_FORCED_TOOL_REFUSAL = ("not supported", "unsupported", "does not support")
# (host, model) of the models that refused a forced tool_choice, for this process only (#1733)
_NO_FORCED_TOOL: set[tuple[str, str]] = state.register_container(__name__, "_NO_FORCED_TOOL", set())
_NO_FORCED_TOOL_LOCK = threading.Lock()

# What Anthropic's structured output (``output_config.format``) takes of JSON Schema (#1733),
# in one place to adjust when the API changes. These keywords are left out of the copy sent
# (the callers check and clamp the reply)...
STRUCTURED_DROPPED = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "maxItems",
        "minProperties",
        "maxProperties",
    }
)
STRUCTURED_MAX_MIN_ITEMS = 1  # ... and ``minItems`` above this.
# Every object gets ``additionalProperties: false`` and every property in ``required``; an
# object with ``additionalProperties`` other than false (a map) or ``patternProperties`` has
# no such form.
_SCHEMA_MAPS = ("properties", "$defs", "definitions")  # keywords whose values are schemas
_SCHEMA_ONE = ("items", "not", "additionalItems", "contains")
_SCHEMA_LISTS = ("anyOf", "allOf", "oneOf", "prefixItems")


def refuses_forced_tool(why: str) -> bool:
    """Whether the 400 error text ``why`` refuses a forced ``tool_choice`` (#1733)."""
    low = why.lower()
    return "tool_choice" in low and any(w in low for w in _FORCED_TOOL_REFUSAL)


class _NoStrictForm(ValueError):
    """The schema has no form Anthropic's structured output takes."""


def structured_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """A copy of ``schema`` as Anthropic's structured output takes it: the keywords of
    :data:`STRUCTURED_DROPPED` (and ``minItems`` above :data:`STRUCTURED_MAX_MIN_ITEMS`) left
    out, every object closed (``additionalProperties: false``) with every property required.
    None: it has a map object, which has no such form. ``schema`` is never changed."""
    try:
        return _strict(schema)
    except _NoStrictForm:
        return None


def _strict(node: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k in STRUCTURED_DROPPED:
            continue
        if k == "minItems" and isinstance(v, int) and v > STRUCTURED_MAX_MIN_ITEMS:
            continue
        if k == "patternProperties" or (k == "additionalProperties" and v is not False):
            raise _NoStrictForm(k)
        if k in _SCHEMA_MAPS and isinstance(v, dict):
            out[k] = {n: _strict(sub) if isinstance(sub, dict) else sub for n, sub in v.items()}
        elif k in _SCHEMA_ONE and isinstance(v, dict):
            out[k] = _strict(v)
        elif k in _SCHEMA_LISTS and isinstance(v, list):
            out[k] = [_strict(sub) if isinstance(sub, dict) else sub for sub in v]
        else:  # a value, not a schema (enum, description, ...): a deep copy
            out[k] = json.loads(json.dumps(v))
    kind = node.get("type")
    if kind == "object" or (isinstance(kind, list) and "object" in kind) or "properties" in node:
        out["additionalProperties"] = False
        props = out.get("properties")
        if isinstance(props, dict):
            out["required"] = list(props)
    return out


def _anthropic_block(b: dict[str, Any]) -> dict[str, Any]:
    """A content block as the Messages API takes it: the neutral image part
    ``{"type": "image", "media_type", "data" (base64)}`` becomes a base64 ``source``."""
    if b.get("type") != "image":
        return b
    source = {"type": "base64", "media_type": b["media_type"], "data": b["data"]}
    return {"type": "image", "source": source}


def _responses_part(p: dict[str, Any]) -> dict[str, Any]:
    """A neutral text or image part as a Responses input part (an image as a data URL)."""
    if p.get("type") == "image":
        return {"type": "input_image", "image_url": f"data:{p['media_type']};base64,{p['data']}"}
    return {"type": "input_text", "text": str(p.get("text") or "")}


def _anthropic_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """``(system, messages)`` for the Messages API: system text joined, each message as content
    blocks without empty text, consecutive messages of one role merged."""
    system: list[str] = []
    out: list[dict[str, Any]] = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role == "system":
            if isinstance(content, str) and content.strip():
                system.append(content)
            continue
        if role not in ("user", "assistant"):
            continue
        raw = [{"type": "text", "text": content}] if isinstance(content, str) else content
        blocks = [
            _anthropic_block(b)
            for b in (raw if isinstance(raw, list) else [])
            if isinstance(b, dict)
            and not (b.get("type") == "text" and not str(b.get("text") or "").strip())
        ]
        if not blocks:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"] = [*out[-1]["content"], *blocks]
        else:
            out.append({"role": role, "content": blocks})
    return "\n\n".join(system), out


def _ollama(settings: AssistantSettings) -> Provider:
    return OllamaProvider(
        settings.url or ollama_url(),
        settings.model,  # "": auto (OllamaProvider.resolve_model)
        settings.context_tokens or OLLAMA_CONTEXT_TOKENS,
    )


CLAUDE_CODE_IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."
DEFAULT_CODEX_MODEL = "gpt-5.6-sol"
DEFAULT_ANTIGRAVITY_MODEL = "gemini-3.1-pro"
DEFAULT_SUBSCRIPTION_MODELS: dict[str, str] = {
    "claude-code": DEFAULT_ANTHROPIC_MODEL,
    "codex": DEFAULT_CODEX_MODEL,
    "antigravity": DEFAULT_ANTIGRAVITY_MODEL,
}
SUBSCRIPTION_PROVIDERS = ("claude-code", "codex", "antigravity")
SUBSCRIPTION_HOSTS = {
    "claude-code": "api.anthropic.com",
    "codex": "chatgpt.com",
    "antigravity": "daily-cloudcode-pa.googleapis.com",
}


def is_subscription(name: str | Provider) -> bool:
    if not isinstance(name, str):
        name = getattr(name, "name", "")
    return name in SUBSCRIPTION_PROVIDERS


def _format_openai_message(m: dict[str, Any]) -> dict[str, Any]:
    msg = dict(m)
    content = msg.get("content")
    if isinstance(content, list):
        converted_parts: list[dict[str, Any]] = []
        for p in content:
            if not isinstance(p, dict):
                continue
            ptype = p.get("type")
            if ptype == "text":
                converted_parts.append({"type": "text", "text": str(p.get("text") or "")})
            elif ptype == "image":
                media_type = p.get("media_type") or "image/jpeg"
                data = p.get("data") or ""
                converted_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{data}"},
                    }
                )
            else:
                converted_parts.append(p)
        msg["content"] = converted_parts
    return msg


class SubscriptionProvider(OpenAIProvider):
    """A subscription provider (Claude Code, Codex, or Antigravity)
    routed through the external CLIProxyAPI daemon over loopback.
    """

    def __init__(
        self,
        provider: str,
        url: str = "",
        model: str = "",
        context_tokens: int = 0,
    ) -> None:
        self.name = provider
        if url and url.strip():
            raise AmbiguousURLError(
                f"{TITLES.get(provider, provider)} does not accept a custom base URL; CLIProxyAPI handles routing"
            )
        super().__init__(OPENAI_URL, model, context_tokens, key=None)
        self.host = SUBSCRIPTION_HOSTS.get(provider, "hosted")
        self.local = False

    @property
    def title(self) -> str:
        return TITLES.get(self.name, self.name)

    @property
    def model(self) -> str:
        return self._model or DEFAULT_SUBSCRIPTION_MODELS.get(self.name, "")

    @property
    def responses(self) -> bool:
        return False

    @property
    def has_key(self) -> bool:
        st = cliproxy.cached_status(self.name)
        return bool(st.get("logged_in"))

    def _need_key(self) -> None:
        st = cliproxy.cached_status(self.name)
        if not st.get("logged_in"):
            # a cached logout may predate a login in another process: ask once more first
            st = cliproxy.status(self.name)
        if not st.get("logged_in"):
            err = st.get("error") or f"{self.title}: run cutpoint login {self.name} first"
            raise ProviderError(err)

    def resolve_model(self) -> str:
        if not self._model:
            models = self.list_models()
            if not models:
                raise ProviderError(f"{self.title}: no models available from proxy")
            available = [m["id"] for m in models]
            def_model = DEFAULT_SUBSCRIPTION_MODELS.get(self.name, "")
            if def_model and def_model in available:
                self._model = def_model
            elif self.name == "antigravity":
                self._model = next((m for m in available if m.startswith("gemini-")), available[0])
            else:
                self._model = available[0]
        return self._model

    def list_models(self) -> list[dict[str, str]]:
        try:
            return cliproxy.list_models(self.name)
        except cliproxy.ProxyError as err:
            raise ProviderError(str(err)) from err

    def capabilities(self) -> Capabilities:
        """Logged in on a running proxy (one status request, reused as
        :func:`cliproxy.cached_status` reuses it; never starts the proxy or logs in), as every
        other provider proves it is reachable (A299). Tool calls; no JSON schema."""
        if self._caps is None:
            self._need_key()
            self._caps = Capabilities(tool_calls=True, json_schema=False)
        return self._caps

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        schema: dict[str, Any] | None = None,
        cancelled: Callable[[], bool] | None = None,
        deterministic: bool = False,
    ) -> Reply:
        # deterministic is not sent: the proxy's models (Codex's among them) may refuse a
        # temperature, and the reply is checked either way
        formatted_messages = [_format_openai_message(m) for m in messages]
        if self.name == "claude-code":
            has_identity = any(
                m.get("role") == "system" and CLAUDE_CODE_IDENTITY in str(m.get("content") or "")
                for m in formatted_messages
            )
            if not has_identity:
                formatted_messages.insert(0, {"role": "system", "content": CLAUDE_CODE_IDENTITY})
        payload: dict[str, Any] = {
            "model": self.resolve_model(),
            "messages": formatted_messages,
        }
        if tools:
            payload["tools"] = tools
        if schema and not self._no_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "cutpoint_reply", "schema": schema},
            }
        self._stop(cancelled)
        try:
            try:
                resp_data = cliproxy.chat(self.name, payload)
            except cliproxy.ProxyHTTPError as err:
                # same as OpenAIProvider.chat: refused once, asked again without it, remembered
                if err.status != 400 or "response_format" not in payload:
                    raise
                if refused_field(str(err), payload) != "response_format":
                    raise
                logger.info("%s refused response_format: asking without it", self.title)
                self._no_schema = True
                del payload["response_format"]
                resp_data = cliproxy.chat(self.name, payload)
        except cliproxy.ProxyError as err:
            why = str(err)
            low = why.lower()
            if tools and "tool" in low and any(w in low for w in _NO_TOOLS):
                raise ToolsUnsupportedError(why) from err
            raise ProviderError(f"{self.title} failed: {why}") from err
        self._stop(cancelled)
        return self._reply(resp_data)

    def _reply(self, data: dict[str, Any]) -> Reply:
        choices = data.get("choices")
        first = choices[0] if isinstance(choices, list) and choices else None
        if isinstance(first, dict):
            finish = first.get("finish_reason")
            if finish == "length":
                raise TruncatedError(f"{self.title}'s reply was cut off; try a simpler request")
            if finish == "content_filter":
                raise ProviderError(f"{self.title} declined this request (content filter)")
        reply = super()._reply(data)
        if (
            isinstance(first, dict)
            and first.get("finish_reason") == "tool_calls"
            and not reply.tool_calls
        ):
            raise ProviderError(f"{self.title}'s answer ended without completed tool calls")
        msg = first.get("message") if isinstance(first, dict) else None
        if isinstance(msg, dict) and isinstance(reply.message, dict):
            for k, v in msg.items():
                if k not in reply.message:
                    reply.message[k] = v
        return reply


def _claude_code(settings: AssistantSettings) -> Provider:
    return SubscriptionProvider(
        "claude-code", settings.url, settings.model, settings.context_tokens
    )


def _antigravity(settings: AssistantSettings) -> Provider:
    return SubscriptionProvider(
        "antigravity", settings.url, settings.model, settings.context_tokens
    )


def _codex(settings: AssistantSettings) -> Provider:
    return SubscriptionProvider("codex", settings.url, settings.model, settings.context_tokens)


DEFAULT_URLS = {"openai": OPENAI_URL, "anthropic": ANTHROPIC_URL, "xai": XAI_URL}


def key_host(name: str, url: str) -> str:
    """The host a ``name`` provider with base URL ``url`` ("": its default) sends its key to:
    what its key is looked up and saved for (:func:`cutpoint.assistant.keys.lookup`)."""
    return host_of(_http_url(url or DEFAULT_URLS.get(name, "")))


def is_preset(name: str, url: str) -> bool:
    """Whether base URL ``url`` of provider ``name`` is its preset's (:data:`PRESETS`): "" or
    the official base URL itself (Ollama: the configured Ollama URL). Any other is custom."""
    if not url:
        return True
    if name == "ollama":
        try:
            default = ollama_url()
        except (ValueError, TypeError):  # a bad OLLAMA_HOST or config.json
            return False
        return _http_url(url).lower() == _http_url(default).lower()
    default = DEFAULT_URLS.get(name)
    if not default:
        return False
    norm = _http_url if name == "anthropic" else _openai_base
    return norm(url).lower() == default.lower()


def _openai(settings: AssistantSettings) -> Provider:
    key = keys.lookup("openai", key_host("openai", settings.url))[0]
    return OpenAIProvider(settings.url, settings.model, settings.context_tokens, key)


def _xai(settings: AssistantSettings) -> Provider:
    key = keys.lookup("xai", key_host("xai", settings.url))[0]
    return XAIProvider(settings.url, settings.model, settings.context_tokens, key)


def _anthropic(settings: AssistantSettings) -> Provider:
    key = keys.lookup("anthropic", key_host("anthropic", settings.url))[0]
    return AnthropicProvider(settings.url, settings.model, settings.context_tokens, key)


# provider name in config.json -> builder; config.ASSISTANT_PROVIDERS lists the names it accepts
PROVIDERS: dict[str, Callable[[AssistantSettings], Provider]] = {
    "ollama": _ollama,
    "openai": _openai,
    "anthropic": _anthropic,
    "claude-code": _claude_code,
    "codex": _codex,
    "antigravity": _antigravity,
    "xai": _xai,
}


_PRESET_CLASSES: dict[str, type[_HttpProvider]] = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "xai": XAIProvider,
}


def preset(name: str, context_tokens: int = 0) -> Provider:
    """Preset ``name`` (:data:`PRESETS`) at its official base URL, chosen in Settings but not
    saved: its key is only its own (its variable or keyring entry for the official host), never
    :data:`keys.ENV_KEY`, which may be meant for the saved provider's host."""
    if name == "ollama":
        return _ollama(AssistantSettings("ollama", context_tokens=context_tokens))
    key = keys.lookup(name, key_host(name, ""), shared=False)[0]
    return _PRESET_CLASSES[name]("", "", context_tokens, key)  # type: ignore[return-value]


def make(settings: AssistantSettings | None = None) -> Provider:
    """The configured provider (``assistant`` in ``config.json``), with its key.

    Raises:
        ValueError: If ``config.json`` is invalid, or the Ollama URL has a bad port.
    """
    settings = settings or assistant_settings()
    return PROVIDERS[settings.provider](settings)


def vision_key_shared(name: str, url: str, chat_name: str, chat_url: str) -> bool:
    """Whether the Vision role's ``name`` provider at base URL ``url`` may use
    :data:`keys.ENV_KEY`: only when the assistant's provider (``chat_name`` at ``chat_url``)
    takes a key and sends it to the same host, the one that variable is set for.
    :func:`keys.lookup` still never sends it to an official host (#504)."""
    return chat_name in keys.KEYED and key_host(name, url) == key_host(chat_name, chat_url)


def make_vision(settings: AssistantSettings, chat: AssistantSettings | None = None) -> Provider:
    """The Vision role's provider (``vision_assistant`` in ``config.json``), with its key: as
    :func:`make`, but :data:`keys.ENV_KEY` only for the key host of the assistant's provider
    (``chat``, default: ``assistant`` in ``config.json``; :func:`vision_key_shared`), so a key
    meant for one custom host never goes to another.

    Raises:
        ValueError: If ``config.json`` is invalid, or the Ollama URL has a bad port.
    """
    cls = _PRESET_CLASSES.get(settings.provider)
    if cls is None:  # Ollama or a subscription: no API key
        provider = make(settings)
        if isinstance(provider, OllamaProvider):
            provider.vision = True
        return provider
    chat = chat or assistant_settings()
    shared = vision_key_shared(settings.provider, settings.url, chat.provider, chat.url)
    host = key_host(settings.provider, settings.url)
    key = keys.lookup(settings.provider, host, shared=shared)[0]
    provider = cls(settings.url, settings.model, settings.context_tokens, key)
    provider.key_shared = shared
    provider.vision = True
    return provider  # type: ignore[return-value]


# (provider name, base URL, role) -> (when it was read, its models); successes only
_MODELS: dict[tuple[str, str, str], tuple[float, list[dict[str, str]]]] = {}
_MODELS_LOCK = threading.Lock()
_clock = time.monotonic  # replaced by tests


def clear_model_cache(provider: str | None = None) -> None:
    """Evict cached model lists for ``provider`` (or all providers if None)."""
    with _MODELS_LOCK:
        if provider is None:
            _MODELS.clear()
        else:
            keys_to_del = [k for k in _MODELS if k[0] == provider]
            for k in keys_to_del:
                del _MODELS[k]


state.register(state.Entry(f"{__name__}._MODELS", clear_model_cache, lambda: len(_MODELS)))


NO_IMAGES_NOTE = "may not accept images"


def vision_models(models: list[dict[str, str]], keep: str = "") -> list[dict[str, str]]:
    """``models`` as the Vision role lists them (none of Ollama, which says what it takes): the
    ones known to take images first, then unknown, then the known text-only ones, which are left
    out (:func:`accepts_images` False), except ``keep`` (the saved model). When that leaves
    nothing the whole list stays. A text-only model that stays is marked :data:`NO_IMAGES_NOTE`."""
    rank = {True: 0, None: 1, False: 2}
    sure = {m["id"]: accepts_images("", m["id"]) for m in models}
    shown = [m for m in models if sure[m["id"]] is not False or m["id"] == keep]
    if not any(sure[m["id"]] is not False for m in shown):
        shown = list(models)
    shown.sort(key=lambda m: rank[sure[m["id"]]])
    return [
        {**m, "name": f"{m['id']} ({NO_IMAGES_NOTE})"} if sure[m["id"]] is False else m
        for m in shown
    ]


def model_list(
    provider: Provider,
    consent: tuple[str, ...],
    *,
    role: str = "assistant",
    refresh: bool = False,
    keep: str = "",
) -> dict[str, Any]:
    """The models ``provider`` offers, for Settings' Model field: ``{state, models, message}``.

    ``state`` is ``"ok"`` (``models``: ``{id, name}``), ``"key_needed"`` or ``"consent_needed"``
    (a hosted provider is asked only with its key and once the user agreed to it, ``consent``
    of ``config.json`` for ``role``, :func:`consent_key`; nothing is sent otherwise),
    ``"unsupported"`` or ``"error"``
    (``message`` says why, keys redacted): the field then takes any typed name. A list is kept
    for :data:`MODELS_TTL_S` per provider, base URL and role; ``refresh`` asks again. For the
    Vision role the list is :func:`vision_models` of it (``keep``: the saved model).
    """
    lister = getattr(provider, "list_models", None)
    if lister is None:
        return {"state": "unsupported", "models": [], "message": None}
    if missing := missing_key(provider):
        return {"state": "key_needed", "models": [], "message": missing}
    if (want := consent_key(provider, role)) is not None and want not in consent:
        return {
            "state": "consent_needed",
            "models": [],
            "message": (
                f"The model list loads once this provider is saved and you agree "
                f"{'with Allow vision requests' if role == 'vision' else 'in AI Chat'} to "
                f"use {provider.host}."
            ),
        }
    cache_key = (provider.name, str(getattr(provider, "url", "")), role)
    now = _clock()
    with _MODELS_LOCK:
        hit = _MODELS.get(cache_key)
    if hit is not None and not refresh and now - hit[0] < MODELS_TTL_S:
        models = list(hit[1])
    else:
        try:
            models = lister()
        except ProviderError as err:
            return {"state": "error", "models": [], "message": keys.redact(public(str(err)))}
        with _MODELS_LOCK:
            _MODELS[cache_key] = (now, models)
        models = list(models)
    if role == "vision" and provider.name not in ("ollama", "anthropic"):
        models = vision_models(models, keep)
    return {"state": "ok", "models": models, "message": None}

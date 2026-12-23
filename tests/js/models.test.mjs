// The Models tab (#575): per-role provider and model choice, subscription accounts, saving.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { answerConfirms, boot, reply } from './harness.mjs';

const provider = (name, over = {}) => ({ name, title: name, model_required: false, placeholder: '', models: [], ...over });
const PROVIDERS = [
  provider('ollama', { placeholder: 'qwen3.5:9b', models: ['qwen3.5:9b'] }),
  provider('codex', { subscription: true, model_required: true }),
  provider('openai', { model_required: true, key_env: ['OPENAI_API_KEY'] }),
];

function settings(over = {}) {
  return {
    assistant: {
      provider: 'ollama', model: '', url: '', custom: false, local: true, providers: PROVIDERS,
      keys: { openai: 'none' }, key_hosts: { openai: 'api.openai.com' },
    },
    vision_assistant: {
      provider: 'ollama', model: '', url: '', custom: false, providers: PROVIDERS,
      keys: { openai: 'none' }, key_hosts: { openai: 'api.openai.com' },
    },
    vision: false, vision_model: 'qwen3.5:9b', vision_consent: null,
    ...over,
  };
}

/**
 * Boot, open the Models tab. ``logins`` and ``catalog`` ({provider: models | {state, message}}) are what the
 * server answers; ``calls`` lists the requests the tab made after opening, as "METHOD path?query".
 */
async function modelsTab(t, { logins = [], catalog = {}, st = settings(), routes = {}, setup = null } = {}) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const state = { logins, st };
  const page = await boot({
    routes: {
      'GET /api/settings': () => state.st,
      'GET /api/assistant/logins': () => ({ logins: state.logins }),
      'GET /api/assistant/models': (req) => {
        const prov = new URLSearchParams(req.query).get('provider');
        const c = catalog[prov] ?? [];
        return Array.isArray(c) ? { state: 'ok', models: c } : c;
      },
      ...routes,
    },
    setup,
  });
  t.after(() => page.close());
  const d = page.document;
  const start = page.requests.length;
  d.querySelector('#tabModels').click();
  await page.settle();
  return {
    page, d, state,
    $: (s) => d.querySelector(s),
    calls: () => page.requests.slice(start).map((r) => `${r.method} ${r.url}`),
    optionValues: (sel) => [...d.querySelector(sel).options].map((o) => o.value),
    async choose(sel, value) {
      const el = d.querySelector(sel);
      el.value = value;
      el.dispatchEvent(new page.window.Event('change'));
      await page.settle();
    },
    async click(sel) { d.querySelector(sel).click(); await page.settle(); },
  };
}

test('opening the tab shows the saved providers; a subscription not logged in loads no model list', async (t) => {
  const m = await modelsTab(t, { logins: [{ provider: 'codex', title: 'Codex', logged_in: false }] });
  assert.equal(m.$('#chatRoleProvider').value, 'ollama');
  assert.deepEqual(m.optionValues('#chatRoleProvider'), ['ollama', 'codex', 'openai']);
  assert.deepEqual(m.optionValues('#visionRoleProvider'), ['ollama', 'codex', 'openai'], 'Vision offers the API-key providers too');

  await m.choose('#chatRoleProvider', 'codex');
  assert.match(m.$('#chatRoleModelsStatus').textContent, /Account not connected/);
  assert.match(m.$('#chatRoleProviderHint').textContent, /Not logged in yet/);
  assert.ok(!m.calls().some((c) => c.includes('provider=codex')), 'no catalog request without a login');
  m.page.assertNoUnhandled();
});

test('a logged-in subscription lists its account models for both roles and saves the chosen one', async (t) => {
  const m = await modelsTab(t, {
    logins: [{ provider: 'codex', title: 'Codex', logged_in: true, email: 'jane.doe@example.com' }],
    catalog: { codex: [{ id: 'gpt-5-codex', name: 'GPT-5 Codex' }, { id: 'gpt-5-mini' }] },
    routes: { 'PUT /api/settings': (req) => ({ ...settings(), assistant: { ...settings().assistant, provider: 'codex', model: req.body.assistant.model } }) },
  });
  await m.choose('#chatRoleProvider', 'codex');
  assert.deepEqual(m.optionValues('#chatRoleModel').slice(0, 3), ['', 'gpt-5-codex', 'gpt-5-mini']);
  assert.equal(m.$('#chatRoleModel').options[1].text, 'GPT-5 Codex (gpt-5-codex)');
  assert.ok(m.calls().includes('GET /api/assistant/models?provider=codex&role=assistant'));

  await m.choose('#chatRoleModel', 'gpt-5-mini');
  await m.click('#btnSaveModels');
  const put = m.page.requests.find((r) => r.method === 'PUT');
  assert.deepEqual(put.body, { assistant: { provider: 'codex', model: 'gpt-5-mini', url: '' } });
  assert.equal(m.$('#modelsSaveStatus').textContent, 'Models saved successfully.');
});

test('save: nothing changed sends nothing; a required model left empty is refused; a server error is shown', async (t) => {
  const m = await modelsTab(t, {
    logins: [{ provider: 'openai', title: 'OpenAI', logged_in: false }],
    routes: { 'PUT /api/settings': reply(400, { detail: 'model not allowed' }) },
  });
  const puts = () => m.page.requests.filter((r) => r.method === 'PUT').length;
  assert.equal(m.$('#btnSaveModels').disabled, true, 'nothing changed: Save is off');
  assert.equal(puts(), 0);

  await m.choose('#chatRoleProvider', 'openai'); // a model is required, none chosen
  await m.click('#btnSaveModels');
  assert.match(m.$('#modelsSaveError').textContent, /Choose a model for/);
  assert.equal(puts(), 0);

  await m.choose('#chatRoleProvider', 'ollama');
  await m.choose('#chatRoleModel', m.optionValues('#chatRoleModel').at(-1)); // Other model…
  m.$('#chatRoleModelOther').value = 'llama-x';
  m.$('#chatRoleModelOther').dispatchEvent(new m.page.window.Event('input'));
  await m.click('#btnSaveModels');
  assert.equal(puts(), 1);
  assert.equal(m.$('#modelsSaveError').textContent, 'model not allowed');
  assert.equal(m.$('#btnSaveModels').disabled, false);
});

test('a model list that arrives after the provider changed again is ignored', async (t) => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const m = await modelsTab(t, {
    logins: [],
    routes: {
      'GET /api/assistant/models': async (req) => {
        const prov = new URLSearchParams(req.query).get('provider');
        if (prov === 'openai') { await gate; return { state: 'error', models: [{ id: 'late-model' }], message: 'late failure' }; }
        return { state: 'ok', models: [{ id: 'qwen3.5:9b' }] };
      },
    },
  });
  await m.choose('#chatRoleProvider', 'openai'); // its list is held back
  await m.choose('#chatRoleProvider', 'ollama');
  release();
  await m.page.settle();
  assert.ok(!m.optionValues('#chatRoleModel').includes('late-model'));
  assert.ok(m.optionValues('#chatRoleModel').includes('qwen3.5:9b'));
  assert.ok(!m.$('#chatRoleModelsStatus').textContent.includes('late failure'), 'its status does not land on the other provider');
});

test('a failing model list says why and still allows typing a model id', async (t) => {
  const m = await modelsTab(t, {
    catalog: { ollama: { state: 'error', models: [], message: 'connection refused.' } },
  });
  assert.equal(m.$('#chatRoleModelsStatus').textContent, 'Could not load model list: connection refused. Choose Other model… to enter an id.');
  assert.ok(m.optionValues('#chatRoleModel').includes('qwen3.5:9b'), 'the provider\'s built-in suggestions remain');
});

test('Connected accounts masks the email, also inside an organisation name', async (t) => {
  const m = await modelsTab(t, {
    logins: [
      { provider: 'codex', title: 'Codex', logged_in: true, email: 'jane.doe@example.com', org: 'team bob@corp.io' },
      { provider: 'openai', title: 'OpenAI', logged_in: false },
    ],
    catalog: { codex: [{ id: 'm' }] },
  });
  const items = [...m.d.querySelectorAll('#modelsSubsList li')];
  assert.equal(items.length, 2);
  assert.ok(!items[0].textContent.includes('jane.doe'), items[0].textContent);
  assert.ok(!items[0].textContent.includes('bob@'), items[0].textContent);
  assert.match(items[0].textContent, /j\*\*\*e@example\.com/);
  assert.match(items[0].textContent, /Connected/);
  assert.match(items[1].textContent, /Not connected/);
});

test('an API key: empty is refused locally, a pasted one is sent once and cleared from the field', async (t) => {
  const m = await modelsTab(t, {
    routes: { 'POST /api/assistant/key': (req) => ({ keys: { openai: 'keyring' }, key_hosts: { openai: 'api.openai.com' }, got: req.body }) },
  });
  await m.choose('#chatRoleProvider', 'openai');
  assert.equal(m.$('#chatRoleKey').hidden, false);
  await m.click('#chatRoleKeySave');
  assert.equal(m.$('#chatRoleKeyError').textContent, 'Paste the API key first.');
  assert.ok(!m.page.requests.some((r) => r.path === '/api/assistant/key'));

  m.$('#chatRoleKeyInput').value = ' sk-test ';
  await m.click('#chatRoleKeySave');
  const post = m.page.requests.find((r) => r.path === '/api/assistant/key');
  assert.deepEqual(post.body, { provider: 'openai', key: 'sk-test' });
  assert.equal(m.$('#chatRoleKeyInput').value, '');
  assert.match(m.$('#chatRoleKeyStatus').textContent, /set \(keyring\).*Saved in the system keyring/);
});

test('vision consent: granting moves focus to the vision provider select instead of dropping it (#1620)', async (t) => {
  const st = settings({ vision_assistant: { ...settings().vision_assistant, provider: 'codex' } });
  st.vision_consent = { key: 'codex@host', needed: true, host: 'chatgpt.com' };
  const m = await modelsTab(t, {
    st, logins: [{ provider: 'codex', title: 'Codex', logged_in: true }], catalog: { codex: [{ id: 'm' }] },
    routes: {
      'POST /api/assistant/consent': () => {
        const away = m.page.document.body.appendChild(m.page.document.createElement('button')); // a browser drops focus from a button that became disabled; jsdom does not
        away.focus();
        away.remove();
        return { consent: { key: 'codex@host', needed: false, host: 'chatgpt.com' } };
      },
    },
  });
  m.$('#visionConsentOk').focus();
  await m.click('#visionConsentOk');
  assert.equal(m.$('#visionConsent').hidden, true);
  assert.equal(m.page.document.activeElement, m.$('#visionRoleProvider'));
});

test('vision consent: a failed grant keeps focus on the Allow button and shows the error (#1620)', async (t) => {
  const st = settings({ vision_assistant: { ...settings().vision_assistant, provider: 'codex' } });
  st.vision_consent = { key: 'codex@host', needed: true, host: 'chatgpt.com' };
  const m = await modelsTab(t, {
    st, logins: [{ provider: 'codex', title: 'Codex', logged_in: true }], catalog: { codex: [{ id: 'm' }] },
    routes: {
      'POST /api/assistant/consent': () => {
        const away = m.page.document.body.appendChild(m.page.document.createElement('button')); // a browser drops focus from a button that became disabled; jsdom does not
        away.focus();
        away.remove();
        return reply(400, { detail: 'consent refused' });
      },
    },
  });
  m.$('#visionConsentOk').focus();
  await m.click('#visionConsentOk');
  assert.equal(m.$('#visionConsent').hidden, false);
  assert.equal(m.$('#visionConsentOk').disabled, false);
  assert.equal(m.page.document.activeElement, m.$('#visionConsentOk'));
  assert.match(m.$('#visionConsentError').textContent, /^Permission grant failed: .+/);
});

test('vision consent: a hosted provider needs permission before frames are sent, granting posts the consent key', async (t) => {
  const st = settings({ vision_assistant: { ...settings().vision_assistant, provider: 'codex' } });
  st.vision_consent = { key: 'codex@host', needed: true, host: 'chatgpt.com' };
  const m = await modelsTab(t, {
    st, logins: [{ provider: 'codex', title: 'Codex', logged_in: true }], catalog: { codex: [{ id: 'm' }] },
    routes: { 'POST /api/assistant/consent': () => ({ consent: { key: 'codex@host', needed: false, host: 'chatgpt.com' } }) },
  });
  assert.equal(m.$('#visionConsent').hidden, false);
  assert.match(m.$('#visionConsentTitle').textContent, /Send video frames to chatgpt\.com\?/);

  await m.click('#visionConsentOk');
  assert.deepEqual(m.page.requests.find((r) => r.path === '/api/assistant/consent').body, { role: 'vision', key: 'codex@host' });
  assert.equal(m.$('#visionConsent').hidden, true);
  assert.match(m.$('#visionConsentStatus').textContent, /Permission granted/);

  // an unsaved provider choice never offers consent (it belongs to the saved one)
  await m.choose('#visionRoleProvider', 'ollama');
  assert.equal(m.$('#visionConsent').hidden, true);
});

// ---- subscription login ----

function loginSetup(t, { provider: name = 'codex', statuses = [{ state: 'done' }], confirms = [true], url = 'https://auth.example/login', setup = null } = {}) {
  const opened = [];
  const state = { logins: [{ provider: name, title: name, logged_in: false }] };
  let polls = 0;
  return modelsTab(t, {
    logins: state.logins,
    setup,
    routes: {
      'POST /api/assistant/login': { url },
      'GET /api/assistant/login/status': () => {
        const s = statuses[Math.min(polls++, statuses.length - 1)];
        if (s?.state === 'done') state.logins[0].logged_in = true;
        return s;
      },
    },
  }).then((m) => {
    m.page.window.open = (...a) => opened.push(a);
    const prompts = answerConfirms(m.page, confirms);
    return Object.assign(m, { opened, prompts, polls: () => polls, state });
  });
}

test('login: confirms, opens the sign-in page, polls until done, then shows the account as connected', async (t) => {
  const m = await loginSetup(t, { statuses: [{ state: 'pending' }, { state: 'pending' }, { state: 'done' }] });
  await m.click('#modelsSubsList button');
  assert.deepEqual(m.opened[0].slice(0, 2), ['https://auth.example/login', '_blank']);
  assert.match(m.$('#modelsSubsList').textContent, /Waiting for browser/);
  assert.equal(m.polls(), 0, 'first poll after 1.5 s');

  for (let i = 0; i < 3; i++) { t.mock.timers.tick(1500); await m.page.settle(); }
  assert.equal(m.polls(), 3);
  assert.equal(m.$('#modelsSubsStatus').textContent, 'Logged in.');
  assert.match(m.$('#modelsSubsList').textContent, /Connected/);
  assert.ok(!/Waiting/.test(m.$('#modelsSubsList').textContent));
});

test('login: a failed sign-in reports the reason and stops polling', async (t) => {
  const m = await loginSetup(t, { statuses: [{ state: 'failed', error: 'denied' }] });
  await m.click('#modelsSubsList button');
  t.mock.timers.tick(1500); await m.page.settle();
  assert.equal(m.$('#modelsSubsStatus').textContent, 'Login failed: denied');
  t.mock.timers.tick(6000); await m.page.settle();
  assert.equal(m.polls(), 1);
  assert.match(m.$('#modelsSubsList').textContent, /Not connected/);
});

test('login: a second click on a provider that is already waiting starts no second poll (A285)', async (t) => {
  const m = await loginSetup(t, { statuses: [{ state: 'pending' }] });
  await m.click('#modelsSubsList button');
  const btn = m.$('#modelsSubsList button');
  assert.equal(btn.disabled, true);
  btn.disabled = false; // a stale or re-enabled button must not start another loop
  await m.click('#modelsSubsList button');
  assert.equal(m.prompts.length, 1, 'no second confirmation');
  assert.equal(m.page.requests.filter((r) => r.path === '/api/assistant/login').length, 1);
  t.mock.timers.tick(1500); await m.page.settle();
  assert.equal(m.polls(), 1, 'one poll per interval');
  t.mock.timers.tick(1500); await m.page.settle();
  assert.equal(m.polls(), 2);
});

test('login: a sign-in the server keeps pending stops polling at the deadline and says it timed out (A285)', async (t) => {
  const statuses = [{ state: 'pending' }];
  const m = await loginSetup(t, { statuses });
  await m.click('#modelsSubsList button');
  // the server's own limit is 300 s; the page gives up 10 s later
  for (let i = 0; i < 199; i++) { t.mock.timers.tick(1500); await m.page.settle(); }
  assert.equal(m.polls(), 199, 'still polling at 298.5 s');
  assert.match(m.$('#modelsSubsList').textContent, /Waiting for browser/);
  for (let i = 0; i < 8; i++) { t.mock.timers.tick(1500); await m.page.settle(); }
  const at = m.polls();
  assert.ok(at <= 206, `no poll after 310 s (${at})`);
  assert.equal(m.$('#modelsSubsStatus').textContent, 'Login failed: login timed out');
  assert.ok(!/Waiting/.test(m.$('#modelsSubsList').textContent));
  assert.match(m.$('#modelsSubsList').textContent, /Not connected/);
  for (let i = 0; i < 4; i++) { t.mock.timers.tick(1500); await m.page.settle(); }
  assert.equal(m.polls(), at, 'the poll has ended');

  // logging in again after the timeout works
  statuses[0] = { state: 'done' };
  await m.click('#modelsSubsList button');
  assert.equal(m.prompts.length, 2, 'asked again');
  assert.equal(m.page.requests.filter((r) => r.path === '/api/assistant/login').length, 2);
  t.mock.timers.tick(1500); await m.page.settle();
  assert.equal(m.$('#modelsSubsStatus').textContent, 'Logged in.');
});

test('login: a status reply that is not an object leaves the provider able to log in again', async (t) => {
  const statuses = [null];
  const errors = [];
  // the click handler's promise rejects (s.state of null): catch it here, or node:test fails the test as unhandled
  const setup = (w) => {
    const add = w.EventTarget.prototype.addEventListener;
    w.EventTarget.prototype.addEventListener = function (type, fn, ...rest) {
      const wrapped = typeof fn === 'function' ? function (...a) { const r = fn.apply(this, a); r?.catch?.((e) => errors.push(e)); return r; } : fn;
      return add.call(this, type, wrapped, ...rest);
    };
  };
  const m = await loginSetup(t, { statuses, setup });
  await m.click('#modelsSubsList button');
  t.mock.timers.tick(1500); await m.page.settle();
  assert.equal(m.polls(), 1);
  assert.ok(!/Waiting/.test(m.$('#modelsSubsList').textContent), 'not stuck waiting');
  assert.equal(m.$('#modelsSubsList button').disabled, false);
  t.mock.timers.tick(6000); await m.page.settle();
  assert.equal(m.polls(), 1, 'the poll ended');
  assert.equal(errors.length, 1);
  assert.match(errors[0].message, /state/);

  statuses[0] = { state: 'done' };
  await m.click('#modelsSubsList button');
  assert.equal(m.page.requests.filter((r) => r.path === '/api/assistant/login').length, 2);
  t.mock.timers.tick(1500); await m.page.settle();
  assert.equal(m.$('#modelsSubsStatus').textContent, 'Logged in.');
});

test('login: declining the confirmation asks the server nothing', async (t) => {
  const m = await loginSetup(t, { confirms: [false] });
  await m.click('#modelsSubsList button');
  assert.ok(!m.page.requests.some((r) => r.path === '/api/assistant/login'));
  assert.equal(m.opened.length, 0);
});

test('login: Antigravity asks a second confirmation about provisioning a project', async (t) => {
  const m = await loginSetup(t, { provider: 'antigravity', confirms: [true, false] });
  await m.click('#modelsSubsList button');
  assert.equal(m.prompts.length, 2);
  assert.match(m.prompts[1], /provision/);
  assert.ok(!m.page.requests.some((r) => r.path === '/api/assistant/login'));
});

test('login: the risk consent is the page\'s own dialog, never a native confirm', async (t) => {
  const m = await loginSetup(t);
  m.page.window.confirm = () => { throw new Error('native confirm'); };
  await m.click('#modelsSubsList button');
  assert.equal(m.prompts.length, 1);
  assert.match(m.prompts[0], /^Log in with .+\? Use at your own risk\.$/);
  assert.equal(m.opened.length, 1);
});

for (const url of ['javascript:alert(1)', ' javascript:alert(1)', 'data:text/html,x', 'http://evil.example/login', 'not a url']) {
  test(`login: the sign-in address ${JSON.stringify(url)} is neither opened nor linked`, async (t) => {
    const m = await loginSetup(t, { url });
    await m.click('#modelsSubsList button');
    assert.equal(m.opened.length, 0);
    assert.equal(m.$('#modelsSubsStatus a'), null);
    assert.match(m.$('#modelsSubsStatus').textContent, /not a web page/);
  });
}

for (const url of ['https://auth.example/login', 'http://localhost:1455/auth']) {
  test(`login: ${url} opens and is linked without a referrer`, async (t) => {
    const m = await loginSetup(t, { url });
    await m.click('#modelsSubsList button');
    assert.deepEqual(m.opened[0], [url, '_blank', 'noopener,noreferrer']);
    const link = m.$('#modelsSubsStatus a');
    assert.equal(link.getAttribute('href'), url);
    assert.equal(link.getAttribute('rel'), 'noopener noreferrer');
  });
}

test('logout drops that provider\'s cached models and refreshes the accounts', async (t) => {
  const logins = [{ provider: 'codex', title: 'Codex', logged_in: true }];
  const m = await modelsTab(t, {
    logins, catalog: { codex: [{ id: 'gpt-5-mini' }] },
    routes: { 'POST /api/assistant/logout': () => { logins[0].logged_in = false; return {}; } },
  });
  await m.choose('#chatRoleProvider', 'codex');
  assert.ok(m.optionValues('#chatRoleModel').includes('gpt-5-mini'));
  const logout = [...m.d.querySelectorAll('#modelsSubsList button')].find((b) => b.textContent === 'Log out');
  logout.click();
  await m.page.settle();
  assert.deepEqual(m.page.requests.find((r) => r.path === '/api/assistant/logout').body, { provider: 'codex' });
  assert.ok(!m.optionValues('#chatRoleModel').includes('gpt-5-mini'));
  assert.match(m.$('#chatRoleModelsStatus').textContent, /Account not connected/);
});

// ---- Vision through an API key (anthropic, openai, xai) ----

const API_PROVIDERS = [
  provider('ollama', { placeholder: 'qwen3.5:9b', models: ['qwen3.5:9b'] }),
  provider('anthropic', { model_required: true, key_env: ['ANTHROPIC_API_KEY'] }),
  provider('openai', { model_required: true, key_env: ['OPENAI_API_KEY'] }),
  provider('xai', { model_required: true, key_env: ['XAI_API_KEY'] }),
  provider('codex', { subscription: true, model_required: true }),
];
const OFFICIAL = { anthropic: 'api.anthropic.com', openai: 'api.openai.com', xai: 'api.x.ai' };
const NO_KEYS = { anthropic: 'none', openai: 'none', xai: 'none' };

function apiSettings({ visionProvider = 'ollama', consent = null, chatHosts = OFFICIAL } = {}) {
  const role = (over) => ({ provider: 'ollama', model: '', url: '', custom: false, providers: API_PROVIDERS, keys: { ...NO_KEYS }, key_hosts: { ...OFFICIAL }, ...over });
  return settings({
    assistant: role({ local: true, key_hosts: { ...chatHosts } }),
    vision_assistant: role({ provider: visionProvider }),
    vision_consent: consent,
  });
}

const apiTab = (t, opts = {}, tab = {}) => modelsTab(t, { st: apiSettings(opts), logins: [{ provider: 'codex', title: 'Codex', logged_in: true }], ...tab });

test('Vision lists the three API providers and describes each one as billed to the user\'s key', async (t) => {
  const m = await apiTab(t);
  assert.deepEqual(m.optionValues('#visionRoleProvider'), ['ollama', 'anthropic', 'openai', 'xai', 'codex']);
  for (const [name, title] of [['anthropic', /Anthropic API/], ['openai', /OpenAI API/], ['xai', /xAI API/]]) {
    await m.choose('#visionRoleProvider', name);
    const hint = m.$('#visionRoleProviderHint').textContent;
    assert.match(hint, title);
    assert.match(hint, /billed to your API key/);
    assert.match(hint, /rates video frames/);
  }
});

for (const [url, local] of [['http://127.0.0.1:1234/v1', true], ['https://openrouter.ai/api/v1', false]]) {
  test(`a Vision role with a custom ${local ? 'local' : 'hosted'} URL names it, not the preset's host`, async (t) => {
    const st = apiSettings();
    st.vision_assistant = { ...st.vision_assistant, provider: 'openai', url, custom: true, local };
    const m = await modelsTab(t, { st });
    const hint = m.$('#visionRoleProviderHint').textContent;
    assert.ok(hint.startsWith(`The provider and base URL set in config.json (${url}).`), hint);
    assert.doesNotMatch(hint, /api\.openai\.com|billed/);
    assert.equal(/It runs on this machine; no frames leave it\./.test(hint), local);
    assert.equal(hint.split('Use at your own risk.').length - 1, local ? 0 : 1, 'the risk sentence at most once');
    await m.choose('#visionRoleProvider', 'anthropic');
    assert.match(m.$('#visionRoleProviderHint').textContent, /Anthropic API \(api\.anthropic\.com\)/, 'another provider: its preset text');
  });
}

test('the Vision key field shows for an API provider and hides for Ollama and a subscription', async (t) => {
  const m = await apiTab(t);
  assert.equal(m.$('#visionRoleKey').hidden, true, 'Ollama');
  for (const name of ['anthropic', 'openai', 'xai']) {
    await m.choose('#visionRoleProvider', name);
    assert.equal(m.$('#visionRoleKey').hidden, false, name);
    assert.equal(m.$('#visionRoleKeyStatus').textContent, `API key for ${OFFICIAL[name]}: not set`);
  }
  await m.choose('#visionRoleProvider', 'codex');
  assert.equal(m.$('#visionRoleKey').hidden, true, 'a subscription has no key');
  await m.choose('#visionRoleProvider', 'ollama');
  assert.equal(m.$('#visionRoleKey').hidden, true);
});

test('Vision key: empty is refused locally; Save and Clear post role vision and show the answer', async (t) => {
  const answer = (where) => ({ keys: { ...NO_KEYS, openai: where }, key_hosts: { ...OFFICIAL } });
  const m = await apiTab(t, {}, {
    routes: {
      'POST /api/assistant/key': () => answer('keyring'),
      'POST /api/assistant/key/clear': () => answer(null),
    },
  });
  const posts = () => m.page.requests.filter((r) => r.method === 'POST' && r.path.startsWith('/api/assistant/key'));
  await m.choose('#visionRoleProvider', 'openai');
  await m.click('#visionRoleKeySave');
  assert.equal(m.$('#visionRoleKeyError').textContent, 'Paste the API key first.');
  assert.equal(posts().length, 0);

  m.$('#visionRoleKeyInput').value = ' sk-test ';
  await m.click('#visionRoleKeySave');
  assert.deepEqual(posts()[0].body, { provider: 'openai', key: 'sk-test', role: 'vision' });
  assert.equal(posts()[0].path, '/api/assistant/key');
  assert.equal(m.$('#visionRoleKeyInput').value, '');
  assert.match(m.$('#visionRoleKeyStatus').textContent, /api\.openai\.com: set \(keyring\)\. Saved in the system keyring/);

  await m.click('#visionRoleKeyClear');
  assert.deepEqual(posts()[1].body, { provider: 'openai', role: 'vision' });
  assert.equal(posts()[1].path, '/api/assistant/key/clear');
  assert.match(m.$('#visionRoleKeyStatus').textContent, /not set\. Removed from the keyring/);
  m.page.assertNoUnhandled();
});

for (const [chatHost, shared] of [['api.openai.com', true], ['openrouter.ai', false]]) {
  test(`a key saved for Vision ${shared ? 'updates' : 'leaves'} the Chat key status when the Chat host is ${chatHost}`, async (t) => {
    const answer = { keys: { ...NO_KEYS, openai: 'keyring' }, key_hosts: { ...OFFICIAL } };
    const m = await apiTab(t, { chatHosts: { ...OFFICIAL, openai: chatHost } }, { routes: { 'POST /api/assistant/key': () => answer } });
    await m.choose('#chatRoleProvider', 'openai');
    assert.match(m.$('#chatRoleKeyStatus').textContent, /not set/);
    await m.choose('#visionRoleProvider', 'openai');
    m.$('#visionRoleKeyInput').value = 'sk-test';
    await m.click('#visionRoleKeySave');
    assert.equal(/set \(keyring\)/.test(m.$('#chatRoleKeyStatus').textContent), shared);
  });
}

test('the Chat key saved for a shared host shows in the Vision key status too', async (t) => {
  const answer = { keys: { ...NO_KEYS, openai: 'keyring' }, key_hosts: { ...OFFICIAL } };
  const m = await apiTab(t, {}, { routes: { 'POST /api/assistant/key': () => answer } });
  await m.choose('#visionRoleProvider', 'openai');
  await m.choose('#chatRoleProvider', 'openai');
  m.$('#chatRoleKeyInput').value = 'sk-test';
  await m.click('#chatRoleKeySave');
  assert.match(m.$('#visionRoleKeyStatus').textContent, /set \(keyring\)/);
});

test('vision consent: the box shows for a saved API provider and granting posts its vision-v2 key', async (t) => {
  const key = 'vision-v2:openai@api.openai.com';
  const m = await apiTab(t, {
    visionProvider: 'openai', consent: { key, needed: true, host: 'api.openai.com', missing_key: null },
  }, { routes: { 'POST /api/assistant/consent': () => ({ consent: { key, needed: false, host: 'api.openai.com' } }) } });
  assert.equal(m.$('#visionConsent').hidden, false);
  assert.match(m.$('#visionConsentTitle').textContent, /Send video frames to api\.openai\.com\?/);
  await m.click('#visionConsentOk');
  assert.deepEqual(m.page.requests.find((r) => r.path === '/api/assistant/consent').body, { role: 'vision', key });
  assert.equal(m.$('#visionConsent').hidden, true);
});

for (const [kind, missing, title] of [['key', 'Set OPENAI_API_KEY or save a key here', 'API key needed'], ['login', 'Log in to Codex under Connected accounts', 'Login needed']]) {
  test(`vision consent: a missing ${kind} shows its hint and no Allow button`, async (t) => {
    const key = 'vision-v2:openai@api.openai.com';
    const consent = { key, needed: true, host: 'api.openai.com', missing_key: missing, missing_kind: kind };
    const m = await apiTab(t, { visionProvider: 'openai', consent });
    assert.equal(m.$('#visionConsent').hidden, false);
    assert.equal(m.$('#visionConsentTitle').textContent, title);
    assert.equal(m.$('#visionConsentText').textContent, `${missing}.`);
    assert.equal(m.$('#visionConsentOk').hidden, true);
  });
}

test('vision consent: a hint that already ends in a period gets no second one', async (t) => {
  const key = 'vision-v2:openai@api.openai.com';
  const missing = 'No API key for OpenAI API in jobs started from cutpoint ui: save one in the Models tab.';
  const m = await apiTab(t, { visionProvider: 'openai', consent: { key, needed: true, host: 'api.openai.com', missing_key: missing, missing_kind: 'key' } });
  assert.equal(m.$('#visionConsentText').textContent, missing);
  assert.equal(m.$('#visionConsentOk').hidden, true);
});

test('vision key status says an environment key is for the CLI only; chat keeps "set (env)"', async (t) => {
  const keys = { ...NO_KEYS, openai: 'env' };
  const st = apiSettings();
  st.assistant = { ...st.assistant, keys };
  st.vision_assistant = { ...st.vision_assistant, keys };
  const m = await modelsTab(t, { st });
  await m.choose('#visionRoleProvider', 'openai');
  await m.choose('#chatRoleProvider', 'openai');
  assert.match(m.$('#visionRoleKeyStatus').textContent, /env \(CLI only\)/);
  assert.match(m.$('#visionRoleKeyStatus').title, /use the key saved in the Models tab/);
  assert.match(m.$('#chatRoleKeyStatus').textContent, /set \(env\)/);
});

test('vision consent: saving the key re-reads the consent, so the Allow button appears', async (t) => {
  const key = 'vision-v2:openai@api.openai.com';
  const missing = { key, needed: true, host: 'api.openai.com', missing_key: 'Set OPENAI_API_KEY or save a key here', missing_kind: 'key' };
  const m = await apiTab(t, { visionProvider: 'openai', consent: missing }, {
    routes: { 'POST /api/assistant/key': () => ({ keys: { ...NO_KEYS, openai: 'keyring' }, key_hosts: { ...OFFICIAL } }) },
  });
  assert.equal(m.$('#visionConsentOk').hidden, true);
  m.state.st = apiSettings({ visionProvider: 'openai', consent: { key, needed: true, host: 'api.openai.com', missing_key: null } });
  m.$('#visionRoleKeyInput').value = 'sk-test';
  await m.click('#visionRoleKeySave');
  assert.equal(m.$('#visionConsentOk').hidden, false);
});

test('Refresh catalog loads the Vision list for the Vision role, not the Chat list', async (t) => {
  const m = await apiTab(t, { visionProvider: 'codex' }, {
    routes: {
      'GET /api/assistant/models': (req) => {
        const q = new URLSearchParams(req.query);
        return q.get('role') === 'vision'
          ? { state: 'consent_needed', models: [], message: 'Allow vision requests first' }
          : { state: 'ok', models: [{ id: 'chat-only-model' }] };
      },
    },
  });
  const refresh = [...m.d.querySelectorAll('#modelsSubsList button')].find((b) => b.textContent === 'Refresh catalog');
  refresh.click();
  await m.page.settle();
  assert.ok(!m.optionValues('#visionRoleModel').includes('chat-only-model'));
});

test('vision consent names the data it sends and that the AI Chat consent is separate (moved from a source-text pin, #1085 A594)', async (t) => {
  const key = 'vision-v2:openai@api.openai.com';
  const m = await apiTab(t, { visionProvider: 'openai', consent: { key, needed: true, host: 'api.openai.com', missing_key: null } });
  const text = `${m.$('#visionConsentText').textContent} ${m.$('#visionConsentMore').textContent}`;
  for (const part of ['video frames', 'transcript excerpts', 'file names and times', 'on-screen text', 'telemetry', 'The AI Chat gets other data', 'allowing one never covers the other']) {
    assert.ok(text.includes(part), part);
  }
});

test('opening the tab asks for each model list once, shared by the roles and Connected accounts (#1481)', async (t) => {
  const m = await modelsTab(t, {
    logins: [{ provider: 'codex', title: 'Codex', logged_in: true }],
    catalog: { codex: [{ id: 'gpt-5-mini' }] },
    st: settings({
      assistant: { ...settings().assistant, provider: 'codex' },
      vision_assistant: { ...settings().vision_assistant, provider: 'codex' },
    }),
  });
  const lists = () => m.calls().filter((c) => c.startsWith('GET /api/assistant/models')).sort();
  assert.deepEqual(lists(), ['GET /api/assistant/models?provider=codex&role=assistant', 'GET /api/assistant/models?provider=codex&role=vision']);
  assert.ok(m.optionValues('#chatRoleModel').includes('gpt-5-mini'));
  assert.ok(m.optionValues('#visionRoleModel').includes('gpt-5-mini'));
  await m.click('#chatRoleModelsRefresh');
  assert.equal(lists().length, 3, 'Refresh asks again');
  assert.ok(lists().includes('GET /api/assistant/models?provider=codex&role=assistant&refresh=1'));
});

test('a saved key asks for the model list again, without refresh (#1481)', async (t) => {
  const m = await modelsTab(t, {
    catalog: { openai: [{ id: 'gpt-4o' }] },
    routes: { 'POST /api/assistant/key': () => ({ keys: { openai: 'keyring' }, key_hosts: { openai: 'api.openai.com' } }) },
  });
  const asked = () => m.calls().filter((c) => c === 'GET /api/assistant/models?provider=openai&role=assistant').length;
  await m.choose('#chatRoleProvider', 'openai');
  assert.equal(asked(), 1);
  await m.choose('#chatRoleProvider', 'ollama');
  await m.choose('#chatRoleProvider', 'openai');
  assert.equal(asked(), 1, 'switching back reuses the list');
  m.$('#chatRoleKeyInput').value = 'sk-test';
  await m.click('#chatRoleKeySave');
  assert.equal(asked(), 2, 'the new key lists again');
});

test('a login asks for the logged-in subscriptions\' model lists again, without refresh (#1481)', async (t) => {
  const logins = [{ provider: 'codex', title: 'Codex', logged_in: true }, { provider: 'antigravity', title: 'Antigravity', logged_in: false }];
  const m = await modelsTab(t, {
    logins,
    catalog: { codex: [{ id: 'gpt-5-mini' }] },
    routes: {
      'POST /api/assistant/login': { url: 'https://auth.example/login' },
      'GET /api/assistant/login/status': () => { logins[1].logged_in = true; return { state: 'done' }; },
    },
  });
  m.page.window.open = () => {};
  answerConfirms(m.page, [true]);
  const asked = () => m.calls().filter((c) => c === 'GET /api/assistant/models?provider=codex&role=assistant').length;
  assert.equal(asked(), 1);
  const login = [...m.d.querySelectorAll('#modelsSubsList button')].find((b) => b.textContent === 'Log in');
  login.click();
  await m.page.settle();
  t.mock.timers.tick(1500);
  await m.page.settle();
  assert.equal(m.$('#modelsSubsStatus').textContent, 'Logged in.');
  assert.equal(asked(), 2, 'the login lists codex again');
});

// Save and Discard stay at the top, dirty tracking and the leave guard (#1617)
const dirtyState = (m) => ({
  save: !m.$('#btnSaveModels').disabled,
  discard: !m.$('#btnDiscardModels').disabled,
  marker: !m.$('#modelsUnsaved').hidden,
  dot: m.$('#tabModels').classList.contains('unsaved'),
  label: m.$('#tabModels').getAttribute('aria-label'),
});

test('the bar is the first thing in the panel and clean after load: Save and Discard are off, no marker', async (t) => {
  const m = await modelsTab(t);
  const panel = m.$('#panelModels');
  assert.ok(panel.querySelector('.models-save').compareDocumentPosition(panel.querySelector('fieldset')) & 4, 'before the first section');
  assert.deepEqual(dirtyState(m), { save: false, discard: false, marker: false, dot: false, label: null });
  assert.equal(m.$('#modelsSaveStatus').getAttribute('role'), 'status');
  assert.equal(m.$('#modelsSaveError').getAttribute('role'), 'alert');
});

test('changing a provider or the enabled box marks the form unsaved; Discard restores it and writes nothing', async (t) => {
  const m = await modelsTab(t);
  await m.choose('#chatRoleProvider', 'openai');
  assert.deepEqual(dirtyState(m), { save: true, discard: true, marker: true, dot: true, label: 'Models, unsaved changes' });
  m.$('#visionRoleEnabled').checked = true;
  m.$('#visionRoleEnabled').dispatchEvent(new m.page.window.Event('change'));

  await m.click('#btnDiscardModels');
  assert.equal(m.$('#chatRoleProvider').value, 'ollama');
  assert.equal(m.$('#visionRoleEnabled').checked, false);
  assert.equal(m.$('#chatRoleKey').hidden, true, 'the key field follows the restored provider');
  assert.deepEqual(dirtyState(m), { save: false, discard: false, marker: false, dot: false, label: null });
  assert.equal(m.page.requests.filter((r) => r.method === 'PUT').length, 0);
  m.page.assertNoUnhandled();
});

test('"Recognize footage with vision model" shows vision_detect and saves only itself, apart from the rating box', async (t) => {
  const m = await modelsTab(t, {
    routes: { 'PUT /api/settings': (req) => ({ ...settings(), vision_detect: req.body.vision_detect }) },
  });
  const box = m.$('#visionDetectEnabled');
  assert.equal(box.checked, true, 'on by default');
  box.checked = false;
  box.dispatchEvent(new m.page.window.Event('change'));
  assert.equal(dirtyState(m).save, true);
  await m.click('#btnSaveModels');
  const put = m.page.requests.find((r) => r.method === 'PUT');
  assert.deepEqual(put.body, { vision_detect: false }, 'the rating box is not sent');
  assert.equal(box.checked, false);
  assert.equal(m.$('#visionRoleEnabled').checked, false);
  assert.equal(dirtyState(m).save, false, 'saved: the form is clean');
  m.page.assertNoUnhandled();
});

test('a model typed under Other counts as a change; saving it makes the form clean', async (t) => {
  const m = await modelsTab(t, {
    routes: { 'PUT /api/settings': (req) => ({ ...settings(), assistant: { ...settings().assistant, model: req.body.assistant.model } }) },
  });
  await m.choose('#chatRoleModel', m.optionValues('#chatRoleModel').at(-1));
  assert.equal(dirtyState(m).save, false, 'Other with nothing typed is still the default');
  m.$('#chatRoleModelOther').value = 'llama-x';
  m.$('#chatRoleModelOther').dispatchEvent(new m.page.window.Event('input'));
  assert.equal(dirtyState(m).save, true);

  await m.click('#btnSaveModels');
  assert.equal(m.$('#modelsSaveStatus').textContent, 'Models saved successfully.');
  assert.deepEqual(dirtyState(m), { save: false, discard: false, marker: false, dot: false, label: null });
});

test('a failed save keeps the form unsaved', async (t) => {
  const m = await modelsTab(t, { routes: { 'PUT /api/settings': reply(400, { detail: 'nope' }) } });
  await m.choose('#chatRoleProvider', 'codex');
  await m.choose('#chatRoleModel', m.optionValues('#chatRoleModel').at(-1));
  m.$('#chatRoleModelOther').value = 'x';
  m.$('#chatRoleModelOther').dispatchEvent(new m.page.window.Event('input'));
  await m.click('#btnSaveModels');
  assert.equal(m.$('#modelsSaveError').textContent, 'nope');
  assert.equal(dirtyState(m).save, true);
});

test('leaving the Models tab asks only when it has unsaved changes; yes discards them, no stays', async (t) => {
  const m = await modelsTab(t);
  const asked = answerConfirms(m.page, [false, true]);
  const to = async (id) => { m.$(id).click(); await m.page.settle(); };

  await to('#tabSequence'); // clean: no question
  assert.equal(asked.length, 0);
  await to('#tabModels');

  await m.choose('#chatRoleProvider', 'openai');
  await to('#tabSequence'); // answered no
  assert.equal(asked.length, 1);
  assert.equal(m.$('#tabModels').getAttribute('aria-selected'), 'true');
  assert.equal(m.$('#chatRoleProvider').value, 'openai');

  await to('#tabSequence'); // answered yes
  assert.equal(asked.length, 2);
  assert.equal(m.$('#tabSequence').getAttribute('aria-selected'), 'true');
  assert.equal(m.$('#chatRoleProvider').value, 'ollama');
  assert.equal(dirtyState(m).dot, false);
});

test('closing the page warns only while the Models tab has unsaved changes', async (t) => {
  const m = await modelsTab(t);
  const unload = () => {
    const e = new m.page.window.Event('beforeunload', { cancelable: true });
    m.page.window.dispatchEvent(e);
    return e.defaultPrevented;
  };
  assert.equal(unload(), false);
  await m.choose('#chatRoleProvider', 'openai');
  assert.equal(unload(), true);
});

// Review of #1617: key and consent buttons, a failed load, focus, saving in flight, arrow keys
test('saving or clearing a key leaves the form clean and Discard off', async (t) => {
  const st = apiSettings();
  st.assistant.provider = 'openai';
  const m = await modelsTab(t, {
    st,
    routes: {
      'POST /api/assistant/key': () => ({ keys: { ...st.assistant.keys, openai: 'keyring' }, key_hosts: st.assistant.key_hosts }),
      'POST /api/assistant/key/clear': () => ({ keys: { ...st.assistant.keys }, key_hosts: st.assistant.key_hosts }),
    },
  });
  m.$('#chatRoleKeyInput').value = 'sk-test';
  await m.click('#chatRoleKeySave');
  assert.ok(m.page.requests.some((r) => r.path === '/api/assistant/key'));
  assert.deepEqual(dirtyState(m), { save: false, discard: false, marker: false, dot: false, label: null });
  await m.click('#chatRoleKeyClear');
  assert.ok(m.page.requests.some((r) => r.path === '/api/assistant/key/clear'));
  assert.deepEqual(dirtyState(m), { save: false, discard: false, marker: false, dot: false, label: null });
});

test('a failed load of the settings leaves Save and Discard off', async (t) => {
  const m = await modelsTab(t, { routes: { 'GET /api/settings': reply(500, { detail: 'down' }) } });
  assert.equal(m.$('#modelsError').textContent, 'down');
  assert.deepEqual(dirtyState(m), { save: false, discard: false, marker: false, dot: false, label: null });
});

test('Discard after picking a hosted vision provider brings back the saved consent panel', async (t) => {
  const key = 'vision-v2:openai@api.openai.com';
  const m = await apiTab(t, { visionProvider: 'openai', consent: { key, needed: true, host: 'api.openai.com', missing_key: null } });
  assert.equal(m.$('#visionConsent').hidden, false);
  await m.choose('#visionRoleProvider', 'ollama');
  assert.equal(m.$('#visionConsent').hidden, true);
  await m.click('#btnDiscardModels');
  assert.equal(m.$('#visionRoleProvider').value, 'openai');
  assert.equal(m.$('#visionConsent').hidden, false);
  assert.match(m.$('#visionConsentTitle').textContent, /Send video frames to api\.openai\.com\?/);
});

test('arrow keys off the Models tab ask while unsaved; Cancel keeps the tab and its focus', async (t) => {
  const m = await modelsTab(t);
  const asked = answerConfirms(m.page, [false]);
  await m.choose('#chatRoleProvider', 'openai');
  m.$('#tabModels').focus();
  m.$('#tabModels').dispatchEvent(new m.page.window.KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
  await m.page.settle();
  assert.equal(asked.length, 1);
  assert.equal(m.$('#tabModels').getAttribute('aria-selected'), 'true');
  assert.equal(m.d.activeElement, m.$('#tabModels'));
  assert.equal(m.$('#chatRoleProvider').value, 'openai', 'nothing was discarded');
});

test('leaving the tab while a save is in flight asks nothing (the save finishes on its own)', async (t) => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const m = await modelsTab(t, {
    routes: { 'PUT /api/settings': async () => { await gate; return { ...settings(), assistant: { ...settings().assistant, provider: 'openai', model: 'm' } }; } },
  });
  const asked = answerConfirms(m.page, [true]);
  await m.choose('#chatRoleProvider', 'openai');
  await m.choose('#chatRoleModel', m.optionValues('#chatRoleModel').at(-1));
  m.$('#chatRoleModelOther').value = 'm';
  m.$('#chatRoleModelOther').dispatchEvent(new m.page.window.Event('input'));
  m.$('#btnSaveModels').click();
  await m.page.settle();
  m.$('#tabSequence').click();
  await m.page.settle();
  assert.equal(asked.length, 0);
  assert.equal(m.$('#tabSequence').getAttribute('aria-selected'), 'true');
  release();
  await m.page.settle();
  assert.equal(m.$('#chatRoleProvider').value, 'openai', 'the saved value was not put back');
});

test('after Discard or a successful Save, focus moves from the button that turned off to the first field', async (t) => {
  const m = await modelsTab(t, {
    routes: { 'PUT /api/settings': (req) => ({ ...settings(), vision_assistant: { ...settings().vision_assistant, provider: req.body.vision_assistant.provider } }) },
  });
  await m.choose('#visionRoleProvider', 'openai');
  m.$('#btnDiscardModels').focus();
  await m.click('#btnDiscardModels');
  assert.equal(m.d.activeElement, m.$('#chatRoleProvider'));

  await m.choose('#visionRoleProvider', 'codex');
  m.$('#btnSaveModels').focus();
  await m.click('#btnSaveModels');
  assert.equal(m.$('#btnSaveModels').disabled, true);
  assert.equal(m.d.activeElement, m.$('#chatRoleProvider'));
});

// The save bar shows only while there is something to save (#1617), and the form is locked while saving (#1619)
const barHidden = (m) => m.$('.models-save').hidden;
const typeOther = (m, v) => {
  m.$('#chatRoleModelOther').value = v;
  m.$('#chatRoleModelOther').dispatchEvent(new m.page.window.Event('input'));
};
const editChat = async (m) => {
  await m.choose('#chatRoleProvider', 'codex');
  await m.choose('#chatRoleModel', m.optionValues('#chatRoleModel').at(-1));
  typeOther(m, 'x');
};
const okSave = { 'PUT /api/settings': () => ({ ...settings(), assistant: { ...settings().assistant, provider: 'codex', model: 'x' } }) };
const ROLE_FIELDS = ['#chatRoleProvider', '#chatRoleModel', '#chatRoleModelOther', '#visionRoleEnabled', '#visionRoleProvider', '#visionRoleModel', '#visionRoleModelOther'];

test('the save bar is hidden after load and appears on the first edit', async (t) => {
  const m = await modelsTab(t);
  assert.equal(barHidden(m), true);
  await m.choose('#chatRoleProvider', 'openai');
  assert.equal(barHidden(m), false);
});

test('the save bar hides again after Discard', async (t) => {
  const m = await modelsTab(t);
  await m.choose('#chatRoleProvider', 'openai');
  await m.click('#btnDiscardModels');
  assert.equal(barHidden(m), true);
});

test('the save bar stays visible after a failed save', async (t) => {
  const m = await modelsTab(t, { routes: { 'PUT /api/settings': reply(400, { detail: 'nope' }) } });
  await editChat(m);
  await m.click('#btnSaveModels');
  assert.equal(barHidden(m), false);
  assert.equal(m.$('#btnSaveModels').disabled, false);
});

test('after a good save the bar shows the result, then hides; an edit meanwhile keeps it', async (t) => {
  const m = await modelsTab(t, { routes: okSave });
  await editChat(m);
  await m.click('#btnSaveModels');
  assert.equal(m.$('#modelsSaveStatus').textContent, 'Models saved successfully.');
  assert.equal(barHidden(m), false, 'the result is shown first');
  t.mock.timers.tick(3100);
  await m.page.settle();
  assert.equal(barHidden(m), true);

  await editChat(m);
  m.$('#chatRoleModelOther').value = 'y';
  await m.click('#btnSaveModels');
  await m.choose('#visionRoleProvider', 'openai'); // a change inside the window
  t.mock.timers.tick(3100);
  await m.page.settle();
  assert.equal(barHidden(m), false);
});

test('the marker and the status share one line under the buttons', async (t) => {
  const m = await modelsTab(t);
  const line = m.$('.models-save-line');
  assert.ok(line.contains(m.$('#modelsUnsaved')) && line.contains(m.$('#modelsSaveStatus')));
  assert.equal(line.contains(m.$('#btnSaveModels')), false);
});

test('the role fields are off while a save is pending and back after success', async (t) => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const m = await modelsTab(t, { routes: { 'PUT /api/settings': async () => { await gate; return okSave['PUT /api/settings'](); } } });
  await editChat(m);
  m.$('#btnSaveModels').click();
  await m.page.settle();
  for (const id of ROLE_FIELDS) assert.equal(m.$(id).disabled, true, id);
  release();
  await m.page.settle();
  assert.equal(m.$('#chatRoleProvider').disabled, false);
  assert.equal(m.$('#visionRoleProvider').disabled, false);
  assert.equal(m.$('#chatRoleModel').disabled, false);
});

test('the role fields come back after a failed save', async (t) => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const m = await modelsTab(t, { routes: { 'PUT /api/settings': async () => { await gate; return reply(400, { detail: 'nope' }); } } });
  await editChat(m);
  m.$('#btnSaveModels').click();
  await m.page.settle();
  assert.equal(m.$('#chatRoleProvider').disabled, true);
  release();
  await m.page.settle();
  for (const id of ['#chatRoleProvider', '#chatRoleModel', '#visionRoleProvider']) assert.equal(m.$(id).disabled, false, id);
  assert.equal(m.$('#modelsSaveError').textContent, 'nope');
  assert.equal(m.$('#chatRoleModelOther').value, 'x', 'the edit is kept');
});

test('a field that was off before the save stays off after it', async (t) => {
  const m = await modelsTab(t, { routes: okSave });
  await editChat(m);
  m.$('#visionRoleModel').disabled = true;
  await m.click('#btnSaveModels');
  assert.equal(m.$('#visionRoleModel').disabled, true);
  assert.equal(m.$('#chatRoleProvider').disabled, false);
});

test('no bar after a failed settings load', async (t) => {
  const m = await modelsTab(t, { routes: { 'GET /api/settings': reply(500, { detail: 'down' }) } });
  assert.equal(barHidden(m), true);
  assert.equal(m.$('#modelsError').hidden, false);
});

test('Discard during the Saved window hides the bar and the timer does no harm', async (t) => {
  const m = await modelsTab(t, { routes: okSave });
  await editChat(m);
  await m.click('#btnSaveModels');
  assert.equal(barHidden(m), false);
  await m.choose('#visionRoleProvider', 'openai');
  await m.click('#btnDiscardModels');
  assert.equal(barHidden(m), true);
  assert.equal(m.$('#modelsSaveStatus').textContent, '');
  t.mock.timers.tick(3100);
  await m.page.settle();
  assert.equal(barHidden(m), true);
  m.page.assertNoUnhandled();
});

test('a save error shows in the bar, not above the form, and Discard clears it', async (t) => {
  const m = await modelsTab(t, { routes: { 'PUT /api/settings': reply(400, { detail: 'nope' }) } });
  await editChat(m);
  await m.click('#btnSaveModels');
  assert.ok(m.$('.models-save').contains(m.$('#modelsSaveError')));
  assert.equal(m.$('#modelsSaveError').textContent, 'nope');
  await m.click('#btnDiscardModels');
  assert.equal(m.$('#modelsSaveError').textContent, '');
});

test('a key error shows beside its key field and does not touch the bar', async (t) => {
  const m = await modelsTab(t);
  await m.choose('#chatRoleProvider', 'openai');
  await m.click('#chatRoleKeySave');
  assert.ok(m.$('#chatRoleKey').contains(m.$('#chatRoleKeyError')));
  assert.equal(m.$('#modelsSaveError').textContent, '');
});

test('returning to the tab after the Saved window already ran out shows no empty bar', async (t) => {
  const m = await modelsTab(t, { routes: okSave });
  await editChat(m);
  await m.click('#btnSaveModels');
  m.$('#tabSequence').click();
  await m.page.settle();
  m.$('#tabModels').click();
  await m.page.settle();
  assert.equal(barHidden(m), true);
});

test('after a good save focus stays where the user moved it during the save', async (t) => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const m = await modelsTab(t, { routes: { 'PUT /api/settings': async () => { await gate; return okSave['PUT /api/settings'](); } } });
  await editChat(m);
  m.$('#btnSaveModels').click();
  await m.page.settle();
  m.$('#tabSequence').focus();
  release();
  await m.page.settle();
  assert.equal(m.page.document.activeElement, m.$('#tabSequence'));
});

test('after a good save focus goes to the first field when it was in the bar', async (t) => {
  const m = await modelsTab(t, { routes: okSave });
  await editChat(m);
  m.$('#btnSaveModels').focus();
  await m.click('#btnSaveModels');
  assert.equal(m.page.document.activeElement, m.$('#chatRoleProvider'));
});

test('an assistant notice stays in the bar past the Saved window and Discard clears it', async (t) => {
  const m = await modelsTab(t, { routes: { 'PUT /api/settings': () => ({ ...okSave['PUT /api/settings'](), assistant_check: 'no key' }) } });
  await editChat(m);
  await m.click('#btnSaveModels');
  t.mock.timers.tick(3100);
  await m.page.settle();
  assert.equal(barHidden(m), false);
  assert.equal(m.$('#modelsSaveError').textContent, 'Assistant notice: no key');
  await m.choose('#visionRoleProvider', 'openai');
  await m.click('#btnDiscardModels');
  assert.equal(m.$('#modelsSaveError').textContent, '');
});

test('returning to the tab clears an assistant notice and hides the bar', async (t) => {
  const m = await modelsTab(t, { routes: { 'PUT /api/settings': () => ({ ...okSave['PUT /api/settings'](), assistant_check: 'no key' }) } });
  await editChat(m);
  await m.click('#btnSaveModels');
  m.$('#tabSequence').click();
  await m.page.settle();
  m.$('#tabModels').click();
  await m.page.settle();
  assert.equal(m.$('#modelsSaveError').textContent, '');
  assert.equal(barHidden(m), true);
});

test('a key error goes away when the provider changes or the tab is opened again', async (t) => {
  const m = await modelsTab(t);
  await m.choose('#chatRoleProvider', 'openai');
  await m.click('#chatRoleKeySave');
  assert.equal(m.$('#chatRoleKeyError').textContent, 'Paste the API key first.');
  await m.choose('#chatRoleProvider', 'ollama');
  assert.equal(m.$('#chatRoleKeyError').textContent, '');

  await m.choose('#visionRoleProvider', 'openai');
  await m.click('#visionRoleKeySave');
  assert.equal(m.$('#visionRoleKeyError').textContent, 'Paste the API key first.');
  await m.choose('#visionRoleProvider', 'ollama');
  assert.equal(m.$('#visionRoleKeyError').textContent, '');

  m.$('#chatRoleKeyError').textContent = 'x';
  m.$('#visionRoleKeyError').textContent = 'x';
  m.$('#visionConsentError').textContent = 'x';
  m.$('#tabSequence').click();
  await m.page.settle();
  m.$('#tabModels').click();
  await m.page.settle();
  for (const id of ['#chatRoleKeyError', '#visionRoleKeyError', '#visionConsentError']) assert.equal(m.$(id).textContent, '', id);
});

test('saving a key after an assistant notice drops the notice and the bar', async (t) => {
  const m = await modelsTab(t, { routes: {
    'PUT /api/settings': () => ({ ...okSave['PUT /api/settings'](), assistant_check: 'no key' }),
    'POST /api/assistant/key': () => ({ keys: { codex: 'keyring' }, key_hosts: {} }),
  } });
  await editChat(m);
  await m.click('#btnSaveModels');
  assert.equal(m.$('#modelsSaveError').textContent, 'Assistant notice: no key');
  m.$('#chatRoleKeyInput').value = 'sk-test';
  await m.click('#chatRoleKeySave');
  assert.ok(m.page.requests.some((r) => r.path === '/api/assistant/key'), 'the key was sent');
  assert.equal(m.$('#modelsSaveError').textContent, '');
  assert.equal(barHidden(m), true);
});

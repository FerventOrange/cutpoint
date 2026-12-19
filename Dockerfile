# uv, pinned by digest; a FROM line so Dependabot can propose updates.
FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv

# ubuntu 24.04, pinned by multi-arch index digest so a rebuild at the same commit starts from the same base.
# Dependabot (docker ecosystem) proposes updates.
FROM ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18
ENV DEBIAN_FRONTEND=noninteractive
# libgl1, libglib2.0-0t64, libxcb1: needed by the opencv-python wheel (cv2 import); fontconfig and
# fonts-dejavu-core: burned-in captions (libass).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgl1 libglib2.0-0t64 libxcb1 fontconfig fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
# uv from the first stage.
COPY --from=uv /uv /uvx /usr/local/bin/
# Managed Python lives outside /root so the non-root user can run the venv.
ENV UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/uv-python

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE AGENTS.md ./
RUN uv sync --locked --no-install-project --no-default-groups && uv cache clean
ARG INSTALL_EVENTS=false
RUN if [ "$INSTALL_EVENTS" = true ]; then uv sync --locked --no-install-project --no-default-groups --extra events && uv cache clean; fi

COPY src ./src
RUN uv pip install --no-deps --editable . && uv cache clean

# ffmpeg: the build Cutpoint is tested with, installed the way users get it (`cutpoint setup --only ffmpeg`;
# the URL and SHA256 are pinned in src/cutpoint/ffmpeg_build.py, the one place to change it). It goes
# outside /data, which a volume hides, and is readable by any uid. No apt ffmpeg: a failed download fails the build.
ENV CUTPOINT_TOOLS_DIR=/opt/cutpoint-tools
RUN for attempt in 1 2 3 4 5; do \
        /app/.venv/bin/cutpoint setup --only ffmpeg && break; \
        [ "$attempt" -lt 5 ] || exit 1; \
        sleep $((10 * attempt)); \
    done \
    && chmod -R a+rX /opt/cutpoint-tools

# Non-root runtime user. ubuntu:24.04 ships "ubuntu" (1000:1000); remove it so the ids are free.
# An existing group with the same gid (e.g. 100 "users") is reused.
# Override with --build-arg CUTPOINT_UID=$(id -u) --build-arg CUTPOINT_GID=$(id -g) to match the host.
ARG CUTPOINT_UID=1000
ARG CUTPOINT_GID=1000
RUN (userdel -r ubuntu 2>/dev/null || true) \
    && (getent group "$CUTPOINT_GID" >/dev/null || groupadd --gid "$CUTPOINT_GID" cutpoint) \
    && useradd --no-log-init --uid "$CUTPOINT_UID" --gid "$CUTPOINT_GID" --create-home --shell /usr/sbin/nologin cutpoint \
    && mkdir -p /data/huggingface \
    && chown -R "$CUTPOINT_UID:$CUTPOINT_GID" /data

# NUMBA_CACHE_DIR: librosa/numba needs a writable cache when run with --user <uid> (HOME is /).
ENV CUTPOINT_HOME=/data HF_HOME=/data/huggingface NUMBA_CACHE_DIR=/tmp/numba-cache
VOLUME /data
USER cutpoint
ENTRYPOINT ["/app/.venv/bin/cutpoint"]
CMD ["ui"]

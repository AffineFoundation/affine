# Self-contained Playwright + Chromium Python sandbox image for offline (--network=none) runs (G7).
# Built to avoid missing playwright Python bindings in upstream MCR images and to support
# rootless/root container execution where Chromium requires --no-sandbox.
FROM mcr.microsoft.com/playwright/python:v1.52.0-noble

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    PLAYWRIGHT_CHROMIUM_ARGS="--no-sandbox --disable-dev-shm-usage"

# Bake the playwright Python package and Chromium browser binaries into the image
# so tasks execute cleanly under --network=none.
RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir playwright==1.52.0 \
    && python3 -m playwright install chromium \
    && python3 -m playwright install-deps chromium

# Ensure `sleep` is available for daemon `--entrypoint sleep` idle container lifecycle (G6).
RUN command -v sleep >/dev/null 2>&1

WORKDIR /workspace
CMD ["sleep", "infinity"]

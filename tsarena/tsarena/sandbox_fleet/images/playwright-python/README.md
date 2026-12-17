# Playwright Python Sandbox Image (`tsarena/web-browse:v1`)

Self-contained Playwright + Chromium Python image for `--network=none` browser evaluation tasks (G7).

## Why a Baked Image Is Required

- Upstream `mcr.microsoft.com/playwright/python` images do not always include the matching `playwright` Python package pre-installed in the active interpreter, and sandbox containers run with `--network=none` so `pip install` cannot run at task time.
- Inside hardened root containers (`--cap-drop=ALL`, `--security-opt=no-new-privileges`), Chromium refuses to start its internal sandbox as root and must be launched with `--no-sandbox` (exposed via `PLAYWRIGHT_CHROMIUM_ARGS="--no-sandbox --disable-dev-shm-usage"`).

## Build

```bash
docker build -t tsarena/web-browse:v1 tsarena/tsarena/sandbox_fleet/images/playwright-python
```

## Manifest Spec Note

Reference the baked image digest or tag (e.g. `tsarena/web-browse:v1`) in `EpochManifest` `required_now` / `required_next` so `set_image_manifest` pre-pulls it before browser tasks are scheduled.
When launching Chromium inside a sandbox task:

```python
browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
```

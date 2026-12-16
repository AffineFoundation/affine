# affine.io website

Static site for https://affine.io (Affine, Bittensor subnet 120). This directory is the source of truth for the live site.

## Auto-deploy

Every push to `main` that changes anything under `website/` is deployed to https://affine.io by `affine-site-autodeploy.timer` on the validator host. It polls `origin/main` every 60 seconds, so changes are live about 1 to 2 minutes after the push. No manual step is needed.

What is served: this directory's files **except** `*.py`, `*.md`, `*.sh`, `review/`, `llms.txt`, `robots.txt`, `_headers` and dotfiles (those stay in git only).
A deploy is refused (the live site stays unchanged) if `index.html`, `dashboard.html`, `developers.html`, `site.css`, `site.js` or `base.css` is missing or empty.

## Conventions

- Plain static files, no build step on deploy. Run any generators (`sync_header.py`, `build-guide.py`, `refresh.py`) locally and commit their output.
- Entry pages: `index.html`, `dashboard.html`, `developers.html`, `research.html`, `affine-i-9b.html`, `paper.html`. Do not add files that shadow validator routes (`/public/*`, `/ff/*`, `/llms.txt`, `/mining.json`, `/site-data.json`, `/head.json`, `/api/*`, `/v1/*`): a file here wins over the validator route of the same path. `llms.txt` and `robots.txt` are always served by the validator, never from this directory.
- Live data is read from the public JSON feeds on https://affine.io. The local-only endpoints used by `serve_dashboard.py` (`/training`, `/activity`, `/data`, `/trace`, `/guest-key`) do not exist in production; the pages fall back to the committed snapshots (`network.js`, `activity-snapshot.js`, `terminal-data.js`).
- Never commit secrets, tokens, keys or `.env` files.
- Rollback: revert the commit on `main`; the host redeploys the previous tree.


## Coding examples

The homepage streams `performance.mp4`. The study uses the original `affine-demos.mp4` and the individual recordings and posters in `page-demos/`. Run `python3 build-reel.py` with FFmpeg on your PATH to rebuild the homepage video after changing a recording. The script takes the web examples in `research.html` order. The scene selector values in `index.html` and `research.html` are start frames at 30 fps. The timed builds take 660 frames and each web example takes 360 frames.

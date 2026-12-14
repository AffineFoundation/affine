# Live operations code outside the validator code directory

Copied from production on 2026-12-14 (UTC) and scrubbed: node IPs (`NODE_IP_REDACTED`), SSH ports (`$SSH_PORT`), pod and
agent ids (`ID_REDACTED`), the tailnet name, the validator hostname and the operator home path (`/home/operator`).
No key, token, env file, wallet or credential file is included; units reference them by path only.

| Folder | What it is | Live location |
|---|---|---|
| `systemd/` | systemd units and timers for SN120 services (queue refresh, refill, eval fee watch, public evals and live feeds, llms.txt augmenter, generator, weights writer, site pull and autodeploy, inference gateway and tunnels) | validator `/etc/systemd/system` |
| `publish/` | public feed publisher: `publish_evals.py` (evals.json), `live_evals.py` / `live_merge.py` (live.json, live-series.json), `llms_augment.py` + `llms_liquid_section.md` (the live section of affine.io/llms.txt) | validator `sn120-liquid-publish/` |
| `site/` | affine.io deploy: GitHub-to-site autodeploy (`deploy.sh`), site rebuild, live API server, feeds API | validator |
| `inference/` | the public inference gateway (`gateway.py`, OpenAI/Anthropic-compatible, serves the king) and its units | validator `affine-inference/` |
| `evalfee/` | eval fee accounting and the chain watcher that credits miner top-ups | validator `sn120-liquid/evalfee/` |
| `teardown/` | `nodeteardown.py` (releases idle eval nodes; holds them while epoch batches are unfinished), `bankguard.py`, `crownwatch.py` (operator watchers) | operator box |
| `kingbox/` | king reference generation (king bank sampling) launch and serve scripts and their patches | operator box |
| `affine-checkout/` | files that differ from git `ff1777f2238a833db017449e64126063cd80b667` in the second live checkout that runs the weights writer, payout, site pull, links, supply and bench services; `v2/sn120_v2/payout.py`, `weights_writer.py` and `params.py` are included in full | validator `~/affine` |

Payout (from `affine-checkout/v2/sn120_v2/payout.py`): the last `kings_window` = 10 distinct winning UIDs, newest first, each paid
only while the hotkey that earned the win is still registered on that UID; the paid kings split all weight equally (1/N).
An owner payout roster file, when present, replaces the kings up to its anchor round (`weights_writer.py`).

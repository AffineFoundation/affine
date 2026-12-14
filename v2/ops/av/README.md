# Live operator scripts (production validator)

Copied from the production validator's sn120-liquid directory on 2026-12-14 (UTC), with node IPs, SSH ports and the
operator home path scrubbed.

Scoring and eligibility:

* `cw_scan.py`: copy scan of seat completions against published king completions.
* `decontam.py`: decontamination v3 (`scan_seat`), king-completion copies and eval-task overlap. Imported by `v2/ops/epoch/av/eligibility.py`.
* `sn120pin.py`: pin helpers.
* `crownfreeze.py` (+ `test_crownfreeze.py`): crown freeze guard.
* `kb_*.py`: king bank preparation, grading (K samples per task), merge and heal.
* `seqify.py`, `carryfwd.py`, `newsubs.py`, `voidrequeue.py`: queue and cohort helpers.

Node-operations scripts (`addnode.sh`, `dispatch.sh`, `launch*.sh`, `push*.sh`, ...) are included for completeness and need
node addresses and ports supplied by the operator.

e3c solo-lane retry (bb thr_e3cijwuk34 live port) on top of code-seqfix-20261212, 2026-12-12T09:40Z
STATUS 2026-12-12T09:41Z: NOT DEPLOYED - 2 live test_solo_round retry tests fail (injected-clock deadline); awaiting bb thr_e3cijwuk34 fix. Do not deploy as-is.
STATUS 2026-12-12T09:46Z: DEPLOYED to all 7 endpoints (bb port v2, solo.py 06502cbd, evaluator.py f997db68; live tests pass except pre-existing test_second_solo_round...). current-code flipped from code-seqfix-20261212 (rollback: ln -sfn code-seqfix-20261212 current-code + deploycode.sh per node).

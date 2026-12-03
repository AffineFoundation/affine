# Continuous test scheduler operations

This kit runs a local test controller only. It does not install a service,
deploy, set weights, pay crowns, publish to a website, access a wallet or use a
cloud credential. Do not run it on the production validator account.

## Prerequisites

- Check out the exact reviewed commit; record its full SHA.
- Build or select the pinned worker image. Its digest and the production GPU
  package's `code_digest()` must match the operator's signed input parameters.
- Prepare a local read-only projection of the public snapshot, current head,
  IRT snapshot, public model/master files and selected miner batch objects.
  Do not put credentials in the shell environment, config or repository.
- Use an isolated OS account with no wallet files or signing environment.
- Select free GPUs. The standard box is `0-7`; the smoke profile uses `0-1`.

## Run

```sh
export SN120_CONT_STATE=/disposable/continuous-state
export SN120_CONT_PROD_READ_ROOT=/read-only/production-projection
export SN120_CONT_IMAGE_DIGEST='sha256:<approved-image>'
export SN120_CONT_CODE_DIGEST='<verified-code-digest>'
export SN120_CONT_GIT_SHA='<full-reviewed-commit>'
export SN120_CONT_GPUS='0-7'
bash v2/ops/continuous/run.sh --max-draws 8000
```

The controller verifies public head/parameter/IRT identities and miner batch
hashes. All LoRAs, merged candidates, rollout captures, rotated draw logs,
local journals and summaries are under `SN120_CONT_STATE`. vLLM binds only to
`127.0.0.1`; no HTTP status server is opened. The script does not copy or sync
anything to production. Local status is available after a bounded run:

```sh
cd v2
python3 -m sn120_v2.continuous status /disposable/continuous-state
python3 -m sn120_v2.continuous replay /disposable/continuous-state
```

## Simulation

`config.example.toml` preserves the requested production-test defaults.
`config.smoke.toml` uses two logical GPUs and a 200-draw cap for a 64-task
synthetic smoke stream; its shortened evidence limits are not live defaults.

```json
{
  "n_batches": 12,
  "arrival_times": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
  "train_durations": [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
  "effects": [0, 0, 0, 0, 0, 0, 0, 0, 0, -0.02, 0.05, 0.08]
}
```

```sh
cd v2
python3 -m sn120_v2.continuous sim \
  --config ops/continuous/config.example.toml \
  --inputs ops/continuous/sim.example.json --max-draws 8000
```

## Lifecycle and validation

Keep the current merged king and in-flight local inputs. Completed rollout
captures and obsolete local merged candidates may be removed by the operator
after the local journal/draw logs and required artifacts are safely retained;
no automatic retention writes to a remote bucket. There is no production
journal fence, cloud mirror or weight-setting transaction in this controller.

Run `cd v2 && python -m pytest -q` in the prepared test environment. The CPU
integration test covers eight fake GPUs, crown/handover/removal, exact replay,
summary redaction and read-only mutation denial. It does not qualify real GPU
training, serving or KL; those must be exercised on the intended test machine.

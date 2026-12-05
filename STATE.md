MiMo second public update completed, 2026-10-13 15:31 UTC:
Epoch190 finalized in68m14s with68 external miners submitting95 groups.
The32-task update trained210 completed trajectories and masked46 unresolved
ones, advancing the original optimizer tostep2 and checkpoint6e02820b….
Epoch191 opened15:31:42 with deadline16:01:42. External miners are submitting;
unchanged-commitment capture reuse is observed live (11 reused,0 reprocessed
on one poll). Model-only publication and original hourly best-assessment weights
continue. The15:00 chain update included254 currentUIDs at block9275119.

A transient finalization ValueError recovered automatically without repeating
training. A separate regression reproduces stale tick-time rejection of a valid
later-arriving report; a fresh receipt-clock correction is prepared in source.
Transaction-scoped optimizer hash reuse also removes two redundant full reads
of roughly107GB local state. Both are prospective, require a qualified source
migration and are NOT in the currently advertised frozen69ae058b archive.
Source-only upgrades must preserve original checkpoints, optimizer lineage,
policy-specific historical evidence and uninterrupted hourly weight setting.
Public first matched result remains18/32→19/32; formatting sensitivity is under
investigation and no convergence or sustained learning improvement is claimed.

MiMo matched public evaluation, 2026-10-13 15:20 UTC:
The first public update's exact matched fixed32 result is19/32 correct versus
18/32 at the base. Five tasks became correct; four previously correct became
unresolved. Both original worker-signed reports were authenticated, with identical
tasks, prompt hashes, common random draws, harness, runtime and source. This is
a small first observation, not convergence evidence. Updated reportd8313445…,
public baselinece16a508…. Second update has finished computation and is publishing
candidate6e02820b…; authoritative adoption is still pending.

MiMo continued operation, 2026-10-13 15:17 UTC:
Epoch190 captured95 groups from68 external miners and selected32 distinct tasks
for its second GRPO update. Native admission took124.39seconds versus528.39
seconds in epoch189 after the host import-path fix. The second update retains
the original trainer and optimizer lineage. Its predecessor's matched held-out
evaluation is still running; no public learning gain is established yet.
The15:00 hourly assessment submitted for254 currentUIDs at block9275119 with
the original cursor and six-hour EMA, and the next tick correctly skipped it.

At15:16:47 UTC a separately ROOT-admitted host capture wrapper was activated.
It reuses exact unchanged commitments already captured by the same process,
preserving the final complete listing, cutoff, ledger and original validation
for changed inputs.29 cache/launcher tests and real two-group data parity passed;
34 public tests include the existing import-path controls. Frozenv7 worker science,
issued manifests and remote workers are unchanged. Original active leases renewed
after the coordinator restart, and CURRENT retained the same bytes. Production
capture-speed improvement must still be measured in the next collection window.
See docs/MIMO_HOST_CAPTURE.md. Five sampler rejections remain under diagnosis;
the existing narrowly scoped four-report diagnostic deferral is not acceptance.

MiMo first public update completed, 2026-10-13 14:23 UTC:
Global epoch189 finalized in70m16s. External miners submitted42 task groups;
32 distinct task groups/256 trajectories entered the GRPO update, with207
completed trajectories trained and49 unresolved trajectories masked. Published
checkpoint b756440a2d1831dbb6b2b7f15b081ad5430133977ddd82f9eb00eed71dcb12b0.
Only model files went toR2; optimizer remained local. Epoch190 is collecting
against that checkpoint and its fixed32 evaluation is running. Public base
score18/32; post-update improvement is not established.14h weights submitted
for252 currentUIDs at block9274816. Original hourly writer/cursor/6hEMA retained.

At14:30 UTC the coordinator received host-only import-path housekeeping through
ops/mimo_host_path_launcher.py. Frozenv7 scientific code and issued manifests
are unchanged. Exact native grading parity passed on2 authentic groups;
spawned workers keep distinct import roots rather than accumulating duplicates.
This is an explicitly recorded host execution change, not a sampler change.
Several sampling-boundary audit rejections are under independent investigation;
these are not established evidence of intentional manipulation.

MiMo MAINNET ACTIVE, 2026-10-13 13:12:53 UTC:
Global epoch189 / affine-mimo9b-grpo-20261013-e000000 is collecting against
base87de8304… and approved source69ae058b… (code c770e351). Public signed
opening83f59a82… was independently fetched and authenticated.254 activated
identities have capabilities. N8 nonces0–7, at least1correct/1completedwrong,
nine groups/UID,8192output. One trainer,three verifiers andone evaluator are
started with detached reconnect-safe remote ownership. Initial32-task update
ceiling and30-minute collection; timing/learning improvement remain unproven.
Old188 completed naturally at13:11:39 with checkpoint6da07b81…; no old189
was opened. Sole original timer/cursor/6hEMA/currentUID semantics preserved;
13h weights submitted block9274515 to253UIDs. New evidence-reader composition
now feeds the existing writer. Mainnet adaptation/first training are being
monitored. Site appearance unchanged; public llms.txt updated.

MiMo qualification, 2026-10-13 12:38 UTC:
Mainnet activation is still pending. The legacy network completed epoch187 in
57.46 minutes and opened188; the12:00 hourly assessment submitted for253 current
UIDs at block9274215. Preserve the sole writer, cursor and six-hour EMA.

Both original N8 groups passed independent sampling audits (16 rollouts), with
cached replay required for all16. Fresh final-v6 controls accepted the same two
honest artifacts on two H200 hosts and rejected three token mutations with fresh
proofs. Strict prefill differs from cached sampling on426/39131 tested tokens;
zero acceptance thresholds do not imply zero measured numerical error.

The final-v6 external supervisor adopted the genuine trained checkpoint,
committed one eligible group and exited cleanly in1252.46seconds. The matched
final-suite base/updated fixed32 evaluation is still running; no learning gain is
claimed. The production trainer reproduced the private update's model bytes and
full model-only publication. Experimental optimizer state is separate from the
empty new production state.

Prospective v7 adds bounded parallel native grading (eight warm jobs8.47seconds
versus64.17seconds serial, identical results) and removes duplicate same-owner
transaction hashing. Cold recovery still hashes all bytes. This hashing memo
trusts the private directory and exclusive owner; filesystem timestamps are not
proof against malicious concurrent same-UID writes. These are operational
changes; the scientific model, sampler, grader and GRPO objective are unchanged.
Frozen qualification sources and original records remain intact. Public docs
and services must switch together only at the reviewed epoch boundary.

MiMo qualification, 2026-10-13 11:35 UTC:
Public activation has NOT happened. The current learner is collecting global
epoch187; the sole hourly writer successfully submitted the11:00 assessment for
253 current UIDs. Preserve that writer, its transaction cursor and six-hour EMA.

An actual leased-queue GRPO job trained two original N8 groups with the reference
bias/one-dimensional weight-decay exclusions:16 trajectories,11 trained and five
unresolved masks. Compute took109.21seconds; the signed queue report and publisher
receipt authenticate checkpoint037cf62afbb4e9493cd848e712dd3ef3759fafa1569767e1ebc78b99e16a75db.
All18.84GB of model files were published and fully read back; optimizer state
remained local. Training did not wait for inference audits. This is execution
qualification, not evidence of learning improvement.

The external supervisor rehearsal committed one complete eligible group, then
adopted that genuine successor checkpoint without restarting. It hash-verified
the new files, automatically retired its obsolete owned checkpoint and began
new mining. A post-commit replica cleanup failure in the first child remains
recorded. The prospective fix uses bounded process-exit sentinels rather than
racing the executor manager's process reaping; CPU regression and real H200
two-process graceful shutdown controls pass. Final release includes this fix.

The fresh short N8 group passed independent sampling/native audits; all eight
trajectories required cached-reference adjudication. The longer group is still
being audited. A dedicated production trainer is qualifying the same original
two groups separately. Active llms.txt remains the previous contract until the
signed public handover. Runtime installer downloads are public and explicitly
prepared-not-active. No website appearance change has been made.

Earlier preparation snapshot, 2026-10-13 11:03 UTC:
The authorized mainnet cutover has NOT happened. Prepared implementation is on
feat/mimo-fixed-group-grpo. The current learner and sole hourly best-assessment
writer remain active; the latest independently checked 10h submission covered
254 current UIDs. Keep its cursor, six-hour EMA and last-valid fallback intact.

Actual private H200 qualification has completed a GRPO optimizer update,
18.84GB model publication with full R2 GET hashing, and an exact cold retry that
did not repeat the update. This historical first update used the explicitly
recorded all-parameter decay policy. A new real leased-queue job now tests the
reference bias/one-dimensional parameter decay exclusions on two fresh groups.
Its completion and successor checkpoint handover are still pending.

The opening-first 8192-token mining test produced two native-eligible complete
nonce groups (16 rollouts), without changing their original signed artifacts.
The earlier independent N8 audit passed all trajectories, but each required
cached-reference adjudication: about46minutes for the whole group. Do not claim
fast-prefill acceptance or numerical portability from that result. Independent
audits of the fresh groups and the external miner startup path are running.
The original model fixed32 baseline finished22/32 with no evaluator errors;
this is a baseline, not learning improvement.

Integration checks passed154 tests and27 subtests. Frozen source-integration-v5
inventory19ee83d9e09f8abee43145b91c04b412971535c18121a18e6bb1a6c194d9e3cc
and archive688cd46e93af41c48294f827a80096b260f068ffdee7a8b284c68c02a0467e26
include replica lifecycle fixes, bounded CDF checks, parallel model transfers,
and external-launcher archive validation. Earlier source-integration-v2 remains
unqualified and must not be deployed. Three existing verifier runtimes are
staged side by side; do not replace active legacy jobs during qualification.
Dashboard layout is unchanged; the new data projection and independent evaluator
are prepared. Active llms.txt still describes the running old contract until
an authenticated cutover. Original unsuccessful experiments remain preserved.
Operational evidence: /home/const/subnet120-rewrite/state/root-audits/20261013-mimo-cutover-v1

Earlier snapshots below are historical, not current operational authority.

Verified first fresh opening, 2026-10-08, 21:40 UTC:
Global epoch78 is now collecting with its original signed public manifest.
ROOT fully read back and authenticated source74f132, base checkpoint6493a901,
K4/L4/max3 and prime-v1-2-completed-math from R2. Genuine calibration and fresh
confirmation completed before this opening. The owned miner's original job
is running. The new diagnostic baseline completed21/32 with durable R2 report
readback and automatic owned-cache disposal complete; affine.io now shows
only this run's first epoch and baseline. No new optimizer update or learning
gain is yet claimed. Seven reachable verifier handovers are acknowledged.
The independent hourly writer's earlier uncertain chain outcome remains a
separate known issue; its cursor is preserved, not bypassed by this reset.

Verified completed-answer reset, 2026-10-08, 21:34 UTC:
This entry supersedes operational snapshots below. ROOT applied the explicit
restart from original Qwen2.5-Math-7B-Instruct checkpoint 6493a901 at global
round 78, with fresh optimizer zero. Historical epochs, audit evidence and
reward history remain intact. Completed boxed answers retain native grading;
missing, empty or unfinished latest boxes are unresolved and excluded from
sample quotas and training. K4/L4, max3 batches/UID, nonces0-999 and output2048
remain unchanged. Source74f132 is independently staged and admitted by the
API, learner, trainer and seven reachable verifier workers; the eighth roster
endpoint remains unreachable. No first fresh training completion is claimed.
The authenticated read-only assessment completed with 283 miner estimates
and zero refusals. Same-hour original assessment reuse avoids rebuilding it
on each calibration observation. The learner is opening, observing the same
original successor-calibration job. The independent fresh fixed32/cap1024
baseline is running from optimizer zero in a separate state; old original
requests and completed evaluation archives are preserved. affine.io serves
the signed new-run boundary and resets only learning charts, preserving the
layout, historical database rows and incentive history. The first public
fresh manifest is still pending normal calibration. Updated miner source,
protocol documentation and run projection are pushed to Affine main.
The hourly weight writer's unresolved earlier chain outcome still requires
actual-chain reconciliation; the learning reset does not erase its cursor or
claim that payout blocker resolved. Activation observations are archived with
full R2 readback, without publishing credentials.

Verified continuation, 2026-10-07, 14:40 UTC:
This entry supersedes older snapshots below. The controller recorded epoch 46
complete and epoch 47 opening at 14:36 UTC, with eligible unaudited training
inputs. The 14:00 hourly assessment successfully submitted weights for 223
current UID/hotkey recipients at registration/submission block 9231618.

The original checkpoint-32 full evaluation completed all 750 held-out tasks.
Independent reconstruction authenticated all 24 groups, 72 ROOT signatures,
101 input files and matching task/prompt/seed identities. Scores were base
548/750, checkpoint 24 482/750, and checkpoint 32 496/750. Checkpoint 32 remains
6.93 percentage points below base; its paired bootstrap 95% interval is
[-10.13, -3.60]. Its increase over checkpoint 24 does not establish recovery.
The metadata closure was published and independently fully read back before
ROOT signed its final archive ACK. These are native-grader findings, not
inference-proof assurance or evidence about later checkpoints.

At 14:37 UTC the original same-parent negative-quality comparison had seven
of eight actual successful child waits; the final treatment group was live.
Do not interpret partial scores or restart that original job. Separate CPU
verification of the staged checkpoint-33/model/optimizer research inputs has
started with streaming full hashes and durable actual-wait receipts; it performs
no GPU work. The next objective comparison remains undispatched pending study
interpretation and genuine hardware qualification. Production K1/L1/max3 and
the public miner contract are unchanged. More per-task samples remain a
controlled research proposal; larger-quota ledgers are not live. Learning is
unproven, and cleanup/community messaging remain deferred.

Verified continuation, 2026-10-07, 13:30 UTC:
This entry supersedes older operational snapshots below. Epoch 44 completed
naturally and promoted checkpoint fdf5725a65c52b0d4a34625f13de6f8b267a09216d610ee033b9063f3b8e6a1b
with authentic Adam lineage 34->35. Independent signed full readback verified
all 23 optimizer objects (91,387,491,264 bytes). Signed epoch timestamps put
the interval from epoch 44 to 45 at 45m20s; do not sum overlapped phase timings.
The same controller opened epoch 45 and is collecting. Training still uses
eligible unaudited inputs without an inference-audit barrier. Eight verifier
workers were physically live in bounded read-only checks at 13:25 UTC;
continuous audit work advanced with zero capture failures in that observation.
The 13:00 current assessment submitted for 223 unique registered UID/hotkey
recipients, using the same registration snapshot and submission block 9231316.
The assessment was fresh and the hourly writer exited successfully.

Learning remains unproven. The matched completed base/CP24 750-task comparison
found regression, not convergence. The original CP32 full-750 run and original
same-parent capped-negative/completed-EOS comparison are still running; at
13:28 UTC they had 14/24 and 2/8 original group waits respectively. Partial
scores are not final trends. Observe those original executions; do not reissue
jobs merely because an observation times out. The next positive-only objective
comparison has 19 independently passing CPU controls and an immutable reviewed
research packet, but no GPU dispatch or production objective change. Its actual
execution still requires the preceding study interpretation and authenticated
source/runtime/model/Adam staging and hardware admission. Production remains
K1/L1/max3. Larger-quota identity/application ledgers remain research-only;
do not mistake passing CPU controls for live integration. Cleanup and community
messaging remain deferred. Public contracts and optimizer history are preserved.

Verified continuation, 2026-10-07, 10:02 UTC:
E42 captured 220 commitments / 652 rows inside its original collection window;
native grading accepted 256 selected unaudited pairs. Its trainer capacity probe
failed at SSH before training-job allocation. ROOT stopped only the learner retry
service, preserved controller round42/train/optimizer32, and rebooted only the
existing trainer pod once. Strict SSH recovered; its new ED25519 fingerprint was
matched against authenticated provider logs before admission. The mounted /root
gocryptfs volume lacks the previous source/venv/E41 checkpoint cache. Recovery
must use exact source/runtime plus authenticated checkpoint32/full Adam32 from
R2, with fresh cache routing, before the same E42 first dispatch. No trainer job
reissue, genesis optimizer reset, new rental or production sampler change occurred.
Eight continuous verifiers remain independent; recent auditor health advances.
The original CP24 prefix diagnostic genuinely completed and ROOT independently
verified its full archive/readbacks. Seven of eight capped controls show high
entropy in both cached/uncached FP32; zero completed-EOS controls do. The strict
predeclared onset never triggered; learning and causal attribution are unproven.
ROOT signed a fresh isolated same-parent negative-quality baseline after current
resource/process fences. Exact two-helper staging finished0, and the original
baseline is running under tool session16624. Preserve that original handle;
no timeout/reissue. Treatment awaits baseline completion and full model readback.
Production K1/L1/max3 unchanged; larger quota remains prospective. Cleanup and
community messages remain deferred. Earlier entries below are preserved history.

Verified continuation, 2026-10-07, 09:37 UTC:
This entry supersedes older operational snapshots below. E41's original training
job completed and the controller committed checkpoint 32 after ten model-object
publication receipts and the independent signed full readback of all 23 optimizer
shards. ROOT freshly read and authenticated both R2 authority descriptors and
confirmed optimizer lineage 31→32. Training used 256 native-eligible UNAUDITED
task pairs, did not repeat sampling verification, and did not wait for audits.
Measured restore51.32s, training/checkpoint455.12s, optimizer export/PUT913.97s,
final overlapped publication332.80s. E41 missed one hour because of its recovery
outage; no checkpoint32 held-out gain is claimed.
The same controller naturally opened E42 and entered collect. ROOT authenticated
its first signed manifest on checkpoint32: start1791365709/deadline1791366309.
Production still K1/L1, max3; larger per-task quotas remain a controlled proposal.
Latest ROOT-signed SAME128 score CP31=77/128 versus CP30=78/128 and CP23=90/128;
learning/convergence remains unproven. The exact same-parent negative-quality
study precedes quota changes. A bounded prefix diagnostic stopped before model
loading at its exclusive-GPU fence because its launcher left an extra actor;
that actual failure is preserved and an isolated launcher correction is being
prepared without weakening the fence or changing model/sampler source.
Community messages and local-cache cleanup remain deferred. Durable R2 evidence,
original jobs, optimizer lineage and current deployed contracts remain preserved.

Verified continuation, 2026-10-07, 00:37 UTC:
ONE guarded H200 rental genuinely completed:podc3a949f7-8f67-44dc-b5f7-3b5479e05e24,
affine-verifier8-cp21-owned-v2,$5.76/h. Exact ROOTsigned intent4a772a2d6ddd30d0c36e3da18ecbfa070f955bd25f434640c9551bf2295db82a
pinned fresh offer/template/operator/registry; manual retained ownership was
registered BEFORE sole provider callback. Hardware/count/price receipt matched;
originalprovider/binding/process receipts retained. Readback heartbeat passed
with0provideractions. node_qualified=False:seven productionverifiers remain.
Separate CP21/f213/bootstrap qualification is being prepared; no automatic
scientific enrollment or alias of the interrupted/deleted H200 run.
Default-off native-label proposal adopted on main with18rootCPUtestsPASS;
real64grade/7boundarycontrols evidence retained. Its future controllerhook is
being built; current training admission and issuedjobs are unchanged.

Verified continuation, 2026-10-07, 00:34 UTC:
Corrected optional numerical loader now passed ACTUAL prepare_runtime→real
ContinuousAuditor constructor through exact frozen import graph, authenticating
all3archives/17policy; wrong/missing pin rejected and legacydefaultoff passed.
Distinct ROOTsigned policy9e84fd6f0f54bfbd60e9bc8b5f35f983917e54968663c8f83c4af5072dcfcc0f.
Explicit absolute runner5b9c4f38 andmatchingWorkingDirectory/PYTHONPATH installed;
originalPID2683248/inv820d57963e7940319c129bc01852fad9 staysactive/NRestarts0.
Root observed completecycles health1791333162 and1791333209; latter selected4,
enqueued1/no backpressure. Exact original argv/proc/start identity authenticated.
Earlier -m invocation inheritedoldunitruntime and was corrected; all receipts
and rollback records retained. API1167935/learner1884735/queueinode unchanged.
Portable corrected runner and5new import controls added; root20durabletestsPASS.
Native grading proposal measured32predeclared originalE32pairs/64rollouts:
alllabels matched, ~11seconds/4CPUworkers. No inferenceverification, penalties,
newGPUjobs orproductionchange.15core and7real public-boundary controls passed
on isolated proposal; prospective eligibility policy/controller hook still needed.
Learning remains unproven; current scientific objective andK1/L1cap3 unchanged.

Verified correction, 2026-10-07, 00:29 UTC:
Auditor17 startup --check passed but actual constructor failed because the
pinned durable loader ignored the fourth overlay dependency numerical_resolution.
No new-policy complete cycle occurred. Root stopped only failed auditor,
preserved dropin and failure/rollback receipts, restored previous immutable
population-once policy:PID2665052/invocationc3939c063a2e4fb7b8b18c7978b9cd9a,
active/NRestarts0. API and learner unchanged; writer17 remains installed.
Corrected optional dependency loader plus real integrated constructor control
must pass before a distinct signed handoff. Do not infer deployment success
from --check or initial active status. Earlier00:28 entry is preserved history.

Verified continuation, 2026-10-07, 00:28 UTC:
Root deployed exact reviewed auditor17 policy431e5c86587f3b9314f833be6e463f3689d37596e43459de2ec68fb57c1a9f8f.
Same unit/singleton, new originalPID2650879/ticks418805361/invocationb875fc2f9cab4f948197c3882e5a38b4,
active/NRestarts0. Existing API1167935, learner1884735 and queueinode unchanged.
Original before-state/unit bytes preserved; no old snapshots/reports rewritten.
Pinned durable runner startup --check passed before start. First complete
new-policy cycle still awaiting observation; do not infer it from old health.
Root independently authenticated whole2563job/19population comparison hashes,
admission core/deferrals/points/weights unchanged, exact17historicalUNKNOWN only.
Portable startup support and protected rental operator adopted with actual
root22ownership/operator and18startup/fixture controls passing. No replacement
rental yet; hardware/price/source validation now precedes successful binding.

Verified continuation, 2026-10-07, 00:22 UTC:
E32 normal authority closure independently authenticated: SHA429e77442a9408fce68afeb241e4d15684b7acc718dc3e2f18742fa62bd0cf31,
3022.332439s /50.372207min, optimizer22→23,256 of419 eligible unaudited pairs.
CP23 efa864a85bb72975ffc17639497b6e08144286f77e11dd9340417517eb77a357;
full10 model15,242,726,226bytes and full23 optimizer91,387,491,264bytes read back.
Original publisher exited0; natural cache ACK promotion completed; same learner
opened E33 fromCP23 without restart/reissue/manual promotion.
Frozen f213 pretraining admission selects claimed outcome labels, validates
native prompt but DOES NOT independently grade outcomes. Native-only pinned
MATH grading is under isolated CPU review; no scientific deployment yet.
Training stability analysis finds R32 142/256 negative rollouts cap-limited and
non-EOS. Existing objective is already token-length-normalized and centered
against its input checkpoint. Norms are below clip1 and weights change;
matchedCP21/22 evaluation remains87/128, not proven convergence.
Auditor17 full-population comparison is ongoing; writer17 already deployed.
Research ownership wrapper reviewed: receipt hardware/price validation requested
before adoption or any replacement rental. Original same-parent generation
continues without task/seed replacement; no research training authorized yet.

Verified continuation, 2026-10-07, 00:06 UTC:
The sole midnight writer naturally submitted the signed assessment7e51e8222ea15cb7552effe4d5d78c90a59970018a21e14f96922157566e3280
under the installed combined policy e713, at block9227402 for205 currentUIDs.
ROOT independently authenticated exact signed policy/assessment binding,
submitted cursor and205UID/hotkey/weight entries; zero refused/deferrals,
stale=False, no excludedstale/unregistered/remaps. This is actual submission
and does not claim an independently observed reveal. The minute timer continues.
E32's original training terminal0 was authenticated:256unauditedpairs,
optimizer22→23/effectiveweightschanged. Its original publisher and full23reader
are running; authority stillCP22 until normal full readback succeeds.
ROOT signed generation-only research scope52152f5d6399c738314adb4a95d5df1e42bb38cbd34d0580eccd83f2023892cc
following actual full10modelSHA/177runtime/native/RECORD/GPUidle/lock checks.
One original H100 supervisor9240/ticks280974980 launched256 prescribed draws
for16predeclared tasks. No research optimizerGET or training was authorized.
The prior V2 ROOT scope was never dispatched; its TTL rounding was corrected
in the distinct exact7200s V3 scope. No tasks/seeds/source changed.
The deleted H200 was released by the existing affine-pod-reaper as an
unregistered owned-name rental after90min; provider audit and exactreaper logs
agree. Partial evidence remains archived. The retained H100 is already
explicitly protected; coded ownership-before-rental protection is in review.

Verified continuation, 2026-10-06, 23:59 UTC:
Matched SAME128 evaluations for checkpoint21 and checkpoint22 both completed at
87/128. The exact task indices, seeds, task hashes and cohort are identical;
original four-group terminal reports and full archive acknowledgements were
verified. This is a plateau across these two checkpoints, not convergence.
The same-parent H100 study prerequisite completed genuinely: original child8352
waited293.139s, exit0/no timeout, four honest controls VALID and sixteen mutants
INVALID. All four fabricated supported-token mutants regenerated target-model
fingerprints/logprobs with unchanged draw receipts and failed the CDF check.
ROOT independently authenticated the signed scope, all45 archive members,
helper hashes and controls, and full-read325,509 archive bytes from R2 before
signing/uploading/full-reading ACK7d24b5385a3d9ff58329ca4407ce8684c8a5f9956a8bdd10dad7b799eacc5f6b.
Study generation remains separately gated; no production objective/quota change.
The additional H200's original eight-case CP21 reference run was interrupted:
Lium recorded its deletion at23:56:43 after a request through the rental API key.
Only one case was retrieved; no original terminal completion was observed.
Partial evidence is preserved and archived. No numerical resolution or new
worker enrollment follows from this interrupted run. Seven verifiers remain
configured; ROOT freshly observed the original learner and auditor active with
zero restarts. Epoch32's original trainer is uploading its optimizer state;
checkpoint23 is not yet committed. The new hourly writer policy is installed
prospectively for00UTC; its actual new-policy submission remains pending.

Verified continuation, 2026-10-06, 23:20 UTC:
E31 normal closure is genuine: ROOT-signed completion at1791328815.2914548,
2931.291s/48.855min from epoch label. Original train-b174d081 completed with256
unaudited task pairs, effective weight changes, optimizer21→22 and no trainer
verification. CP22=6fd7f7cc17843cf728bc98e11fb926b1c0b36c5cb3763359c8dfda68190af79b;
optimizer descriptor1b06eee75cf9ca01c9fdc13eeff58ac157e7f6296e82b8262f959a323f5f52f3.
Original publisher37c3d71e succeeded without a recovery run. ROOT independently
authenticated the original full23 reader (91,387,491,264bytes), all ten model
fullGET hashes (15,242,726,226bytes), and completion/authority checkpoint binding.
Controller advanced to round32. Automatic cache ACK promotion was still pending
at last remote observation; no manual cleanup or promotion performed.
Actual report: warmrestore45.424s, training/checkpoint466.264s (gradient105.684,
CPUoptimizer190.639,save66.236), optimizerexport942.914s, aggregate96.920MB/s.
Eight upload lanes overlap; these timers are not independent epoch totals.
Current epoch's original collection captured574/574, eligible428, selected256.
This establishes one normal sub-hour closure, not sustained cadence or convergence.
Nine original CP20 cross-node references completed under a distinct ROOT scope:
allnine child waits0/no timeout,418.895s,18rollouts (four exact references,
14TOPLOC rejections). ROOT authenticated the original scope/terminals/result
hashes and independently full-read the10,601,510byte archive before signing and
full-reading its R2 ACK. Eight cases fit the previous narrow numeric bounds;
case1 has mean2/128 and remains excluded. Later sampler/grader gates are not
proved for TOPLOC-rejected trajectories. Eight-only historical UNKNOWN resolver
is CPU preparation only; no tolerance change, VALID label or reward activation.
The same-parent learning study's BF16 proof replay defect was caught before GPU
execution: generation uses the exact forced FP32 contract; research training
admits only ROOT-acknowledged original generations and never compares their
FP32 proofs using a BF16 training model. Real tiny controls pass. CPU staging
on the retained H100 is authorized; fresh CP21 qualification and ROOT execution
scope remain prerequisites. Production source/quota/objective are unchanged.

Verified continuation, 2026-10-06, 23:05 UTC:
The population-once CPU auditor overlay is deployed. Actual immutable comparison
of2352 enrolled reports and7013 population rows produced identical admissions
and deferrals:339.966s before,94.349s after (3.603x).49 CPU controls passed.
The same auditor unit, nowPID2074147/invocation1a8172f4d4db45ee98c166019a41003c,
completed a fresh cycle135.604s after startup with32 selected/eight jobs,
zero restarts/backpressure/source deferrals. Startup-to-health includes the whole
cycle and is not the isolated admission benchmark. The original queue inode,
ROOT-signed exact50 historical reports, source/runtime and live claim roster
are preserved; API, learner and writer did not restart for this change.
The23UTC writer recorded a successful submission for202 currentUIDs atblock9227099,
with stale=False under the numerical-v2 policy. This is submission evidence,
not an independently observed reveal. Newer CP20 numerical penalties remain open.
E31 originaltrain-b174d081 runner364368/child364393 is confirmed alive;
no terminal report or new checkpoint is claimed. Captured574/574,eligible428,
selected256 remain the measured collection/selection counts, not trained counts.
Eighth-H200 V3 bounded qualification genuinely completed exit0 in287.9s:
four honest VALID and16 required mutants INVALID, including four supported-token
mutants with regenerated genuine proof/logprob rejected by the CDF sampling gate.
Four seed-alias diagnostics are separate. Original failures and full archives are
preserved. ROOT independently read all4,500,524 archive bytes fromR2, authenticated
scope/terminal/controls, and signed/uploaded/full-read the ACK. This qualifies the
bounded research plan, not universal forgery resistance, a new numerical profile
or production enrollment. Nine original CP20 cross-node cases are being prepared.
Learning updates are effective, but convergence is unproven. InR29,125/201 negative
rollouts reached1024 tokens, with mean initial margin9.286 versus-.0777 for the
other76. This is a sample-quality confound, not proof of causation or fraud.
Controlled same-parent quota/EOS-completion study is still preparation only.

Verified continuation, 2026-10-06, 22:48 UTC:
E31 retained574 of574 timely batch documents from194 authenticated miners,
zero infrastructure deferrals.146 duplicate-task exclusions left428 eligible
unaudited pairs; bounded postfreeze selection chose256 for original train-b174d081.
The172 unselected pairs remain audit/reward eligible. Token capture took27.583s
and finished deadline+36.839s, within cutoff+60. Whole capture74.800s; cheap reads
and decoding22.779s; complete collection/selection98.300s. E30 retained91/549,
so capture improvement is real; new training/checkpoint completion still pending.
Auditor repair completed a genuine service cycle under original PID1946327,
NRestarts0, fresh health1791326879.669209, selecting24 rows/enqueuing6 jobs,
no source deferrals/backpressure;32 immutable hours reconciled. Original queue
inode and seven active claim identities unchanged. No history rewritten.
The corrected eighth-H200 qualification now runs its separately signed V2
original supervisor2301/child2308 using authenticated read-only CP20 cache;
qualification and prospective numerical source changes remain unproven.

Verified continuation, 2026-10-06, 22:42 UTC:
E31 passed genuine fresh calibration and reconfirmation, then opened collection
fromCP21 under signed capture-v2 (8 readers,16MB in flight,16-decision checkpoints).
Its mining window is600 seconds. CP21 diagnostic fixed32 completed19/32 with
original job/report and ROOT full-readback ACK authenticated; independent SAME128
is running its original grouped evaluation and has no final summary yet.
Continuous auditor reconciliation had been restarting because50 completed
reports from retired verifier7 were absent the active claim roster. A narrowly
ROOT-signed exact historical job/report digest allowlist is now installed under
the same queue/singleton;44 CPU controls and all50 original signature/admission
checks passed. Original new auditor PID1946327 is live; first successful service
cycle is not yet verified. API, learner, worker claim credentials and weight
writer are unchanged. New eighth H200 qualification's original run failed on
research helper artifact naming before verification; checkpoint full SHA download
completed, but zero control verdicts means hardware qualification is unproven.
The original terminal is preserved; a separately scoped helper correction is
being prepared without changing frozen scientific code or resetting models.

Verified continuation, 2026-10-06, 22:33 UTC:
E30 publication-only recovery completed without retraining: checkpoint21 and
optimizer step21 are committed after independent full readback of ten model
files (15,242,726,226 bytes) and23 optimizer shards (91,387,491,264 bytes).
Automatic cache promotion completed and the original recovery service exited
naturally with status0. Original failed publisher and recovery records remain.
The sole ordinary capture-v2 learner is running and E31 is opening fromCP21.
Its pinned CPU overlay retains scientific sourcef213 and remote runtime identity;
no model reset or optimizer reset occurred. Capture throughput benefit is not yet
measured through a completed epoch. Seven H200 verifiers remain active; an eighth
H200 is rented at$5.76/hour and awaits isolated20-control qualification before
production enrollment. Newer numerical penalties remain unresolved.
The isolated CP19 pilot32 genuinely completed32 prescribed rollouts, zero
optimizer steps. Task193 yielded16 successes/zero failures; task28 yielded3
successes/13 token-cap failures. This does not establish quota improvement or
learning. The independent SAME128 result remainsCP20=84/128; convergence unproven.

Verified continuation, 2026-10-06, 22:13 UTC:
The numerical-resolution writer v2 is deployed under an isolated pinned CPU
runtime and signed policy, first effective cutoff23:00 UTC. Real evidence dryrun
changed exactly nine reviewed historical TOPLOC rows to UNKNOWN; unrelated
observations and50 existing refusal records remained identical. Original22:00
assessment is unchanged. That hour genuinely committed188 currentUIDs at block
9226798, assessment_staleFalse, excluding22 deregistered identities.
Newer TOPLOC rejections still keep three affected miners at zero multiplier;
those rows and prospective gate ordering/metrics require further investigation.
Do not claim that current numerical penalties are fully repaired.

Durable whole-stage capture is default-off on GitHub main after120 related
controls. A separately pinned CPU coordinator overlay is being prepared to
retain remote f213 scientific code and optimizer-cache identity. Publication
recovery is still pending; committed checkpoint20 remains authoritative.
The bounded isolated CP19 pilot32 is genuinely running one original supervisor
PID5875/startticks280290020 under a fresh ROOT scope; no optimizer updates or
production contract change are permitted. It measures sample supply, not learning.

Verified continuation, 2026-10-06, 22:01 UTC:
E30 original train-c8f0ae8b genuinely exited zero: 79 unaudited task pairs,
339 gradient tensors, optimizer20→21 staged. Warm parent restore took46.61s;
training checkpoint357.78s and export/upload-state1022.29s. The original model
publisher137ae110 genuinely failed with an SSL EOF during R2 PUT. Authority
remains checkpoint20/optimizer20; CP21 is not yet durably published. All ten
local CP21 export files (15,242,726,226 bytes) were independently rehashed and
unchanged; original publisher processes are absent. Publication-only recovery
is being prepared under a distinct authorization, preserving original training,
failed publication and completed 23-shard readback. No retraining is needed.

E30 declared549 batches/192 identities, captured91 and trained79 after12 task
duplicates;458 were infrastructure-deferred, not penalized as fraud. A prospective
whole-stage durable capture WAL plus bounded parallel reads passed40 CPU controls,
including three genuine crash/recovery cases; live benefit is not yet measured.
All nine original E29 TOPLOC rejections now have independent original terminal
reference runs showing small fingerprint deviations. These do not prove fraud
or establish sampler/grader completion. Exact UNKNOWN resolution is under review;
original evidence remains immutable. CP20 SAME128 is84/128, so learning convergence
and sustained hourly cadence remain unproven.

Verified independent TOPLOC research, 2026-10-06, ~21:49 UTC:
Four original E29 batches completed independent H100 diagnostics under exact
CP19/f213/artifact bindings. All four reproduced zero-tolerance TOPLOC rejection;
eight rollouts include2 exact passes and6 tiny mismatches (mantissa mean.0078125,
median0, isolated exp1). Genuine original terminal exit0/no timeout, full archive
R2 readback and ROOT ACK completed. This does not prove cheating or admit VALID;
no production reports/rewards rewritten. Remaining5 rows and explicit numerical
resolution policy remain pending.
Global gateway serialization measured~.106s/21.66MB;537 rewrites project~57s
before R2/write costs. Basic parallel capture alone is insufficient; recoverable
small capture journaling is being prepared separately. Production unchanged.

Verified independent evaluation, 2026-10-06, ~21:46 UTC:
Checkpoint20 SAME128 completed at84/128 (65.625%), compared with85 atCP19
and86 atCP18. ROOT summary signature, unchanged cohort SHA and four original
full-R2-ACK claims authenticated; convergence remains unproven. Independent
four-case TOPLOC reference job now has one bounded original execution on the
retained H100 under fresh ROOT V8 scope; no historical reward changes.

Verified continuation, 2026-10-06, ~21:43 UTC:
Isolated CP19/f213 qualification genuinely completed 20 controls (4 honest VALID,
16 mutations INVALID), original exit zero, no optimizer updates or production
changes. Full 4,444,043-byte archive independently read back from R2; ROOT ACK
preserves borrowed model for independent four-case reference diagnostics.
Original E30 train-c8f0ae8b remains physically live with unchanged PID/ticks;
checkpoint20/optimizer20 remains committed.
Prospective bounded-parallel token capture is implemented default-off and passed
35 related CPU tests, including actual signed manifest and persisted gateway
binding. No active f213 policy/source changed; deployment and measured benefit
remain pending. See docs/BOUNDED_TRAINING_CAPTURE.md.

Verified supply investigation, 2026-10-06, ~21:32 UTC:
E30 is training its original train-c8f0ae8b job from optimizer parent20. R29
capture coverage is now distinguished from total submissions: 537 timely proof
batches/184 committed identities; 237 captured training candidates minus36
same-task duplicates yielded201 eligible pairs.300 timely token documents were
infrastructure-deferred by bounded4-reader capture. Continuous audits checked537
unique rows (528accepted/9TOPLOCrejected), without duplicate confidence inflation.
A prospective versioned parallel capture fix is being prepared; active jobs and
historical deferral records remain untouched. Independent reference qualification
is executing its distinct V3 original with owned read-only CP19 cache reuse after
V2's missing-dependency failure. No qualification pass or proof cutover is claimed.

Verified continuation, 2026-10-06, ~21:10 UTC:
Epoch 29 completed its original 201-pair unaudited training job. Independent
full readback authenticated all 23 optimizer shards (91,387,491,264 bytes), and
the authority committed optimizer step 20 and checkpoint
94e8999b75838cddf70d3e767318e7b169a5421c890ea9c7eeef2e2aa6104e6d.
The learner advanced to round 30/opening; independent SAME128 evaluation has
discovered checkpoint 20, with no completed score yet. The recovered epoch took
66.55 minutes from opening recovery through publication, including 54.78 minutes
in training/publication. Total original epoch wall time was 301.06 minutes,
including 234.51 minutes of opening/calibration recovery. Hourly cadence and
learning convergence remain unproven. This supersedes the in-progress status below.

Current verified continuation, 2026-10-06, ~20:42 UTC:
Epoch 29 reopened after genuine fresh calibration and independent confirmation
on immutable source f21373d7ccb167bcd868f5ed03ce9ac7ef567d894e8ecc9e61f5d7f8645b67b8.
Its mining window is closed; 237 committed/201 eligible unaudited task pairs
feed the single original train09b20872 job. Optimizer19/CP19 remains committed;
no optimizer20 publication is claimed yet. Independent SAME128 CP19 is 85/128
(66.41%); CP18 was 86/128, so sustained learning convergence remains unproven.

ROOT deployed and restart-tested durable boot-enabled CPU API, auditor and
learner units, all Restart=on-failure. The same queue inode/WAL/schema, signed
historical source admissions, optimizer lineage and original remote training
job were preserved. Exact code lives in ops/durable_audit_services.py and
ops/durable_learner_service.py; private signed policies/evidence live under
state/root-audits/durable-CPU-service-recovery-20261006-v1 on Arbos.life.
Seven H200 verifiers are active; hourly current-assessment weights are
independent of training/opening. The 20:00 UTC commit finalized for 193 UIDs.
Recent TOPLOC rejections need diagnostic/reference adjudication before
attributing intent; generic rejection reports lack mismatch magnitudes.
Cleanup remains automatic code, not manual cache clearing. No scientific
proof change, token-only cutover, K2/L2 change or optimizer reset occurred.

Earlier history follows and does not supersede this verified continuation.

Current operational continuation, 2026-10-05:
E16's 256-document trainer cap caused a retry loop after successful capture.
ROOT resumed the original signed manifest under a bounded training-only
selection amendment: 359 committed documents, 309 cheap-eligible contributions,
256 selected for the original pending training job and 53 eligible unselected.
All 309 remain eligible for continuous audit/reward estimation. These are
UNAUDITED inputs; there is no inference-audit training barrier. The original
training job is live; optimizer step seven and faster epoch completion are not
claimed until durable publication. Its predecessor remains committed step six.

All seven reachable verifier workers now run automatic completion cleanup.
Fresh authenticated legacy adoption also retired old models and accepted input
downloads without pausing workers. Actual free space is approximately 57, 33,
672, 86, 184, 1,239 and 1,241 GB on nodes 1, 2, 3, 4, 5, 6 and 8 respectively.
Keys, scientific source, diagnostics, queue and bucket history were preserved.
The owned miner's missing identity on its replacement machine was corrected
with a miner-key-only transfer and exact public-identity verification. Its
failed original E16 job remains failed; it was not rerun or relabeled.
A new full prospective source will combine trainer completion cleanup, bounded
training selection, early identity checks, fixed terminal reservations and
four-way bounded cheap-document reads. This future source is not yet active.

Earlier verified deployment update follows; this continuation supersedes it.

Current verified deployment update, 2026-10-05:
The E16 controller is running on immutable source
7459c28cbe11b0999b41644aea2aa672d40eb44faa94ccb261e176d8f71b0d46.
Epoch nonpayable-live-reward-math-v1--1791231289-16 has published its signed manifest from durable
optimizer parent six and checkpoint 2ba94975.... Its owned miner dispatch was
blocked by a stale E14 reservation: authenticated terminal evidence existed,
but the old guard checked workspace migration first. The corrected ordering
is tested and on main. ROOT issued exactly one owned E16 job against the
unchanged signed manifest using the reviewed controller-only overlay; it was
still loading at the end of the window. No completed upload is claimed.
Its prospective contract uses eight-stream optimizer restore/upload and the
actual qualified eight-stream independent full-state reader. The initial
startup failed before opening because verifier one used an incomplete staged
path. Corrected routes passed actual constructor/source preflight on ten nodes;
seven physical verifiers are configured, with the eighth unavailable historical
signer retained for reports/renewals but disabled for new claims.

Automatic verifier cache lifecycle is active on restored nodes one and two:
both completed signed audit jobs, retired their downloaded inputs after ACK,
and retained only the current managed checkpoint. Software adoption recovered
61.4 GB and 30.9 GB of obsolete model replicas respectively. Seven reachable workers now run the pinned-source lifecycle wrapper.
Legacy adoption on roomy nodes three, five, six and eight remains pending;
future receipts and completion cleanup are automatic.
Trainer post-durability software cleanup removed 45.7 GB of old owned models;
current CP2ba remains and actual free disk is 160.50 GB. FP32 transfer shards
already self-delete after successful transfers; none remain in the trainer job.
Automatic future trainer completion hooks are on GitHub but require the separate
reviewed E17 source deployment, which is prepared and not activated yet.

The latest finished epoch took 113.04 minutes. E15's physical training job was
60.49 minutes; only 8.70 minutes were training/checkpointing, versus 17.58 restore
and 18.48 FP32 upload. Eight-reader qualification checked all 23 shards/91.39 GB
in 429.28 seconds. These are measured improvements and bottlenecks, not proof of
a completed faster epoch or sustained model convergence. The independent 128-task paired
evaluation completed: 83/128 before and 82/128 after, with three gains, four
losses and zero infrastructure failures. This is not evidence of convergence. All original evidence and optimizer ancestry remain intact.

Earlier timestamped observations follow; newer verified updates supersede them.

Operator instruction, 2026-10-05: automatic storage lifecycle is now a priority.
This supersedes the earlier request to defer local cache cleanup. Implement job-
owned model and downloaded-rollout retirement in normal worker completion and
capacity admission; R2 retains durable checkpoints, inputs and audit history.
Do not depend on operator/manual per-machine clearing. Preserve live leases,
current trainer state awaiting publication, private keys, code and job reports.

E15 has closed successfully with independently published optimizer step six and
checkpoint 2ba9497519650fbb29ba2213782e5bb76ee22a6721f4b16882f18a7596b039cc.
The independent queue API was restored after the finish-once controller exited.
The dashboard's legacy audited-counter projection omits unaudited learner input
populations: E15 trained on 240 eligible pairs from 270 candidates, not only the
old ten audited batches displayed. The count/provenance projection fix is live on affine.io.
Training does not wait for each batch to pass full inference audits.

Verified recovery update, 2026-10-05 19:07 UTC: the local E15 finish-once controller
failed when its original SSH launch command timed out after 1,800 seconds.
The same remote trainer remained live and progressed through optimizer restore
into computation; no second training job was issued. The independent queue API
was restored on the same SQLite database and worker roster, and the continuous
auditor completed fresh scheduling ticks. An original-job-preserving controller
recovery is being prepared; optimizer step six remains uncommitted.
The prospective launch transport now detaches descriptors explicitly and probes
the original job after a lost reply, with exclusive duplicate prevention. Five
transport controls and 24 existing remote controls passed. This operator repair
is not yet activated in the failed controller's immutable launch tree.

Verified fleet update, 2026-10-05 18:57 UTC: the two disk-full verifier workers are
quarantined. Their exact original processes were stopped only after checking
PID/start time, command and absence of live children. No checkpoint, rollout,
queue history or tunnel was deleted or changed. Six other verifiers continue.
One replacement H200 has been rented at USD 5.76/hour with actual 1.287 TB free
disk; runtime and source qualification are still pending, so it is not counted
as an active verifier. A second rental was refused because that offered node
already has a broken pod; that pod was preserved. Replacement capacity is
being qualified before any new worker joins the queue.
E15's original trainer has progressed into GPU computation after restoring its
original optimizer parent. There is no committed step-six checkpoint yet.

Verified operational update, 2026-10-05 18:52 UTC: E14's original paired held-out
evaluation finished: 20/32 correct before and 20/32 after, with no infrastructure
failures, one new win and one new loss. Original signed jobs, checkpoint bindings,
report hashes and the exact task/seed order were checked. This is no net held-out
improvement, and the fixed 32-task diagnostic does not establish convergence.
E15's sole original trainer is still restoring optimizer parent five; requested
step six is not committed yet. Two verifier workers have confirmed disk-full
infrastructure failures during checkpoint download, before inference or reports.
The other six have complete current-checkpoint caches and available disk. These
failures are not evidence of miner cheating; quarantine/replacement is being
prepared without deleting local history.

The prospective native environment-session reuse source has passed actual
full-file/runtime qualification on all eleven existing role endpoints, bounded
real-native reset equivalence, and 687 CPU controls. It is not activated for E15.
A separate opt-in cached evaluator is prepared for actual two-checkpoint hardware
qualification; its future diagnostics are explicitly native-graded, not miner
proofs. Neither prospective change alters the running epoch's source or contracts.

Verified operational update, 2026-10-05 18:37 UTC: the original E15 trainer
started at 18:22 UTC after a reviewed pre-dispatch physical-role swap. The
previous owned miner H200 is now trainer; the previous trainer is now miner.
The existing independent CPU state reader and evaluator remain separate.
Physical checkpoint-cache ownership was remapped exactly, preserving paths.
The new trainer's actual 309 GB usable RAM and 130 GB disk exceed unchanged
four/eight-stream streaming-worker reserves. E15 remains four-stream, on
immutable science source 6a85c31011b7a1ca23d745e9868d7b01dd0e92e9fe74c997e8222482f76393ca.
Its sole original train job has 240 cheap-eligible UNAUDITED inputs, parent five,
and requests step six. At latest observation it was loading inputs before
optimizer restoration; there is no completed step-six report or adoption yet.
The original runner/child handles are preserved, with no duplicate dispatch.
The local finish-once controller and repaired continuous auditor are active;
eight verifiers continue auditing. The original E14 after-evaluation remains
pending, so no paired held-out gain is claimed. E14's authenticated 18:00 UTC
reward aggregate has 77 nonzero normalized shares, totaling one, with no chain
transactions. A native environment-session reuse optimization is being prepared
for a future epoch only; no active E15 scientific file was changed.

Historical pre-dispatch observation follows; the hold described here was resolved
by the above qualified role swap and original dispatch.

Verified operational update, 2026-10-05 18:09 UTC: E15's collection captured
270 candidate contributions, of which 240 passed cheap eligibility checks.
No original training request has been issued. The current trainer's measured
usable RAM is 172.38 GB versus the fixed 177.07 GB requirement; the reserve is
independent of the 240-versus-161 batch count. ROOT held only the local controller
at its unchanged pre-dispatch train phase, preserving CP76bc and optimizer five.
The queue API now runs separately during this routing handoff; audits and the
original evaluator continue. The original miner H200 passed actual BF16,
source/runtime and resource qualification as an alternate trainer. Its measured
309 GB RAM and 130 GB disk exceed the unchanged four/eight-stream requirements.
The disabled role swap is awaiting ROOT-reviewed ledger remapping and activation;
it has not dispatched training. E15 retains its signed four-stream contract.

The real 18:00 UTC reward snapshot for completed E14 was authenticated,
recomputed and read back byte-for-byte from R2. It contains 77 nonzero normalized
weights totaling one, based on continuing audit estimates; chain transactions
remain false. E15 is correctly excluded because it has not completed. The first
owned E15 batch was committed before the deadline; a later upload timed out and
the original failed miner job remains preserved. No paired held-out gain is
claimed while the original E14 after-evaluation is pending.

Continuous-auditor recovery, 2026-10-05 17:49 UTC: the previous auditor exited
because its completion-file glob read both unsigned local mirrors and signed
envelopes. The repaired operator service authenticates signed closures only,
preserving their original timestamps and counting each once. Thirty-three audit
controls, thirteen parallel-capture controls and twenty-one reward-bridge controls
passed. The new auditor service completed a fresh scheduling tick at
17:52 UTC, enqueuing eight jobs that workers have leased. Science, sampling rules,
existing job envelopes, worker processes and the learner were unchanged.

Verified live update, 2026-10-05 17:48 UTC: E15
`nonpayable-live-reward-math-v1--1791222075-15` is mining on immutable source
6a85c31011b7a1ca23d745e9868d7b01dd0e92e9fe74c997e8222482f76393ca,
checkpoint 76bc599baf173cb4d071ff1959492c0a3c23377143aa2d69b749c17becc34785
and actual committed optimizer parent five. The original ROOT-signed mining job
and its nested manifest match the local opening and lineage record. The signed
window is 17:44:29–17:54:29 UTC, with checkpoint-specific calibration, four-stream
optimizer transfers, and no genesis reset. Eight verifier workers and the
four-thread continuous auditor remain independent. No E15 batch, training
completion, held-out gain or new chain transaction is claimed by this opening.

E14 actually completed one update on 161 unaudited task pairs, with full
independent readback and durable checkpoint/state publication. Its signed
manifest-to-closure time was 64.795 minutes; total elapsed time including
opening recovery was 100.71 minutes. Both missed the one-hour goal. Fresh
CPU/cgroup admission passed four streams and rejected eight without reducing
reserves. The fixed 32-task baseline on CP05de was 20/32 with no infrastructure
failures; the original CP76bc after-evaluation remains in progress, so held-out
convergence is not established. Earlier observations below are historical.

Verified recovery and qualification update, 2026-10-05: original E13 is now
closed after its explicit late recovery. The committed inference checkpoint is
05de656e9c215a139f4329ffc9954e7c83955872929a17c35fd1a9bd9eae0923,
and the persistent optimizer counter is four. Controller round fourteen has no
active epoch. The original opening manifest, failed job, and failure evidence
remain unchanged; no replacement training or chain transaction was initiated
by closure. Actual completion and closure receipts are retained in operator
state, not committed as public artifacts.

All eight distinct H200 qualification jobs completed against source f6b39633
and checkpoint 6a2bb631: fifteen of sixteen honest fast-prefill cases verified
directly; one remained numerically ambiguous. The genuine cached-reference
check accepted all sixteen honest cases and rejected all sixteen freshly
fingerprinted forged controls. These controls do not prove arbitrary-hardware
compatibility or qualify checkpoint 05de656e. A narrow prospective v3 change
adds automatic reference adjudication for numerical ambiguity; unavailable
reference computation remains unknown rather than fraud. Its focused tests
pass, while actual GPU confirmation and final source admission are pending.
The decoupled mechanism is not activated yet. Cleanup remains deferred.

Verified implementation update, 2026-10-05 14:08 UTC: GitHub main contains
reviewed integration d3a5d026, including explicit eligibility-bound continuous
scores, authenticated infrastructure retry handling, and a prospective FP32
Hopper inference profile. The latest 21 continuous-audit, 14 recovery and four
runtime-profile controls pass. These are implementation controls, not a live
mechanism qualification. Recovery replacement job E13-startup-recovery-v1-0da1aeb6
is actually running with original supervisor36171 and child36178; its report is
not yet present. The original failure and optimizer lineage remain preserved.
Actual BF16 H200 controls passed native TOPLOC and three honest selected-token
interval checks, and rejected three freshly fingerprinted forged controls, but
exceeded the current global numerical calibration bounds; no fast-policy
admission was signed. A distinct FP32 calibration is running on the reserved
H200. Four added verifier nodes remain unenrolled. Cleanup remains deferred.

Verified preparation update, 2026-10-05: the combined learner/transport code is
on GitHub main at eddef1f81f409b27830b2a2941460586745558fa; later integration
changes remain under review. Four added H200 runtimes are installed but not
enrolled. The calibration node downloaded checkpoint 6a2bb631 in 88 seconds,
with all 15,242,726,226 bytes checked against the pinned file hashes; numerical
GPU qualification has not yet passed. Dedicated recovery source 156aa5fb
passed 470 CPU controls, full R2 archive/member readback, and seven-role CPU
staging. Fresh trainer readiness found no original processes, no GPU compute
apps, no original output objects, and all ten original compact inputs intact
with persistent optimizer parent step three. These are preparation results,
not a completed recovery or new-policy deployment. Cleanup remains deferred.

Active goal implementation update, 2026-10-05: the decoupled learning and
continuous-audit goal is registered and active. Three parallel agents own
learner/controller, fast audits/scoring, and fleet/miner transport respectively.
Four additional single-H200 machines were rented at a combined $23.02/hour;
qualification and enrollment are pending. Rentals do not establish active audit
capacity. The new contracts are not deployed. See
docs/DECOUPLED_IMPLEMENTATION_PLAN.md. Historical E13 and optimizer lineage
remain preserved; cleanup work remains deferred.

Earlier operator fleet planning note, 2026-10-05: double the verifier fleet from four
qualified single-H200 nodes to eight, adding four more H200 verifier machines
for the continuous-audit architecture. This request is to record the expansion;
no additional rentals, admission or deployment are performed by this note.

Operator epoch architecture direction, 2026-10-05: decouple continuous audits
from the miner/trainer checkpoint loop. Miners submit immutable checkpoint-bound
batches during a collection window; the trainer may consume eligible committed
inputs as they arrive or after a bounded initial window, without waiting for
expensive audits. The operator explicitly removes the requirement that training
inputs or their submitting miners must already have been verified. Unaudited
submissions may enter training after cheap structural/identity/checkpoint/task
eligibility checks; they must remain labelled unaudited, not certified correct.
Confirmed invalid submissions can be excluded from future consumption while
continuous audits independently adjust incentives. After the training step and durable checkpoint publication,
advance the authoritative epoch/checkpoint pointer and have miners switch to the
new weights and stop searching against the previous checkpoint. Freeze exact
old submission identities/cutoff so ongoing historical audits cannot observe
mutable replacements. Verifiers independently sample current and historical
batches and publish authenticated evidence for statistical per-miner scoring.
Hourly reward snapshots need explicit evidence cutoffs and versioned score
estimates; no audit completion should gate checkpoint advancement in this target
design. Cheap eligibility checks and training safety remain necessary. This
direction is not yet implemented; existing live/recovery policies remain exact
and cannot be silently reinterpreted. Cleanup work remains deferred.

Operator design direction, 2026-10-05: move toward incentive-based statistical
assurance rather than requiring every rewarded/training rollout to receive a
full exact audit. Verifiers should continuously sample immutable current and
historical submissions, preferably using qualified fast prefill checks, and
accumulate per-miner evidence. Epoch scores should combine eligible unique batch
count with an estimated valid fraction/confidence adjustment and explicit
penalty hyperparameters. This is not implemented or activated. Numerical
ambiguity and infrastructure errors must not be counted as fraud; ambiguous
fast checks need calibrated reference adjudication. Confidence is not proof of
all unaudited data, must be able to decrease, and needs current-data sampling
and checkpoint/verifier-version accounting to avoid reputation laundering.
Training risk controls and honest false-positive rates remain design work.
Local-data cleanup remains explicitly deferred; this direction does not resume it.

Operator performance note, 2026-10-05: current uncached token-by-token sampling
replay is unacceptable for scaling; the operator described it as a couple of
orders of magnitude too slow. That is a requested performance target/assessment,
not a measured speedup. Latest single-batch claim-to-report time was103–164s.
Investigate and qualify a faster shared miner/verifier runtime, including KV
caching, while preserving exact sampling checks and exploit resistance. Measure
stage timings and genuine end-to-end speed before claiming improvement. This
note does not change the currently approved sampler or authorize a silent swap.

Deferred by operator, 2026-10-05: make every role's local data lifecycle fully
automatic, with R2 as the durable record. Download epoch-pinned weights and
required inputs; upload and confirm durable results; remove obsolete local
rollouts, training data, models and optimizer-state replicas while protecting
current and in-flight data. Existing coverage is incomplete. Record this
requirement only; do not work on lifecycle changes until the operator resumes
that work. Trainer recovery and the core epoch/learning goal remain separate.

Latest verified operational update, 2026-10-05 12:12 UTC: E13 completed six
authenticated verifier queue jobs containing ten accepted pairs and no rejected
pairs. The two audit waves took approximately326 seconds; freeze took45 seconds.
The original trainer child exited1 before model loading with a fresh-source
bootstrap admission error. No training update or checkpoint publication occurred;
the committed persistent optimizer remains at step3. ROOT stopped only the
identified controller retry loop after checking its PID/start ticks, train phase,
zero children and original terminal failure. The controller state bytes, failed
request, audits, checkpoint and optimizer lineage are unchanged. Recovery needs
an approved source fix and explicit original-failure handling, not deleting or
relaunching the failed request. Parallel work covers this startup blocker,
asynchronous mining deadlines and bounded selected-proof storage copies. The
one-hour epoch and sustained learning goal remain active and unproved.

Latest verified completion, 2026-10-05 03:30 UTC: original E10 after-evaluation
completed with21/32 correct versus19/32 before, with exact matching task/seed
identities, source and runtime. The controller is now idle at round11, learned
checkpoint6a2bb631… and committed optimizer step3. A sustained held-out trend
and full-hour epoch remain unproved. The next preparation is capacity-bound to
the FOUR currently qualified verifiers:12 initial audits+4 reserved escalation
checks, increasing to18+6 only after six workers actually qualify. The new
owned-commitment upload budget propagation fix32331b1b passed the actual128MB
ZIP regression without increasing signed limits. V8 remains failed and immutable;
a fresh V9 GPU qualification is being prepared.

Latest verified update, 2026-10-05 03:21 UTC: E10 has completed its original
three full-model persistent updates. Its authority-committed 23-shard FP32 state
is 91,387,491,264 bytes at global step three, and checkpoint 6a2bb631… is durably
published. Original after-evaluation job eval-after-a5969492 remains live under
runner34132/ticks212283728 and child34139/ticks212283739. No successor is open;
the exact learned optimizer parent must be retained at cutover.

Three acceleration tracks now run in parallel: one replacement H200 is executing its original isolated verification control;
the other control terminated with a GPU error and remains unenrolled; the reader
agent is integrating overlap of optimizer and checkpoint publication; and the
source agent is fixing a V8 upload admission bug. The original V8 miner found
a success/failure pair but exited before upload because the owned upload path
used the legacy decoder budget instead of the signed larger artifact budget.
No successful new-transport GPU audit is claimed.
Four verifiers remain admitted. Qualification is not normal queue enrollment.

The old sampled budget256 effectively audited every submitted pair. Authenticated
E10 job costs support preparing 18 initial checks plus six reserved escalation
checks within a 600-second audit window, with zero minimum allocation when the
identity population exceeds capacity. This is not a live policy change or proof
of six-worker throughput. The prospective full-hour phase budget, one training
update, independent evaluation and confirmed-invalid epoch-zero penalty remain
gated on genuine GPU qualification, measured state transport, source admission,
and the safe learned-parent boundary. No hourly completion or learning gain is
claimed. See docs/HOURLY_EPOCHS.md and the private parallel-hourly-acceleration
preparation for the measured basis. Older snapshots below are historical.

2026-10-05 hourly cutover implementation update: reviewed sampled commitments,
post-freeze bounded audit cutoffs, confirmed-invalid-only penalties/exclusions,
stable append-only pair uploads, and compatible reward-reader changes are on
GitHub main as15df44fe. Root reran156 focused regression tests; preparation
agent ran298 combined tests. The actual new-source candidate is sealed e0e48d95,
with1,941 members and149 runtime files; seven original roles plus verifier6
have independent complete CPU source readbacks. This is not live activation.

A separate root-signed CPU-only production-size transport control is actually
running on idle verifier6: original supervisor2337 / child2344, explicit isolated
zero-gradient control, no network-training epoch or public optimizer promotion.
It measures actual four-stream91GB export/full-R2-readback/restore. Original E10
trainer10045 and guarded controller3262639 are unchanged and still running.
The UID131 miner-only signing seed was installed at0600 on the miner host and
matched to its original registered public key; no authority key was exported.
Genuine new-transport GPU qualification and safe learned-parent cutover remain.
The full-hourly target and held-out convergence remain unproved; goal stays active.

Latest independently observed update: 2026-10-05 01:57 UTC. E10 has completed
78 authenticated audit jobs with 176 accepted batch documents and 168 adjusted
points across 75 nonzero proposed weights. Four verifiers are active. Two more
H200s passed genuine honest/adversarial controls but remain stopped and unenrolled.
The original trainer job train-7761fdb3 (supervisor10038 / child10045) is still
running; at 1791165451 its current temporary optimizer export was shard000011.
No completed public optimizer update or learning improvement is claimed yet.
The actual original fixed32 pre-training evaluation completed with19/32 correct.

The controller observation timeout was recovered without creating a second
training job. Guarded existing-epoch controller PID3262639 is actually running,
using the original sealed source763, configuration and E10 requests, with --once.
It must not open another epoch or reset the optimizer lineage.

Main now includes bounded four-way FP32 export/restore and independent root
state readback, signed optimizer transport admission, and independent checkpoint
evaluation. These are prospective features; the original E10 still uses its
signed serial publication code. The sampled-commitment hourly candidate is under
independent review and real H200 qualification preparation. It retains exact
selected-pair sampler/TOPLOC checks, audited-only rewards/training, typed no-credit
budget/infra deferrals and confirmed-invalid-only penalties. No one-hour epoch,
24 updates/day, six live verifiers, new-source activation or convergence is claimed.

Latest verified operational snapshot: 2026-10-05 00:33 UTC. E10's original
controller PID2059490 remains live in the audit phase. Independently
signature-checked queue reports show 53 completed submission jobs and 115
accepted batch documents, with four existing H200 workers still processing.
These are partial audit totals, not finalized unique points or a learning gain.
The owned UID131 genuine batch passed on H200; the same artifact's negative
rollout failed exact sampling replay on retained H100. H100s remain unenrolled.

One additional H200 was rented for the authorized six-verifier expansion at
$5.30/hour. Exact source763, all ten checkpoint files, runtime and native grader
controls passed. Its original bounded honest/adversarial verification process
is live (supervisor1865, child1872); no successful scientific result or worker
enrollment is claimed yet. A fresh provider listing has no second H200 offer.
Four verifiers are active, not five or six. Trainer capacity readback shows
207.19GB available RAM and 1.237TB free disk. The original E10 training gate
still waits for its complete authenticated audits.

Completed-download retention now supports authorized source upgrades; commit
ee3b09f0 is on main. The prospective f775 source is independently byte-reviewed
and published, but is not active. Its reader-compatible boundary package
preserves the SAME controller state, actual committed public optimizer parent
and counter. Continuous next epochs must only be enabled after original E10
completion and durable state/checkpoint publication. No genesis reset, proof
relaxation, training replay duplication or convergence claim is authorized.

2026-10-04 operational continuation: all8 E9 escalation audits complete. Root signed exact receipt inventory for121submissions/186acceptedbatches and3requestedupdates, independently admitted1.25TBtrainer capacity against114,297,322,503requiredbytes. Original signed training job nonpayable-live-reward-math-v1--1791128338-9-train-b4b84b02 now exists, source94ff/141runtimefiles, authenticated-verifier-receipts-v1; controller1154992 phase=train. No completion claim yet. Short prospectiveCDF H200reference independently passed; all3 legacy target original supervisors exited0 but genuine probabilities failed unchangedtolerance (B2002.1558,L40S5.6279,40903.7422maxabs). Noneenrolled. Originaldiagnosticreceipts private understate/root-audits/legacy-full-forward-cdf-qualification-20261004-v1. Separatefp32acc-profile r2 prepared only; freedoldtrainerH20005b27 alternative fourthverifier control draft underway. Corecomputecontractunchanged.

Latest operational update: 2026-10-04 20:35 UTC. Three admitted H200 verifiers are now concurrently processing original E9 escalation jobs (three leased jobs, three distinct workers), after an operational-only controller dispatch patch. Controller PID1088995 retains --once; signed E9 challenge and computational sources unchanged. Patch and guide pushed to main as 27c682e0. Five legacy pods/six GPUs have isolated pinned CPU runtimes; cross-hardware qualification is still required before live admission. Root launched a private, bounded full-forward robust-CDF H200 reference diagnostic (original supervisor52082) using the freed old trainer; no queue/live contract changes. Persistent private-lab optimizer state independently read back all23shards/91,387,491,264bytes,339parameters, then committed descriptor last; this is not a live production checkpoint promotion. Training-amendment helper now binds the actual parallel-controller activation record. E9 training remains held pending final escalation reports.

Existing-machine reuse update: the freed original trainer H200 passed all three genuine original-E9 batch controls. Root independently authenticated the full original request, job, report, accepted batch hashes and actual successful process completion; numerical tolerances are unchanged. It is now enrolled and running as the fourth verifier (actual worker PID 52853), with a cumulative signed workforce supplement. The controller roster-only restart preserved the exact original E9 train request and remote runner; actual new controller PID 1397491. The existing oneshot reward writer loaded the authorization and exited successfully; its timer remains active. Two existing H100s passed the short prospective full-forward robust-CDF honest and adversarial controls; a third H100 diagnostic has launched. These H100 results do not authorize the current E9 prefix-sampling contract or constitute live enrollment. The live roster is now four verifiers while the original E9 training job runs. No additional machines were rented for this reuse work.

# Sampling-enforced live learning goal — October 4, 2026

At 20:18 UTC, sealed receipt source94ff has full independent R2 readback and
its authority-signed descriptor. The controller runs that immutable source with
`--once`, preserving original E9 scientific contracts and queue, and cannot
open E10 automatically. Large H200 0a7aba3d is selected for receipt-v3 training:
its exact 1934 source files, ten CP093 files, 34 contexts and eight native
controls passed; CUDA was unused during admission. It has approximately1.25TB
free. Only its train endpoint and current checkpoint cache map changed. Final
accepted receipts/amendment remain required; no E9 train request exists yet.

The original 200-reserved-problem CP093 baseline is actually terminal exit0.
Root independently authenticated all13 original signed jobs, full reports,
fixed task/seed cohort and final signed aggregate:141/200 correct (70.5%). This
is a baseline, not evidence of convergence or causal training improvement.
Private persistent-v4 optimizer-state full root readback is running separately,
one bounded shard at a time; it does not change live training or checkpoints.


At 19:54 UTC, the additional H200 passed all three known-good original-input
controls and is enrolled as the third verifier. Its actual worker has claimed
an epoch-nine audit job. The controller roster restart preserved the original
scientific contracts, frozen inputs, queue and hard training gate; its new PID
is 842437. A signed epoch-scoped workforce supplement authorizes this worker
for the existing guarded reward writer. Nineteen workforce/writer controls pass.
The epoch-nine queue has 105 completed, two preserved failed and three leased
requests at this observation. This is three active verifiers, not six.

The operator authorized reuse of retired Affine pods instead of more rentals.
Five GPU-idle pods provide six GPUs (two B200, two RTX6000 Ada, one L40S and
one RTX4090), already costing $14.41/hour. Their existing CPU services are
preserved while isolated hardware verification is prepared. These SM100/SM89
GPUs are not admitted by the current immutable SM90 profile. The loaded
8-GPU legacy eval server is not claimed as idle; a legacy RTX3090 has a changed
SSH host key and is not accessed by bypassing trust. A retained idle H200's
runtime installation completed but its CUDA smoke failed with driver error
999; it is not admitted. An H100 honest control also failed exact sampling
replay, so that worker is held out rather than risking false miner penalties.


At 19:08 UTC, the operator requested no trainer re-verification and six
verifier machines, up from two. Four additional dedicated machines have been
rented: one H200 ($5.70/hour) and three H100s ($1.30, $1.30 and $1.80/hour),
adding $10.10/hour. Their pinned source/runtime/checkpoint installation and
known-good original-input controls precede queue enrollment; they are not yet
claimed as active audit workers. The existing two workers continue auditing.

Root restarted the controller with a reviewed controller-only hard gate that
prohibits an epoch-nine training request until the authenticated-receipt
implementation replaces it. Original computational manifests, frozen inputs,
verifier jobs and worker processes remain unchanged. The actual new controller
PID is 535432; its private source/approval/process records are in
`state/root-audits/e9-pending-training-gate-activation-20261004-v2`.
The gate's three isolated controls pass. At 19:08 UTC, the queue had 76 complete,
two preserved failed requests and two leased jobs, and no epoch-nine training
request. At the preceding 73-job observation, 107 batches had been accepted;
mean job wall time was 202.9 seconds. The six-worker roster and receipt-based
training cutover still need actual admission and activation.

At 18:27 UTC, epoch nine has 49 completed verifier reports and 74 accepted,
fully audited batches. Two outcomes are confirmed-invalid by the deployed
contract: one probability mismatch and one exact-sampling replay mismatch.
The original probability rejection was independently reproduced on the idle
evaluator H200, using the exact original source, checkpoint, frozen input and
runtime. Shapes and float32 framing match and values are finite, but
35,681,112 of 36,191,232 elements exceed tolerance; maximum absolute
log-probability difference is 2.999601 versus tolerance 0.00001. The original
diagnostic process exited successfully and root authenticated its report,
statistics and completion. This rejects the submitted computation under the
contract without inferring miner intent or sampling provenance from that
particular failure. The separate sampling rejection still needs diagnosis.

The qualification-only successor checkpoint is being uploaded with exact
private PUT/GET scopes and per-object full readback; independent operator
readback is prepared but waits for the original transfer's actual completion.
No live checkpoint, policy or scoring record changed. The original H200
training process continues exporting optimizer shards. Six reserved-evaluation
shards have completed under the original 200-task run. The operator explicitly
asked to prioritize the running mechanism and hold community work.

At 18:08 UTC, epoch nine had 34 completed verifier jobs, 56 accepted fully
audited batches, eighteen unchecked outcomes and one confirmed-invalid
`InvalidSample: probabilities` outcome. Two original ENOSPC requests remain
preserved as failed, with authenticated replacement results; two workers are
actively auditing. The probability rejection occurs before sampling replay
and does not establish miner intent. A separate original-input diagnostic is
prepared for the idle evaluator H200, without changing scoring or tolerances.

Verifier two is recovered. Independent full R2 readback authenticated the ten
current checkpoint files; bounded retirement removed only a redundant physical
copy and reclaimed 15,361,839,104 allocated bytes. The retained admitted copy,
pending checkpoint and failed-attempt records survive. The restarted worker
uses an explicit retained-checkpoint mapping, and its first three accepted
batches were independently authenticated. Automatic future cache-map handover
and verifier retention integration still need review; see
`docs/VERIFIER_CACHE_LIFECYCLE.md`. Fourteen local cache controls pass.

The isolated persistent-training H200 job has finished three local updates
and exported successor checkpoint `30eefc49...` (ten files,
15,242,726,226 bytes). Its original process is still exporting 23 FP32 optimizer
shards. Complete bucket readback, authority publication, fresh restore,
corruption controls and authenticated continuation remain pending. This is
qualification only: live source e415/v3 and checkpoint 093 remain unchanged.

An independent 200-task evaluation of current checkpoint 093 is running on
the retained H100 under a signed, precommitted reserved cohort. Four shards
have completed; no aggregate result or convergence claim is available yet.
The original process is retained without restart. These checks strengthen the
comparison beyond the small diagnostic, but qualification updates themselves
are not public learning epochs.

The operator resumed work and authorized continuous iteration, new prospective
contracts, GitHub publication, miner-guide updates, Discord communication and
delegated reviews. Priority order is: verified live environment sampling and
rewards; effective, stable training and held-out learning; then cheaper audits,
larger per-UID caps and epoch throughput. Website polish is secondary. The
target is a demonstrably robust system, not an unsupported absolute claim that
no exploit exists. Every known trust assumption and unresolved attack remains
documented. Contract changes must apply prospectively and keep `/llms.txt`
compatible with the actual signed source, sampler, rewards and training rules.

Completion requires repeated genuine public mining epochs, independent exact
sampler/TOPLOC/environment audits, authenticated reward lineage, reproduced
adversarial controls, effective gradient updates and durable checkpoint/state
lineage, and an independent paired held-out comparison showing credible gains.
Changed checkpoint bytes, optimizer step counters, qualification controls or
32-task diagnostics alone are insufficient evidence of convergence. Optimize
or increase the three-batch pilot quota only after those core paths work.

Current handoff: all 134 original epoch-eight audits finalized under the old
contract. Its three final training updates were explicitly retired after the
trainer refused disk admission before any training job was issued. The signed
retirement preserves checkpoint 093 and fifteen cumulative updates, original
scores and reward evidence. A source-version compatibility bug in the writer
was then found: historical jobs were required to carry future module pins.
The fix validates required modules from each authority-approved original source
archive, without executing archive code or relaxing current worker admission.
Seventy-nine targeted backend, queue and lineage/writer checks pass and all
354 original audit lineages authenticate. The guarded cutover completed after
the running reward transaction returned. Epoch nine opened at 15:38:58 UTC as
`nonpayable-live-reward-math-v1--1791128338-9`, using immutable source e415623e,
exact `forced-inverse-cdf-replay-v1`, covered v3 training and the original
checkpoint 093/fifteen-update history. The actual controller and both new-source
verifier workers are running. Owned UID 131 started with a scoped upload grant;
its actual isolated CLI source pin was observed, with no wallet key exported.
R2 confirms a 699,084,961-byte cumulative upload at 16:00:49 UTC. Public HTTPS
discovery and `/llms.txt` independently match the active source and guide.
Audit credit, successful new training, chain inclusion of new-contract rewards
and held-out learning have not yet been established by these launch records.

At 16:49 UTC, epoch nine had frozen and published 126 submissions totaling
82,230,766,806 bytes. Three independent worker jobs had completed successfully,
each reporting one valid fully audited success/failure batch under the exact
forced sampler. This is live audit evidence, not yet finalized epoch scoring,
new-contract chain inclusion, successful training or held-out improvement.
The owned UID 131 submission is still awaiting its audit in the full population.
A separate large-disk H200 has been rented for trainer qualification at
$4.22/hour and retained; actual initial observation shows approximately 1.29 TB
free disk and 207 GB available RAM. No live trainer replacement has occurred.

At 17:17 UTC, nine epoch-nine verifier jobs had completed with fifteen valid,
fully audited batches and no confirmed invalid outcome among those completed
checks. Two original requests failed after verifier two exhausted its disk;
all three attempt logs for each request preserve ENOSPC evidence. The idle
worker was quarantined and both original requests were replaced under their
unchanged scientific contract with separate authenticated recovery records.
Both replacement jobs completed on verifier one. Original failed records remain;
infrastructure errors impose no miner penalty. Verification of the remaining
population is ongoing. Scores, new training and new-contract chain rewards are
not yet finalized.

The prospective persistent FP32 master/moment policy is committed at 51093ce9;
forty persistent/security controls and 114 backend/sampler regressions pass.
Its separate source fee16055 is signed and published for qualification only,
not admitted into any live epoch. Actual full-model H200 training, durable state
export/readback and authenticated continuation still need qualification. The
large-disk node is receiving the exact approved checkpoint/runtime; no optimizer
or inference-state reset has been applied to the live run. This is not evidence
of held-out convergence.

The polished two-chart affine.io frontend is deployed and passed actual public
checks at desktop, mobile and narrow-mobile widths. Chart records and headlines
match the public JSON, assets and guide match checkout, and empty/offline/cohort
controls pass. Arbos.life was not changed. A prospective bounded upload broker
also has twelve passing local controls and actual tiny-R2 size/conditional/expiry
checks; it remains unintegrated and does not alter current raw-PUT grants.

The operator removed the earlier paused tracker record. The replacement live
learning goal was created successfully and is active. The new priority order
and acceptance criteria above govern continued work. No incomplete goal was
falsely marked complete to bypass the earlier tracker restriction.

Ten additional adversarial controls pass: arbitrary second-turn tokens with
fresh genuine evidence, truncation, post-EOS extension, reseeding and contextual
substitution fail exact replay; forged/stale/unchecked reward evidence is
rejected. See `docs/SAMPLING_ADVERSARIAL_REVIEW.md` for explicit trust limits.
The training review reproduced BF16 AdamW update rounding and task-concentration
risks. Dedicated persistent FP32/task-normalized modules are prospective and
not selected by the current signed v3 contract. Their integration, H200/R2
qualification and held-out gains remain required; a proposal is not deployment.

# Historical live reward launch authorized — October 3, 2026

October 4 operator correction: cleanup must be part of normal worker and epoch
completion. R2 retains checkpoints, rollouts and audit history; machines retain
only current weights and data still needed by active work. Automatic retirement
after durable publication takes priority over additional one-off cleanup tools.
This is the required target lifecycle, not a claim that it is already deployed.

October 4 trainer lookup recovery: during the original epoch-eight freeze,
root authenticated the completed epoch-seven training request/report and R2
publication. The ten current checkpoint files were hashed on the trainer and
linked into the original router's missing default input-cache directory.
The original runner and child were absent and the GPU was idle. This added no
physical model-data bytes and changed no controller PID, configuration, signed
manifest, job, source or cache-map entry. The conservative capacity reserve
remains unchanged; accepted training bytes are unknown until audits complete.

Main also contains a prospective covered-policy capacity correction, with
52 relevant controls passing: reserve the final checkpoint plus a temporary
export, all selected ZIPs, one raw workspace, any missing input and the safety
margin. It does not discard accepted pairs. This is newer than source 3bacecbf
and requires separate source admission before deployment. The original epoch
and the armed immutable handoff helpers remain unchanged.

October 4 eligibility update: the original writer's repeated ValueError was
independently reproduced with live chain registrations. Three positive-point
identities in the pending hour ending 06:00 UTC had deregistered, so the previous
rule refused that entire hour. The signed operator cutover now opts into explicit
`exclude-ineligible-v1` eligibility from that pending hour. Original earned scores,
reward ledger, nonce and cursor were preserved during installation; only the
writer receipt path changed. The timer is restored. Its actual proposal contains
86 positive recipients and three explicit exclusions, totaling 210,000,000 units.
The original writer reported successful submission and exited; the next scheduled
invocation advanced to the following hour. Independent chain readback at block
9208448 found exactly the 86 intended positive UIDs, identical normalized shares
and current ownership for every recipient. Thirty-eight reward/writer checks pass.

An original epoch-eight boundary watcher is now running with a six-hour
observation budget and the unchanged fifteen-minute hold budget. Eight real
process lease controls pass. It can hold only the completed original epoch and
resumes that same controller on expiry; it cannot cancel active GPU work or
extend an old lease. Future covered-policy preparation must inherit the current
signed eligibility cutover and unit pointer, rather than the superseded original
writer descriptor. Source activation remains pending; epoch eight is unchanged.

October 4, 08:28 UTC observation: epoch seven is complete with fifteen cumulative
training updates. Its controller diagnostic remained 20/32 before and after;
this is not evidence of an independent held-out gain. Epoch eight opened at
08:27:39 UTC from published checkpoint 093a61c3 under the original source and
three-batch per-UID cap. Authenticate current discovery and the signed manifest
for its actual upload window.

All five actual-successor CPU hydrations and native admissions completed, with
original successful waits and process absence checked. The failed initial native
launcher and one failed hydration remain recorded; fresh scoped attempts passed.
Completed training retention archived and retired 85,570,137,876 local bytes,
preserving final checkpoints and original evidence. The covered-policy handoff
did not activate: the original writer did not quiesce within the first bounded
wait, and the next attempt reached an expired maintenance window. Its guard
resumed the original controller without cancelling jobs or extending the lease.
Both attempts preserved the existing compute services, reward history and cursor.
The prepared full-coverage upgrade remains pending a future completed boundary.
The three-batch setting is a conservative pilot quota, not measured capacity.

The observations below preserve the earlier preparation history; use the current
signed manifest rather than historical prose to determine mining availability.

October 4 source preparation update: qualified source 3bacecbf (public code
9722bbbc) is now published in R2. Root downloaded the complete 6,637,530-byte
archive and signed descriptor and checked their exact hashes. Publication did
not alter the active epoch, live controller or chain-writer approval.

This candidate includes covered-pair training, bounded concurrent freezing,
checkpoint-read recovery and the native math JSON argument transport fix. All
five roles passed CPU admission on checkpoint 660 with full source/model hashes,
34 contexts and eight native controls. A separate H100 CPU control passed 16
normal/null-text grader outcomes. The complete H200 training/proof control passed
independent review: five pairs, three updates, all 339 tensors receiving gradients,
new checkpoint reload and a changed-proof rejection. Peak allocation was
78,636,225,536 bytes. These controls are not public mining epochs or learning gains.

The original 200-task baseline failed after 80 verified tasks when a model reply
contained a null character rejected by the grader's argv transport. Original
failed runner/child terminal evidence and those 80 diagnostic records remain.
A signed transport-only amendment preserves all 200 problems, seeds, checkpoint
660, harness and statistical test; the entire baseline is running again under
the repaired source. All thirteen original shards and all 200 rows completed.
Independent review authenticated the original requests, source, runtime, model
bytes, task identities, seeds, deadlines and actual process completions. The
baseline scored 131/200 (65.5%). No post-training comparison or improvement is
claimed; the predetermined comparison remains after three nonempty completed
public covered-policy epochs. See docs/data/math200-baseline-20261004.json.

The original epoch-seven controller and two verifiers remain live. All 90
submissions are frozen and all 90 submission audits completed. Independent queue
review checked 220 completed historical jobs and preserved all four historical
HTTP403 failures linked to independently verified successful replacement jobs.
Two unused historical model replicas were authenticated, fully read back from
R2 and retired locally, freeing 30,485,486,873 bytes. The original epoch-seven
training job then finished successfully at 07:18 UTC: three full-model updates,
all 339 tensors receiving gradients. Its runner completed with exit zero and both
original process identities were independently observed absent.

The older pinned controller repeated new-job disk admission after the completed
job consumed that reserve, blocking result collection. Explicit scoped recovery
authenticated the exact original signed request, report, scientific source,
runtime and all actual successor bytes; it reused the same output without new
training. All ten successor R2 objects (15,242,726,234 bytes) passed full hash
readback before immutable descriptor/metrics publication at 07:40 UTC. Successor
093a61c368dc9aeee4551d87365ad5504cc7b13eb0a9bdcc999a58964e8ee570 is published.
The original upload runner completed successfully and its original PIDs are absent.

The original controller advanced to post-training evaluation. The actual fresh
successor-preparation supervisor launched five CPU-only hydrations and completed
successfully; original child completions remain to be inspected. The controller
still records twelve completed updates until evaluation/epoch finalization; the
original training result adds three. The covered-policy source is not active.
Its five-role actual-successor native admission and original unexpired completed
boundary remain required before activation. Eight original-training recovery
controls pass, alongside the 37 retention controls. Completed-job housekeeping is
archiving intermediates; current/pending checkpoints and all original evidence
remain protected. No held-out improvement or open mining window is claimed.

The following older preparation notes are retained as historical evidence; the
3bace candidate above supersedes the earlier future-source candidates.

Epoch-seven infrastructure recovery succeeded. Root authenticated all four new
worker reports against their original signed requests, identical frozen input
hashes, model descriptors, source/runtime pins and original job deadlines. Twelve
batches were accepted. The four failed original jobs and their expiries remain
unchanged; no expired lease was extended and no infrastructure penalty was
applied. Ordinary epoch-seven audits are now advancing on both original verifiers.

Candidate source b3493bd0 (public code a05dc9a8) is installed in fresh namespaces
on all five roles, with independently checked 1,886-file inventories. All five
read-only CPU preparations completed successfully on checkpoint 660, each with
34 tokenizer contexts and eight native controls; original process waits and
absence were checked. This is preparation for that checkpoint, not admission of
the future epoch-seven successor or activation of the covered policy.

A new 200-task independent benchmark was signed before the covered-policy
handoff. Its tasks have no index or exact-problem overlap with mining, fixed32,
or the earlier math128 cohort. A separate retained H100 is running the original
baseline job on checkpoint 660 (twelve updates). The comparison is predetermined
as the checkpoint after the first three nonempty completed covered-policy public
epochs after precommit, without selecting it by benchmark score. Original runner
and child were observed live. No result or held-out gain is claimed yet. See
docs/INDEPENDENT_COVERED_MATH_BENCHMARK.md.

The complete signed covered-training worker now passed its isolated H100 control
on source e6f7ba6d: it downloaded the frozen R2 artifacts, fully audited five
curated pairs, accumulated every pair across three full-model updates, and
verified a fresh successor proof with independent reload and mutation rejection.
Root separately checked all 1,885 source files, every input/successor weight file,
remote artifact hashes and the recorded gradient/reference arithmetic. Original
process wait succeeded and the GPU was independently observed idle. This is
not a public mining epoch or evidence of held-out improvement. Production source
admission and the future policy handoff remain incomplete.

Epoch seven has frozen all 90 final submissions. Four verification jobs exhausted
their bounded retries on HTTP 403 downloading the approved checkpoint: model
read capabilities expired 90 minutes after opening, before the slow freeze
finished. Their artifact capabilities and original frozen contents remain intact;
this is an infrastructure error, not a miner-fraud finding. Explicit recovery
independently checked both verifier checkpoint caches and all twelve terminal
failure logs, then issued four separate replacement jobs. Both verifier nodes
claimed new attempts; all four subsequently completed and passed root checks. Original
signed requests, expiries and failed rows are preserved. Future epoch openings
now give immutable model read capabilities seven
days independently of the unchanged upload deadline. Three actual signed-opening
controls, fourteen reward-bridge and eighteen remote-backend controls pass.

Prospective covered training is now integrated into epoch opening, signed worker
admission, original-request recovery and successor publication. The v2 default
remains unchanged. Covered jobs bind the original post-freeze seed and receipt
population, refuse changed contexts before artifact reads, collapse exact audited
pair clones and check returned context before publishing a successor. Seventeen
covered controls, eight original recovery controls, three real opening controls,
and existing backend/routing/reward controls pass. The complete signed GPU worker
path now passed as described above; no running source or policy has changed.

The earlier full-coverage training candidate passed its isolated original-process H100
control. Five curated native success/failure pairs contributed across three
updates, all 339 parameter tensors received gradients, and the fresh successor
passed model reload/full proof replay plus a proof-mutation rejection. Root
independently read every input/successor checkpoint byte and all source files,
hashed/decoded all five original artifacts and reconstructed each fixed
reference from their verified probabilities. The actual original successful
wait, process absence and idle GPU were checked. Ten CPU controls pass. Earlier
admission/probe failures have terminal receipts and remain preserved. This is
not a public mining epoch or evidence of improved held-out performance. See
docs/COVERED_EPOCH_TRAINING.md; production deployment remains unfinished.
Evidence: future-source-af37a105-v1/covered-training-control-h100-v4.

Epoch seven still uses its original source and controller. Snapshotting/publication
has completed and verification resumed after the checkpoint-download recovery
described above. No upload window was extended and no active GPU job was restarted.

Epoch six is complete with twelve cumulative updates. Root authenticated both
original 32-task evaluation reports: 21 correct before training and 20 after.
This decline and the independent 128-task no-gain result remain visible; steady
learning is unproven. Its expiring boundary hold released the original controller
at the original deadline, without restarting jobs. Epoch seven opened at
01:50:17 UTC on October 4 from successor 66009823 under the unchanged source 548.
Its original upload deadline is 02:20:17 UTC. A new exact-epoch expiring guard
is waiting for epoch seven's completed boundary; it cannot cancel active jobs.

Recovery source 8b passed an actual isolated H100 generated rollout, independent
model reload/native replay and five tamper rejections. Root checked the signed
control plan, all 1,874 source files, original successful child wait, exact
receipt binding, actual process absence and post-control GPU quiescence.
Evidence: future-source-af37a105-v1/isolated-h100-gpu-control-v2. This does not
prove learning or qualify all H200 configurations.

Read-only CPU preparation now proceeds without a controller hold and makes no
global-idle claim. All five roles completed 34 tokenizer contexts and eight
original native controls on checkpoint 660; actual successful original waits
and absent process identities were checked. The first four original helper
versions are preserved, and verifier two used the hardened pre-import source
check. Public tool docs/READONLY_SOURCE_ADMISSION.md describes the separate
preparation and deployment gates; six controls pass. These receipts do not
admit any future successor's weights or authorize live deployment by themselves.

Verifier two was reachable from verifier one and continued authenticated polls
to the coordinator while direct SSH from this host timed out. A narrowly scoped
host-and-port SSH relay is installed with strict original host-key checks and
no agent/key forwarding; the other verifier's effective route is unchanged.
The same original hydration was reached and its successful result recovered.
One SFTP evidence-copy observation timed out; it was not treated as a failed
scientific job. Original reports/helpers and partial transfer evidence remain.
Evidence: future-source-af37a105-v1/verifier2-scoped-ssh-route-v1 and the two
readonly-admission directories. No pod, worker, GPU job or signed manifest
was restarted for this access recovery.

The old in-memory trainer router expects a default cache path for 660 that
differs from the completed export. Root authenticated the signed descriptor,
original job/report and current manifest, then created a no-copy hard-link
alias at that exact default cache path. All ten source/destination byte hashes,
shared inodes and unchanged modes were checked; original export and evidence
remain intact. No GPU job was launched and no model bytes were copied. This
lets the running old-source epoch reach its normal input-capacity check without
a missing-directory failure. Evidence: original-successor-cache-alias-v1.
The new source is still prospective; completed-boundary activation remains.

After the scoped SSH repair, root observed cache-retention watch v2's original
actual child-wait exit one. Its last cycle had failed only in verifier-two's
presence observation, before any retirement command or plan was created. A
fresh v3 watcher was launched with the same reviewed bounded scopes and source.
Its original PID/start ticks were checked live, and its first cycle completed:
15,242,726,234 bytes reclaimed from verifier two's obsolete 7f model cache after
fresh authenticated full R2 readback. Current/pending checkpoints, original
jobs/reports/exports and archives remain intact. Use checkpoint-cache-retention-
watch-v3 and automatic-checkpoint-cache-retention-v3 for the actual live handles.

Public main c510c076 and the exact HTTPS /llms.txt bytes were independently
verified. Arbos Discord update 1556129594505961512 has actual POST and independent
GET receipts. Both verifiers were freshly observed making authenticated polls,
and the reward timer remains active/enabled. The goal is active; source upgrade
activation and independently demonstrated steady learning remain unfinished.

The exact public af37a105 snapshot plus the original pinned MATH asset is now
sealed as source archive 8b46ca8d11f2670cfd5af3711a5c781653f7587eec962ebfaea0611f680fa78d.
All five roles completed fresh CPU-only installation and independent full
readback of all 1,874 files. This candidate includes the newly tested training
recovery/streaming-publication fixes as well as the earlier parallel hashing and
transport changes. Original numerical execution modules are byte-identical;
model computation outside the hashing inventory is AST-identical. Runtime changes
are model.py, paired_evaluation.py, remote_backend.py, role_router.py and storage.py.
It supersedes the a7 candidate for future handoff, without erasing its evidence.
No active workspace, signed manifest or writer anchor changed and no new-source
GPU job ran. Checkpoint/native admission and completed-boundary deployment remain.
Evidence: distributed-preparation/future-source-af37a105-v1/source-install-v1.

Epoch-six recovery is now complete. The original three-update output 66009823
was uploaded through its checked original publication job; all ten R2 objects,
15,242,726,234 bytes, passed independent full-byte readback before the immutable
descriptor and recovered metrics were published. The original controller
advanced naturally to after-training evaluation. Its original evaluator runner
20662 and child 20669 were checked live with matching start ticks. Completed
epoch accounting remains nine cumulative updates until after-evaluation finishes;
the pending successor records twelve. No training was repeated. Main 1dbcaa1d
and full HTTPS /llms.txt bytes were independently checked; Discord update
1556113701810086071 has actual POST and independent GET receipts. The new reward
writer's hour ending 01:00 reports submitted at block 9206105; this is a submission
record, not an independent latest reveal/recipient-balance confirmation. All
four actual legacy writer units were freshly confirmed disabled and inactive.

The recovered trainer verified 175 available pairs but its fixed three-update
optimizer only uses three of them. Avoid interpreting `input_pairs` as the number
of pairs contributing gradients. Together with the complete 128-task no-gain
result, this motivates a larger, better distributed training sample and lower
redundant verification/reference cost, subject to a future signed contract/source.
The in-memory old role router may also need a completed-boundary restart to read
the recovered successor's trainer cache mapping; its configured default cache
path differs from the actual final export. Do not cancel the after-evaluation or
reuse the previously staged a7 source as though it includes the 1dbc recovery fix.
Continue with exact new-source admission and a controlled completed-boundary
handoff. The full goal is active and steady independent improvement is unproven.

The first separate 128-task paired comparison finished on October 4. Root checked
all eight original signed jobs and bound reports, full matched indices/seeds/task
hashes and binary verified native outcomes, the signed cohort and final result,
and the original successful supervisor wait. Baseline solved 88/128; the learned
nine-update checkpoint solved 89/128. Six gains/five losses give exact paired
two-sided p=1.0. This does not establish improvement. Reserved identities remain
private; aggregate evidence is published in docs/data/math128-20261004.json and
docs/INDEPENDENT_MATH_BENCHMARK.md. The full goal remains active.

Epoch six's original trainer completed three updates, but its coordinator retry
hit the disk reserve before fetching the completed report. Root authenticated
that original report and actual successful exit/process absence, then protected
successor 66009823 in pending state without changing the active train phase or
nine cumulative completed steps. An upload-only recovery is publishing the
original output and will independently read every R2 byte before restoring its
metrics; training was not repeated. Its original upload runner/child are live
under checked start ticks. Evidence lives under completed-epoch6-training-original-
recovery-v1 and completed-epoch6-checkpoint-publication-recovery-v1.

Main now checks exact original signed training requests before reapplying a new-
job disk reserve. Existing running/completed jobs reuse their original handles;
changed or failed/missing originals refuse. Existing-checkpoint streaming uploads
reserve metadata rather than another model copy. Seven new controls, eighteen
remote-backend controls, nine routing controls and three download-capacity controls
pass. The obsolete-export guard additionally protects the current epoch's bound
completed training successor before coordinator status advances; three export
and eight existing archive/retirement controls pass. The original failed final-
export housekeeper's actual exit one is preserved, and its corrected replacement
is deployed as obsolete-export-retention-watch-v2. These public runtime fixes
still require future source admission; the signed live source is unchanged.

An expiring completed-epoch hold is also tested and deployed as a waiting guard
for epoch six. Seven real-process controls pass. It only stops the original
controller after that epoch completes and releases its own hold within fifteen
minutes or on interruption; active work and next epochs are never cancelled.
The lease is not source/checkpoint/native/GPU admission. Its original process is
recorded under boundary-lease-watch-v1; no completed-boundary activation is claimed.

Scoped model-cache housekeeping is now deployed as a separate actual-wait
worker. Its first original completed cycle reclaimed 15,242,726,234 bytes from
verifier two's obsolete f9 cache after authenticating the public descriptor and
reading every archive object in full. Current 7f weights, R2 archives and original
job/report evidence remain intact. A reviewed correction selects dispatched jobs
by their actual role field, including evaluation labels such as before/after.
The original housekeeping worker was checked sleeping between cycles with no
children, terminated for that specific upgrade, and its actual child-wait exit
was recorded before the corrected worker was launched. No GPU job was restarted.
Six supervisor controls and 28 existing retention controls pass, including real
isolated deletion, corruption refusal, busy-GPU deferral and references arriving
during archive readback. See docs/CHECKPOINT_CACHE_RETENTION.md and
continuous-upgrade-f590-new9-v1/automatic-checkpoint-cache-retention-v1 plus
checkpoint-cache-retention-watch-v2. Model-cache retention is separate from
intermediate/final training-export housekeeping; neither changes scoring.
The corrected worker's first actual cycle subsequently reclaimed another
15,242,726,234 bytes from verifier one's obsolete 94 cache, with full authenticated
archive readback and checked original dispatch history. Total reclaimed by these
two completed cache operations is 30,485,452,468 bytes. The corrected original
worker PID/start ticks and reviewed source hashes were checked live.

Epoch six completed all 78 original audit jobs and advanced to its before-training
evaluation phase under the original controller. Cumulative updates remain nine;
new epoch-six training and scores are not yet established. The independent
H100 benchmark completed all four original baseline shards and is running learned
shard zero with its original runner/child start ticks confirmed. Four of eight
jobs are complete. A paired improvement conclusion still requires complete
learned coverage and authenticated matched-task comparison. The goal remains
active; steady public learning and independently demonstrated gains are unproven.
The original epoch-six before-training report then completed successfully and
the original trainer launched. Its runner PID 24395 and child PID 24401 were
checked alive with matching original start ticks at 00:18 UTC; cumulative updates
remain nine until that original training report completes. A new Discord reply
1556099145985560728 answers the miner's stuck-window question, explains the current
training/next-window flow and points to discovery, /llms.txt and main. Its actual
POST and independent GET readback are retained privately. Main 84d2e2c6 and the
matching full HTTPS guide bytes were independently verified before this followup.

The combined prospective transport/hashing source is now sealed from exact
public commit 25230949 plus the original pinned MATH asset as archive a7d557dc….
All five production-role machines completed new-directory CPU installation and
independent full readback of all 1,865 files. Its 129-module runtime inventory
changes only model.py (complete bounded parallel hashes), storage.py (previously
qualified streaming/conditional freeze) and the new statistics-only paired
reducer. AST comparison confirms model computation outside the hashing inventory
is unchanged; the storage module exactly matches the already-tested candidate.
This preparation supersedes the earlier 2240 candidate for future admission;
original candidate evidence remains intact. No live source, manifest, writer
anchor or scientific job was changed. Checkpoint/native/GPU admission and a
completed-epoch boundary handoff still remain. Evidence:
distributed-preparation/future-source-25230949-v1/source-install-v1.

The independent benchmark's first original baseline shard completed with all
32 native/model-verified task outcomes. Its second original baseline shard is
confirmed running. One of eight jobs is complete; the 128-task paired conclusion
must wait for complete baseline and learned coverage. Epoch six's current audit
queue separately reached 62 completed jobs and two leased at 23:37 UTC, while the
original controller remained live with nine cumulative updates. Source and
retention changes do not establish completed new training or a quality gain.

A prospective full-checkpoint hashing improvement now uses at most four bounded
readers without skipping any bytes or trusting metadata. CPU-only real checks of
the same 15,242,788,091-byte baseline on the idle extra machine took 55.74/60.60
seconds serially and 13.36/14.70 seconds with four readers, with all original
hashes matching in every run. A separate execution of the exact new public
functions matched the full original file map in 12.41 seconds. Six new integrity
controls, 21 checkpoint controls in total and two runtime-factory checks pass.
This is not a whole-verifier throughput claim. Live role and independent
benchmark source pins remain unchanged; a future source admission is required.
See docs/CHECKPOINT_HASHING.md and independent-math128-precommit-v1/
cpu-hash-throughput-v1 plus actual-parallel-checkpoint-reader-v1.

At 23:26 UTC the H100's fresh admission completed with actual child-wait exit
zero: both full checkpoint file maps hashed exactly, original native positive/
negative controls passed, a 64-token honest rollout verified after an independent
model reload, and token, proof, full-logprob, native-outcome and pinned-weight-hash
mutations were rejected. Source inventory matched before and after. The parent
then observed the exact control process absent and no GPU compute process before
launching baseline shard zero. Its original remote runner and child are confirmed
live under matching start ticks. This starts the planned eight-job, matched
128-task comparison; no completed shard or improvement result is claimed yet.
The preceding v4 admission reached its final allocator-zero assertion and exited
one. The new control records 33,554,432 residual allocator bytes before process
exit, and requires actual successful exit plus observed GPU quiescence afterward.
No proof, probability or native grading tolerance changed. Both failed attempts
and original handles are preserved; the new attempt uses the unchanged signed
cohort and exact baseline/learned weights.
Evidence: independent-math128-precommit-v1/benchmark-run-v5-h100 and the separate
actual-wait benchmark-supervisor-v2. Main d5087d95 and the actual HTTPS guide
SHAd5f2e008 were checked independently before this status update.

At 23:14 UTC epoch six had 47 completed audit jobs and two leased under the
original live controller. Its scores are not finalized. Read-only writer checks
confirmed the exact waiting cause: this old-hour active epoch lacks both original
and signed scores. Legacy writers remain disabled and the suppression bytes match.
The reward writer now distinguishes that first-check pending condition from an
integrity failure: its actual 23:13 invocation exited zero with
waiting_for_epoch_finalization. It does not advance the cursor, export an hour,
construct the chain adapter or submit a transaction for that wait. Partial score
artifacts and other evidence errors still refuse. Thirty-one live-reward controls
pass, including no chain/export/handoff mutation during the wait. This is not a
new payout or completed current-epoch training claim.

At 23:04 UTC the original controller and all three storage housekeeping workers
were independently confirmed alive under exact start ticks. Epoch six had 42
completed audit jobs and two leased; cumulative training was still nine updates.
Both approved verifier identities and source pins were freshly checked live.
These are completed checks, not final current-epoch scores or training results.

Independent benchmark admission fully hydrated both precommitted checkpoints
and passed CPU tokenizer/original grader controls on the extra H200, but failed
when retaining its CUDA device context. Both the approved mirrored Torch and the
provider's default Torch fail a one-element CUDA allocation there. No benchmark
shard ran. The original actual-wait exit and diagnostics remain preserved; no
host GPU reset, driver change or production-role restart was made.
A different single-H200 request was rejected because that host requires all eight
GPUs; independent inventory confirms it created no pod. A separate single H100
was then rented at $1.30/hour and registered for manual retention. Both its default
and approved copied Torch runtime actually allocate on SM90 successfully. The
approved 1,852-file source installation and independent full readback completed.
Its first model-cache transfer failed solely because the destination parent was
absent; actual child-wait failure and destination absence were checked before
creating that parent and issuing a separate exact-cache copy. Copy completion,
full checkpoint/control admission and benchmark shards are still pending.
The original 128-task cohort, checkpoints, seeds and numerical tolerances remain
unchanged. The unusable extra H200 remains retained at $3.40/hour. Neither extra
machine is used for live role computation or weight writing.

Automatic obsolete-final-export housekeeping is now running separately from
intermediate/ZIP retention. Four actual cycles completed as no-ops: current
weights, pending successors and unfinished signed audit jobs are protected.
It authenticates the original training job/report/source, reads every already
public archive object in full, and uses the existing remote process/file/idle-GPU
retirement guard before removing at most one obsolete final replica per cycle.
Model caches and original evidence are preserved. Thirty-six training/retention
controls pass, including real isolated final-export retirement and corrupted
archive refusal. No new live deletion by this companion is claimed.
Main f424c5f3 and actual HTTPS guide SHA5712b660 were independently read back
before this additional retention/status publication.

At 22:36 UTC the original epoch-six controller and both retention supervisors
were independently confirmed alive under their exact start ticks. Twenty-one
current verifier jobs were complete and two leased. Three observed retry failures
were original R2 read timeouts; earlier affected jobs completed through the
existing lease retry path. These infrastructure errors are not evidence of fraud.

The independent evaluator's mirrored runtime reports torch 2.14.0,
transformers 5.14.1, TOPLOC 0.1.6 and verifiers 0.3.1. CPU source installation
and independent readback matched all 1,852 files of approved archive 548effe0….
The signed 128-task precommit is unchanged. A supervised admission attempt is
now actually hydrating and hashing baseline 2173 and learned 7f objects on the
separate H200 before original-grader/tokenizer and honest/tampered GPU controls.
Its original root PID/start ticks were freshly checked alive. Benchmark shards
have not yet been launched and no quality result is claimed.
Two earlier admission attempts exited before GPU work: the first expected a
baseline authority-specific R2 descriptor that does not exist; the authenticated
original zero-update job/report is now retained as its trust anchor. The second
imported source-dependent modules before installing the fresh-source loader.
Original failures and actual remote absence/idle observations remain preserved
under independent-math128-precommit-v1. Neither failure changed the live fleet.

The public paired-evaluation reducer and six meaningful controls now check exact
cohort coverage, matched seeds/task hashes and binary verified native outcomes,
then compute paired gains/losses, accuracy intervals and an exact two-sided
McNemar probability. Missing tasks and grader errors stop the comparison rather
than altering its denominator. The reducer itself authenticates no execution;
the operator must first check original signed jobs and admitted runtime evidence.
See docs/INDEPENDENT_MATH_BENCHMARK.md. Main and the actual HTTPS guide were
independently read back at bdb14c12… with matching guide bytes SHA228c4312… before
this additional report-tool/guide publication.

Epoch six froze 78 in-window uploads (37,717,616,503 bytes). Both approved
verifier identities subsequently claimed distinct original jobs; at 22:01 UTC
one current audit job had completed and two were leased. The owned capability-only
miner also has an actual exit-zero child-wait receipt; it was not restarted after
the deadline. Final scores, new training and a successor are not yet established.
Another 15,242,726,234 bytes were recovered from the trainer by retiring only the
obsolete completed f9 final export, after original job/source/runner checks and
fresh full public checkpoint archive hashing. Current 7f weights and job/report
evidence remain intact. The trainer measured 107,958,386,688 bytes free afterward;
the higher upload population still requires prospective full-download admission.

The next transport source, exact eligible main commit 2240f1d2… plus the original
pinned task asset, is sealed as archive 32c73fc5…. All five machines completed
fresh CPU-only source installation and independent 1,858-file readback in new
directories. The first verifier-2 SSH attempt timed out before installation;
an authoritative probe found no destination or installer, then its distinct
retry completed. Original failure and four original successful stages remain.
Only subnet/storage.py changed in the 128-module runtime inventory. This is source
staging, not activation or checkpoint/native/GPU admission for the next boundary.

A 128-task comparison cohort is signed and precommitted, excluding both mining
tasks and the existing 32-task diagnostic. It pins the original zero-update 2173
checkpoint and nine-update 7f checkpoint, matched seeds/harness and four bounded
32-task shards each. No benchmark jobs have started. One additional H200 was
actually rented for it at $3.40/hour and registered for indefinite manual retention
before rent, with provider UUID attached afterward. The actual GPU query reports
one H200 and about 4.62 TB free disk. Its default packages differ from the approved
runtime, so dependency runtime copying/admission is underway; it is not yet a
qualified evaluator. The larger benchmark and sustained improvement remain
unproven. See independent-math128-precommit-v1 and the actual rental/runtime-copy
process and terminal records; never duplicate a request on observation timeout.

The prospective freeze path now streams each atomic submission GET in 1 MiB
chunks and conditionally copies its exact ETag within R2, with bounded concurrent
snapshots. It preserves successful siblings after another copy fails, retaining
original deadline/receipt semantics. Twenty transport controls pass. A real
private R2 qualification completed four concurrent 8 MiB freezes in 1.69 seconds,
fully read back all four and rejected an actual post-hash overwrite. This does
not prove large-submission throughput and is not activated in the current epoch.
At 21:35 UTC the original active controller was still advancing through freeze
(50 snapshotted uploads, 117 missing/policy observations, no new audit jobs yet).
See `docs/TRANSPORT_RECOVERY.md` and `stream-snapshot-qualification-*` evidence.
The community upgrade/mining-guide message was posted and GET-read back as
Discord message 1556055774931845290; main and the live HTTPS guide had already
been independently checked at 8a1d4643… and exact guide SHA64ea3aa4….

The completed-trainer archive/retention supervisor is now deployed under an
actual-wait parent, with the child independently observed alive under its original
start ticks. Its first real cycle authenticated the live source approvals and
completed job evidence, probed the trainer and completed as a no-op: the preceding
bounded cleanup had already removed those replicas. It runs every 300 seconds,
defers while the trainer GPU is occupied, and handles at most one completed job
and two intermediate exports per cycle. Six operator controls plus eight remote
retirement controls pass, including real isolated Python/HTTP archival/deletion
and corrupted archive rejection that preserves all local files. This is not
evidence that a new live training archive has already been retired automatically.
Final learned exports and model caches remain retained; bounded final/model cache
history and stable held-out improvement are still unfinished. See
`docs/TRAINING_RETENTION.md`, `trainer-retention-watch-v1/process.private.json`
and `automatic-completed-trainer-retention-v1/` in the current upgrade directory.

At 21:14 UTC both upgraded verifier workers were independently observed alive
with their original start ticks, exact admitted source and approved public
identities. The actual coordinator database records recent authenticated requests
from both. An earlier startup attempted the helper's legacy seed namespace and
was rejected by coordinator authentication; that identity did not claim a job.
The operator helper now accepts an explicit remote seed path and validates its
derived public identity before startup. Eight controls pass, including wrong-key,
public-file and symlink rejection. The current epoch has crossed its original
deadline; the controller and capability-only owned miner were still alive under
their original ticks. No current audit jobs had been enqueued at that observation,
so this proves authentication recovery, not completed new-epoch verification or
training. See `verified-current-roles-*.private.json` in the upgrade directory.

The storage/transport upgrade is now active at the original completed epoch
boundary. All five retained H200 roles completed actual exit-zero checkpoint
hydration, exact-source admission and CPU tokenizer/native grading checks against
learned checkpoint 7f017e94… and source 548effe0… (the frozen eligible f590bce9
public tree plus the separately pinned original MATH asset). The old controller
was retired only after round five finished; the new supervised continuous
controller inherited round six and nine cumulative optimizer steps. Existing
signed epochs, reward cursor/ledger and original source approvals were preserved.
Both verifier workers now run the new source. Verifier 1's exact idle noncanonical
19081 tunnel was retired and replaced with a strict canonical forward; unrelated
19082 tunnels remain intact. Actual HTTPS discovery and the original R2 first
manifest agree: epoch nonpayable-live-reward-math-v1--1791060145-6 opened with
241 activated identities, the learned checkpoint, unchanged K1/L1 and three-batch
cap, and its original 21:12:25 UTC deadline. The owned UID131 capability-only
public miner has an actual successful remote launch and the old root monitor
has been retired. See private continuous-upgrade-f590-new9-v1 receipts.

The preceding completed epoch's matched fixed32 evaluation went from 20/32 to
21/32 after three additional updates, nine cumulative. Root authenticated both
original jobs/reports and checked identical task indices, seeds and task hashes;
this is not an independent GPU rerun or a larger held-out benchmark. The score
remains below the earlier 22/32 diagnostic. Stable held-out improvement is unproven.

Two completed intermediate trainer checkpoints were fully archived and read back,
then retired alongside 33 exact downloaded submission replicas after full original
archive readback and actual runner/child exit checks. This recovered 47,533,468,807
bytes; the trainer measured 92,631,937,024 free bytes against an 83,166,404,923-byte
next-job reserve. Current weights, original requests, reports and runner records
were preserved. Twenty-two retention controls pass, including eight new completed
trainer controls. The verifier retention watcher has been relaunched under the
new config/source approvals. Automatic trainer archival/retention and sustained
learning remain unfinished; this was an actual bounded one-shot trainer cleanup.
See docs/TRAINING_RETENTION.md and trainer-full-archive-retention-* evidence.

The actual three-step training job completed and published its next checkpoint;
the original controller advanced to after-training evaluation. Global completed
step count stays six until that evaluation and history publication finish.
The prospective trainer now reserves all selected frozen submission downloads,
rather than only one compressed-artifact budget. Hash/size/population guards and
existing routing/backend controls pass; this admission-only change is not active
in the current signed job. See `docs/TRAINER_STORAGE.md`.
Root also freshly hashed every archived object of old checkpoint 94ae9c68… and
retired exact idle miner/evaluator cache copies, totaling 30,485,452,468 bytes.
Current f9 weights, jobs, reports and the independent verifier copy remain intact.
Seven retirement controls cover archives, identity, GPU occupancy, hard links,
descriptors and real memory maps. See `docs/CHECKPOINT_RETENTION.md` and private
`old94-full-archive-retention-*` receipts. Automatic optimizer-export/model-history
retention and sustained held-out improvement are still incomplete.

The bounded verifier-retention watcher is now actually running every 300 seconds
under a recorded PID/start tick, with the original controller also confirmed
alive. Its first cycle completed successfully against both approved workers;
no duplicate downloads remained. The training runner and child were independently
observed alive under their original ticks with one GPU compute process and no
completion report yet. These observations do not claim optimizer completion or
quality improvement. Evidence: `verifier-retention-watch-v1/process.private.json`,
`automatic-verifier-retention-v1/` and
`training-actual-liveness-after-retention.private.json` in the continuous-upgrade
directory. The bounded command and its controls were pushed and independently
read back on main at c4d76244…; the worktree was clean after publication.

The before-training evaluation subsequently finished under its original signed
job: all 32 prescribed held-outs passed model/native checks with 20 successes,
matching the previous after-training diagnostic. This does not establish a gain.
The controller has advanced naturally into the original three-step training job.
All 33 current completed verifier download replicas have now been removed after
fresh archive and local checks, totaling 17,048,016,339 bytes. One intermediate
SSH observation failed; its evidence is preserved, a fresh operation succeeded,
and a final presence check found no remaining current replicas on either worker.
A reusable bounded retention command also completed an actual no-op pass against
the signed roster and historical queue. Forty-five relevant controls pass,
including archive truncation/corruption and boundary/roster guards. Main and the
live HTTPS guide were independently checked at 00ce65f4… and exact guide SHA256
855ea376… before this additional retention-command publication.

At 18:47 UTC the original continuous controller remained alive with its exact
start ticks; 31 current audit jobs were complete and both verifier identities
held leases. Two actual retention operations removed eighteen duplicate completed
verifier download ZIPs, recovering 9,520,312,600 bytes. Every removed replica had
fresh full R2 archive hashing and original signature/local report/file checks;
no model, report, job, archived submission or signed deadline was changed.
Seven retention controls pass. See `docs/SUBMISSION_RETENTION.md` and private
`submission-replica-retention-*` receipts in the continuous-upgrade directory.
The operator provisioner now validates actual forward/worker argument bindings
and source directories, preserves mismatched forwards, checks the remote listener,
and refuses replacing a mismatched live worker. Five startup/process controls
pass. This change is prospective; current scientific worker sources remain pinned.
Training and held-out improvement for this epoch remain unproven, and automatic
checkpoint/export retention is still required for bounded continuous disk usage.
Subsequently all 33 current jobs completed and the controller advanced naturally
to before-training evaluation. The original signed final score records 79 unique
task points across 33 miners; 87 batches passed verification before cross-miner
duplicate exclusion. The score is not provisional. The tested retention/startup
changes were pushed and independently read back on GitHub main at f1da1605….

The continuous epoch's 33 in-window uploads have now been frozen and published;
the actual controller remains alive and audits are progressing. Root found that
verifier 2's retained SSH forward exposed remote 19082 while its new worker
requested 19081. The missing worker and absent listener were checked against
actual processes and lease state. Root preserved the old forward, created a
distinct correct listener and restarted only the absent worker. Both verifier
identities now hold original coordinator leases. At 18:09 UTC, six jobs had
completed with 18 accepted batches and no confirmed invalid outcomes; these are
partial audit observations, not final epoch scores or new training results.
Evidence: `state/live-math-launch-preparation-v1/continuous-upgrade-e6357200-f9-v1/verifier2-transport-recovery-v2/`
and `post-transport-recovery-audit-observation.private.json` in that parent.

Prospective source now streams and parallelizes hash-checked frozen publication,
stops late miner submissions explicitly and keeps verifier daemons alive through
connection outages. Sixteen new controls and 38 existing focused controls pass.
A private actual R2 probe verified every copied byte and rejected a changed
source with HTTP 412; four-worker publication of four 8 MiB objects took 0.93 s
versus 3.55 s serially. This is a small qualification, not production throughput.
The current signed epoch retains source ae44200b…; these source changes require
future admission. See `docs/BUCKET_PUBLICATION.md` and `docs/TRANSPORT_RECOVERY.md`.
The actual UID131 miner completed after the original deadline and received 403;
its late candidate is not eligible. Its original exit-one receipt is preserved.
Root subsequently froze commit 0fc239de… as candidate source c68f798e… and
installed it into fresh directories on all five roles. Every actual installer
completed with exit zero; independent SSH readback matched all 1,842 files on
each node. No GPU job, active code replacement, public epoch manifest change or
writer-anchor change occurred. This is source preparation, not future runtime
admission or activation. Evidence:
`state/live-math-launch-preparation-v1/distributed-preparation/future-source-0fc239de/source-install-v1/`.
At 18:18 UTC, 11 current audit jobs had completed with 30 accepted batches and
zero confirmed invalid outcomes; both verifiers had leases and the original
continuous controller was actually live. Final scoring, the three configured
training steps and after evaluation for this epoch remain pending.

The continuous successor opened at 16:57:27 UTC with its original 17:27:27
deadline, learned checkpoint f9ea6c2d… and source ae44200b…. All five separate
H200s passed fifteen actual supervised CPU exits, complete source/checkpoint
hashes, 34 tokenizer contexts and eight original grader controls each. Root
independently read the original remote results and checked all 19 earlier
worker-authenticated audit lineages. Approval was extended while preserving
older signed anchors, reward records, cursor and closed-hour proposals.
The real continuous controller and two narrow-key verifiers are running, with
234 activated identities admitted. Mining selects the qualified cached sampler;
the original held-out harness/cohort is preserved. Three optimizer steps are
configured for future training; they have not run in this epoch yet.
An actual registered UID131 miner was launched with an epoch upload grant and
the new signed source; its wallet key remains on the operator host.
The public HTTPS discovery was authenticated against the signed pointer and
manifest. A running observer closes discovery at the original deadline or when
the controller is absent, and follows new epochs automatically. Six controls
cover expiry, signatures, source/weight binding and refreshed read capabilities.
Root recovered local capacity by removing only two exact duplicate old-94
checkpoint caches after independently hashing a retained verifier copy and
authenticating the archived descriptor. Current f9 weights, reports, submissions
and qualification artifacts remain intact. Verifier 2 now has 33.46 GB free and
the trainer 108.11 GB. Continued retention still needs a bounded policy;
unlimited snapshots and stable uninterrupted learning remain unproven.
The new upload window closed at its original deadline. A root observation found
33 private staging artifacts totaling 17.05 GB, awaiting freeze/audit; this is
not a claim that all are valid or eligible. The owned miner's actual CLI source
pin matched ae44200b… and its original process was observed live, with no wallet
key exported. The discovery endpoint automatically closed uploads on time.
Arbos's live-weights announcement was posted and independently read back in the
public Subnet 120 channel (message 1555994811419336797). It explains agent mining,
the setup guide, continuous main/llms updates, audit rules and unproven gains.

Fresh sampled-audit epoch `nonpayable-live-reward-math-v1--1791036559-4`
opened at 14:09:19 UTC with its original 14:39:19 deadline. All five H200 roles
passed actual source/runtime/checkpoint admission and CPU tokenizer/native
controls (34 contexts and eight original grader controls each). The actual public
UID131 miner used source 2361c1ea… and learned checkpoint 94ae9c68…;
its observed isolated CLI source pin matched. Only the epoch upload grant left
Arbos.life, not its wallet key. Two new narrow-key verifier workers are connected
to the shared queue. The controller retains round 4 and five completed updates.
Public affine.io discovery closed at the original deadline, with an actual HTTPS
readback. The UID131 process completed with a real exit-zero receipt but no batch.
The gateway froze 19 other registered miners' in-window uploads. All 19 worker
jobs completed and root authenticated their original requests, source/runtime
pins, deadlines, worker signatures and frozen receipt bindings. Finalized scores
credit 42 fully verified distinct task batches across those 19 UIDs. The same
original controller completed training and after evaluation, then exited cleanly.
The successor is f9ea6c2d… with six cumulative updates; matched fixed32 performance
declined from 22/32 to 20/32. This epoch does not show a learning gain.
The real writer dry run passed for the completed 15:00 UTC hour, with zero
eligible points in that hour. This epoch finalized at 15:14 UTC, so its first
positive reward hour ended at 16:00 UTC. The writer finalized an encrypted
commitment at block hash 0xa5b1cab7653bbb75adb8b6eb7b222bcded4fe9b8f3300b45d17faaf04fdcab30.
Commit-reveal is enabled; its owner commitment for round 32748064 revealed.
Independent readback at block 9203767 confirmed exactly the intended 19 recipients,
their normalized shares and current ownership of all winning UIDs. Root rechecked
the legacy production suppression guard and disabled/inactive old weight writers.
Our validator's active vector assigns 100% of its weights to the new mechanism;
this does not establish other validators' vectors or wallet-level payments.

A future signed-harness KV-cache sampler is being qualified on the idle miner
H200 in an isolated namespace. Seven CPU controls pass. Independent H200 replay
passed for a genuine success and failure from different tasks, with exact full
F32 probabilities, zero TOPLOC mismatches and eight typed tamper rejections.
Root authenticated the original signed job and actual exit-zero receipt; a
same-task success/failure pair has now also passed independent H200 verification
with exact full probabilities, zero TOPLOC mismatches and eight typed tamper
rejections. Root authenticated both original jobs and checked the original
supervised results and transferred artifact hashes. Five-role admission of the
prospective source and learned f9 checkpoint remains in progress. It does not change
the current epoch's sampler, source, checkpoint, deadline or numerical tolerances.
The writer now supports a signed approved-source registry so prospective code
upgrades retain each older epoch's original archive and authenticated job pins.
Ten writer, seven completeness and fourteen bridge controls pass after that change.
The reviewed cache harness, native TaskError recovery and R2 server-copy path are
in main for prospective release; the running epoch keeps its original source.
Four cache, three native-error and eight storage controls pass, alongside fifteen
harness/budget regressions. A real private R2 copy passed byte-for-byte readback.

The sampler bounds work by epoch and per-UID caps; this epoch permits three
batches per miner, initial budget 256/escalation 64 and multiplier 0.5 per confirmed
invalid batch. Pure shared audit arithmetic generates both proposed weights and
reward units; unchecked batches earn no points, and infra errors are not fraud.
The single-writer cutover configuration is genuinely root-signed. Its user timer
is enabled and active after the actual dry run and 19 authenticated worker reports.
The first positive reward hour ended at 16:00 UTC; its commitment finalized and
the revealed vector subsequently passed independent recipient/share/owner checks.
A host-interpreter launch failed before opening and
was preserved; the fresh launch uses the rewrite's actual shared environment.

The writer now refuses incomplete finalized evidence and checks the controller's
finalization watermark before and after chain identity discovery. It cannot close
an old hour while its scoring is still unresolved or silently import late rewards
into a closed hour. All 46 targeted writer/completeness/bridge/sampler controls pass.
This does not establish a completed new epoch, optimizer update, live payout or
held-out improvement; those remain under the active goal.

The operator's new nine-part goal explicitly authorizes live SN120 rewards,
new-mechanism-only weight setting, a Discord launch announcement after actual
cutover, continuing public adversarial mining and independently verified held-out
improvement. See LIVE_LAUNCH_PLAN.md. Historical nonpayable epochs are preserved;
there is no retroactive conversion of earlier nonpayable epochs.

The public affine.io dashboard now contains only the current reward run and
exactly two charts: held-out math performance and batches per epoch. Historical
run selectors and dropdowns are removed from both UI and public data export.
All 22 dashboard controls pass. Actual HTTPS byte readback matches the deployed
assets, and browser checks passed at five phone viewports and one desktop size,
including touch tooltips, no horizontal overflow and no JavaScript errors.
Arbos posted the system/setup instructions to the public Subnet 120 channel,
including the pending weight reveal, continual main/llms updates and current
22/32 to 20/32 performance decline; no improvement or active-vector claim was made.

Root checked the legacy production weight guard exists. Both old transition and
hourly-burn timers/services are now disabled/inactive, with before/after evidence
in state/live-math-launch-preparation-v1. The new writer timer is now enabled.
The independent source deployment and prospective authenticated reward bridge
are being prepared. Model execution remains separate from chain signing.

The prospective bridge is now integrated in the worktree: signed first-opening
and final audit/score evidence, shared exact penalty arithmetic, a reward-only
hourly exporter and authenticated chain-adapter handoff. Root corrected a missing
fresh-finalize export hook and qualified idempotent opening recovery. 128 targeted
tests passed including 14 bridge controls. This is implementation qualification,
not a live weight transaction. See docs/LIVE_REWARDS.md.

Root's current SSH observations show all five retained H200s idle, and all eleven
old verifier queue jobs completed. Capability-only checkpoint hydration/reuse is
complete on all five nodes, with actual supervised exit0 and all ten learned
checkpoint hashes matching the approved descriptor. The final source 2361c1ea…
(exact compute commit 04f4e129, 1,827 files/127 runtime modules) passed full R2
archive readback and installed on all five nodes with actual exit0. Runtime and
CPU tokenizer/native admission subsequently completed as recorded above. Initial admission attempts
refused their own unbound supervisor; a separately reviewed parent-bound guard
and fresh commands preserve those failures. No GPU job or chain transaction was
started by those staging checks. The fresh epoch above now runs GPU inference.
Raw observations and original failure receipts are retained under
state/live-math-launch-preparation-v1.

The operator-only single writer is now implemented, with actual global locking,
process/systemd/legacy-hook checks, original worker-authenticated queue lineage
verification, completed-hour selection and uncertain-transaction refusal. Its
ten CPU controls and the shared reward/sampler controls passed (45 tests).
The runtime service is not enabled; a concrete signed cutover still must be bound
to the admitted compute source and fresh public epoch.

The original I3Math experiment has actual supervisor exit0 and no live original
PIDs. It found a genuine K1/L1 pair on index1 after ten attempts, with full native
self-verification, pair SHA91620d2d… and169,098,030bytes. This is a private
generation-only result, not an independently audited public epoch or training.
Its original evaluator is now free; small raw terminal/report receipts are
preserved under state/live-math-launch-preparation-v1.

# Bounded audit sampler implementation — October 3, 2026

The rewrite now has an opt-in bounded-random-v1 GPU audit policy with per-UID
submission quotas, global initial/escalation budgets, post-freeze deterministic
random selection, ordinary distributed verifier leases, expanded audits after
confirmed invalid data, and parameterized proposed weights. Only fully audited
unique task batches earn points or enter training; sampled scores remain
provisional because unchecked duplicate claims are unresolved. Unexpected sampled
inference exceptions fail the job for ordinary retries without miner penalties.
Typed InvalidSample comparisons distinguish actual data mismatches from execution
errors. Expansion budgets include repeated initial checks. Duplicate identical
cross-UID artifacts cannot multiply allocated work.

The independent ops.audit_weights command authenticates validator-signed frozen
ledgers/reports and recomputes proposed weights without chain access. Example
parameters and operation are in configs/bounded-audit-policy.json and
docs/AUDIT_SAMPLING.md. This is worktree implementation and local integration
qualification only: existing signed epochs, frozen source bundles, running nodes,
production, and chain submission settings were not modified or redeployed.
The allocator now uses a prefix-sum tree to scale remaining random draws without
changing seeded results: 160 comparisons against the previous committed allocator
matched. The weights preview and reward bridge share exact rational penalty
arithmetic, preserving small rewards until hourly aggregation. 131 targeted
policy/controller/worker/source-admission/runtime regression tests passed,
including a 4,096-identity, 20,000-slot allocation. A new source admission and
epoch are still required before using this policy live.

# First uninterrupted v11 revision2 math epoch qualified — October 3, 2026

The recovered v10 epoch is fully qualified, including its signed nonempty history,
three independently audited batches and exactly one full-model update. Fixed32
math performance changed from 22/32 to 23/32. Its original controller exited 1;
operator recovery completed with an actual exit 0. Preserve that distinction:
this is a recovered completion, not an uninterrupted automatic epoch.

Root admitted all five retained H200 source installations, checked the actual
trained caches on trainer/evaluator, and adopted checkpoint `5756f804…` without
resetting or repeating training. The new source `86a38cba…` and authority
`3301134b…` opened epoch
`nonpayable-separated-hopper-original-math-v11-revision2-1791013177-2`.
Its signed deadline was 08:09:37 UTC; that epoch is closed. Its snapshot includes 237 activated
subnet identities, including UID 85, and the full 6,746 original MATH mining
indices. There is no operator registration allowlist. Activation and current
on-chain UID ownership remain required. This epoch inherits round 2 and three
completed full-model updates; its own update and complete closeout are now qualified.

The real UID 131 public client completed and uploaded a genuine task-1278 pair
before the deadline, with the exact isolated source pin and capability-only
delegation. Six submissions have authenticated independent full-audit reports
accepting distinct tasks 2192, 3953, 1278, 1925, 6823 and 7215. Root independently
checked the signed score tally: six points and proposed equal shares of 1/6.
One verifier's initial checkpoint download failed with NetworkUnreachable; its
ordinary bounded second attempt passed without manual recovery. The same
controller completed the pre-training evaluation at 23/32. Root verified one
full-model update using task 2192: 7,615,616,512 trainable parameters, all 339
parameter tensors receiving gradients, and changed parameter-value hashes. The
other five accepted pairs were not consumed by this single update. Root streamed
and verified all ten successor files in R2 (15,242,726,234 bytes), matching the
training file map, controller publication receipt and signed descriptor for
`4c0ed049…`. The separate evaluator completed the identical 32 held-out tasks
at 22/32, down from 23/32 before training. Root verified the original controller’s
actual clean exit 0, complete authenticated history and all published artifacts.
This epoch required no operator recovery and is fully qualified. The small-cohort
decline is retained; broader performance improvement is not established.
The raw signed first history is archived before any refreshed publication. A
reviewed once-only follow-on controller is running from that successor, with
round 3 and four cumulative updates. Root verified its actual new signed opening
`nonpayable-separated-hopper-original-math-v11-revision2-1791019460-3`, deadline 2026-10-03 09:54:20 UTC,
237 activated identities including UID 85, and all 6,746 MATH tasks. Actual
affine.io mining discovery closed at that signed deadline. Five activated
identities submitted; both independent verifier nodes have claimed audit jobs.
The UID 131 public client exited 0 with its exact isolated source pin and
uploaded a genuine task-6905 success/failure pair (321,385,846 bytes) before
the boundary. All five independent full audits passed, with one unique point
each for UIDs 168, 165, 131, 100 and 156 and nonpayable proposed shares of 0.2.
The before evaluation repeated the preceding checkpoint's exact fixed32 result,
22/32, with identical task IDs, seeds, harness and task hashes. The trainer
reported one full-model update on task 2469, changed parameter-value hashes and
successor `94ae9c68…`. Root authenticated the native training and upload reports;
the controller subsequently hashed all ten published files (15,242,726,234 bytes).
The separate after evaluation completed at 22/32, unchanged from its matched
baseline. The original controller exited 0. The root closeout verifier also
exited 0 after checking all current checkpoint bytes, authenticated reports,
frozen submissions, scoring, training, comparable evaluations and signed history
continuity. There are now two qualified uninterrupted public epochs, round 4 and
five cumulative updates. No operator recovery or chain submission occurred.
The next MATH opening is held while the evaluator runs original I3Math generation.
Accepted UID bindings are 168, 137, 131, 43, 12 and 85. UID 85 matches the user's
supplied hotkey and earned one point; no payout or chain submission occurred.
Two independently hosted verifier workers are live under the new authority.
Actual affine.io HTTPS mining discovery and /llms.txt show the verified following
opening and admission for all activated keys. No chain weight
submission is enabled. See the opening, discovery, handover and worker receipts
in `state/prospective-separated-hopper-math-v11-revision2/`.

The original RGym generation diagnostic completed normally with 32 unsuccessful
attempts and no K1/L1 pair. Two private exact-seed replay diagnostics preserved
the original negative outcomes: one correct boxed answer was incompatible with
the native answer extraction; the other was arithmetically wrong. Neither is
training-qualified. The separately reviewed Verbatim generation-only run finished
with actual exit 0 and ten negative attempts (eight on index 1, two on index 3),
using the untouched base and unchanged original grader. It found no K1/L1 pair
and produced no batch artifact. Neither independent verification nor training is
permitted from that result. Its actual terminal and fresh admission evidence are retained in
`state/original-qwen-next-prospective-v1/verbatim-generation-only-v1/`.
Original I3Math now has independently reviewed local data/grader controls and
actual evaluator CPU admission. Its original 7,583 tasks include seven exact
normalized matches to reserved MATH750 questions; excluding those and eight
internal held-out tasks leaves 7,568 mining tasks. Native source1449, untouched
BASE2173 all11 hashes, runtime and isolated grader versions passed. An initial
CPU check incorrectly counted tokenizer mapping fields as tokens; all original
v2 receipts and the superseded review remain preserved and disqualified. The
corrected v3 uses the exact frozen harness renderer; its actual exit0 verifies
real prompt lengths97–203, ten contexts within4096 with2048 output, and twenty
original native positive/negative controls. Model output width152064 and actual
tokenizer length151665 are distinct. After the second MATH epoch's full closeout,
root freshly checked all five retained source installations/GPU roles idle and
the evaluator's provider status. The reviewed original I3Math generation-only
supervisor is now live on that evaluator (PID 12333, child 12340), using the
untouched base and preserving every actual attempt privately. No genuine pair,
independent inference qualification or training result is established yet.
Fourteen prospective independent-verifier/scheduling controls passed locally;
those controls are not a public pipeline qualification.
Evidence: state/original-qwen-i3math-prospective-v1/.

Verbatim and other original environment qualifications remain unfinished. The broad goal is
active; consecutive uninterrupted math handovers and broader qualification still
need actual terminal, artifact, training and evaluation evidence.

# Repaired v10 public epoch opened — October 3, 2026

The next-release worktree now rejects malformed normal-backend submission
containers and over-quota artifacts as zero-credit audit outcomes. Root confirmed
the original frozen v10 decoder throws on those inputs, verified the actual epoch
manifest used for the CPU controls, and independently passed 82 focused tests.
Approved policy errors and runtime/harness admission failures remain worker
errors. This change is not deployed into the immutable running v10 epoch; it does
not alter numerical inference, proofs, or the exact K1/L1 quota. The standalone
verifier, older long-context audit, and historical unpack-first checker require
separate handling before claiming equivalent robustness across those paths.
Evidence: `state/malformed-math-submission-controls-v1/root-review.private.json`.

Root independently verified the signed R2 manifest and repaired opening history
for `nonpayable-separated-hopper-original-math-v10-1791005319-1`, opened at
05:28:39 UTC with its original signed deadline 05:58:39 UTC. The fresh chain
snapshot admits 239 activated subnet identities including UID 85 and all 6,746
original MATH mining tasks. Separately signed source `7e4ebdf8…` and new authority
`89b5a84d…` retain the verified published v9 successor `159ad21c…`, cumulative
training step 2 and round 1. Old v9 failed history/opening receipts remain intact;
its full-model update is not repeated.

Actual affine.io/mining.json now atomically publishes the controller's read-only
discovery metadata with status active/accepting_submissions=true. The pilot is
nonpayable and chain weight submission is disabled. The dashboard keeps exactly
two charts and /llms.txt; actual HTTPS/browser checks retain the comparable v9
fixed32 before 20/32 and after 22/32 measurements and two fully-audited accepted
miner batches. An active v10 opening does not establish completed new training,
a new evaluation gain or consecutive-epoch completion. The validator remains on
Arbos.life; its website and DNS were not changed. Evidence:
`state/prospective-separated-hopper-math-v10/public-opening-root-review.private.json`.

# V9 training verified; history publication blocks handover — October 3, 2026

The original 03:37:20 UTC deadline closed normally. The owned UID 131 public
client and an independent activated miner UID 168 each uploaded one real K1/L1
batch, for task indices 1278 and 6260 respectively. Root independently streamed
both frozen R2 artifacts (331,379,315 and 225,886,481 bytes), checked their SHA
against the frozen signed audit jobs, authenticated verifier queue/report
bindings, exact 125 module hashes, approved weights/runtime/numerical policy,
and fully-audited accepted positive/negative rollouts. Two distinct H200 verifier
workers completed the audits. The external audit retried after a temporary R2
network error; lease renewals continued and attempt 2 passed without a controller
restart or modified source/thresholds.

Actual signed R2 scores give each miner one point and proposed weight 0.5.
The fixed before32 evaluation completed at 20/32 on checkpoint `253f921e…`,
cumulative step 1. The sole full-model training job then completed one AdamW
update with gradients across all 339 parameter tensors (7,615,616,512 trainable
parameters) and changed parameter hashes. Both admitted pairs were inputs;
this one-step update selected the genuine external UID 168 task 6260 pair.
The owned UID 131 task 1278 pair was accepted but unused in that update.

The normal successor checkpoint `159ad21c…` was uploaded as ten objects totaling
15,242,726,234 bytes. The controller independently streamed and hashed every
published object before publishing its descriptor and training metrics. The
separate evaluator completed the same fixed 32 tasks at 22/32, versus 20/32
before. Root independently streamed both frozen submissions and all ten published
checkpoint files, and verified the authenticated reports and comparable cohort.
The terminal proposal and cumulative step 2 were written. The two-task increase
is a measurement on this fixed cohort, not an established broader trend.

The controller then failed its final history publication: the history reader
expected `source_bundle.key`, while the signed bootstrap descriptor contains
archive URLs and a digest. A bounded next-epoch attempt hit the same error while
opening. Its original manifest and deadline are retained, and no new owned miner
was dispatched. The waiting owned capability-renewal supervisor was stopped.
The initial complete-epoch qualification was explicitly superseded; its verified
training, checkpoint and evaluation evidence remain intact. The next release
must pass corrected history publication and a clean handover. Chain submissions
remain disabled.

The working-tree fix resolves the exact digest-bound bootstrap archive into the
public source-audit namespace without changing old signed manifests. Final
history publication now precedes checkpoint/counter commit, so a failed publish
retains the after phase and can retry without rerunning the optimizer. Focused
publication and failure/retry tests pass; this fix is not hotpatched into v9.

The live two-chart dashboard now includes v9: actual HTTPS readback shows two
submitted and two accepted batches, zero rejected/unchecked, and no training
claim at that observation. Desktop/mobile browser checks preserve two charts and the distinct H200
fixed32 cohort. Nineteen projection tests passed. Follow-on public epochs remain
gated on repaired history publication and independent clean completion review.

# Open admission live — October 3, 2026

The per-key whitelist is removed in the active v9 pilot config. Root verified the
actual signed R2 epoch `nonpayable-separated-hopper-original-math-v9-1790996840-0`
opened at 03:07:20 UTC, deadline 03:37:20 UTC, with every one of the 239 current
subnet 120 identities having a valid signed Ed25519 activation, including UID 85.
Each identity has an encrypted upload capability; no individual operator approval
is required. New activations enter at the next epoch's fresh chain snapshot.
Public read-only discovery is https://affine.io/mining.json; actual HTTPS readback
matched. Upload access and wallet/bucket secrets remain private.

The frozen v9 source passed all 170 bundled tests. Root independently verified
all five deployed source caches, actual R2 archive/descriptor, local and remote
bootstrap admission, checkpoint handover and the original empty v8 closeout.
The v8 epoch completed zero accepted batches and unchanged before/after 20/32;
no optimizer was repeated. V9 admission does not establish new training or gains.
Two independent verifier workers use the new authority; the validator remains
on Arbos.life. The pilot remains nonpayable, with chain submissions disabled.

The older records below describe their original windows and are preserved.

# Affine rewrite status

## Open subnet admission requested — October 3, 2026

The operator requested removal of the per-key whitelist. The new explicit
`all_activated_subnet` registration policy admits every current subnet 120
identity returned by the existing signed Ed25519 activation checks. It refreshes
that authenticated snapshot at each new epoch and preserves participants when
resuming an existing signed epoch. The mode omits `registration_allowlist`;
ambiguous or unknown policies fail before external side effects. Legacy configs
retain their existing explicit allowlist behavior. Twenty focused admission and
controller tests passed, including discovery of a new participant at the next
real controller opening and preservation of an existing epoch's snapshot.
The change is being frozen and admitted as v9; it is not hotpatched into v8.

UID 85 and the provided hotkey were independently confirmed on Finney at block
9199333 with a valid signed Affine activation. Its earlier separate two-key
admission plan is superseded by open admission. The live v8 empty epoch and its
evaluations continue unchanged, and chain weight submission remains disabled.

## Public-client epoch opened — October 3, 2026

The restored miner passed independent source membership, all eleven pinned
base-model file hashes, native BF16 initialization, two exact honest replay
controls and four tampering rejections. The final restored-endpoint config
retains all approved scientific settings. A fresh admission check passed on
all five active H200 roles before the controller was activated once.

Actual signed R2 epoch `nonpayable-separated-hopper-original-math-v8-1790992415-0`
is open until 02:23:35 UTC. Root independently verified its manifest against
the approved config: trained checkpoint `253f921e…`, source `24d3638f…`, all
6,746 mining tasks, the exact 32 fixed held-out tasks, and nonpayable scope.
Both independent verifier workers are running. The owned UID 131 public-client
bootstrap has started on the restored miner with only a scoped upload capability;
no wallet key or operator bucket credentials were transferred. Actual checkpoint
hydration, mining completion, upload, audit and this epoch's training remain
to be verified. Internal mining dispatch and chain weight submission are off.
The first completed public-client epoch must pass independent review before
continuous follow-on epochs are activated. Earlier failure records remain intact.

The first public bootstrap subsequently exited before downloading source or
checkpoint bytes. Its preserved traceback identifies a descriptor schema
mismatch: the frozen bootstrap requires `source_bundle.url`, while the signed
challenge contains `source_bundle.read_url`. This is not evidence of an R2
connectivity failure. The current manifest and deadline remain unchanged. A
prospective next-epoch descriptor will retain `read_url` and provide the canonical
`url` alias for the same approved archive; actual frozen-bootstrap admission
must pass before a fresh epoch is activated. No sample or training credit is
claimed for the failed attempt.

The prospective dual-URL descriptor has now been signed by the existing pilot
authority and independently fetched from R2. Root independently reran the frozen
bootstrap against a separately signed diagnostic pointer and manifest: all 1,446
source members admitted, the isolated CLI source-pin arguments matched, and four
malformed descriptor controls were rejected. Execution stopped before the CLI or
model. The prospective config changes only the equal URL alias and admission
metadata. Restart and distinct second-attempt helpers are reviewed, but remain
unactivated until the existing controller closes naturally and its completed
state is checked. The next run must retain round, checkpoint and cumulative
training counters; no optimizer replay or fabricated batch is permitted.

The original public-client window closed naturally at 02:23:35 UTC. Root fetched
and authenticated the actual frozen R2 scores: no submission receipts, accepted
batches, points or proposed weights. Cumulative training remains at step one.
The real 32-task before evaluation is running on the separate evaluator as
`...-eval-before-ae5bf750`; its signed source pins, exact task indices and seeds,
and actual remote process handles were independently checked. Full closeout and
the after evaluation are still pending.

The corrected descriptor also passed on the actual restored Lium miner through
a separate CPU-only diagnostic bootstrap. Root independently fetched its remote
receipt, rehashed the transferred helpers and rechecked all 1,446 source files
against the actual signed R2 archive. Only a diagnostic read URL, public authority,
hash-pinned bootstrap/helper and empty dummy capability were transferred. Final
execution was intercepted before the CLI or model; this proves remote R2 source
admission, not genuine mining, upload or training. The original failed attempt
remains preserved.

## Corrected handover candidate — October 3, 2026

The next separated pilot source is v8, archive
`24d3638ff736b21b5ca1232b0da2f8fa980a266a8b2059ce85d61aef7bac6533`.
It preserves all v7 compute/proof bytes and adds only the reviewed successor
download-link fix and its regression tests. All 136 checks passed against the
actual frozen archive; strict cache admission passed afterward. Its signed R2
publication passed an independent byte-for-byte GET. This is preparation,
not activation or a performance result. Commit
`316a44fc5a9ac89570cbde48b32c255884741657` is verified on GitHub main.

The evaluator's CPU-only hydration of the already-trained v2 successor completed
under a signed six-object plan. Root independently rehashed all six local files,
15,242,698,782 bytes, and approved an after-only retry against those exact bytes.
No optimizer repeat is authorized by this recovery. The incomplete old baseline
remains an error; fresh corrected-source baseline and successor evaluations are
needed. All five retained H200 nodes have admitted v8 source membership;
CPU runtime admission and actual corrected GPU qualification remain separate.

The original v2 after-only evaluation retry completed as job
`...-eval-after-10771995` on the evaluator. The controller is terminal at round
one, one full-model update and checkpoint `253f921e…`; root checked the signed
evaluation job and exact 32-task result plan. Its result remains an error:
31 verified tasks and task 6665 rejected by the old TOPLOC path, so no mean
reward or performance trend is established. A fresh corrected-source untouched
base-model 32-task evaluation is running as
`nonpayable-separated-hopper-original-math-v8-corrected-paired32-v1-eval-before-92264392`
on the trainer, with the exact original held-out indices, seeds and harness.
These jobs perform no optimization. The v8 baseline's signed compute-file pins
and admitted source bind its actual computation; its standalone initial manifest
omits the source-bundle field and is preserved as submitted.

The first verifier-2 codec diagnostic, `...codec-1790987526-58e0b6a0`, exited
with a KeyError and no result receipt. Its diagnostic manifest lacked the
source-bundle field required by the final result writer. A separately signed
attempt adds that exact field and keeps the same helper, source, model, task,
seed and rejection thresholds. The failed attempt is retained and is not a
qualification pass. Corrected paired performance remains unproven.

The distinct second codec attempt completed successfully on verifier node 2.
Root independently checked its signed job, helper/source/runtime bindings and
receipt: task 6665 reproduced the original hidden bytes, 87 prompt tokens,
218 outputs and 15 proof blocks; encoded prefill modulus 65496 now verifies
with exact zero errors. All four token, probability, proof and activation
mutants were rejected without changing thresholds. The v8 corrected GPU
qualification gate is satisfied for the pinned H200 profile. Fresh base and
successor evaluations both completed all 32 tasks under the identical corrected
source, task/seed/harness/runtime cohort: 20/32 correct (mean reward 0.625) at
training steps zero and one. Root verified both signed jobs and reports. Two
tasks improved and two declined; aggregate change is zero. These measurements
are published on affine.io and browser-checked at desktop and mobile widths.
They do not establish a performance gain or qualification across arbitrary
hardware.

The v8 trained-successor handover candidate retains the actual checkpoint and
cumulative step one. All six R2 objects passed a fresh full hash check before
the new authority signed its normal descriptor; root independently checked
that descriptor in R2, candidate config and lineage. Its prepared initial state
skips blind weight re-publication but has not been written to runtime state.
Final activation and the genuine external-client epoch remain pending.

The final active config passed independent review, retaining the nonpayable
contract and external-client-only mining. Its fresh activation check stopped
before writing runtime state because the retained miner's SSH endpoint refused
connections. Root independently queried Lium: UUID
`a682e733-ba12-4c59-9bff-b39519fd47ff` is reported RUNNING with the same endpoint,
and the two-hour pod audit returned no events. This does not establish deletion
or a healthy runtime. No new epoch or miner was launched; provider and endpoint
diagnosis is underway. The current production validator, independent retained
pilot and GPU guardian were also confirmed live.

A single guarded reboot of that same retained miner completed as an API request,
then Lium recorded REBOOT_FAILED at 01:20:04 UTC: "Executor unreachable".
Root checked the lifecycle and failed-executor audit events. No repeated reboot
or deletion was requested. One replacement H200 miner is now being provisioned
under the existing fleet authorization, with retained ownership registered
before rental. Its source, runtime, model and proof checks must pass and its
exact updated endpoint config must be reviewed before activation. The old failed
pod, its histories and the already-reviewed prospective config are preserved.

The replacement is now RUNNING: `lunar-eagle-c4`, UUID
`eafd56dc-7597-42bb-8a22-dd79929d4faf`, exactly one H200 at $3.75/hour.
Root independently checked the provider inventory, open endpoint and retained
manual ownership with no lifetime ceiling. Runtime installation PID 1319 and
the pinned base-model download PID 1373 were independently observed live over
SSH. Preparation is still running; this is not model/proof admission or epoch
activation. The prospective config changes only the miner endpoint and its
qualification gate, preserving checkpoint, source, sampling and training rules.

## Separate H200 deployment — October 2, 2026

The operator's Arbos.life name refers to this current code/validator host.
The original five single-H200 nodes passed pinned CUDA BF16, Qwen import,
TOPLOC generation/replay and mutation controls. However, Lium account audit
records now show all five were deleted through an API key on October 2:
delete requests occurred at 20:57:38–20:57:48 UTC and were marked
`user_initiated`. This is distinct from the original miner's earlier
`REBOOT_FAILED` event. The deletion client was the local `affine-pod-reaper`: its logs and ledger
match all five account API requests. The nodes lacked required ownership
registration, so its 90-minute unregistered-pod rule deleted them. The surviving
replacement miner now has explicit retained ownership with no lifetime ceiling.
Four replacement roles were registered before rental; the shared reaper
remains running.
The replacement miner and four restored H200 nodes are now present as RUNNING
in independently queried Lium inventory, and all five have retained ownership
records. All five passed fresh source/model/native-grader admission. The four restored
nodes additionally passed strict independent replay, tampering, weight-restoration
and corrected-source production initialization controls. The retained miner also
passed corrected-source initialization. The restored fleet's listed hourly rate
totals $15.35; node inventory and worker liveness are checked separately.

The recovery epoch
`nonpayable-separated-hopper-original-math-recovery-v1-1790975553-0`
opened at 21:12:38 UTC and kept its signed 21:42:38 UTC deadline. The replacement
miner genuinely searched 20 samples and uploaded one success/failure batch
before the deadline. Its R2 artifact is 318,236,285 bytes with SHA-256
`676815117403b201844f7e5318fdc671d17d030b6feb5b2819bb303d49ce1013`.
The genuine frozen batch passed the real audit and earned one nonpayable
point (proposed weight 1.0). Two additional audit jobs ran concurrently on the
two distinct verifier workers; both accepted the same batch, and the actual
score-file hash stayed unchanged. The recovery companion completed the original
fixed eight-task untouched-model baseline: eight correct out of eight, with no
training. That saturated small cohort does not measure performance on all MATH
problems. The companion and its original workers are terminal. The original
manifest, submission and signed deadline remain unchanged.

Review found that the frozen training guard assumes a single weight file and
rejects Qwen's sharded checkpoint. Commit
`745cee2a2fd040ee601ba4fb8c5e5defa6235c8d`, pushed to main, compares all
weight shards and verifies actual parameter-value hashes before and after
optimization. Relevant verification passed 105 tests. That fix requires a
new signed source and fresh epoch; the original source and submission cannot
be silently relabeled. The corrected v2 source was signed and strictly admitted
on all five nodes, and its full 15,242,788,091-byte initial checkpoint publication
completed. On October 2 at 22:41:46 UTC, its first mining epoch opened:
`nonpayable-separated-hopper-original-math-v2-1790980906-0`. The exact remote
mining job `...-mine-598fa5ce-00339d36` completed successfully. It searched
20 genuine samples and uploaded one success/failure batch for task 1278 before
the original deadline. Root independently fetched and hashed the 318,236,285-byte
R2 submission: `edc79ec48ff59c884809c6161d3c123de0966fa0c5e1e43b0e7bb2698836b689`.
The epoch froze after its original signed 23:11:51 UTC deadline. Its actual
independent audit accepted the batch, yielding one nonpayable point and proposed
weight 1.0. The full-model training job completed one AdamW update across
7,615,616,512 parameters and all 339 parameter tensors. Actual parameter-value
hashes changed, independently of serialization layout; the exported successor
is `253f921e60baee63d803e69c78408e3ae5b96b088b7e93c2d288c7ea571d7c29`.
Evidence: `state/prospective-separated-hopper-math-v2/actual-training-root-review.private.json`.

Checkpoint publication then failed: Transformers exported a single roughly
15 GB weight object, exceeding R2's 5 GiB single-PUT limit. The once-controller
is terminal and retains phase `train`; its committed step counter is still zero
because publication and handover have not completed. Recovering the exact
trained bytes through multipart upload must not repeat the optimizer update.
Future source exports now explicitly request 4 GB shards and preflight every
object against the single-PUT limit before starting an upload. Those changes
do not alter the frozen live source or its existing checkpoint.

Before v2 activation, a new fixed heldout cohort of 32 tasks was selected without
consulting outputs: sixteen Level 4 and sixteen Level 5 problems, all reserved
and disjoint from mining. Before/after evaluations use that identical cohort
and numerical profile. The baseline attempted all 32 tasks, but one task
(reserved index 6665) failed strict TOPLOC verification. Its status is `error`,
with 31 verified results and no mean reward or confidence interval. It is not
a completed baseline or evidence of improvement. The original failed record
is preserved; a same-model, same-task diagnostic is being prepared without
changing thresholds, seeds or cohort. A separate same-source, same-base
one-task diagnostic reproduced the TOPLOC failure with index 6665 and seed
26926002; the original baseline and score hash stayed unchanged. A read-only
diagnostic then confirmed identical hidden bytes and zero full-probability
error. Only prefill block zero failed, including against the original hidden
tensor used to build its proof. Root reproduced the omitted index remapping
in TOPLOC's Python list verifier; its native C++ verifier already applies that
mapping. The future-source correction follows those native semantics and
retains exact zero-error thresholds; see `docs/TOPLOC_INDEX_MAPPING.md`.
The old eight-task baseline remains a separate record.

Public miner fixes now preserve the complete delegated epoch upload capability
and honor the signed long-proof artifact budget in packing, restoration and
upload. Twenty-six focused tests pass; commit
`57fa14c8700e1d03177f744141e158b5076e557e` is verified on GitHub main.
A separately signed prospective v3 source will qualify that public client on
real H200 outputs. The running v2 source remains unchanged. Prospective v3 source
`c20009a33302e8268407160a63668d9f4f5c718c9d4a61d42aa1203e688e2a47`
contains only the six reviewed public-client changes. Its 1,438-member archive
passed strict installation and source/runtime/native-grader admission on all
five H200 nodes. Root separately verified its signed descriptor and exact R2
bytes. This admission uses the initial checkpoint as a placeholder; v3 remains
preparation-only until the actual trained successor and handover are reviewed.
Internal mining is disabled in v3 so the delegated public CLI can be tested
without competing internal submissions. Successful checkpoint publication,
paired heldout evaluation, public-client GPU qualification and consecutive
handovers are still required.

The future corpus source v5 has 1,443 strictly admitted files and passed 109
tests in its frozen tree. Its startup guard refuses preparation-only plans
before opening network or controller resources. Source
`9160d4786c5c74237ad093205343f79e18568e86e65e7684c28c7605acd2e8b7`
is signed and independently read back from R2, but has no activated controller
or GPU jobs. Its older export code still needs the subsequent shard fix before
it can be used for a new production training release. The larger DeepMath and
Numina tasksets remain CPU-qualified preparation, not proven GPU training.

The prospective v6 source includes the explicit export shard setting and
single-PUT size guard. Its 1,444-file archive
`b5cac29975cc2a01d5db17d47b5c964a697232cde0efddca4d448144ebcea781`
passed 128 tests in the frozen source and strict post-test membership checks.
It is signed and independently read back from R2 under authority
`861b6ba38150b0f17097abe1918f8d74d9ad932eab42d3828887203bbad43897`.
The next external-client pilot now targets a fresh v7 source containing both
the export fix and index-map verification correction. v3 and v6 remain
preparation history. The next pilot still requires actual trained-checkpoint
and verification admission. No v6 epoch has opened or proposed score been created.
The dashboard now explicitly allows its eventual public measurements; fifteen
projection privacy tests and the deployed affine.io JavaScript readback pass.

Root independently streamed all six recovered successor objects from R2 and
verified 15,242,698,782 bytes against the original trained file map. The failed
single-PUT job remains failed. The reviewed CPU transport-recovery adapter
resumes only that exact publication, rechecks current R2 bytes and signs the
normal checkpoint descriptor before continuing the original once-controller.
It reuses the original completed training report and does not repeat the update.
The resumed controller reached the after-evaluation phase, then its evaluator
failed before model loading because the returned successor descriptor omitted
`read_urls`. The failed job and terminal controller are preserved. A narrow
hash-checked evaluator hydration is being prepared; no optimizer rerun is needed.
The future publisher now returns exact read links after independent verification
and refreshes them for cached training only with a matching publication receipt.
The immutable checkpoint descriptor and saved training metrics stay unchanged.

Corrected proof source v7
`175cd629e397f3b1a32d3066fcb673dddacfe674fb39682f117ca1af2ff27ce9`
has 1,446 strictly admitted files and passed 132 tests in its frozen tree.
Its signed archive was independently read back from R2 under authority
`d372183790955364d0cd7758d1d64d71200b8d6d30ad1e39d05c4f446dc0a3f2`.
Separate fleet source installation and runtime admission are in progress;
the known-task GPU qualification and fresh comparable evaluations are pending.
No v7 mining epoch is active. The next deployment source must also include the
successor-download-link fix; v7 remains a proof-qualification stage. affine.io
now allows that future namespace, keeps
the two-chart layout, and explains the distinct Qwen cohort in `/llms.txt`.
Sixteen privacy projection tests and actual HTTPS readbacks pass.
Chain submissions remain disabled. Production, the retained-3090 pilot and
independent services are preserved.

DeepMath and NuminaMath-CoT catalog/native-adapter qualification now yields
832,335 training tasks plus separate heldouts, represented by 106 bounded
assets. Their GPU mining/proof/training qualification is still pending; see
`docs/MATH_CORPORA_QUALIFICATION.md`. Resources are separate signed, hashed
data assets outside immutable executable source caches.

affine.io now has exactly two charts: evaluation performance over time and
batches per finalized epoch, with a linked `/llms.txt`. Live desktop/mobile
browser checks pass. No Arbos website or DNS was changed.

## Earlier retained-3090 qualification — October 2, 2026

That earlier pilot is restricted to the original MATH environment and the untouched
upstream SmolLM2-1.7B-Instruct base. Its six model files have been downloaded to
the retained GPU host and checked against pinned upstream metadata. The original
loader provides 7,496 distinct tasks: 6,746 authorized mining tasks and 750
reserved evaluation tasks, with an initial fixed cohort of 32. All prompts fit
the pinned tokenizer/context budget. Grader controls and portable source,
bootstrap, cumulative-upload and rotating-search controls pass.

The untouched base's 32-task GPU baseline completed with 6 correct answers,
zero verification failures and no optimizer update, inside its original signed
lease. Its six R2 objects were independently streamed and hashed. The registered
UID 131 miner has now completed the real external bootstrap path: signed source
admission, isolated CLI execution, checkpoint download, autoregressive sampling,
and a private R2 cumulative upload. The independently hashed 32,373,517-byte
artifact contains one batch for original task 503, with two rollouts and full
49,152-vocabulary float32 probabilities. The epoch closed at its original deadline,
passed the normal inference verification and native grading, earned one point,
and completed eight full-model updates. All 218 parameter tensors received
gradients under one persistent AdamW optimizer with an immutable epoch reference.
The actual published successor checkpoint bytes were independently streamed and
hashed, and the epoch's test score was excluded from payout aggregation.

The same 32 held-out tasks improved from 6 correct (0.1875) to 7 correct (0.21875),
with zero verification failures. Three tasks improved, two declined and 27 were
unchanged. Full tokenizer semantics, special tokens, chat template and all 32
prompt token sequences are unchanged despite export serialization differences.
Actual affine.io browser checks include the new math cohort and completed batch.

The second epoch exposed an owned-worker admission ordering bug: resolving the
task subset imported pinned environment modules before installing the fresh
source loader. Its four failed jobs, original manifest and deadline are preserved.
The registered external miner recovered the window with two genuine batches,
for tasks 1235 and 4454. Both passed full verification and earned two nonpayable
test points. The controller resumed at the original deadline, completed another
eight full-model updates and exited normally. All six successor checkpoint
objects were independently streamed and hashed; only the model-weight file
changed. The pre-training evaluation reproduced the previous 7/32 result exactly.
After training, the same 32 tasks reached 9/32: two improvements, no declines and
30 unchanged. The untouched-base series is therefore 6, 7 and 9 correct on this
small fixed cohort, with 16 actual optimizer updates across two completed epochs.
These measurements do not establish broader improvement.

The worker fix defers source-dependent
subset and replay checks until after source/runtime admission, still before
creating job artifacts or loading a checkpoint. Fresh-process controls confirm
valid admission and rejection of held-out indices, altered source and preloaded
runtime modules. The corrected immutable source bundle has been published and
all 1,731 actual remote files checked against the reviewed bytes. Fresh-process
admission controls also pass on the retained GPU host. A continuous controller
has resumed from the twice-trained checkpoint with the same task pool, held-out
cohort and training policy. Its first owned GPU mining job completed successfully
and uploaded three cumulative batches for tasks 1862, 7197 and 3422. The actual
62,607,619-byte R2 artifact and remote terminal report were independently checked.
The third epoch closed at its original deadline and all three batches passed
full inference/native verification. It completed eight more full-model updates;
every update's positive/negative hashes match the verified pairs. All six actual
R2 checkpoint objects were independently hashed. The fixed cohort remained 9/32,
with one improvement, one regression and 30 unchanged tasks. The independently
inspected ledger now contains three completed epochs, no pending records and no
chain writes: 24 actual updates and a base-to-successor series of 6, 7, 9, 9.
The same continuous controller is proceeding to the next owned-worker handover;
that next epoch's genuine contributions remain to be qualified.

The GPU policy field is now bound when opening and signing an epoch. The generic
bootstrap requests unencoded R2 responses while retaining its encoding refusal,
byte bounds, archive hashes and signature checks. The successful loader recovery
admitted the unchanged deployed source; it did not rewrite the epoch manifest or
extend its deadline. The pilot is nonpayable and does not submit chain weights.
The wider experiment's latest paired evaluation completed with two improving,
four declining and ten unchanged metrics. Its next opening is interrupted by a
truncated local manifest; that historical artifact remains preserved. The older
details below describe earlier milestones and must not be read as current live
job status. See [the math pilot requirements](docs/MATH_PILOT.md).

## Earlier verified state — October 1, 2026

GitHub main now contains the inference-verification rewrite. The deployed public
dashboard is affine.io; Arbos domains are unchanged. New-pipeline test epochs are
nonpayable and do not submit chain weights. Older operational entries below are
historical records, rather than instructions to re-enable their services.

The earlier small-held-out GPU series has five completed epochs with independently checked frozen submissions,
original-environment audits, 13 real optimizer updates, checkpoint publication,
and held-out evaluation records. Those updates consumed verified pairs from
Math, Verbatim, Reasoning Gym, When2Call, IFEval, and Oolong. These measurements
do not establish improvement across all environments.

The wider series has eleven independently checked completed epochs and 41
full-model updates. The latest completed epoch used fourteen original families,
sixteen fixed held-out tasks per family, and eleven balanced fresh/replay updates
with immutable reference probabilities and one persistent AdamW optimizer.
Its successor is checkpoint
`0081b0698c0ccc103edfca0506a2c60aeaf9d0a521716889e6a51fdef0a6513b`.
Independent HTTPS checks matched all 254 public evaluation records and the
checkpoint/256-UID grids. The latest comparison has three improved metrics,
two declines and nine unchanged metrics; Math fell from 0.5 to 0.375 and Trivia
from 0.5 to 0.4375. These measurements do not establish improvement across all
environments. See [paired results](docs/WIDE_EVALUATION_RESULTS.md).

MRCR and TriviaAbstain have now completed genuine common training epochs.
MRCR's public-shell retrieval policy remains a curated control over two disjoint
conversation groups. TriviaAbstain's original grader rewards abstention, so its
successful curated abstention batches do not establish factual knowledge gains.
The balanced replay controller has consumed independently reverified historical
pairs with exact optimizer attribution. Historical standalone qualifications and
failed candidate searches remain preserved separately.

The first sixteen-family controlled empty window honored its full published
900-second deadline and froze zero submissions with no optimizer update. Its
subsequent 256-task evaluation completed 658.770 seconds after the original
signed one-hour lease. That report is preserved as diagnostic evidence and is
rejected for epoch admission; the signed epoch status is `aborted_evaluation`.
A fresh immutable recovery source preserved all sixteen environment contracts
and completed a new empty window using an original signed three-hour evaluation
budget. Both 256-task evaluations passed with no failures, no submissions or
optimizer updates, and an unchanged checkpoint. Independent HTTPS checks matched
its 32 public evaluation records. The subsequent normal epoch has a genuine
Numina index-13 batch with fresh full model/native audit, immutable private and
public R2 copies, and an independently recomputed signed normalized score of 1.
Its before-training evaluation completed with all 256 tasks across sixteen
environments verified and no failures, inside its original signed lease. The
results exactly match the empty epoch's after-evaluation on the unchanged
checkpoint, including fixed task IDs, seeds, dataset identities and rewards.
The signed twelve-step training job completed with one fresh Numina submission
and approved historical replay. Independent source/archive and attribution checks
bind all twelve full-gradient updates, immutable input references and persistent
AdamW counters 1–12. The uploaded successor is
`9d558f36c595bf7f894b820daed11f18f9331ccbe7827ef455ed30381f1c34b6`.
Its paired after-evaluation is running; full epoch completion and the subsequent
rollover remain unproven. The completed-epoch ledger remains eleven epochs and
41 updates until those gates pass. Pydantic index-0 training follows that
recovery; standalone model qualification is insufficient.

The separate mixed-runtime Tau2 common trial completed frozen proof auditing
and an agent-only full optimizer update. Its original after-evaluation retained
11 verified tasks and five infrastructure errors. A separately signed recovery
attempt now verifies all five failed tasks under the same checkpoints, task
seeds and fixed auxiliary user model; the original failed report is unchanged.
A fresh successor contribution under the trained checkpoint passed six-role
independent model verification, original native replay and exact private proof
storage checks. These
separate attempts must not be presented as an error-free original evaluation
or as evidence of broad performance improvement.

The controlled Tau2 tool-use positive/negative pair now passes independent
model verification and replay through the original environment grader. The
positive trajectory has six agent/user responses and reward 1; the negative has
eleven responses and reward 0. Both use the same task and checkpoint, and
auxiliary user tokens are excluded from training targets. Its agent-only
full-model optimizer completed one agent-only update. All six successor
checkpoint objects were independently hashed in R2, and a fresh six-role
rollout passed independent probability/TOPLOC verification and original
tool/grader replay. This is a controlled outcome-conditioned training example;
the separate common mixed-runtime trial and explicit recovery are recorded above.
Held-out quality improvement remains unproven.

The controlled original Agent fixtures now run through the shared GPU epoch
pipeline. Eleven full epochs passed independent artifact, audit, score,
optimizer attribution, checkpoint-publication and held-out evidence checks.
One full-model update per epoch consumed its verified positive/negative pair; all six new
checkpoint objects were independently hashed (272,585,280 bytes). Two fixed
held-out tasks scored 0 before and after training, so no improvement is claimed.
The same miner has uploaded a new pair using the trained checkpoint. The
public actor/private grader images preserve original tools, mutable state and
grading; the full upstream Verifiers orchestrator remains unproven. See
[the shared native Agent scope](docs/NATIVE_AGENT_COMMON.md).

Original Spider SQL now has thirty-two pinned tasks, sixteen for mining and
sixteen disjoint held-out tasks. Public actors and private original graders
passed fresh remote controls. A controlled target-model candidate-policy
positive/negative pair passed independent full probability/TOPLOC checks and
native replay. Fourteen common training epochs now passed independent evidence checks,
including resumed submission, auditing and training after an intervening empty
epoch. Each published six independently hashed checkpoint files and completed
sixteen fixed autoregressive held-out evaluations (0 before and 0 after).
The controller adopted bounded empty-search reporting at a completed epoch boundary.
These checks confirm the controlled loop, without
establishing held-out quality improvement. Calendar's curated positive/negative
six-turn model artifacts also pass signed model-audit binding and separate
original native replay. A new length-balanced Calendar pair additionally passes
seven model turns, including complete-context terminal proofs, and separate
fresh native admission with original rewards 1 and 0. See
[terminal control scope](docs/NATIVE_EOG_BALANCED_TERMINAL.md). These controls do not establish original sampling,
general quality gains; the separate common-pipeline results are recorded below.

Calendar's common long-context controller has three independently checked
completed epochs and three full-model agent-only updates. Signed manifests,
frozen complete-context batches, full inference/native audits, normalized
proposed weights and optimizer attribution were checked. Each successor's six
R2 checkpoint objects were independently streamed and hashed (999,524,442 bytes).
Two fixed, disjoint original held-out tasks scored zero before and after every
update, so no quality gain is claimed. The controller progressed past two empty
search epochs without treating them as negative samples. Live affine.io JSON
matched all six paired evaluation records and the 256-UID grids; earlier
Calendar desktop/phone chart checks remain recorded separately. The auditor
accepts larger bundles only under the exact approved numerical/transport profile.
The active trial uses one step and its frozen source remains unchanged. The
public repo includes a guarded utility that reproduces its exact portable source
variant in an independent checkout; actual Git-archive reproduction passed
without accessing fixtures/models or starting services.

The source-level coverage matrix records 45 imports and 18 trained
original families, with versioned evidence distinguishing native controls,
model/proof qualification and completed common training. Numina and Pydantic
now have qualifying target-model positive/negative controls, but their new
common epochs remain pending. Prolog has a shared-model positive/negative proof
batch independently verified against its original native grader, over the
qualified NQueens fixture; common training remains pending. Its three fixtures
represent two problem geometries. RCore's 64 original operator grader controls
and public arithmetic controls passed, with pinned isolated dependencies and
resource bytes; remote model/proof qualification remains pending.
The public coverage snapshot reflects these milestones, including Tau2's
completion with explicitly recorded evaluation recovery.
These flags describe demonstrated scopes, rather than complete support or broad
task mastery across each environment family.

See [environment coverage](docs/environment-coverage.json) for the source-level
snapshot and [wide tasksets](docs/WIDE_TASKSETS.md) for measurement limitations.
Private operator evidence and the full completion audit remain under `state/`;
the full multi-environment goal is not complete.

## Historical implementation record

## Objective
Rewrite Affine for inference verification through sampling. The previously planned Wednesday teacher-model switch was publicly postponed.

## Workspaces
- New development workspace: /home/const/subnet120-rewrite
- Branch: rewrite/inference-verification
- Legacy running workspace: /home/const/subnet120
- Full legacy archive: /home/const/subnet120-archive/20260930T144912Z/repo
- Archive inventory and restore metadata: /home/const/subnet120-archive/20260930T144912Z/metadata

The full archive copy completed. All 1,396 tracked entries matched recorded checksums, and archived Git connectivity passed. Runtime logs/state were copied live and are not an atomic database snapshot.
Legacy source removals are staged only on the rewrite branch. No rewrite commit or remote push has been made.

## Established access
GitHub PAT authenticates as unarbos, with access to AffineFoundation/affine.
Arbos Discord bot can post in Bittensor SN120 channel 1381987595881414656.
Validator wallet: /home/const/.bittensor/wallets/default/hotkeys/default (Finney netuid 120). Private keys remain outside this checkout.
1Password vault: Arbos. Credentials are not copied into this workspace.

## Existing operations
Public chat was persistently disabled and its pod removed.
The legacy validator and support services remain active. The operator deferred the shutdown decision and requested a standalone hourly owner-weight burn script; that implementation is underway in a separate sub-agent.
No GPU pod is terminated by workspace preparation.

## Next design decisions
1. Define the work miners perform and the inference-verification protocol.
2. Define sampling, scoring, fraud handling, and incentive rules.
3. Specify validator/miner interfaces and compute/storage requirements.
4. Plan migration, rollout, and restoration of the previous system if needed.

## Hourly owner-weight heartbeat
Installed independent owner-only SN120 weight job: `ops/hourly_burn.py`; operator reference `ops/HOURLY_BURN.md`. Runtime is `~/.local/share/affine-burn/` with dedicated Bittensor 11.0.2 venv; user-systemd timer `affine-hourly-burn.timer` is enabled and active at each UTC hour, with user lingering enabled. Owner resolved live to hotkey `5HmYnmUYT6qe3yFMg1Ad8WLLqDvnwtjYakXBpDvoRW1Qqzb8`, UID 0. Commit/reveal is enabled and automatically handled by SDK. The first manual invocation was deferred because the live validator had recently set weights (100-block limit); no extrinsic was sent by the new job. Legacy services remain untouched. The old validator can overwrite these weights or keep the hourly job rate-limited until the operator decides its transition.

## Verification experiment (2026-09-30)

Operator delegated an end-to-end GPU prototype and explicitly requested retaining its machine for follow-up experiments. New experimental Lium pod `affine-proof-experiment` / HUID `golden-comet-16`, ID `8c416640-e9dd-453a-b78f-ce1d9a866df8`, single RTX3090 24GB, $0.22/hour, SSH `root@90.95.12.246` port20062; created15:35:12 UTC, no removal schedule. At15:52 UTC Lium reported $0.06 spent. This is separate from all production pods.

`prototype/pipeline.py` ran pinned SmolLM2-1.7B-Instruct through upstream Prime Intellect Mastermind, generated a genuine3-turn trajectory, full-vocabulary log-probabilities and12 TOPLOC fingerprints, then independently verified it in a fresh process. Positive curated control accepted as intended. Final report:2 accepted controls and14 rejected resealed adversarial artifacts, including actual changed-layer computation and isolated changed-weight fingerprints. Full warm verification about0.47seconds; same GPU/backend/bfloat16 only. Trusted weights policy is outside miner ZIPs. See `prototype/README.md`, `prototype/pod.json`, and local/remote `prototype/artifacts/report.json`; full weights+trajectory are in `complete-rollout.tar`. Pod source is `/root/affine-proof`; Python `/root/proof-venv/bin/python`. TOPLOC0.1.6 had to be rebuilt for torch2.12.0 ABI. Production environment remains unchanged. Next: repeated/cross-hardware trials and random partial-audit design.

## Equal registration transition — 2026-09-30
User replaced owner-only burn with 1/N for model registrations activated from now onward. Burn timer disabled; affine-transition-weights.timer active every minute. Cutoff Finney block 9181759, 15:54:34 UTC. Verified new uploaded R2 models only; no current eligible miners at deployment. Original validator restarted online with persistent marker payout guard, intake/evaluation retained. Submission window ends October 2 15:54:34 UTC; no automatic old payout restoration. See ops/EQUAL_REGISTRATION_WEIGHTS.md.

Experiment artifacts are fully retrieved locally. All16 attack/control ZIP SHA256 values match the report; the3,438,131,200-byte full-state bundle matches its remote SHA256 `430d9d27540a6eb77cb9daafdf4cbb6d23a5f123a9522c73d614f673ea3ecec5`. Billing ledger through15:55:01 UTC:1,189.86seconds, $0.0727136884. The experimental pod remains running at $0.22/hour.

## Extended inference checks (2026-09-30)

Local isolated TOPLOC0.1.6 extension rebuilt for torch2.14.0+cu130 using privately extracted Python3.12 development headers; `.venv/bin/python` now imports and verifies native proofs. Transformers5.14 BatchEncoding chat-template return handled in prototype context helper. Experimental GPU was externally removed: Lium ledger `user_initiated`17:20:20 UTC, final$0.382979/6,266.93seconds; this agent did not terminate or re-rent it. Full approved1.7B state is preserved locally.

CPU-vs-originalGPU **cross-runtime** test (hardware and software versions both differ) rejects honest GPU proofs at exact settings. Worst honest exponent mismatches3/128, mean mantissa error1.76, full logprob delta0.62977. One post-hoc tolerant point admits altered-weight computations with layer scales1.003/1.01, despite rejecting the original four numeric attacks. These tolerances are diagnostics only, not deployed.55frozen-artifact random audit configurations/1.1million sampled challenges match hypergeometric detection predictions; cached reference computations mean this measures detection rather than savings. See prototype/EXTENDED_RESULTS.md and prototype/artifacts/extended JSON reports. Production services untouched; no additional rental.

## Complete synchronous pipeline — 2026-09-30

Implemented `subnet/` controller, private cumulative R2 upload gateway, signed epoch
manifests, Ed25519 sealed capabilities, miner search/upload client, bounded ZIP
transport, independent full-audit verifier, uniqueness scoring, separate trainer
subprocess, checkpoint publication/next-epoch barrier, fresh-chain registration
adapter and hourly SDK payout worker. See IMPLEMENTATION_PLAN.md and
[architecture](docs/ARCHITECTURE.md).

Actual dedicated R2 mock completed epoch `mock-1790789692`: three local miner keys,
real135M target-model sampled guesses, full-vocabulary probabilities/TOPLOC proofs,
independent verifier processes and environment replay. Two miners collided on
index0 and each had one unique valid index, producing points1/1/0 and weights.5/.5/0.
Third miner's corrupted reward rejected. Private access403, wrong-key decryption
failed, late overwrite403, frozen public SHA verified. Real preference training
changed weights; checkpoint `97f3406807b61835a497eeba9ff82b58244b722632065d2a8786b230f0b1e3d8`
was uploaded and its next-model rollout verified. No blockchain transactions.
Private evidence `state/e2e/report.json`; later separate trainer-process proof in
`state/e2e/separate-trainer-report.json`. Two protocol and nine chain-adapter checks
pass. This is conservative full-audit smoke, not a finalized research objective.

Live read-only chain inspection found212 current signed Ed25519 registrations at
block9182279; actual participation in the NEW pipeline not yet demonstrated.
Payout cutover and reachable HTTPS controller deployment remain to be verified.
Original transition writer still active as of this record; no new chain extrinsic.
Cross-backend numerical compatibility is not proven and tolerances remain strict.

Final current-source mock also completed `mock-1790790431` with separate trainer
subprocess and invalid miner intentionally colliding with valid index1. Scores stayed
1/1/0, verifying invalid data cannot cancel valid competitor. Evidence
`state/e2e-final/report.json` success=true. Cached finalization was separately checked
idempotent, retaining the exact finalized timestamp/report. Service units verify.

Live controller and dedicated temporary Cloudflare quick tunnel were started,
without altering old production ingress. Independently fetched/verified signed
manifest over HTTPS: `live-1790790840-0`,212 registered miner mailboxes,8000 indices,
deadline2026-09-30T18:04:00 UTC. Temporary gateway
https://takes-binding-pastor-biblical.trycloudflare.com; authority public key
`cebf616ae4cdd1a78a4441040046a1714522dfb6d4e8ecedbdd3974f66a09646`.
Local evidence `state/live/readiness.json`. New controller is collecting, not proof
of actual miners or accepted live weights. Transition payout timer remains active
until root cutover; no new mechanism extrinsic. Quick-tunnel hostname changes on
restart: replace it with a durable named ingress before claiming durable operation.
Full-audit CPU tiny Mastermind/135M checkpoint are explicit smoke settings.

## Registered remote trial steering

Operator now requests remote owned-registered-miner trial **without chain payouts**.
No payout cutover occurred; new payout timer/service inactive. Added permanent
nonpayable report flag and payout filtering of `nonpayable-`, `test-`, `mock-` epochs;
ten chain checks (including nonpayable exclusion) plus two protocol checks pass.
`subnet.registered_test` isolates test uploads/epochs and never writes payout ledger.
Remote miner may receive only an expiring scoped capability after local mailbox
decryption, so the operator wallet need not be transferred.

Rented and retained separate RTX3090 pod `affine-registered-miner-test`,
`816e4656-05f5-4b11-afee-cd823068ef17` / `gentle-fox-99`, $0.22/hour,
SSH root@90.95.12.246:20062; new container at prior experiment's endpoint, with a
separate explicitly accepted host-key file. No scheduled removal. Exact CPU
runtime installation is underway in `/root/miner-venv`; global image torch2.12 pip
constraints were overridden for isolated torch2.14 install.

Identity discovery is blocked:17 original miner wallets and validator are sr25519;
no Ed25519 seed/public matches in backups. Relevant authorized vault mining and
validator mnemonic records likewise correspond to sr25519. Their Ed25519 derived
alternatives have no SN120 UID at fresh block9182516. See public-only evidence
`state/registered-test-discovery.json`. Transient private vault copies were deleted.
An already-registered owned Ed25519 private-key source is needed; no replacement
identity or new on-chain registration is fabricated. Existing transition writer
may independently transact; this trial has submitted no chain extrinsic.

## Owned registered remote trial (2026-09-30)

One explicitly authorized paid Ed25519 miner registration succeeded on Finney SN120 at block 9182681, UID131, hotkey `5E68nqmVj1gSjoJHbusG2o4SiJ1dq17M7QG5PVzFKK2ic49u`. Actual funded coldkey balance decrease including burn+fee:1.061166556TAO; remaining95.669061463TAO. Registration evidence `state/registered-test-registration/receipt.json`; activation commitment confirmed and visible at block9182704. Coldkey and Ed25519 private key remain on operator host.

Retained Lium miner pod `816e4656-05f5-4b11-afee-cd823068ef17` (`gentle-fox-99`, affine-registered-miner-test), RTX3090, $0.22/hour, SSH root@90.95.12.246:20062; only expiring encrypted-mailbox-derived upload capability delegated to host, no coldkey exported. Pinned CPU inference runtime installation in progress. Isolated nonpayable epoch job is `state/registered-test/job.json`, temporary HTTPS ingress `https://the-organization-initial-latex.trycloudflare.com` forwarding8792. Port8790 was already occupied by production uvicorn and was left untouched; discarded first trial tunnel stopped.

New payout writer and cutover remain DISABLED. Trial epoch prefix `nonpayable-` and `payable:false` are excluded independently from hourly points. No payout ledger inputs are written by trial runner; registration+activation were setup transactions, no chain weights submitted by this experiment. Existing unrelated transition writer remains active.

### Registered trial progress19:36 UTC

Aligned CPU execution profile (MKL_CBWR=COMPATIBLE, ATEN_CPU_CAPABILITY=default, ONEDNN_MAX_CPU_ISA=SSE41) allowed the honest remote batch to pass unchanged strict full-logprob/TOPLOC checks. Independent audit accepted index2; frozen SHA d8cf3fb11d00fc537efdc02a3376509ca6fc67c2a74a45b76257c32356d12168. Real trainer step completed with loss0.6931471824645996 and changed weights. Initial tokenizer publication omitted Transformers5 chat_template.jinja; model_files now includes it. Repaired immutable checkpoint2b80bfabb0b54a409d8fb4df832112d208773d40391a76e5e2475d3306f31166 is public in nonpayable-registered-1790795876-next-complete.

Unexpected external interruption: Lium pod816e4656-05f5-4b11-afee-cd823068ef17 was deleted19:34:48→19:35:27 UTC, authoritative reasonuser_initiated. This agent did not issue deletion/reboot/TTL. Saved describe evidence state/registered-miner-pod-current.json. Final next-round remote sampling/verification has NOT completed. Health source state/registered-test-compatible/health.json truthfully blocked_remote_pod_deleted; prior accepted batch and training remain valid. Root was notified to reconcile possible user cancellation before any replacement rental. No weights/cutover were executed.

## Public dashboard — September 30
User mockup implemented and deployed to affine.io: monochrome Affine wordmark, hero batches-per-epoch chart,256-cell UID grid. SQLite public projection refreshed every15seconds by affine-network-dashboard.service; exported network-data.json uses only allowlisted public metrics. Pilot/nonpayable mode separate from live; UID131 recorded batch1. Desktop/mobile and public HTTPS checks passed. No Arbos/DNS edits. Dashboard README has backup/rollback paths.

### Registered remote trial COMPLETE (20:07 UTC)

The root cause of the original rental removal was the existing `affine-pod-reaper`: the rental's required ownership entry was omitted, so it removed the pod after 90 minutes. Replacement pod `0a67adc9-b484-4172-96c1-073efec7d8be` (`zesty-comet-b2`, `affine-registered-miner-retained`) is RUNNING, RTX3090 at $0.22/hour, SSH `root@90.95.12.246:20059`. It is registered explicitly as `manual:user-retained-verification` with expected_hours=0 (indefinite); global production cleanup was not disabled. Exact known tested runtime was copied as a portable package bundle. No coldkey/private hotkey was exported.

The remote replacement downloaded the complete trained checkpoint, generated and uploaded another positive/negative batch, and passed the independent full audit at environment index 1. Frozen artifact SHA `c1f3a9aadb97438fd235c15cd64c1a57cc7a41780b5287ba24ad83f611ed50e6`. Final epoch `nonpayable-registered-1790795876-next-retained`. The initial accepted epoch index 2, genuine separate-process training step, publication of changed weights, and fresh next-epoch remote verification are all complete. First failed unconstrained CPU audit and incomplete tokenizer-packaging attempt remain historical evidence; thresholds were not loosened.

Final report and health `state/registered-test-compatible/report.json` / `health.json` have complete=true / status=complete / next_remote_rollout_verified=true. UID131 Ed25519 hotkey ownership rechecked at block9183026. All test scores remain nonpayable, future payout points empty, no chain weight submission or writer cutover occurred. Existing unrelated transition writer remains active; new payout worker inactive.

13 protocol/chain tests pass; four trained-checkpoint attack controls (forged reward, forged feedback, forged full log-probs, substituted TOPLOC proof) reject with expected reasons. `trained-checkpoint-tampering-controls.json` records them. Final public experiment, health, chain-activity and tampering-controls reports are signed under first accepted epoch at the retained temporary HTTPS gateway. Gateway service retains audit access; remote pod stays running indefinitely as user requested.

## Latest nonpayable multi-environment milestone — 2026-09-30 21:52 UTC

Three actual epochs completed on the retained remote registered UID131 miner:
Prime Verbatim, Prime Mastermind, and original reasoning-gym count_bits. Each
provided an accepted positive/negative batch, full independent target-model and
environment replay audit, local proposed weights, one genuine training step and
publication of the next immutable checkpoint. Final checkpoint:
`d53bb84e8eddd39b4168800e6744359ae4b399a13e5c8c6676292b1c12b365ef`.
All reports are permanently nonpayable; this experiment made no weight extrinsic.
The older transition service is separate and may still operate independently.

Current evidence: `state/multi-environment/report.json`, `progress.json`,
`status.json`, and cumulative `state/evaluations/*.json` (operator-owned metrics
consumed by affine.io). Same fixed-task before/after means are Verbatim1→1,
Mastermind1→1, count_bits0→0. Those are curated control policies; no training
improvement or autonomous-solving claim follows. A separate fixed original-task
suite is continuously evaluating baseline and newly trained checkpoints, with
honest unsuccessful autoregressive samples retained as valid evaluation evidence.

The active nonpayable service is `affine-multi-environment.service`; stop/start
instructions and exact numerical profile are in `docs/CONTINUOUS_EXPERIMENT.md`.
The immutable source implementation for these three epochs is retained under
`state/source-bundles/`, with an authority-signed public descriptor. Runtime v2
explicitly bounds TOPLOC native bit-extraction threads to avoid its upstream
hardware-concurrency override while retaining strict numerical comparisons.

An additional real 1.7B GPU original-Math inference/replay pilot accepted its honest
trace and rejected five tampering controls, reward0, with exact same-GPU backend
weights reload. Evidence `state/multi-environment/gpu-pilot/report.json`. That is
larger-model proof evidence, not training or cross-hardware compatibility.

## Independently checked wide/replay milestones — 2026-10-01

The root full-ledger auditor now verifies nine completed nonpayable wide epochs
and 27 actual full-model updates, including the first original MRCR common epoch
`nonpayable-gpu-wide-v7-mrcr-1790865913-5`. Its checkpoint is
`aaac517b5a1a39f3fdd78cf2c73adbad62f9f8b94f00793a95f7f8bcf6d3739d`.
All six checkpoint objects (3,426,302,727 bytes) were independently streamed and
hashed from R2. Actual affine.io HTTPS export includes the matching nine epochs
and 200 evaluation records. MRCR heldout mean declined; original correlated
conversation coverage and curated public-shell controls remain disclosed.

The isolated nine-family balanced replay experiment also completed. Independent
root checks authenticated both before/after model jobs and their 384 task rows,
fixed identities, and all 24 public dashboard aggregates. Math improved, Trivia
and Reasoning Gym declined, and nine other families were flat. The replay-aware
continuous auditor preserves fresh-only checks and requires signed current-model
replay provenance with exact consumed target and request bindings. Deployment of
that source is a separate completed-boundary gate.

The versioned equal-token TriviaAbstain candidate probe obtained K1L1 for original
indices 0 and 1 after 4 and 9 attempts. All four retained traces passed separate
fresh model/TOPLOC/original-native verification. Root checked actual source,
snapshot and ZIP bytes. This clears a prerequisite for that new harness, not a
continuous-training or factual-knowledge improvement claim. Original failed
all-positive probe remains preserved. See docs/TRIVIA_ABSTAIN_BALANCED_PROBE.md.

The fresh controlled native Tau2 window has positive/negative full-role proofs,
private R2 cumulative submission and signed final boundary selection. Before
heldout evaluation is in progress. It has no completed optimizer claim yet.
Signing keys and R2 account credentials remain on the operator. All these new
experiments remain nonpayable and make no chain weight submissions.

## 2026-10-01: verified common adapter expansion, staged only

The root independent wide-loop audit confirms ten completed nonpayable epochs and thirty optimizer updates, with two authenticated aborted openings and no demonstrated empty wide epoch yet. The live v7f controller has fourteen environments and is collecting epoch `nonpayable-gpu-wide-v7f-balanced-replay-1790874860-7`. Actual affine.io HTTPS projection matches all ten completed epochs, their checkpoints/UID131 points, and 226 paired evaluation records. These checks do not establish improvement across all environments.

Numina qualified its original index13 public-starter positive/negative pair under the shared adapter, with direct R2 hydration and separately reloaded full-logit/TOPLOC/native verification (`state/numina-model-control/1790874912/root-evidence-check.json`). Pydantic's preserved v1 found only positives; a new public-schema wrong-type v2 qualified original index0 K1/L1 (`state/pydantic-type-model-control/1790875093/root-evidence-check.json`). Neither family has completed a common training epoch yet.

Separate undeployed expansion archives preserve every existing environment/harness and heldout identity: Numina15 archive `2e9a6e6481c8dd0040dfb794a6eef3c584279fdf0c1d2fa9a9c72c73eecb518b`, then Pydantic16 archive `211bdd956d83230c00c8251b4031af7f593f585ee1e7a7e81aa5612d62ed6fa3`. Both preserve existing compute source bytes. Their configs/preparation records are in `state/gpu-wide/numina-v7g-1790875313-*` and `state/gpu-wide/pydantic-v7i-1790875568-*`; subsequent signed empty-recovery control requires a new reviewed source, not modification of either frozen archive.

The separate original native Tau2 common-service epoch completed all sixteen baseline tasks. Root checked all 148 signed role receipts against the exact approved role/task seed formulas (`root-before-seed-receipt-check.json`). Its optimizer, after-evaluation and successor remain pending; the historical heldout digest alone omits agent seeds, so completion still requires explicit before/after signed seed comparison.

## 2026-10-01: current balanced epoch optimizer and independent publication

The current fourteen-environment epoch `nonpayable-gpu-wide-v7f-balanced-replay-1790874860-7` completed eleven actual full-model updates across eleven contributing source families. Its authority-approved remote training job produced checkpoint `0081b0698c0ccc103edfca0506a2c60aeaf9d0a521716889e6a51fdef0a6513b`. Root independently authenticated the job/report and streamed all six checkpoint objects from R2 (3,426,302,727 bytes), checking every file digest without storing weights on the operator disk. Evidence: `state/gpu-wide/nonpayable-gpu-wide-v7f-balanced-replay-1790874860-7-root-checkpoint-publication.json`.

The controller is performing post-training evaluation. Its earlier 224 baseline rows across fourteen environments were independently checked; paired after results and full epoch completion remain pending. The completed ledger remains ten epochs/thirty updates until those gates pass; the current optimizer would bring the cumulative total to forty-one. This publication alone establishes neither improvement nor the prospective sixteen-environment empty/recovery sequence. Native Tau2's separate after-evaluation is also still running. No chain weights were submitted.

## 2026-10-01: balanced epoch finalized; sixteen-family controlled window opened

Independent full-ledger verification now accepts eleven completed wide epochs and forty-one actual optimizer updates. The first balanced epoch consumed eleven fresh/replay family pairs; the auditor reconstructs their signed provenance and binds each update to the positive/negative rollout's environment index. Historical replay carries an environment definition rather than a fresh batch, so index validation now also checks agreement between both rollouts and any fresh-batch index. Four mutation controls plus sixteen replay and ten ledger controls pass; the actual ledger rerun passes.

The fourteen fixed heldout suites (sixteen tasks each, independently checked before and after) show three improved means, two declines and nine unchanged. Math fell from 0.5 to 0.375; Trivia fell from 0.5 to 0.4375. This does not establish improvement across all environments. Actual affine.io HTTPS data matches all eleven completed epochs and 254 paired evaluation records.

At the completed idle boundary, the service activated source `6c9df7739a910c494eff3b2c8fc7996b3277aea967b6e1573f5f2fe14bf03be9` and opened `nonpayable-gpu-wide-v7j-replay-recovery-1790878859-8`. Root authenticated the actual R2 first manifest: sixteen environments, exact deadline 1790879759, signed mining disabled, no mining jobs at inspection. Real empty completion and its subsequent trained Numina/Pydantic recovery remain pending. Evidence: `state/gpu-wide/root-sixteen-empty-opening-check.json`.

## Durable replay-source reproduction

The independent auditor now tries the immutable `public/source-bundles/{signed-sha256}.tar.gz` locator when an archived manifest's key hint is stale or missing, before relying on an expiring signed URL. It retains exact signed size/digest and complete module-inventory checks; access-denied errors remain failures. Root removed the ephemeral URL from a copy of the authenticated completed v7f manifest and successfully fetched its 9,149,057-byte archive with all forty-seven source digests matching the signed job. Evidence: `state/gpu-wide/root-v7f-durable-source-check.json`. Seven source-route controls, ten ledger controls and the actual eleven-epoch ledger pass. No frozen manifest or active compute source was modified.

## 2026-10-01: Tau2 recovered heldouts published without rewriting failures

The separate native Tau2 common epoch completed one full-model update and all
sixteen after-checkpoint heldouts with five explicitly separate recovery attempts.
The original eleven-success/five-error evaluation remains unchanged. Its signed
completion and all inventoried evidence were independently checked; the fresh
successor also passed independent native/model verification without another
optimizer step. Both baseline and completed after means are zero.

The dashboard now exposes three authenticated derived records: sixteen baseline,
eleven original partial, and sixteen completed with explicit recovery. A separate
signed approval binds the unchanged completion and paired metadata contracts;
the derived cohort includes the actual agent seeds omitted by the historical
dataset digest. Seven export mutation/privacy controls and ten dashboard checks
pass. Actual affine.io HTTPS JSON returned all three exact records (HTTP200),
including original error and recovery counts. Evidence:
`state/native-tau2-common-live/epoch-1790869388/root-public-dashboard-recovery-check.json`.
This does not establish quality improvement, wide empty-epoch completion, or
chain payouts. The sixteen-family wide evaluation remains a separate live job.

## 2026-10-01: original Wikispeedia native controls qualified

Four original Wikispeedia tasks now have real positive/negative tool trajectories
and fresh native replay through the shared environment adapter. Thirty-two
mutation controls rejected forged observations, rewards, task identities and
source hashes. Root independently reran all eight retained trajectories and
checked 4,610 extracted SNAP graph/article files against the recorded archives.
The initial tool-prefix mismatch attempt is preserved; the successful v3 records
bind the full environment definition. No model/TOPLOC/training/remote epoch claim
is made. Evidence and reproduction: `docs/WIKISPEEDIA_NATIVE_CONTROLS.md`.

## 2026-10-01: original standard UUIDCTF native controls qualified

Two original standard-difficulty UUIDCTF tasks have successful and unsuccessful
real sandbox trajectories using a public-file forensic solver. The unchanged
original grader returned 1/0 for each pair. Eight forged observation/reward
mutations were rejected; a separate root process reran all four native
trajectories and recorded the actual image digest and observed owned-container
teardown. Hidden expected answers are not inputs to the solver. No model,
TOPLOC, remote epoch or common training is claimed. Evidence and reproduction:
`docs/UUIDCTF_NATIVE_CONTROLS.md`.

## 2026-10-01: Wikispeedia model-cohort prerequisites

The original Wikispeedia snapshot now has twenty native-qualified tasks, scoped
for four mining indices and sixteen separate heldouts. Forty positive/negative
native controls and 160 mutations passed; both shared candidate branches also
ran through the common tool dialect on all twenty tasks. Hash-checked R2
tokenizer/configuration files show both registered harnesses fit the retained
control paths within the pinned model context, with no model weights downloaded
or model executed. Evidence: `state/native-wikispeedia-candidate-cohort20-v1/root-model-budget-preflight.json`.
Mixed-choice context coverage, remote model/TOPLOC qualification and common
training remain pending. No active signed GPU source bundle was changed.

## 2026-10-01: Wikispeedia mixed-path context qualification

Exhaustive original native replay now covers all 384 public good/bad choice paths
across the twenty-task cohort. Both legacy harnesses overflow the pinned context
on eight turn contexts. The separately versioned `text-tools-window-v1` retains
the initial messages and latest complete messages in model context while keeping
full history for replay verification; all 384 paths fit with zero context
failures. Five focused controls pass, including rejection of an altered old
observation omitted from the current model prompt. The reproducible public CLI
was rerun against original tools and grader, and root independently checked its
entire retained trace population. This establishes native/context prerequisites,
not remote model/TOPLOC or training coverage. See `docs/WINDOWED_HARNESS.md` and
`docs/WIKISPEEDIA_NATIVE_CONTROLS.md`.

## 2026-10-01: RCore prospective package review

The isolated v2 RCore model resource guard passes eleven controls. Root's archive
review found that the preparation tarball predates final path-dependent
`environment.json` and the signed model plan: it has 8,797 files, one older source
hash and no plan, whereas the final signed profile protects 8,798 files. This is
a bootstrap/finalization distinction, not evidence of model execution. The old
tarball remains preserved; a separate final sealed packaging artifact and an
independent actual remote inventory check are required before approval. No RCore
GPU inference or training has been launched. The live wide evaluation and its
normal Numina/Pydantic recovery keep priority.

Root subsequently compared a fresh SSH inventory of all 8,798 remote files with
the signed profile: exact membership, sizes and hashes match. The complete
bootstrap-plus-finalized-fixtures audit also passes, including both authority
signatures, the original snapshot, approved checkpoint, all 49 source pins and
48 unchanged v7k modules. The original bootstrap discrepancy remains recorded;
a final self-contained archive is still being prepared. GPU launch remains
withheld while the actual wide evaluation uses the retained GPU.

## 2026-10-01: Wikispeedia prospective model contract

A separate model search probe now binds the original twenty-task snapshot,
four mining indices, per-task public graph candidates, signed windowed harness,
checkpoint and numerical/source policies. Five contract controls pass, including
refusal of heldouts, payable scope, altered context budgets, preloaded providers
and an unapproved cache. Root ran a fresh original native preflight across all
four mining tasks and 4,610 original resource files, then confirmed rejection of
a substituted candidate. Remote resources-only staging also completed; model
plan/resource guard preparation is pending. No GPU model, TOPLOC, training or
new coverage claim is made. See `docs/WIKISPEEDIA_MODEL_QUALIFICATION.md`.

## 2026-10-01: real wide empty epoch completed

The sixteen-environment controlled empty epoch completed naturally. Independent
full-ledger verification now accepts eleven trained wide epochs, three preserved
aborts and one completed empty epoch. Root authenticated both original evaluation
jobs and manifests, their 10,800-second leases and all 512 model/native-verified
heldouts. All sixteen before/after cohorts have identical indices, seeds, task
hashes, runtime, harness and means at unchanged checkpoint `0081b069...`.
There are no mine/train jobs, optimizer metrics, accepted batches or proposed
payouts for the empty epoch. Evidence:
`state/gpu-wide/root-v7k-completed-empty-pair-check.json`.

The same controller subsequently opened normal round ten and a fresh remote
mining worker is confirmed live. This proves natural continuation after the
empty window; completed normal training recovery remains pending. An existing
separate native SQL evaluation also uses the retained host and is preserved.
No new qualification GPU job or chain submission was started.

## 2026-10-01: Wikispeedia signed remote stage reviewed

Root authenticated the separate model plan and resource profile, checked every
one of the 1,391 regular source-archive files and all 108 current compute-module
pins, and independently hashed the actual 6,364 protected remote files via SSH.
Exact membership, sizes and bytes match. The original twenty-task snapshot,
checkpoint, native preparation and imported ops helper are pinned. Seven
resource-guard controls pass. The Verifiers namespace is controlled; full
transitive dependency closure is explicitly not claimed. Evidence:
`state/wikispeedia-window-model-stage-v1/root-signed-stage-actual-byte-check.json`.
This qualifies preparation only. Model K/L, TOPLOC, numerical replay and common
training remain pending behind the normal wide recovery priority.

## 2026-10-01: post-empty private R2 submission checked

The first normal post-empty mining job completed successfully under its original
signed job and source/runtime/lease bindings. Root independently read the actual
46,230,234-byte R2 staging object and checked its SHA, atomic completion metadata
and arrival within the signed window. Bounded decoding confirms one Numina index
13 batch with K1/L1, 484 float32 probability rows over all 49,152 vocabulary
entries, finite normalized log probabilities and proof framing. This checks
transport and artifact structure; it is not fresh inference verification or
optimizer recovery. The actual controller remains alive and honors the original
deadline before freeze. Evidence:
`state/gpu-wide/root-post-empty-private-R2-batch-check.json`.


## Original E9 receipt training completed; prospective transport review

Root independently matched the actual original remote runner 4415/child 4422 and
start ticks to terminal exit 0, full report hash, signed train job and all 121
authenticated admissions. E9 trained 183 distinct pairs across three full-model
updates (61 each), removing three exact copies from 186 admitted pairs. Trainer
verification was false; the independent verifiers supplied the original evidence.
Successor checkpoint is 28d478ac16c36fb0ab816f0273aee220e42927136c1e5a8ee3c34792b6d38384.
Independent publication and held-out improvement are not established by this
training result. Evidence: state/root-audits/e9-original-completed-training-review-v1/review.private.json.

Prospective authenticated-verifier-compact-inputs-v2 integration and independent
audit reader are implemented, preserving historical ZIP lineage and signed
original verifier evidence. Root ran 70 compact/old-source/native-grader controls
and 130 receipt/backend/covered/persistent/capacity controls successfully. This
commit does not activate v2 or amend E9. Future role source admission and actual
durable compact readback remain necessary. New native grader runtime qualification
is in progress; grader timeouts must be indeterminate rather than valid negatives.

Original CPU hydration qualification17510/17517 exited1 at the cgroup resource
gate before downloads. A separately reviewed v2 attempt uses the already-sealed
conservative clean-inactive-cache accounting, with unchanged133GB memory reserve
and separate namespace. Actual observed effective RAM was199.76GB. Neither the
failed attempt nor a staged restore constitutes optimizer restoration or public
persistent-v4 activation. Four qualified H200 verifier workers remain admitted.


## E9 evaluation/publication independently checked

The original controller completed E9 and exited successfully under --once; it
has not opened E10. Root independently matched both original evaluation jobs
and remote terminal reports, with the same 32 task/seed/hash contexts: before
20/32, after 19/32, no grading failures. This is a small observed decline, not
convergence. Root streamed and hashed all ten published successor objects
(15,242,726,234 bytes) and authenticated the exact signed descriptor from R2.
Evidence: state/root-audits/e9-evaluation-publication-review-v1/review.private.json.

Corrected CPU hydration supervisor 17681 / child 17688 exited zero, preserving
the earlier failed v1 attempt separately. It fully staged the original fee160
source and private checkpoint30ee. A separately scoped restore qualification is
being launched after a fresh complete staged-file readback, retaining original
parent optimizer step 3, 23 shard commitments and all 339 parameter inventories.
No public optimizer-state activation is claimed by staging.


## Prospective native MATH grader qualification complete

Native grading no longer certifies timeouts or malformed runtime output as
negative samples under the prospective profile. Exact interpreter/stdlib pairs,
five grader distribution inventories and isolated -I -S execution are bound.
All seven existing roles passed direct and actual native-runtime controls
(91 remote controls); the agent ran 93 local tests, and root independently ran
71 native/source-pin/old-source/backend controls. Root matched every final
review asset hash before committing. Evidence:
state/root-audits/math-grader-security-20261004-v1/final-prospective-review.private.json.
The historical E9 source and reports remain unchanged. Production source sealing
and prospective role admission are still required before opening E10.

## E10 active: native grading, compact inputs, persistent optimizer

As of 2026-10-04 23:10 UTC, epoch
`nonpayable-live-reward-math-v1--1791154261-10` is collecting until 23:21:01 UTC.
The running controller uses immutable source
`7630e0d25f388fe480341614c861fa5be1650f110b49e343dc9134c05e492ab0` and
starts from the fully published E9 checkpoint28, with explicit persistent-v4
optimizer genesis at step zero. Native indeterminate grading and compact-v2
training inputs are active. This is not a completed persistent training epoch.
Four existing H200 verifier identities now run this same source; miner,
trainer, evaluator and coordinator sources are aligned. A signed additive
reward-source authorization preserves the original historical cutover.

The original independent CPU restore completed with exit zero, authenticating
all 23 private optimizer shards and all 339 parameter slot inventories. Its
private step-three state is qualification evidence, not E10's public counter.
Current configuration and activation records are under
`state/root-audits/e10-native-compact-persistent-unsigned-preparation-20261004-v1/root-activation-preparation-v1/`.

One owned public test miner (UID131) is actually running on the retained H200,
using the signed E10 source/checkpoint and delegated epoch-only upload access.
At this observation it is generating on GPU but has no complete uploaded pair.
Do not restart it or count an unobserved attempt as a submission. The two idle
H100 candidates are hydrating source763/checkpoint28 for fresh current-contract
compatibility checks; they are not enrolled. The spare H200 remains CUDA999
after its single scoped pod reboot and is not usable verification capacity.

The normal-completion lifecycle retired 121 completed E9 trainer ZIP replicas
(78,664,386,387 bytes) after full current R2 archive readback. The original
retirement supervisor exited zero. Models, optimizer state and original records
were preserved. A fresh trainer observation found 157,610,639,360 available RAM
bytes and 1,237,442,359,296 free disk bytes; actual training must still pass its
launch-time resource admission. Evidence is in
`state/root-audits/persistent-receipt-continuation-cp30ee-20261004-v3/original-E9-normal-completion-lifecycle-v1/`.

The discovery monitor was corrected to track the actual new controller/config
instead of the retired process. Root verified public `affine.io/mining.json`
returns the open E10 window and `affine.io/llms.txt` exactly matches the current
17,314-byte guide (SHA256
`2f7b08128f2dbecaaabf26194d3606a91f9dd29b4bbeec7e06ccba60c0061df1`).
The reviewed source-authorization, guide, worker-cache selector and completion
hook are on GitHub main through `0e3ba462`. The worker-cache selector is only
prospective: sealed candidate `e6ac9aaf...` passed 76 CPU controls but has not
replaced source763 or any active worker. Future activation must retain the
actual learned checkpoint and persistent optimizer parent. No held-out
improvement or faster completed E10 timing has yet been demonstrated.

## Retained verification capacity and E10 audits

At 2026-10-04 23:54 UTC, the original E10 controller has frozen and published
78 submission files. The other 167 registered identities had no completed
upload; these are not invalid-sample findings. Nine verification jobs have
completed, with 17 accepted batch documents so far. Audits are still running;
this is neither a finalized score nor a completed training epoch.

Four H200 verifier workers remain the admitted fleet. Two retained H100s were
tested against the actual source763/checkpoint28 owned-miner artifact. Both
original controls failed. A separately reviewed diagnostic on one H100 found
that the positive rollout passed, while the negative rollout failed exact
sampling replay after its probability and TOPLOC checks passed. No sampler
tolerance, historical contract, or reward eligibility was changed to admit
these machines. Current-contract qualification is required before reuse.

The existing authenticated checkpoint-retention process retired one obsolete
verifier-2 checkpoint replica, reclaiming 15,242,726,234 bytes. It checked the
signed bucket descriptor, complete bucket and local file hashes, terminal old
jobs, current checkpoint protections, and actual idle/open-file guards. The
current checkpoint, jobs, reports, and durable R2 objects were preserved.
Evidence is under
`state/root-audits/h100-source763-cp28-reuse-v1/`.

A fresh retained-machine inventory also found an idle legacy two-GPU B200
benchmark host and an idle legacy evaluation service holding eight Blackwell
GPUs. They are candidates, not enrolled workers. No new machine was rented and
neither legacy service was stopped by this capacity review. The spare H200
still has its observed CUDA failure. Miner, trainer, evaluator, and validator
roles remain separate.


## 2026-10-05 hourly rollout qualification and capacity recovery

The original E10 training job completed successfully: three full-model updates,
optimizer counter 0→3 for all 339 parameters, and changed checkpoint
`6a2bb631eebdc748b577976038a673437309d7953d3440eb8e873e5035671ea7`.
The trainer did not repeat verification. Independent optimizer-state commitment,
checkpoint publication and finalization remain pending; this is not yet a
completed hourly epoch or evidence of held-out improvement.

The genuine V7 commitment miner test terminated before model initialization:
admission imported the pure commitment parser, then the fresh-source guard
rejected that already-loaded module. The corrected loader discards only that
verified admission parser and reloads it through the authenticated finder.
Fresh-process tests retain rejection of pre-imported computation modules.
Original failed job and source remain immutable; a new source and fresh
qualification are required before activation. The affected regression suite
passed 122 tests.

Two reserve verifier rentals were removed by the legacy reaper because the
legacy ownership registry did not include them. The interrupted CPU transport
control observed 12/23 fully uploaded/read-back optimizer shards (47.99 GB),
not a complete export/restore. A narrow retained-owner rule now protects the
`affine-verifier-capacity-*` fleet; unrelated cleanup enforcement is unchanged.
Four physical verifiers remain admitted. One replacement H200 has been rented
and a distinct retained H200 is being qualified. Neither is an admitted fifth
or sixth worker yet; an idle GPU alone does not establish an unused machine.

Prospective operator code supports explicit signed verifier retirements in a
new-source roster while preserving historical source-specific grants. An
independent CPU-only optimizer reader adapter is also present but unwired:
full object hashing and actual original terminal evidence are still required,
with authority publication last. An operator-controlled reader attestation is
not a cryptographic proof against a malicious reader. Current scientific
sampler, model, TOPLOC tolerances and historical contracts are unchanged.


## 2026-10-05 decoupled continuous-audit deployment

ROOT started the reviewed controller and independent continuous auditor using
source `6a85c31011b7a1ca23d745e9868d7b01dd0e92e9fe74c997e8222482f76393ca`.
Eight actual verifier workers are running on the approved source. E14
`nonpayable-live-reward-math-v1--1791214814-14` was observed in `opening`,
with registration inventory present and no local signed epoch manifest yet.
The controller was stopped after opening rejected a stale persistent-training admission source pin
(a65 instead of 6a85); no mining job was issued. Auditor and evaluator remain
running. Repair must prospectively bind
the new source while preserving CP05de, optimizer four and genesis history.
No produced batches, completed update, or chain payout is claimed by this
deployment record. The original E13 recovery committed checkpoint
`05de656e9c215a139f4329ffc9954e7c83955872929a17c35fd1a9bd9eae0923`
and optimizer step four; its failed requests and closure remain preserved.

Active config requests token-only v2 commitments, unaudited learner admission,
FP32 v3 forced-CDF prefill checks with exact cached-reference adjudication,
separate BF16 trainer runtime, lossless level-one packing, and independent
continuous probabilistic audits. Both real CP05de qualification jobs passed
before activation. Original predecessor sampling seed is retained solely to
reuse those immutable calibration requests; opening resolves the actual
checkpoint-specific signed policy. Historical contracts are unchanged.

Signed audit policy V2 uses eight recent cohorts, decay .8, Beta(1,1), invalid
multiplier .1, zero epoch after two confirmed invalids, and blacklist after
three for four epochs. Numerical ambiguity and infrastructure failures remain
unknown, not fraud. Hourly publication reconciles original completion times
and evidence cutoffs; learner training does not wait for audit completion.
This is a nonpayable pilot, not convergence evidence or a universal provenance
proof. Public guide now distinguishes current deployment from historical rules.


## 2026-10-05 corrected E14 opening

The prospective persistent-training admission repair preserved CP05de, optimizer
step four and original genesis history. E14 now has its immutable first signed
manifest: source 6a85, checkpoint CP05de, mining deadline 1791217569,
`sampling_contract.version=forced-inverse-cdf-prefill-support-v3`, and
`training_input_policy=committed-unaudited-training-v1`. The owned UID131 miner
job has started. The prior opening hold is resolved; no produced batches,
completed training update, reward publication or chain transaction is claimed
by this record. The signed contract uses calibrated CDF checks plus exact
cached-reference adjudication for ambiguity/support mismatches; this is
empirical/probabilistic assurance, not universal historical execution proof.


## 2026-10-05 actual audits and operator parallel capture

E14 has closed mining and captured its submissions. Actual completed verifier
reports passed authenticated source/runtime/profile/TOPLOC/sampler/grader
checks; at least the initial fourteen valid completions were independently
observed. At this update SQLite shows21 complete/6 leased continuous jobs;
queue completion count alone is not a reward-admission claim. Trainer phase
is `train`, parent optimizer counter remains four, and actual GPU computation
has begun. Step five, durable publication and held-out improvement remain
unvalidated. No optimizer reset or new chain transaction is claimed.

ROOT deployed auditor-only four-thread proof capture and an explicitly signed
standard-backend execution-evidence policy, effective at the next17:00 UTC
hour cutoff. Original jobs, draw seeds, artifact checks and expiry timestamps
remain unchanged. The standard scientific backend reports resource enforcement
false by implementation; admission now binds that truthful flag to exact source
6a85/module inventory/profile/runtime rather than inventing a true OS-enforcement
claim. New snapshots record the execution policy digest and explicitly say
historical execution is not proven. Old snapshot interpretation is preserved.
Worker science source remains immutable6a85; only reviewed operator modules
changed. Eight H200 verification workers remain independent of training.

## 2026-10-05 E14 actual training execution, publication pending

The original E14 train job exited zero at 1791220154.837078. Its authenticated
report matches the original signed job, source 6a85, manifest and BF16 runtime:
161 unaudited task pairs, zero trainer audits, 339 gradient tensors, finite loss
0.69314718 and gradient norm 0.02844238. Staged optimizer counter advances four
to five; 778,502,279 exported BF16 elements changed. Mean training-pair margin
rose by 0.0213843, which is not held-out improvement. Staged checkpoint is
76bc599baf173cb4d071ff1959492c0a3c23377143aa2d69b749c17becc34785.
Independent full-state readback and authoritative adoption are still pending.

Actual state restore took 860.65 seconds, training/checkpoint work 324.40
seconds and upload-only state export 969.46 seconds. The signed 2100-second
training/publication target was missed. The local controller now finishes
the same original job in existing one-shot mode before opening E15; remote
training, evaluation and continuous audit jobs are preserved. Eight-stream
transport is prepared prospectively, without changing E14's four-stream
contract or claiming deployment. Current-parent cache work is isolated and
unmerged. Cleanup remains deferred and chain transactions remain disabled.

E14 subsequently closed at 1791220857.4448066 with original full-state reader
and checkpoint publication complete, actual parent counter five and checkpoint
76bc599b. The one-shot controller exited zero. Recorded wall time was 6042.57
seconds, including 2157.71 seconds of opening recovery; mining through closure
took 3884.86 seconds. Hourly completion remains false. Fresh actual CPU/cgroup
capacity admits four streams (179,005,138,944 bytes required) but rejects eight
(195,005,138,944 required versus 187,602,862,080 available). The cgroup maximum
is 206,158,430,208 bytes. No reserve was reduced. E15 subsequently opened against that actual committed step-five parent using
four streams; independent evaluations and the continuous auditor remain
separate from its mining and learning phases.

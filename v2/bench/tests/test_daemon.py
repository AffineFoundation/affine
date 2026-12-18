"""The host path: public files and a store from the CPU simulation of v2, a fake node and a fake Lium."""
import ast, dataclasses, importlib, json, os, pathlib, re, runpy, shutil, types
import pytest
from sn120_v2 import layout, sim
from sn120_v2.errors import ConfigError, InfraError
from sn120_v2.params import GENESIS_BASE_HASH, Params
from affine_bench import config as C, daemon as D, pod as P, publish, registry as R, source

POD = dict(id="pod-exact-id", name=P.NAME, huid="fake-pod", gpu="8xB300", cost=1.0, bootstrapped=True)
TABLE = C.SITE + "/benchmarks.json"
RUNNABLE = R.benchmarks(enabled_only=True, runnable_only=True)
BENCH_VIEW = runpy.run_path(str(pathlib.Path(__file__).resolve().parents[2] / "site" / "build.py"))["bench_view"]


class Store:
    """No copy and no delete, and a put to one key only: any other write by the service fails the test."""
    def __init__(self, inner): self.inner, self.signed, self.hidden, self.down, self.tables, self.read = inner, [], set(), False, [], []
    def put(self, key, data): assert key == layout.BENCHMARKS; self.tables.append(data); self.inner.put(key, data)
    def presign_get(self, key, ttl_s): self.signed.append(key); return f"https://signed.example/{key}?ttl={ttl_s}"

    def get(self, key):
        self.read.append(key)
        if self.down: raise InfraError("the store does not answer")
        if key in self.hidden: raise KeyError(key)
        return self.inner.get(key)


def green(v2, uid):
    """One round that a miner wins. Returns the folded head that the controller leaves."""
    v2.register(uid, 0.3)
    assert v2.round().outcome == "applied"
    return v2.controller.state.head


class Node:
    """The rented box as the daemon sees it over ssh: a fetch, one runner, and its result files."""
    def __init__(self): self.cmds, self.stdin, self.fetched, self.dies = [], [], set(), False

    def run(self, cmd, inp=None, timeout=0):
        self.cmds.append(cmd); self.stdin.append(inp)
        return types.SimpleNamespace(stdout=self.out(cmd), stderr="", returncode=0)

    def out(self, cmd, timeout=0):
        if ".verified" in cmd: return "yes" if cmd.split(f"{C.NODE_KINGS}/", 1)[1].split("/", 1)[0] in self.fetched else ""
        if "echo ok=1" in cmd: return "done=\nalive=\nlines=0\nok=1\n" if self.dies else "done=1\nalive=\nlines=4\nok=1\n"
        if "summary.json" in cmd:
            bid = cmd.split(" 2>")[0].split("/")[-2]  # .../runs/<model>/<benchmark>/summary.json
            return json.dumps(dict(benchmark=bid, score=0.5, se=0.1, tasks=2, tasks_total=2, samples=2, rollouts=1, cap_rate=0.0,
                                   bench_version=R.bench_version(R.benchmark(bid)), finished_at=1, wall_seconds=1, mean_out_tokens=9))
        if "per_task.jsonl" in cmd: return '{"idx":0,"correct":1.0}\n{"idx":1,"correct":0.0}\n'
        return '{"wall_seconds": 60}' if cmd.endswith("/DONE") else "4321"  # 4321: the pid of the launched runner


def empty_host(monkeypatch):
    """A host with nothing on its disk and a new daemon process. The store, and so the published table, is untouched."""
    for path in (D.RES, D.PRIV, D.SF, P.RECORD, TABLE):
        shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else pathlib.Path(path).unlink(missing_ok=True)
    os.makedirs(D.RES); os.makedirs(D.PRIV)
    D.S.clear(); D.S.update(fail={}, unavailable=[], history=[], rollout_uploads={}, rollout_pending={}); D.C_POD.clear(); D.SYNCED.clear()
    for cache in ("_manifests", "_absent", "_rounds", "_served"):
        monkeypatch.setattr(source, cache, set() if cache == "_absent" else {})


@pytest.fixture
def world(monkeypatch, tmp_path):
    v2, node, removed = sim.SimWorld(tmp_path, sim.sim_params()), Node(), []
    store = Store(v2.store)
    empty_host(monkeypatch)
    monkeypatch.setattr(source, "store", lambda: store)
    monkeypatch.setattr(D, "fetch_king", lambda ck, node: (node.fetched.add(ck), dict(status="rc0", out="fetched"))[1]
                         if node.run("fetch king " + ck, inp=json.dumps(source.presigned(ck))) else None)  # the real fetch is covered separately
    monkeypatch.setattr(D, "fetch_reference", lambda m, node: (node.fetched.add(m["model_id"]), dict(status="rc0", out="fetched"))[1])
    monkeypatch.setattr(D, "NODE", node); monkeypatch.setattr(P, "IDLE_RELEASE_S", 0)
    monkeypatch.setattr(P, "rent", lambda S, log: (S.setdefault("rents", []).append(1), P.save(POD), dict(POD))[-1])
    monkeypatch.setattr(P, "listed", lambda: [dict(id=POD["id"], name=P.NAME), dict(id="someone-elses-pod", name="other")])
    monkeypatch.setattr(P, "lium", lambda *a, **k: (removed.append(a), types.SimpleNamespace(returncode=0, stdout="", stderr=""))[-1])
    return v2, store, node, removed


def table(): return json.load(open(TABLE))
def states(): return {m["model_id"]: m["status"] for m in table()["models"]}
def ids(head): return ("king-" if head.parent_version_id else "genesis-") + head.base_hash[:16]


def test_rows_are_the_launch_model_and_each_folded_king_read_from_public_files_only(world, monkeypatch, tmp_path):
    v2, store = world[:2]
    genesis = v2.controller.state.head
    v2.register(1, 0.0)
    assert v2.round().outcome == "null"
    (row,) = source.models()  # a round with no winner makes no row
    assert (row["model_id"], row["kind"], row["round_id"], row["uid"]) == (ids(genesis), "genesis", "genesis", None)
    assert (row["base_hash"], row["head_version_id"], row["crowned_at"]) == (genesis.base_hash, genesis.version_id, genesis.applied_at)
    first, second = green(v2, 2), green(v2, 3)
    rows = source.models()
    assert [(r["model_id"], r["kind"], r["uid"], r["hotkey"]) for r in rows] == [
        (ids(genesis), "genesis", None, None), (ids(first), "king", 2, "hk2"), (ids(second), "king", 3, "hk3")]
    assert [(r["round_id"], r["head_version_id"], r["crowned_at"]) for r in rows[1:]] == [(h.round_id, h.version_id, h.applied_at) for h in (first, second)]
    assert all(key.startswith("public/") for key in store.read) and not hasattr(C, "JOURNAL")  # no journal, no private object
    blob = source.presigned(second.base_hash)
    assert blob["descriptor"] == dict(id=second.base_hash, files=dict(v2.controller.state.manifest.base_files))
    assert sorted(store.signed) == [layout.public_base_file(second.base_hash, name) for name in sorted(blob["urls"])]
    assert list(source.presigned(genesis.base_hash)["descriptor"]["files"]) == ["model.bin"]  # the launch model is fetched the same way

    # the heads are cached: a second listing reads the pointer and nothing else
    store.read.clear()
    assert source.models() == rows and store.read == [layout.CURRENT]

    # a public file that is not there yet cuts the chain at that point; the newer rows are still listed
    for m in v2.controller.state.manifests.values():
        if not m.head.folded:
            store.inner.put(layout.head_manifest(m.head.version_id), m.to_json())
    empty_host(monkeypatch)
    for cache in ("_manifests", "_absent", "_rounds", "_served"):
        monkeypatch.setattr(source, cache, set() if cache == "_absent" else {})
    store.hidden = {layout.round_file(second.round_id)}
    assert [(r["model_id"], r["uid"]) for r in source.models()] == [
        (ids(genesis), None), (ids(first), 2), (ids(second), None)]
    store.hidden = {layout.head_manifest(genesis.version_id)}
    empty_host(monkeypatch)
    assert [r["model_id"] for r in source.models()] == [ids(first), ids(second)]
    empty_host(monkeypatch)
    store.hidden = {layout.CURRENT}
    assert source.models() == []  # no head is published: no row
    store.hidden, store.down = set(), True
    with pytest.raises(InfraError):  # a store that does not answer is an error, never an empty list
        source.models()

    # a king whose LoRA is still stacked on the base has no row: the node serves plain weights
    stacked = sim.SimWorld(tmp_path / "k2", sim.sim_params(fold_every_k=2))
    empty_host(monkeypatch); monkeypatch.setattr(store, "inner", stacked.store); store.down = False
    assert green(stacked, 1).loras and [r["kind"] for r in source.models()] == ["genesis"]


def test_lineage_retains_a_fold_confirmed_after_the_next_round_opened(world):
    """Two deferred folds form parent links through their stacked heads, independently of the later round's open head."""
    v2, store = world[:2]
    genesis = v2.controller.state.head
    first, second = green(v2, 11), green(v2, 12)
    for m in (v2.controller.state.manifests[first.parent_version_id], v2.controller.state.manifests[second.parent_version_id]):
        store.inner.put(layout.head_manifest(m.head.version_id), m.to_json())  # these crowns are public in the live store
    stacked_first = v2.store.get(layout.head_manifest(first.parent_version_id))
    stacked_second = v2.store.get(layout.head_manifest(second.parent_version_id))
    assert json.loads(stacked_first)["head"]["parent_version_id"] == genesis.version_id
    assert json.loads(stacked_second)["head"]["parent_version_id"] == first.version_id

    # This closed round opened before the first crown's fold landed; its public report therefore still names genesis.
    report = json.loads(store.get(layout.round_file(second.round_id)))
    report["head_version_id"] = genesis.version_id
    store.inner.put(layout.round_file(second.round_id), json.dumps(report).encode())
    store.inner.put(layout.CURRENT, v2.store.get(layout.head_manifest(second.version_id)))
    assert source._round(second.round_id)[0] == genesis.version_id != first.version_id

    rows = source.models()
    assert [(r["base_hash"], r["head_version_id"], r["round_id"], r["uid"], r["hotkey"]) for r in rows] == [
        (h.base_hash, h.version_id, h.round_id, uid, None if uid is None else f"hk{uid}")
        for h, uid in ((genesis, None), (first, 11), (second, 12))]
    store.read.clear()
    assert source.models() == rows and store.read == [layout.CURRENT]


def test_genesis_is_benchmarked_once_and_each_new_king_once_each_on_a_pod_released_by_exact_id(world, capsys):
    v2, store, node, removed = world
    genesis = v2.controller.state.head
    D.step()  # rent, fetch and launch the official reference first
    assert states() == {"ref-qwen3.6-35b-a3b": "evaluating", ids(genesis): "queued"} and len(D.S["rents"]) == 1
    D.step()  # collect the reference, then genesis on the same pod
    assert states() == {"ref-qwen3.6-35b-a3b": "scored", ids(genesis): "evaluating"}
    D.step()  # collect genesis and release the one shared pod
    assert states() == {"ref-qwen3.6-35b-a3b": "scored", ids(genesis): "scored"} and D.queue() == []
    assert removed == [("rm", POD["id"], "--name-only", "-y")] and not D.C_POD
    for _ in range(3):  # listed again at each poll: no second run, no second rent, no second write of the table
        D.step()
    assert len(D.S["rents"]) == 1
    assert [json.loads(t)["models"][0]["status"] for t in store.tables] == ["evaluating", "scored", "scored"]  # one write per change
    # the expiring links reach the node on stdin only: never in a command line, never in a log line
    signed_inputs = [s for s in node.stdin if "signed.example" in (s or "")]
    assert signed_inputs and all("signed.example" not in cmd for cmd in node.cmds)
    assert sum(cmd.startswith("fetch king ") for cmd in node.cmds) == len(signed_inputs) == 1
    assert "signed.example" not in " ".join(node.cmds) + capsys.readouterr().out

    king = green(v2, 1)
    assert [m["base_hash"] for m in D.queue()] == [king.base_hash]  # only the new king is queued
    D.step()
    assert states() == {"ref-qwen3.6-35b-a3b": "scored", ids(genesis): "scored", ids(king): "evaluating"}
    D.step()
    row = next(m for m in table()["models"] if m["model_id"] == ids(king))
    assert (row["status"], row["benchmarks_done"], row["benchmarks_total"], row["fails"]) == ("scored", len(RUNNABLE), len(RUNNABLE), 0)
    assert (row["round_id"], row["head_version_id"], row["uid"], row["hotkey"]) == (king.round_id, king.version_id, 1, "hk1")
    assert len(D.S["rents"]) == 2 and json.loads(store.tables[-1])["models"] == table()["models"]  # the store holds the table

    # the site's reader of today takes the file as it is: the king first, reference next, the launch model last
    view = BENCH_VIEW(table())
    assert [(r["kind"], r["status"], r["round_id"]) for r in view["rows"]] == [
        ("king", "scored", king.round_id), ("reference", "scored", None), ("genesis", "scored", "genesis")]
    assert all(set(r["cells"]) >= {b["id"] for b in RUNNABLE} and r["avg"] == 0.5 for r in view["rows"])


def test_disabled_gsm8k_keeps_its_published_history_but_hides_its_column(world):
    v2, store, _, _ = world
    D.step()
    published = table()
    by_id = {b["id"]: b for b in published["benchmarks"]}
    assert "gsm8k" not in by_id and "gsm8k_platinum" not in by_id
    assert set(by_id) == {b["id"] for b in RUNNABLE}
    old = dict(model_id=ids(v2.controller.state.head), benchmark_id="gsm8k", env_version="gsm8k/v1/bench-v2", score=0.91)
    saved = json.loads(pathlib.Path(TABLE).read_text())
    saved["results"].append(old)
    pathlib.Path(TABLE).write_text(json.dumps(saved))
    publish.publish(D.model_rows(), dict(D.S))
    view = BENCH_VIEW(table())
    historical = {b["id"]: b for b in table()["benchmarks"]}["gsm8k"]
    assert historical["hide_column"] is True and historical["in_avg"] is False
    assert "gsm8k" not in {column["id"] for column in view["columns"]}
    assert not {b["id"] for b in table()["benchmarks"] if b.get("enabled")} & {"gsm8k"}
    genesis_row = next(row for row in view["rows"] if row["kind"] == "genesis")
    assert genesis_row["cells"]["gsm8k"]["score"] == 0.91


def test_a_host_with_an_empty_disk_reads_the_published_table_and_runs_no_row_again(world, monkeypatch):
    v2, store = world[:2]
    king = green(v2, 1)
    for _ in range(4):
        D.step()
    assert set(states().values()) == {"scored"} and len(states()) == 3 and len(D.S["rents"]) == 1  # one pod serves the reference, genesis and king
    before = table()

    empty_host(monkeypatch)
    store.down = True
    with pytest.raises(InfraError):  # the published table cannot be read: the step stops before any rent
        D.step()
    assert not D.S.get("rents") and not D.C_POD and not os.path.exists(TABLE)
    store.down = False
    for _ in range(3):
        D.step()
    assert not D.S.get("rents") and D.queue() == [] and states() == {m["model_id"]: "scored" for m in before["models"]}
    assert table()["results"] == before["results"]  # every published result is still there

    # a new king on that host: only it is run, and the write to the store keeps the rows of the old host
    second = green(v2, 2)
    D.step(); D.step()
    assert len(D.S["rents"]) == 1 and states()[ids(second)] == "scored"
    published = json.loads(store.tables[-1])
    assert {r["model_id"] for r in published["results"]} == {m["model_id"] for m in before["models"]} | {ids(second)}

    # two writers by mistake: the table in the store is the base of each write, so a stale local copy drops nothing
    pathlib.Path(TABLE).write_text(json.dumps(dict(before, models=[], results=[])))
    shutil.rmtree(D.RES); os.makedirs(D.RES); D.S.pop("uploaded")
    D.publish_table(D.model_rows())
    assert {r["model_id"] for r in json.loads(store.tables[-1])["results"]} == {r["model_id"] for r in published["results"]}
    assert ids(king) in states()


@pytest.mark.parametrize("where", ["store", "disk"])
def test_reference_rows_that_an_operator_put_in_the_table_stay(world, where):
    """Rows of other models, scored or failed, in the table of the store or in the local file before the first start."""
    v2, store = world[:2]
    cell = dict(model_id="qwen3.5-9b", benchmark_id="math500", env_version="math500/v1/bench-v2", score=0.9, se=0.01,
                complete=True, samples=500, samples_expected=500, cap_rate=0.0, budget=65536)
    seed = json.dumps(dict(updated_at=1.0, benchmarks=[], results=[cell], models=[
        dict(model_id="qwen3.5-9b", label="Qwen3.5-9B", kind="reference", status="scored", crowned_at=None),
        dict(model_id="glm-z1-9b", label="GLM-Z1-9B-0414", kind="reference", status="failed", crowned_at=None)]))
    store.inner.put(layout.BENCHMARKS, seed.encode()) if where == "store" else pathlib.Path(TABLE).write_text(seed)
    D.step(); D.step()
    rows = BENCH_VIEW(json.loads(store.tables[-1]))["rows"]
    # one Qwen row on home: the official v2 run replaces the duplicate display row, but the old store row and scores remain
    qwen = [r for r in rows if r["label"] == "Qwen3.5-9B"]
    assert len(qwen) == 1 and not qwen[0].get("v1") and qwen[0]["status"] == "scored"
    other = next(r for r in rows if r["label"] == "GLM-Z1-9B-0414")
    assert (other["kind"], other["status"], other["cells"]) == ("reference", "failed", {})
    assert next(r for r in rows if r["kind"] == "genesis")["status"] == "running"
    old = next(m for m in table()["models"] if m["model_id"] == "qwen3.5-9b")
    assert old["status"] == "scored" and table()["results"][0]["score"] == 0.9  # v1 scores are not dropped by merge-only publish
    assert len(D.S["rents"]) == 1  # the configured official reference runs; other reference rows never do


def test_a_row_that_fails_three_times_is_failed_until_the_operator_queues_it_again(world, monkeypatch):
    v2, store, node = world[:3]
    monkeypatch.setattr(R, "references", list)  # the existing genesis failure/retry contract, isolated from the reference-first run
    mid = ids(v2.controller.state.head)
    node.dies = True
    seen = []
    for _ in range(D.MAX_FAIL + 1):  # a runner that is found dead is started again in the same step, MAX_FAIL times in all
        D.step(); model = next(m for m in table()["models"] if m["model_id"] == mid); seen.append((states()[mid], model["fails"]))
    assert seen == [("evaluating", 0), ("evaluating", 1), ("evaluating", 2), ("failed", 3)]
    D.step()
    assert states() == {mid: "failed"} and D.queue() == [] and not D.C_POD  # no further try, and the pod is given back
    assert json.loads(store.tables[-1])["models"][0]["status"] == "failed"  # the site sees the state
    node.dies = False
    D.cli("retry", [mid])
    D.step(); D.step()
    assert states() == {mid: "scored"}


def test_release_gives_the_pod_back_and_the_next_start_runs_the_row_again(world):
    v2, store, node, removed = world
    D.step()
    assert D.C_POD and D.S["running"]
    D.cli("release", [])
    assert removed == [("rm", POD["id"], "--name-only", "-y")] and not D.C_POD and not D.S["running"]
    D.step(); D.step()
    assert states() == {"ref-qwen3.6-35b-a3b": "scored", ids(v2.controller.state.head): "evaluating"} and len(D.S["rents"]) == 2
    D.step()
    assert states() == {"ref-qwen3.6-35b-a3b": "scored", ids(v2.controller.state.head): "scored"} and len(D.S["rents"]) == 2
    with pytest.raises(SystemExit):
        D.cli("no-such-command", [])


def test_only_one_daemon_per_state_directory():
    lock = D.only_instance()
    with pytest.raises(SystemExit):
        D.only_instance()
    with pytest.raises(SystemExit):  # a command that writes the daemon's state is refused while the daemon runs
        D.cli("retry", ["king-0"])
    lock.close()


def test_the_operator_document_and_the_unit_file_are_true_to_the_code():
    bench = pathlib.Path(__file__).resolve().parents[1]
    doc, unit = (bench / "OPERATIONS.md").read_text(), (bench / "deploy" / "sn120-v2-bench.service").read_text()
    lines = [line for line in unit.splitlines() if line and not line.startswith("#")]
    assert set(re.findall(r"SN120_[A-Z0-9_]+", "\n".join(lines))) == set(re.findall(r"^#   (SN120_[A-Z0-9_]+)", unit, re.M))
    assert "ExecStart=SN120_PYTHON -m affine_bench.cli daemon" in lines and not any(line.startswith("ExecStop") for line in lines)
    blanks = set(re.findall(r"s\|(SN120_[A-Z0-9_]+)\|", doc))  # the install line of the document fills every blank of the unit
    assert blanks == set(re.findall(r"^#   (SN120_[A-Z0-9_]+)", unit, re.M))
    required = set(re.findall(r'require_env\("(BENCH_[A-Z_]+)"\)', (bench / "affine_bench" / "config.py").read_text()))
    assert len(required) == 7 and all(f"\n   {name}=" in doc for name in required)  # the settings file has each required setting
    defaults = {f.name: f.default for f in dataclasses.fields(Params)}
    evaluator = (bench.parent / "sn120_v2" / "gpu" / "evaluator.py").read_text()
    for fact in (
        f"up to {P.IDLE_RELEASE_S:.0f} seconds of idle time", f"At most {P.MAX_RENTS_PER_DAY} rents in 24 hours", f"default `{P.GPU_PREF}`",
        f"the name `{P.NAME}`", f"asks again every {P.NO_OFFER_RETRY_S:.0f} seconds", f"no progress for {D.STALL_S} seconds",
        f"After {D.MAX_FAIL} fails", f"within one poll ({D.POLL_S} seconds)", f"After {D.POD_CHECK_AFTER_S // 60} minutes the service asks Lium",
        f"runs the {len(RUNNABLE)} benchmarks", f"`bids` names {len(RUNNABLE)} benchmarks", f"`n_gpus = {defaults['n_gpus']}`",
        f"at most {defaults['round_time_limit_s'] // 60} minutes (`round_time_limit_s = {defaults['round_time_limit_s']}`)",
        f"take {R.serving()['server']['gpu_memory_utilization']:.2f} of each GPU's memory", f"vLLM {R.serving()['server']['engine'].split('==')[1]} serves",
        "holds more than 1024 MiB. It waits 120 seconds", "genesis-" + GENESIS_BASE_HASH[:16],
    ):
        assert fact in doc, fact
    assert "free_limit_mib: int = 1024" in evaluator and "free_timeout_s: float = 120.0" in evaluator


def test_settings_come_from_the_environment_and_a_missing_one_stops_the_service(monkeypatch):
    assert source.store() == pathlib.Path.cwd()  # BENCH_STORE names a factory as "module:Class.method"; here pathlib:Path.cwd
    monkeypatch.delenv("BENCH_MAX_PRICE")
    with pytest.raises(ConfigError):
        importlib.reload(C)


def test_the_benchmark_is_informational_only():
    """The bench reads records and the key layout, nothing that decides and no journal. And nothing in v2's control plane reads the bench."""
    allowed = {"sn120_v2", "sn120_v2.layout", "sn120_v2.errors", "sn120_v2.types", "sn120_v2.params"}
    v2 = pathlib.Path(__file__).resolve().parents[2]
    for path in (v2 / "bench" / "affine_bench").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [node.module] if isinstance(node, ast.ImportFrom) and node.module else [a.name for a in getattr(node, "names", []) if isinstance(node, ast.Import)]
            assert not [n for n in names if n.startswith("sn120_v2") and n not in allowed], path
    for path in (v2 / "sn120_v2").rglob("*.py"):  # layout.py names the key of the table; no v2 module reads the table
        text = path.read_text()
        assert "affine_bench" not in text and ("BENCHMARKS" not in text and "benchmarks.json" not in text or path.name == "layout.py"), path
    assert publish.OUT == TABLE

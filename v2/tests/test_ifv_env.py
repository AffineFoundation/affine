"""AFF-138 if_verify_v1 integration tests (staged on top of AFF-71 SWE Phase A)."""
import json
from types import SimpleNamespace

from sn120_v2.envs.registry import IF_ENV, SWE_ENV, make_task, max_problem_chars
from sn120_v2.envs.mixed_grader import MixedGrader, build_grader
from sn120_v2.envs.ifv.task import IfTask, IF_MANDATE
from sn120_v2.envs.ifv.scorer import IfScorer
from sn120_v2.envs.math_pool import MathPool, Task

SPEC = json.dumps({"v": 1, "c": [{"id": "punct:no_comma"}, {"id": "startend:end_phrase", "phrase": "Talk soon."}]}, sort_keys=True, separators=(",", ":"))


class FakeMath:
    def __init__(self): self.calls = []; self.workers = 8
    def grade_many(self, jobs):
        self.calls.append(list(jobs)); return [SimpleNamespace(code="P", reward=1.0, task=j[0].task_id) for j in jobs]
    def close(self): pass


def test_registry_makes_if_tasks():
    t = make_task("ifv:0", IF_ENV, "Write a note.", SPEC)
    assert isinstance(t, IfTask) and t.slice == "if_verify_v1"
    assert t.messages() == [{"role": "system", "content": IF_MANDATE}, {"role": "user", "content": "Write a note."}]
    assert t.batch_prompt() == IF_MANDATE + "\n\nWrite a note."
    assert isinstance(make_task("math:1", "affine_math", "1+1", "2"), Task)
    assert max_problem_chars(IF_ENV, 16384) == 16384


def test_if_scorer_grades_with_think_stripping():
    t = IfTask("ifv:0", IF_ENV, "p", SPEC)
    g = IfScorer().grade_many([(t, "<think>a, b, c</think>\n\nNo commas here. Talk soon.", False),
                               (t, "<think>x</think>Yes, comma. Talk soon.", False), (t, "anything", True)])
    assert [x.code for x in g] == ["P", "F", "C"] and [x.reward for x in g] == [1.0, 0.0, 0.0]
    assert all(x.machine_cause is None for x in g)


def test_mixed_grader_math_only_is_unchanged_and_mixed_keeps_order():
    m = FakeMath(); mg = MixedGrader(m, None, IfScorer())
    math_jobs = [(Task("math:1", "affine_math", "1+1", "2"), "o", False), (Task("dapo:2", "dapo", "2+2", "4"), "o", False)]
    assert [g.task for g in mg.grade_many(math_jobs)] == ["math:1", "dapo:2"] and m.calls == [math_jobs]
    t = IfTask("ifv:0", IF_ENV, "p", SPEC)
    jobs = [math_jobs[0], (t, "No commas. Talk soon.", False), math_jobs[1], (t, "a, b", False)]
    out = mg.grade_many(jobs)
    assert out[0].task == "math:1" and out[2].task == "dapo:2" and out[1].code == "P" and out[3].code == "F"
    assert m.calls[-1] == [math_jobs[0], math_jobs[1]]
    assert mg.workers == 8  # attribute passthrough to the math pool


def test_build_grader_routes_if_without_swe_refs(monkeypatch):
    monkeypatch.delenv("SN120_SWE_REFS", raising=False)
    g = build_grader(FakeMath)
    assert isinstance(g, MixedGrader) and g.swe is None and IF_ENV in g.by_env and SWE_ENV not in g.by_env


def test_pool_lookup_recognises_if_batch_prompts():
    t = make_task("ifv:0", IF_ENV, "Write a note about rain.", SPEC)
    pool = MathPool((Task("math:1", "affine_math", "1+1", "2"), t), "x" * 64)
    assert pool.task_for_prompt(t.batch_prompt()) is t
    assert pool.task_for_prompt("Write a note about rain.") is t

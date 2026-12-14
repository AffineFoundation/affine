# addnode grader probe (no secrets): one grader pool of 8 workers, 20 s official limit; prints probe_ok only if all 8 pass
from sn120_v2.envs.math_grader import GradePool
if __name__ == "__main__":
    t = {"task_id": "probe", "slice": "probe", "problem": "What is 1+1?", "answer": "2"}
    p = GradePool(workers=8, timeout_s=20)
    g = p.grade_many([(t, "<think>easy</think> The answer is \\boxed{2}.", False)] * 8)
    print("probe_ok" if all(getattr(x, "reward", 0) == 1.0 for x in g) else "probe_bad")

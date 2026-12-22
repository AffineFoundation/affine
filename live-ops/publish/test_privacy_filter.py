"""Tests for privacy_filter.py. All identifiers below are fake."""
import copy
import unittest

import privacy_filter as P

FAKE_HK = "5FakeHotkey" + "1" * 37
FAKE_HASH = "ab" * 32


def evals_doc():
    return {
        "counts": {"waiting": 2, "in_flight": 1},
        "waiting": [
            {"seat": "7-" + FAKE_HK[:8] + "-abcd1234-e0004-r1", "uid": 7, "hotkey": FAKE_HK, "batch_sha256": FAKE_HASH},
            {"seat": "8-" + FAKE_HK[:8] + "-abcd1234-e0004-r1", "uid": 8, "hotkey": FAKE_HK, "batch_sha256": FAKE_HASH},
        ],
        "in_flight": [{"seat": "9-x-y-e0004", "uid": 9, "hotkey": FAKE_HK, "status": None}],
        "evals": [
            {"seat": "7-x-y-e0004", "uid": 7, "hotkey": FAKE_HK, "batch_sha256": FAKE_HASH, "head_version_id": P.RUN2_HEAD8 + "ff",
             "status": "infra", "n": 0, "rollouts": None},
            {"seat": "3-x-y-e0004", "uid": 3, "hotkey": FAKE_HK, "batch_sha256": FAKE_HASH, "head_version_id": P.RUN2_HEAD8 + "ff",
             "status": "lost", "n": 4000, "rollouts": {"rows": 10}},
            {"seat": "4-x-y-r1", "uid": 4, "hotkey": FAKE_HK, "batch_sha256": FAKE_HASH, "head_version_id": "c3ba4ec0aa",
             "status": "infra", "n": 0, "rollouts": None},
        ],
        "epoch": {"epoch_id": 4, "cohort": [
            {"queue_pos": 1, "uid": 7, "hotkey": FAKE_HK, "status": "infra", "tasks_done": 0},
            {"queue_pos": 2, "uid": 9, "hotkey": FAKE_HK, "status": "running", "tasks_done": 0},
            {"queue_pos": 3, "uid": 5, "hotkey": FAKE_HK, "status": "done", "score": 0.5},
        ]},
    }


def mining_doc():
    row = {"position": 1, "uid": 7, "hotkey": FAKE_HK, "coldkey": FAKE_HK, "batch_sha256": FAKE_HASH, "file_verdict": "valid"}
    return {"queue": {"length": 1, "line": [dict(row)], "next": [dict(row)], "pending": [],
                      "files": {"verdicts": [dict(row)]}, "dropped": [{"uid": 1, "hotkey": FAKE_HK}]}}


class PrivacyFilterTest(unittest.TestCase):
    def test_evals_waiting_becomes_count(self):
        d = evals_doc()
        P.enforce_evals(d)
        self.assertEqual(d["waiting"], [])
        self.assertEqual(d["waiting_count"], 2)
        self.assertEqual(d["counts"]["waiting"], 2)

    def test_evals_failed_run2_unscored_hidden_others_kept(self):
        d = evals_doc()
        P.enforce_evals(d)
        failed, scored, run1 = d["evals"]
        for k in ("seat", "uid", "hotkey", "batch_sha256"):
            self.assertIsNone(failed[k])
        self.assertEqual(scored["uid"], 3)
        self.assertEqual(run1["uid"], 4)  # Run 1 stays published
        self.assertEqual(d["in_flight"][0]["uid"], 9)  # running stays

    def test_cohort_private_rows_hidden_running_and_done_kept(self):
        d = evals_doc()
        P.enforce_evals(d)
        infra, running, done = d["epoch"]["cohort"]
        self.assertNotIn("uid", infra)
        self.assertNotIn("hotkey", infra)
        self.assertEqual(infra["status"], "infra")
        self.assertEqual(running["uid"], 9)
        self.assertEqual(done["uid"], 5)

    def test_check_catches_leak_before_filter(self):
        probs = P.check_evals(evals_doc())
        self.assertTrue(probs)
        self.assertFalse(any(FAKE_HK in p or FAKE_HASH in p for p in probs))  # messages carry no identifiers

    def test_check_clean_after_filter(self):
        d = evals_doc()
        P.enforce_evals(d)
        self.assertEqual(P.check_evals(d), [])

    def test_fallback_counts_only_when_filter_misses(self):
        d = evals_doc()
        orig = P.filter_evals
        P.filter_evals = lambda doc: {}  # simulate a filter bug
        try:
            s = P.enforce_evals(d)
        finally:
            P.filter_evals = orig
        self.assertIn("fallback", s)
        self.assertEqual(d["waiting"], [])
        self.assertFalse([e for e in d["evals"] if e.get("status") == "infra" and str(e.get("head_version_id", "")).startswith(P.RUN2_HEAD8)])
        self.assertEqual(P.check_evals(d), [])

    def test_idempotent(self):
        d = evals_doc()
        P.enforce_evals(d)
        once = copy.deepcopy(d)
        P.enforce_evals(d)
        self.assertEqual(d["waiting_count"], once["waiting_count"])
        self.assertEqual(d["evals"], once["evals"])

    def test_mining_queue_rows_hidden(self):
        m = mining_doc()
        self.assertTrue(P.check_mining(m))
        P.enforce_mining(m)
        for rows in (m["queue"]["line"], m["queue"]["next"], m["queue"]["files"]["verdicts"]):
            for r in rows:
                for k in ("uid", "hotkey", "coldkey", "batch_sha256"):
                    self.assertNotIn(k, r)
                self.assertEqual(r["position"], 1)
        self.assertEqual(m["queue"]["length"], 1)
        self.assertEqual(P.check_mining(m), [])

    def test_api_live(self):
        a = {"evals": {"waiting": [{"seat": "7-x-e0004-r1", "uid": 7}],
                       "finished": [{"seat": "7-x-e0004", "uid": 7, "head": P.RUN2_HEAD8, "status": "infra", "n": 0},
                                    {"seat": "3-x-e0004", "uid": 3, "head": P.RUN2_HEAD8, "status": "lost", "n": 4000}]}}
        P.enforce_api_live(a)
        self.assertEqual(a["evals"]["waiting"], [])
        self.assertEqual(a["evals"]["waiting_count"], 1)
        self.assertNotIn("uid", a["evals"]["finished"][0])
        self.assertEqual(a["evals"]["finished"][1]["uid"], 3)
        self.assertEqual(P.check_api_live(a), [])


if __name__ == "__main__":
    unittest.main()

"""CPU unit tests for tsarena.regret (ground truth, 8xB300 PS simulator, algorithms, validation)."""

import json
import tempfile
import unittest
from pathlib import Path

from tsarena import regret


class RegretTests(unittest.TestCase):
    def test_ground_truth_bootstrap_and_ties(self):
        """Part A: paired Bayesian bootstrap P(best), CIs, tie flagging, base excluded."""
        # Clear winner case: p2 >> p1, base=1.0 (base must never be crowned).
        rows = regret.make_synthetic_outcomes(
            [1.00, 0.25, 0.85], n_tasks=128, samples_per_task=2, mean_tokens=2048, seed=1
        )
        gt = regret.compute_ground_truth(rows, bootstrap=500, seed=1)
        self.assertEqual(gt["best_player"], "p2")
        self.assertNotIn("base", gt["p_best"])
        self.assertAlmostEqual(sum(gt["p_best"].values()), 1.0, places=6)
        self.assertGreater(gt["p_best"]["p2"], 0.95)
        self.assertFalse(gt["is_tie"])
        self.assertAlmostEqual(regret.crown_regret("p2", gt["p_best"]), 1.0 - gt["p_best"]["p2"], places=9)
        ci = gt["players"]["p2"]["ci95"]
        self.assertLessEqual(ci[0], gt["players"]["p2"]["accuracy"])
        self.assertGreaterEqual(ci[1], gt["players"]["p2"]["accuracy"])

        # Tie case: identical accuracies -> both p1 and p2 have P(best) > 0.10.
        tie_rows = regret.make_synthetic_outcomes(
            [0.50, 0.65, 0.65], n_tasks=128, samples_per_task=1, mean_tokens=2048, seed=2
        )
        gt_tie = regret.compute_ground_truth(tie_rows, bootstrap=500, seed=2)
        self.assertTrue(gt_tie["is_tie"])
        self.assertGreaterEqual(len(gt_tie["ties"]), 2)

    def test_throughput_curve_default_and_fit(self):
        """Part B: default knots, interpolation, saturation, and eval_util.jsonl fitting."""
        c = regret.ThroughputCurve()
        self.assertEqual(c.total_rate(0), 0.0)
        self.assertAlmostEqual(c.total_rate(256), 7500.0)
        self.assertAlmostEqual(c.total_rate(1024), 14500.0)
        self.assertAlmostEqual(c.total_rate(2048), 14500.0)  # saturates
        self.assertAlmostEqual(c.total_rate(640), 11000.0)  # midpoint between 256 and 1024
        self.assertAlmostEqual(c.per_seq_rate(256), 7500.0 / 256.0)

        # Fit from synthetic eval_util.jsonl matching EvalUtilSampler format.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "eval_util.jsonl"
            lines = []
            for running, tps in [(64, 3000), (128, 5000), (256, 7500), (512, 11000), (1024, 14500)] * 4:
                lines.append(
                    json.dumps(
                        {
                            "ts": "2026-12-16T00:00:00Z",
                            "elapsed_s": 10.0,
                            "gpus": {"0": {"running": running, "gen_tokens_s": tps}},
                        }
                    )
                )
            p.write_text("\n".join(lines) + "\n")
            fitted = regret.ThroughputCurve.from_eval_util([p])
            self.assertGreater(fitted.total_rate(1024), fitted.total_rate(128))
            self.assertAlmostEqual(fitted.total_rate(2048), fitted.total_rate(1024))

    def test_processor_sharing_exact_physics_and_cancellation(self):
        """Part B: exact PS completion times and in-flight cancellation."""
        # Constant aggregate throughput R(n) = 1000 tok/s for n >= 1.
        curve = regret.ThroughputCurve([(0, 0.0), (1, 1000.0)])
        srv = regret._GPUServer(0, capacity=16, curve=curve)
        r1 = regret._RunningReq(0.0, 1, 0, 0, "p1", 1, 1000)
        r2 = regret._RunningReq(0.0, 2, 0, 0, "p2", 1, 2000)
        srv.add(r1, 0.0)
        srv.add(r2, 0.0)

        # Both decode at 500 tok/s -> r1 finishes at t=2.0s.
        t1 = srv.next_completion_time(0.0)
        self.assertAlmostEqual(t1, 2.0, places=6)
        done1 = srv.pop_completed(t1)
        self.assertEqual(done1.player, "p1")

        # r2 has 1000 tok left, now decodes alone at 1000 tok/s -> finishes at t=3.0s.
        t2 = srv.next_completion_time(t1)
        self.assertAlmostEqual(t2, 3.0, places=6)

        # Cancellation test: add two requests, cancel p1 at t=3.5s -> frees slot immediately.
        r3 = regret._RunningReq(0.0, 3, 1, 0, "p1", 0, 1000)
        r4 = regret._RunningReq(0.0, 4, 1, 0, "p2", 1, 1000)
        srv.pop_completed(t2)
        srv.add(r3, 3.0)
        srv.add(r4, 3.0)
        freed = srv.cancel_player("p1", 3.5)
        self.assertEqual(freed, 1)
        self.assertEqual(srv.n_running, 1)
        # r4 decoded 250 tok during [3.0, 3.5], 750 tok left at 1000 tok/s -> finishes at 4.25s.
        self.assertAlmostEqual(srv.next_completion_time(3.5), 4.25, places=6)

    def test_max_tokens_cap_simulation(self):
        """Part B: output_tokens > M turns answer wrong (0) and caps work at M."""
        rows = [
            {"task_id": "t0", "sample": 0, "player": "p1", "correct": 1, "output_tokens": 20000},
            {"task_id": "t0", "sample": 0, "player": "p2", "correct": 1, "output_tokens": 4000},
        ]
        pool = regret.OutcomePool.from_rows(rows)
        ep = regret.ResampledEpisode(pool, seed=0, max_tokens=8192)
        c1, w1 = ep.lookup(0, 0, "p1")
        c2, w2 = ep.lookup(0, 0, "p2")
        self.assertEqual((c1, w1), (0, 8192))
        self.assertEqual((c2, w2), (1, 4000))

    def test_all_algorithms_and_cancellation(self):
        """Part C: uniform, uniform_glr, ttts, lucb, sh all crown clear winner with 0 idle slots."""
        rows = regret.make_synthetic_outcomes(
            [0.50, 0.25, 0.30, 0.35, 0.88], n_tasks=128, samples_per_task=2, mean_tokens=2048, seed=7
        )
        pool = regret.OutcomePool.from_rows(rows)
        for spec in [
            "uniform:C=256",
            "uniform_glr:C=256",
            "ttts:C=256",
            "lucb:C=256",
            "sh:C=256",
            "uniform:S=2:M=16k:C=256",
        ]:
            cfg = regret.AlgoConfig.parse(spec)
            res = regret.simulate_fixed_time(pool, cfg, time_limit_s=120.0, n_gpus=8, seed=7)
            self.assertEqual(res["crowned"], "p4", msg=f"failed on {spec}")
            self.assertGreater(res["gens_used"], 0)
            self.assertAlmostEqual(res["idle_slot_fraction"], 0.0, places=6)
            if cfg.algo in ("lucb", "sh"):
                self.assertGreater(res["cancelled"], 0)

    def test_benchmark_driver_and_not_available(self):
        """Part D: leaderboard, regret-vs-T curves, Markdown output, and N > avail handling."""
        rows = regret.make_synthetic_outcomes(
            [0.50, 0.30, 0.45, 0.60, 0.85], n_tasks=64, samples_per_task=1, mean_tokens=2048, seed=9
        )
        pool = regret.OutcomePool.from_rows(rows)
        rep = regret.run_benchmark(
            pool,
            pool,
            n_list=[4, 16],
            t_list=[1.0, 2.0],
            opt_t=2.0,
            algos=[regret.AlgoConfig.parse("uniform:C=128"), regret.AlgoConfig.parse("lucb:C=128")],
            replays=8,
            gt_bootstrap=200,
            seed=9,
            workers=1,
        )
        self.assertEqual(rep["results"]["4"]["status"], "ok")
        self.assertEqual(rep["results"]["16"]["status"], "not-available")
        self.assertEqual(len(rep["results"]["4"]["leaderboard"]), 2)
        md = regret.format_markdown(rep)
        self.assertIn("N = 4 LoRAs", md)
        self.assertIn("not-available", md)

    def test_validate_live_run_exact_match(self):
        """Part E: validate_live_run reproduces exact completed counts on a PS-generated trace."""
        curve = regret.ThroughputCurve([(0, 0.0), (1, 1000.0)])
        # Build a synthetic live trace with 1 GPU, C=2, 4 requests of 1000 tokens each:
        # Req 0 & 1 run at 500 tok/s -> finish at t=2s; Req 2 & 3 finish at t=4s.
        live_rows = [
            {"task_id": f"t{i}", "player": "p1", "output_tokens": 1000, "t_submit": 100.0, "t_done": 102.0 if i < 2 else 104.0}
            for i in range(4)
        ]
        val = regret.validate_live_run(
            live_rows,
            t_marks_min=[1.0 / 60.0, 2.5 / 60.0, 5.0 / 60.0],
            curve=curve,
            concurrency=2,
            n_gpus=1,
        )
        marks = val["marks"]
        self.assertEqual([m["actual_completed"] for m in marks], [0, 2, 4])
        self.assertEqual([m["simulated_completed"] for m in marks], [0, 2, 4])
        self.assertTrue(all(m["abs_error"] == 0 for m in marks))


if __name__ == "__main__":
    unittest.main()

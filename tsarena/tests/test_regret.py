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
        """Part C: uniform, uniform:M=.., uniform_glr, ttts:S=.., lucb:delta=.., sh:eta=2|3, two-stage, drain, prio:long."""
        rows = regret.make_synthetic_outcomes(
            [0.50, 0.25, 0.30, 0.35, 0.88], n_tasks=128, samples_per_task=2, mean_tokens=2048, seed=7
        )
        pool = regret.OutcomePool.from_rows(rows)
        for spec in [
            "uniform:C=256",
            "uniform:M=16k:C=256",
            "uniform:C=256:drain=0.5",
            "uniform:C=256:prio=long",
            "uniform:C=256:drain:0.5:prio:long",
            "uniform_glr:C=256",
            "ttts:S=1:C=256",
            "ttts:S=2:C=256",
            "lucb:delta=0.1:C=256",
            "sh:eta=2:C=256",
            "sh:eta=3:C=256",
            "two-stage:f=0.4:k=2:C=256",
        ]:
            cfg = regret.AlgoConfig.parse(spec)
            res = regret.simulate_fixed_time(pool, cfg, time_limit_s=120.0, n_gpus=8, seed=7)
            self.assertEqual(res["crowned"], "p4", msg=f"failed on {spec}")
            self.assertGreater(res["gens_used"], 0)
            self.assertGreater(res["paired_complete_tasks"], 0)
            if cfg.drain_min == 0.0:
                self.assertAlmostEqual(res["idle_slot_fraction"], 0.0, places=6)
            if cfg.algo in ("lucb", "sh", "two_stage"):
                self.assertGreater(res["cancelled"], 0)

    def test_paired_complete_crowning_ignores_unpaired_short_bias(self):
        """Paired-complete crowning ignores tasks not yet finished by all active players."""
        pol = regret.UniformPolicy(["base", "p1", "p2"], seed=0)
        # Task 0 & 1: paired-complete for both p1 and p2 -> p2 wins 2-0.
        for tid in (0, 1):
            pol.record(tid, 0, "p1", 0)
            pol.record(tid, 0, "p2", 1)
        # Tasks 2..9: ONLY p1 finished (short answers, all correct=1); p2 still in-flight.
        for tid in range(2, 10):
            pol.record(tid, 0, "p1", 1)
        self.assertEqual(pol.paired_complete_count(), 2)
        self.assertEqual(pol.crown(), "p2")

    def test_fcfs_prio_long_oldest_first(self):
        """prio=long (_FCFSServer) completes older requests ahead of newer shorter ones."""
        # Curve with R(1)=1000, R(2)=1000 -> r_max=1000 -> only oldest 1 request active at a time.
        curve = regret.ThroughputCurve([(0, 0.0), (1, 1000.0), (2, 1000.0)])
        srv = regret._FCFSServer(0, capacity=4, curve=curve)
        r_old = regret._RunningReq(0.0, 1, 0, 0, "p1", 1, 2000)
        r_new = regret._RunningReq(0.0, 2, 1, 0, "p2", 1, 500)
        srv.add(r_old, 0.0)
        srv.add(r_new, 0.0)
        # Oldest request (2000 tok) gets full 1000 tok/s and finishes first at t=2.0s.
        t1 = srv.next_completion_time(0.0)
        self.assertAlmostEqual(t1, 2.0, places=6)
        done1 = srv.pop_completed(t1)
        self.assertEqual(done1.req_id, 1)
        # Now r_new (500 tok) runs at 1000 tok/s and finishes at t=2.5s.
        t2 = srv.next_completion_time(t1)
        self.assertAlmostEqual(t2, 2.5, places=6)
        done2 = srv.pop_completed(t2)
        self.assertEqual(done2.req_id, 2)

    def test_world_sampling_crn_monotonicity_extra_samples_and_holdout(self):
        """World-sampling regret, SE, floors, paired-complete, CRN monotonicity, extra-S, holdout."""
        rows = regret.make_synthetic_outcomes(
            [0.50, 0.30, 0.45, 0.60, 0.82], n_tasks=128, samples_per_task=2, mean_tokens=2048, seed=9
        )
        pool = regret.OutcomePool.from_rows(rows)
        rep = regret.run_benchmark(
            pool,
            n_list=[4, 16],
            t_list=[1.0, 3.0, 6.0],
            opt_t=3.0,
            algos=[
                regret.AlgoConfig.parse("uniform:C=128"),
                regret.AlgoConfig.parse("uniform:S=4:C=128"),
                regret.AlgoConfig.parse("two-stage:f=0.4:k=2:C=128"),
            ],
            replays=30,
            gt_bootstrap=200,
            gt_holdout=0.5,
            seed=9,
            workers=1,
        )
        r4 = rep["results"]["4"]
        self.assertEqual(r4["status"], "ok")
        self.assertEqual(rep["results"]["16"]["status"], "not-available")
        self.assertEqual(r4["infinite_data_floor"], 0.0)
        self.assertIn("unweighted_full_data_regret", r4)
        self.assertIn("unweighted_full_data_regret_se", r4)

        # Holdout split is also present and disjoint.
        h4 = rep["holdout_results"]["4"]
        self.assertEqual(h4["status"], "ok")
        self.assertEqual(h4["sim_tasks"] + h4["gt_tasks"], 128)

        # Extra-sample resampling flag: S=1 -> False, S=4 on 2-sample data -> True.
        by_algo = {row["algo"]: row for row in r4["leaderboard"]}
        self.assertFalse(by_algo["uniform:C=128"]["resampled_extra_samples"])
        self.assertTrue(by_algo["uniform:S=4:C=128"]["resampled_extra_samples"])
        self.assertIn("regret", by_algo["uniform:C=128"])
        self.assertIn("regret_se", by_algo["uniform:C=128"])
        self.assertIn("posterior_regret", by_algo["uniform:C=128"])
        self.assertGreater(by_algo["uniform:C=128"]["mean_paired_complete_tasks"], 0.0)

        # Monotonicity sanity: uniform regret at T=6m <= regret at T=1m (+ small MC tolerance).
        u_curve = r4["curves"]["uniform:C=128"]
        self.assertLessEqual(u_curve[-1]["regret"], u_curve[0]["regret"] + 0.05)

        md = regret.format_markdown(rep)
        self.assertIn("Infinite-data floor", md)
        self.assertIn("Unweighted full-data crown regret", md)
        self.assertIn("Paired-Complete", md)
        self.assertIn("Preempts", md)
        self.assertIn("Peak KV%", md)
        self.assertIn("Holdout split", md)
        self.assertIn("not-available", md)

    def test_kv_capacity_preemption_and_task_priority(self):
        """KV block cap triggers recompute preemptions; prio=task preempts highest task_idx first."""
        # Small KV cap: 10 blocks x 100 tokens (+1 mamba block/seq).
        # At prompt=100, start_blocks=2; after 500 generated tokens -> 7 blocks.
        kv = regret.KVCapacity(num_gpu_blocks=10, block_size=100, mamba_blocks_per_seq=1, default_prompt_tokens=100)
        self.assertEqual(kv.blocks_for(100, 0), 2)
        self.assertEqual(kv.blocks_for(100, 500), 7)

        curve = regret.ThroughputCurve([(0, 0.0), (1, 1000.0), (4, 1000.0)])
        srv = regret._KVGPUServer(0, capacity=4, curve=curve, kv=kv, prio="task")
        # Add task 10 first (older req_id=1), then task 2 second (newer req_id=2).
        # Under prio=task, task 2 has HIGHER priority (lower task_idx) so task 10 must be preempted!
        r_low_prio = regret._RunningReq(0.0, 1, 10, 0, "p1", 1, 800, prompt_tokens=100)
        r_high_prio = regret._RunningReq(0.0, 2, 2, 0, "p2", 1, 800, prompt_tokens=100)
        srv.add(r_low_prio, 0.0)
        srv.add(r_high_prio, 0.0)

        t = 0.0
        completed = []
        for _ in range(50):
            tn = srv.next_completion_time(t)
            if tn == float("inf"):
                break
            t = tn
            done = srv.pop_completed(t)
            if done is not None:
                completed.append(done.task_idx)
        # Task 2 must finish BEFORE task 10 because task 10 was preempted when KV filled!
        self.assertGreater(srv.preemptions, 0)
        self.assertEqual(completed, [2, 10])

    def test_kv_peak_tracking_at_low_concurrency(self):
        """Regression test: C=128 with ~27k-token sequences must report >20% peak KV, not 1.8%."""
        kv = regret.KVCapacity()  # B300 fp8: 13906 blocks x 1056 tokens
        curve = regret.ThroughputCurve([(0, 0.0), (128, 128 * 50.0)])
        srv = regret._KVGPUServer(0, capacity=128, curve=curve, kv=kv, prio="none")
        for i in range(128):
            srv.add(regret._RunningReq(0.0, i + 1, i, 0, "p1", 1, 27000, prompt_tokens=1024), 0.0)
        # Advance through ~500s (25k tokens/seq -> ~26 blocks/seq -> 128*26/13906 ~= 23.9%).
        t = 0.0
        while t < 500.0:
            tn = srv.next_completion_time(t)
            if tn > 500.0:
                srv.sync_kv(500.0)
                break
            t = tn
            srv.pop_completed(t)
        peak_util = srv.peak_blocks_used / kv.num_gpu_blocks
        self.assertGreater(peak_util, 0.20)
        self.assertLess(peak_util, 0.35)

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

    def test_none_policy_drop_task_vs_wrong(self):
        rows = [
            {"task_id": "t0", "player": "base", "sample": 0, "correct": 1, "output_tokens": 100},
            {"task_id": "t0", "player": "p1", "sample": 0, "correct": 1, "output_tokens": 100},
            {"task_id": "t0", "player": "p2", "sample": 0, "correct": 0, "output_tokens": 100},
            # t1 has a grader timeout (correct=None) for p2
            {"task_id": "t1", "player": "base", "sample": 0, "correct": 1, "output_tokens": 100},
            {"task_id": "t1", "player": "p1", "sample": 0, "correct": 1, "output_tokens": 100},
            {"task_id": "t1", "player": "p2", "sample": 0, "correct": None, "error": "grader-timeout", "output_tokens": 100},
        ]
        pool_drop = regret.OutcomePool.from_rows(rows)  # default = drop_task
        self.assertEqual(pool_drop.none_policy, "drop_task")
        self.assertEqual(pool_drop.dropped_none_tasks, 1)
        self.assertEqual(pool_drop.task_ids, ["t0"])

        pool_wrong = regret.OutcomePool.from_rows(rows, none_policy="wrong")
        self.assertEqual(pool_wrong.dropped_none_tasks, 0)
        self.assertEqual(pool_wrong.task_ids, ["t0", "t1"])
        self.assertEqual(pool_wrong.task_records[1]["p2"][0][1], 0)

        # Policy-level paired-complete also drops units where any active candidate has None.
        pol = regret.UniformPolicy(["base", "p1", "p2"], base_player="base", seed=0)
        pol.record(0, 0, "p1", 1)
        pol.record(0, 0, "p2", 0)
        pol.record(1, 0, "p1", 1)
        pol.record(1, 0, "p2", None)
        self.assertEqual(pol.paired_complete_count(), 1)

    def test_grade_jobs_with_timeout_retry(self):
        from types import SimpleNamespace
        from tsarena.pod.run_pod import grade_jobs_with_timeout_retry

        calls = []

        class FakeGrader:
            def grade_many(self, jobs):
                calls.append(len(jobs))
                if len(calls) == 1:
                    return [
                        SimpleNamespace(code="C", reward=1, rule="ok"),
                        SimpleNamespace(code="E", reward=0, rule="grader-timeout"),
                        SimpleNamespace(code="E", reward=0, rule="grader-error"),
                        SimpleNamespace(code="E", reward=0, rule="grader-timeout"),
                    ]
                # Retry returns one recovered grade and one persistent timeout.
                return [
                    SimpleNamespace(code="C", reward=1, rule="ok"),
                    SimpleNamespace(code="E", reward=0, rule="grader-timeout"),
                ]

        jobs = [("t0", "a0", False), ("t1", "a1", False), ("t2", "a2", False), ("t3", "a3", False)]
        out = grade_jobs_with_timeout_retry(FakeGrader(), jobs)
        self.assertEqual(calls, [4, 2])
        self.assertEqual([(g.code, g.reward, g.rule) for g in out], [
            ("C", 1, "ok"),
            ("C", 1, "ok"),
            ("E", 0, "grader-error"),
            ("E", 0, "grader-timeout"),
        ])

    def test_mtp_k2_curve_and_scoring_rules(self):
        base = regret.ThroughputCurve([(0.0, 0.0), (16.0, 1000.0), (384.0, 9000.0)])
        mtp = base.with_mtp_k2()
        # Tail speedup ~1.705x at C=16, load speedup ~1.304x at C=384 (calibrated to live v1).
        self.assertAlmostEqual(mtp.total_rate(16) / base.total_rate(16), 1.705, delta=0.02)
        self.assertAlmostEqual(mtp.total_rate(384) / base.total_rate(384), 1.304, delta=0.02)

        # All pluggable scoring rules run cleanly via AlgoConfig.parse + simulate_fixed_time.
        rows = regret.make_synthetic_outcomes([0.50, 0.55, 0.70], n_tasks=64, samples_per_task=1, seed=3)
        pool = regret.OutcomePool.from_rows(rows)
        for mode in ("bt", "mean", "lfe", "surv", "surv1", "tok", "surv_tok"):
            cfg = regret.AlgoConfig.parse(f"uniform:C=16:mtp=2:score={mode}")
            res = regret.simulate_fixed_time(pool, cfg, time_limit_s=120.0, seed=1)
            self.assertIn(res["crowned"], pool.batch_players)

        # ElimPolicy eliminates clearly weaker players and still crowns a valid batch.
        ecfg = regret.AlgoConfig.parse("elim:z=1.5:min=16:C=16:mtp=2:nobase=1")
        eres = regret.simulate_fixed_time(pool, ecfg, time_limit_s=180.0, seed=1)
        self.assertIn(eres["crowned"], pool.batch_players)

    def test_lora_throughput_factor_and_sharded_layout(self):
        # Anchors: <=9 LoRAs -> 1.0, 49 LoRAs -> 0.45, monotone decreasing in log N.
        self.assertAlmostEqual(regret.lora_throughput_factor(1), 1.0, places=6)
        self.assertAlmostEqual(regret.lora_throughput_factor(9), 1.0, places=6)
        self.assertAlmostEqual(regret.lora_throughput_factor(49), 0.45, places=6)
        f16 = regret.lora_throughput_factor(16)
        f32 = regret.lora_throughput_factor(32)
        f64 = regret.lora_throughput_factor(64)
        self.assertTrue(1.0 > f16 > f32 > 0.45 > f64 >= 0.25)

        # At N=48 (+base=49), sharded layout (shards=8 -> ~6 players/GPU -> 1.0x)
        # must complete far more generations than shared layout (49 players/GPU -> 0.45x).
        accs = [0.60] + [0.55 + 0.15 * (i / 47.0) for i in range(48)]
        rows = regret.make_synthetic_outcomes(accs, n_tasks=64, samples_per_task=1, mean_tokens=4096.0, seed=5)
        pool = regret.OutcomePool.from_rows(rows)
        curve = regret.ThroughputCurve([(0.0, 0.0), (32.0, 4000.0)])
        cfg_shared = regret.AlgoConfig.parse("uniform:C=32:layout=shared")
        cfg_shard = regret.AlgoConfig.parse("uniform:C=32:layout=shard")
        self.assertEqual(cfg_shared.shards, 1)
        self.assertEqual(cfg_shard.shards, 8)
        res_shared = regret.simulate_fixed_time(pool, cfg_shared, time_limit_s=300.0, curve=curve, seed=1)
        res_shard = regret.simulate_fixed_time(pool, cfg_shard, time_limit_s=300.0, curve=curve, seed=1)
        self.assertGreater(res_shard["gens_used"], int(res_shared["gens_used"] * 1.6))
        self.assertIn(res_shard["crowned"], pool.batch_players)

        # Also verify ElimPolicy works cleanly under sharded layout.
        cfg_elim_shard = regret.AlgoConfig.parse("elim:z=1.5:min=8:C=32:shards=4:score=surv1")
        res_es = regret.simulate_fixed_time(pool, cfg_elim_shard, time_limit_s=300.0, curve=curve, seed=1)
        self.assertIn(res_es["crowned"], pool.batch_players)

    def test_mtp_k2_64k_measured_and_two_box_sharding(self):
        c64 = regret.ThroughputCurve.mtp_k2_64k_measured()
        # 8-GPU pooled measured median at C=320 is ~10.89k tok/s/GPU.
        self.assertAlmostEqual(c64.total_rate(320), 10890.0, delta=10.0)
        self.assertGreater(c64.total_rate(320), c64.total_rate(258))

        # 2 boxes (n_gpus=16) with shards=4 completes ~2x gens vs 1 box (n_gpus=8).
        accs = [0.62] + [0.60 + 0.06 * (i / 31.0) for i in range(32)]
        rows = regret.make_synthetic_outcomes(accs, n_tasks=64, samples_per_task=1, mean_tokens=4096.0, seed=9)
        pool = regret.OutcomePool.from_rows(rows)
        cfg = regret.AlgoConfig.parse("uniform:C=32:shards=4:score=surv1b")
        res_1box = regret.simulate_fixed_time(pool, cfg, time_limit_s=180.0, curve=c64, n_gpus=8, seed=1)
        res_2box = regret.simulate_fixed_time(pool, cfg, time_limit_s=180.0, curve=c64, n_gpus=16, seed=1)
        self.assertGreater(res_2box["gens_used"], int(res_1box["gens_used"] * 1.7))
        self.assertIn(res_2box["crowned"], pool.batch_players)


if __name__ == "__main__":
    unittest.main()

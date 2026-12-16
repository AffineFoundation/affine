"""CPU unit tests for tsarena.duel, tsarena.replay, and tsarena.sim duel mode."""

import asyncio
import json
import random
import tempfile
import unittest
from pathlib import Path

from tsarena import duel, replay, sim


def _synth_outcomes(accs, k, seed=0):
    rng = random.Random(seed)
    names = ["base"] + [f"p{i}" for i in range(1, len(accs))]
    by_key = {}
    rows = []
    for tid in range(k):
        for p, a in zip(names, accs):
            row = {
                "task_id": tid,
                "kind": "math",
                "gpu": tid % 8,
                "player": p,
                "correct": int(rng.random() < a),
                "finish_reason": "stop",
                "output_tokens": 100 + (tid % 50),
                "latency_s": 1.0,
                "error": None,
            }
            by_key[(tid, p)] = row
            rows.append(row)
    return names, by_key, rows


def _drive(sched, by_key):
    while not sched.done():
        tids, players = sched.next_wave()
        if not tids:
            break
        sched.record([by_key[(tid, p)] for tid in tids for p in players])
    return sched.state()


class DuelTests(unittest.TestCase):
    def test_discordant_only_invariance(self):
        """Both-right (1,1) and both-wrong (0,0) pairs carry zero information."""
        players = ["base", "p1", "p2"]
        base_rows = []
        # 20 discordant tasks (p1 beats p2 15-5, base splits)
        for t in range(20):
            base_rows.append({"task_id": t, "player": "base", "correct": t % 2})
            base_rows.append({"task_id": t, "player": "p1", "correct": int(t < 15)})
            base_rows.append({"task_id": t, "player": "p2", "correct": int(t >= 15)})

        extra_rows = list(base_rows)
        # Add 100 all-right (1,1,1) and 100 all-wrong (0,0,0) draw tasks.
        for t in range(20, 120):
            for p in players:
                extra_rows.append({"task_id": t, "player": p, "correct": 1})
        for t in range(120, 220):
            for p in players:
                extra_rows.append({"task_id": t, "player": p, "correct": 0})

        w1, s1 = duel.paired_advantage_winner(base_rows, players)
        w2, s2 = duel.paired_advantage_winner(extra_rows, players)
        self.assertEqual(w1, w2)
        self.assertEqual(w1, "p1")
        for p in players:
            self.assertAlmostEqual(s1[p]["theta"], s2[p]["theta"], places=9)
            self.assertAlmostEqual(s1[p]["sigma"], s2[p]["sigma"], places=9)
            self.assertEqual(s1[p]["discordant_wins"], s2[p]["discordant_wins"])
            self.assertEqual(s1[p]["discordant_losses"], s2[p]["discordant_losses"])
            self.assertGreater(s2[p]["draws"], s1[p]["draws"])

    def test_retires_clearly_worse_and_stops_early(self):
        """Clearly-worse contenders are eliminated and clear winner triggers GLR stop."""
        names, by_key, _ = _synth_outcomes([0.55, 0.20, 0.25, 0.90], k=1024, seed=7)
        sched = duel.DuelScheduler(range(1024), names, wave_size=64, delta=0.05, min_waves=2, seed=7)
        st = _drive(sched, by_key)
        self.assertEqual(sched.winner(), "p3")
        self.assertEqual(st["stop_reason"], "glr_stop")
        self.assertIn("p1", st["retired"])
        self.assertIn("p2", st["retired"])
        self.assertNotIn("p3", st["retired"])
        self.assertNotIn("base", st["retired"])
        self.assertLess(st["generations_used"], st["generations_full"] // 3)

    def test_keeps_close_contenders(self):
        """Equal-strength contenders are not falsely eliminated early."""
        names, by_key, _ = _synth_outcomes([0.60, 0.65, 0.65], k=256, seed=11)
        sched = duel.DuelScheduler(range(256), names, wave_size=64, delta=0.05, min_waves=2, seed=11)
        # Run 2 waves (128 tasks) and verify both p1 and p2 remain surviving.
        for _ in range(2):
            tids, players = sched.next_wave()
            sched.record([by_key[(t, p)] for t in tids for p in players])
        st = sched.state()
        self.assertEqual(set(st["surviving_batches"]), {"p1", "p2"})
        self.assertFalse(sched.done())

    def test_never_crowns_base(self):
        """Base stays a reference player only, even when it has 100% accuracy."""
        names, by_key, _ = _synth_outcomes([1.00, 0.25, 0.60], k=512, seed=3)
        sched = duel.DuelScheduler(range(512), names, wave_size=64, delta=0.05, min_waves=2, seed=3)
        waves_seen = []
        while not sched.done():
            tids, players = sched.next_wave()
            if not tids:
                break
            self.assertIn("base", players)
            waves_seen.append(players)
            sched.record([by_key[(t, p)] for t in tids for p in players])
        self.assertEqual(sched.winner(), "p2")
        self.assertNotEqual(sched.winner(), "base")
        self.assertNotIn("base", sched.state()["retired"])
        self.assertGreaterEqual(len(waves_seen), 2)

    def test_deterministic_given_seed(self):
        """Identical seed + outcomes produce identical states and winners."""
        names, by_key, _ = _synth_outcomes([0.55, 0.50, 0.55, 0.60, 0.66, 0.70], k=512, seed=99)
        s1 = duel.DuelScheduler(range(512), names, wave_size=64, delta=0.05, min_waves=2, seed=123)
        s2 = duel.DuelScheduler(range(512), names, wave_size=64, delta=0.05, min_waves=2, seed=123)
        st1 = _drive(s1, by_key)
        st2 = _drive(s2, by_key)
        self.assertEqual(s1.winner(), s2.winner())
        self.assertEqual(st1, st2)

    def test_task_selection_favors_middle_and_skips_extremes(self):
        """Middle-difficulty tasks are selected first; all-solve / none-solve are skipped."""
        task_ids = list(range(20))
        priors = {}
        for t in range(0, 6):
            priors[t] = 0.0  # none-solve -> skip
        for t in range(6, 12):
            priors[t] = 1.0  # all-solve -> skip
        for t in range(12, 16):
            priors[t] = 0.2  # moderate
        for t in range(16, 20):
            priors[t] = 0.5  # peak split score

        sched = duel.DuelScheduler(
            task_ids,
            ["base", "p1", "p2"],
            wave_size=4,
            min_waves=1,
            task_priors=priors,
            seed=0,
        )
        wave1_tasks, _ = sched.next_wave()
        self.assertEqual(wave1_tasks, [16, 17, 18, 19])
        # Record wave 1 and check wave 2 gets the moderate tasks, then stops (skipping extremes).
        sched.record(
            [{"task_id": t, "player": p, "correct": int(p == "p1")} for t in wave1_tasks for p in ("base", "p1", "p2")]
        )
        wave2_tasks, _ = sched.next_wave()
        self.assertEqual(wave2_tasks, [12, 13, 14, 15])
        sched.record(
            [{"task_id": t, "player": p, "correct": int(p == "p1")} for t in wave2_tasks for p in ("base", "p1", "p2")]
        )
        wave3_tasks, _ = sched.next_wave()
        self.assertEqual(wave3_tasks, [])
        self.assertTrue(sched.done())
        self.assertEqual(sched.state()["skipped_tasks"], 12)

    def test_successive_halving_when_n_gt_8(self):
        """With N=16 batches, wave 1 runs halving down to 8, then enters duel phase."""
        accs = [0.55] + [0.40 + 0.03 * i for i in range(16)]
        names, by_key, _ = _synth_outcomes(accs, k=512, seed=19)
        sched = duel.DuelScheduler(range(512), names, wave_size=64, delta=0.05, min_waves=2, seed=19)
        self.assertEqual(sched.state()["phase"], "halving")
        tids, players = sched.next_wave()
        self.assertEqual(len(players), 17)  # base + all 16 batches
        st1 = sched.record([by_key[(t, p)] for t in tids for p in players])
        self.assertEqual(st1["phase"], "duel")
        self.assertEqual(len(st1["surviving_batches"]), 8)
        self.assertEqual(len(st1["newly_retired"]), 8)
        self.assertNotIn("base", st1["retired"])

    def test_run_duel_waves_hook(self):
        """Async run_duel_waves drives waves and fires on_retire for retired LoRAs only."""
        names, by_key, _ = _synth_outcomes([0.55, 0.15, 0.90], k=512, seed=5)
        sched = duel.DuelScheduler(range(512), names, wave_size=64, delta=0.05, min_waves=2, seed=5)
        unloaded = []
        waves = []

        async def run_wave(tids, active):
            return [by_key[(t, p)] for t in tids for p in active]

        async def on_retire(retired):
            unloaded.extend(retired)

        st = asyncio.run(
            duel.run_duel_waves(sched, run_wave, on_retire=on_retire, on_wave=waves.append)
        )
        self.assertTrue(st["done"])
        self.assertEqual(sched.winner(), "p2")
        self.assertEqual(unloaded, ["p1"])
        self.assertNotIn("base", unloaded)
        self.assertEqual(len(waves), st["wave"])

    def test_replay_file_and_stability(self):
        """replay.py computes savings, GPU-min saved, bootstrap flip rate, and split-half."""
        _, _, rows = _synth_outcomes([0.55, 0.30, 0.50, 0.85], k=256, seed=13)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            outcomes_path = p / "outcomes.jsonl"
            outcomes_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            timings = {"phases": {f"gpu/{g}": {"duration_s": 120.0} for g in range(8)}}
            (p / "timings.json").write_text(json.dumps(timings))

            res = replay.replay_file(
                outcomes_path,
                wave_size=64,
                delta=0.05,
                min_waves=2,
                seed=0,
                bootstrap=20,
                splits=20,
            )
            self.assertEqual(res["full_winner"], "p3")
            self.assertEqual(res["duel_winner"], "p3")
            self.assertTrue(res["same_winner_as_full"])
            self.assertLess(res["generations_used"], res["generations_full"])
            self.assertGreater(res["token_saved_fraction"], 0.0)
            self.assertAlmostEqual(res["full_gpu_minutes"], 16.0, places=6)
            self.assertGreater(res["estimated_gpu_minutes_saved"], 0.0)
            self.assertEqual(res["bootstrap"]["replays"], 20)
            self.assertLessEqual(res["bootstrap"]["winner_flip_rate"], 0.1)
            self.assertEqual(res["split_half"]["splits"], 20)
            self.assertGreaterEqual(res["split_half"]["duel_agreement"], 0.9)

    def test_sim_compare_duel_smoke(self):
        res = sim.compare_duel(
            [0.55, 0.35, 0.55, 0.80],
            k=256,
            epochs=10,
            wave_size=64,
            delta=0.05,
            min_waves=2,
            seed=0,
            workers=1,
        )
        self.assertEqual(res["batches"], 3)
        self.assertGreater(res["generations_saved_fraction"], 0.0)
        self.assertGreaterEqual(res["p_duel_correct"], 0.9)
        self.assertGreaterEqual(res["agreement_with_full"], 0.9)


if __name__ == "__main__":
    unittest.main()

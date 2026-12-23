import unittest
from sn120_v2.continuous_scoring import estimate, payout


class Estimates(unittest.TestCase):
    def test_partial_pooling(self):
        # Reference moments from independent linear-grid integration over spread.
        history = {i: [(v, 0.0001, 100)] for i, v in enumerate([-.02, 0, .02])}
        r = estimate(history)
        self.assertAlmostEqual(r[2]["network_mean"], 0)
        self.assertAlmostEqual(r[2]["network_sd"], .01764602)
        self.assertAlmostEqual(r[2]["mean"], .01312792)
        self.assertAlmostEqual(r[2]["posterior_sd"], .01002993)

    def test_smaller_sample_shrinks_more(self):
        r = estimate({"small": [(.05, .002, 50)], "large": [(.05, .0002, 500)],
                      "loss": [(-.07, .0002, 500)], "tie": [(0, 0, 500)]})
        self.assertGreater(r["tie"]["posterior_sd"], 0)

    def test_no_spread_or_history(self):
        self.assertEqual(estimate({}), {})
        rows = [(0, 0, 200)]
        result = estimate({"a": rows, "b": rows})
        self.assertGreater(result["a"]["network_sd"], 0)
        self.assertGreater(result["a"]["posterior_sd"], 0)

    def test_small_spread_retains_distinct_estimates(self):
        rows = {i: [(i * .0001 - .003, .001, 200)] for i in range(20)}
        r = estimate(rows)
        self.assertGreater(r[19]["mean"], r[0]["mean"])
        self.assertTrue(all(v["posterior_sd"] > 0 for v in r.values()))

    def test_singleton_keeps_sampling_variance(self):
        r = estimate({"one": [(.02, .0025, 100)]})["one"]
        self.assertAlmostEqual(r["posterior_sd"], .05)
        self.assertAlmostEqual(r["mean"], .02)

    def test_variable_batches(self):
        r = estimate({"a": [(.10, .0001, 500), (-.10, .0001, 500)]})
        self.assertAlmostEqual(r["a"]["batch_sd"]**2, .0199)
        self.assertEqual(r["a"]["samples"], 1000)
        self.assertEqual(r["a"]["n"], 2)


class Clipping(unittest.TestCase):
    def rows(self, gains):
        return [dict(hotkey=str(i), samples=50, last=i, mean=v) for i,v in enumerate(gains)]

    def test_total_collapse(self):
        for value in (0, -.01):
            history = {str(i): [(value, .001, 50)] for i in range(53)}
            fitted = estimate(history)
            rows = [dict(hotkey=k, last=int(k), **v) for k,v in fitted.items()]
            ranked, weights = payout(rows)
            self.assertEqual(len(weights), 10)
            for weight in weights.values():
                self.assertAlmostEqual(weight, .1)
            self.assertEqual(len({r["mean"] for r in ranked}), 1)

    def test_ties_and_backfill(self):
        rows = self.rows([0]*8)
        rows[7]["samples"] = 500
        self.assertEqual(list(payout(rows)[1]), ["7","0","1","2","3","4","5","6"])
        self.assertEqual(list(payout(rows, set("123456"))[1]), list("123456"))
        self.assertEqual(len(payout(rows, set("12"))[1]), 2)
        self.assertEqual(payout(rows, set())[1], {"burn":1.0})

    def test_clips_only_when_needed(self):
        rows = self.rows([.04,.01,0,-.01,-.02,-.03,-.04,-.05,-.06,-.07,-.08])
        ranked, weights = payout(rows)
        self.assertAlmostEqual(ranked[0]["score"], .12)
        self.assertAlmostEqual(ranked[9]["score"], .01)
        self.assertEqual(ranked[10]["score"], 0)
        self.assertAlmostEqual(weights["0"]/weights["9"], 144)
        self.assertEqual(len(payout(self.rows([.01]*12))[1]),10)

    def test_extreme_weights_survive_rounding(self):
        for n in range(1,65):
            for gains in ([1]+[1e-15]*(n-1), [0]*n, [-.1]*n,
                          [1-i*.25 for i in range(n)]):
                _,w = payout(self.rows(gains))
                self.assertAlmostEqual(sum(w.values()),1)
                self.assertEqual(sum(int(x*65535)>0 for x in w.values()),min(n,10))


if __name__ == "__main__":
    unittest.main()

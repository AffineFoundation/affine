import unittest
from sn120_v2.continuous_scoring import estimate


class Estimates(unittest.TestCase):
    def test_partial_pooling(self):
        # Equal sampling variance makes the REML fit analytically checkable.
        history = {i: [(v, 0.0001, 100)] for i, v in enumerate([-.02, 0, .02])}
        r = estimate(history)
        self.assertAlmostEqual(r[2]["network_mean"], 0)
        self.assertAlmostEqual(r[2]["network_sd"]**2, .0003)
        self.assertAlmostEqual(r[2]["mean"], .015)
        self.assertAlmostEqual(r[2]["posterior_sd"]**2, .000075)
        self.assertEqual(r[2]["score"], r[2]["mean"])
        self.assertEqual(r[0]["score"], 0)

    def test_smaller_sample_shrinks_more(self):
        r = estimate({"small": [(.05, .002, 50)], "large": [(.05, .0002, 500)],
                      "loss": [(-.07, .0002, 500)], "tie": [(0, 0, 500)]})
        self.assertLess(r["small"]["score"], r["large"]["score"])
        self.assertGreater(r["tie"]["posterior_sd"], 0)

    def test_no_spread_or_history(self):
        self.assertEqual(estimate({}), {})
        rows = [(0, 0, 200)]
        self.assertEqual(estimate({"a": rows})["a"]["score"], 0)
        result = estimate({"a": rows, "b": rows})
        self.assertEqual(result["a"]["network_sd"], 0)
        self.assertEqual(result["b"]["score"], 0)

    def test_variable_batches(self):
        r = estimate({"a": [(.10, .0001, 500), (-.10, .0001, 500)]})
        self.assertAlmostEqual(r["a"]["batch_sd"]**2, .0199)
        self.assertEqual(r["a"]["samples"], 1000)
        self.assertEqual(r["a"]["n"], 2)
        self.assertEqual(r["a"]["score"], 0)


if __name__ == "__main__":
    unittest.main()

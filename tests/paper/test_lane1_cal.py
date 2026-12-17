import unittest
import x_ranking as xr


class TestLane1Cal(unittest.TestCase):
    def test_sum_and_ratio(self):
        tri = [(i + 1) / 7260 for i in range(120)]
        pw = [sum(p for perm, p in zip(xr.MODEL_PERMS, tri) if perm[0] == str(l)) for l in range(1, 7)]
        t, p = xr._calibrate_lane1(tri, pw)
        self.assertAlmostEqual(sum(t), 1.0, places=9)
        self.assertAlmostEqual(sum(p), 1.0, places=9)
        # 1号艇以外の艇どうしの比は変わらない
        self.assertAlmostEqual(p[2] / p[1], pw[2] / pw[1], places=9)

    def test_monotone(self):
        xs = [i / 1000 for i in range(1, 999)]
        ys = [xr._lane1_cal(v) for v in xs]
        self.assertTrue(all(b > a for a, b in zip(ys, ys[1:])))

    def test_band(self):
        self.assertGreater(xr._lane1_cal(0.26), 0.27)
        self.assertLess(abs(xr._lane1_cal(0.70) - 0.70), 0.005)

    def test_bad_input(self):
        self.assertEqual(xr._calibrate_lane1([0.1] * 3, None), ([0.1] * 3, None))


if __name__ == "__main__":
    unittest.main()

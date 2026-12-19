import unittest
import x_ranking as xr


class TestMotorSwaps(unittest.TestCase):
    def test_detect(self):
        seen = {(9, m): {"motor_2rate": 0.0 if m < 5 else 35.0} for m in range(1, 9)}   # 8基中4基が0% → 半分
        sw = {"09": "20251222"}
        self.assertEqual(xr.detect_motor_swaps(seen, "20261210", sw), ["09"])
        self.assertEqual(sw["09"], "20261210")
        # 60日以内はもう一度は数えない
        self.assertEqual(xr.detect_motor_swaps(seen, "20261215", sw), [])

    def test_not_enough(self):
        seen = {(5, m): {"motor_2rate": 0.0 if m < 3 else 35.0} for m in range(1, 9)}
        self.assertEqual(xr.detect_motor_swaps(seen, "20261210", {}), [])

    def test_filter(self):
        h = {(9, 12): [{"date": "20261201", "place": "1"}, {"date": "20261211", "place": "2"}],
             (5, 12): [{"date": "20261201", "place": "1"}]}
        out = xr.history_after_swaps(h, {"09": "20261210"})
        self.assertEqual([r["date"] for r in out[(9, 12)]], ["20261211"])
        self.assertEqual(len(out[(5, 12)]), 1)


if __name__ == "__main__":
    unittest.main()

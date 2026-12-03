"""x_paper_check（AI成績＝新聞の答え合わせ）のテスト。ネットは使わない。"""
import json
import unittest

import x_paper_check as p


def _k():
    races = {(1, 1): {"winner": 1, "payout": 1200}, (1, 2): {"winner": 3, "payout": 25000},
             (1, 3): {"winner": None, "payout": None}, (2, 1): {"winner": 4, "payout": 8000}}
    motors = {(1, 10): [(1, 1), (2, 5)], (2, 20): [(1, 2), (5, None)]}
    return {"races": races, "motors": motors}


PAPER = {"danger": {"count": 3, "races": [{"venue_num": 1, "race": 1}, {"venue_num": 1, "race": 2},
                                           {"venue_num": 1, "race": 3}]},
         "manshuu": {"count": 2, "races": [{"venue_num": 1, "race": 2}, {"venue_num": 2, "race": 1}],
                     "top10": [{"venue_num": 1, "race": 2}]},
         "hot_motor": [{"venue_num": 1, "motor_no": 10, "races": [1, 2]}],
         "awakening_motor": [{"venue_num": 2, "motor_no": 20, "races": []}]}


class TestCheck(unittest.TestCase):
    def test_counts(self):
        r = p.check_day("20261201", PAPER, _k())
        self.assertEqual(r["status"], "ok")
        self.assertEqual((r["danger_all"]["hit"], r["danger_all"]["done"], r["danger_all"]["no_result"]), (1, 2, 1))
        self.assertEqual((r["manshuu_all"]["hit"], r["manshuu_all"]["done"]), (1, 2))
        self.assertEqual((r["manshuu_top10"]["hit"], r["manshuu_top10"]["done"]), (1, 1))
        self.assertEqual((r["hot_motor"]["top3"], r["hot_motor"]["runs"]), (1, 2))
        self.assertEqual((r["awakening_motor"]["top3"], r["awakening_motor"]["runs"]), (1, 1))  # 欠場は数えない
        self.assertEqual(r["base"]["races"], 3)
        subject, body = p.format_report(r)
        self.assertIn("1/2", body)

    def test_invalid_and_missing(self):
        self.assertEqual(p.check_day("20261202", dict(PAPER, invalid="古い"), _k())["status"], "invalid")
        self.assertEqual(p.check_day("20261202", None, _k())["status"], "no_paper")
        self.assertEqual(p.check_day("20261202", PAPER, None)["status"], "no_result")
        old = {k: v for k, v in PAPER.items() if "motor" not in k}
        r = p.check_day("20261201", old, _k())
        self.assertIsNone(r["hot_motor"])
        p.format_report(r)

    def test_same_as_previous_day_is_invalid(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "daily_stats.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"20261201": PAPER, "20261202": PAPER}, f)
            r = p.run_check("20261202", stats_path=path, opener=lambda u: (_ for _ in ()).throw(AssertionError))
            self.assertEqual(r["status"], "invalid")


if __name__ == "__main__":
    unittest.main()

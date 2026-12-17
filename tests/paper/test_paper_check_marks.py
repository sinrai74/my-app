import unittest
import x_paper_check as pc


class TestMarks(unittest.TestCase):
    def test_marks(self):
        races = {(15, 5): {"winner": 3, "payout": 11610, "top3": [3, 2, 1]},
                 (1, 1): {"winner": 1, "payout": 1000, "top3": [1, 4, 5]}}
        items = [{"venue_num": 15, "race": 5, "rank": 1, "marks": [{"mark": "◎", "lane": 3, "top1": 26.1},
                                                                    {"mark": "○", "lane": 6, "top1": 20.0}]},
                 {"venue_num": 1, "race": 1, "rank": 11, "marks": [{"mark": "◎", "lane": 4, "top1": 30.0}]}]
        r = pc._check_marks(items, races)
        self.assertEqual(r["top10"]["◎"]["win"], 1)
        self.assertEqual(r["top10"]["◎"]["n"], 1)
        self.assertEqual(r["all"]["◎"]["n"], 2)
        self.assertEqual(r["all"]["◎"]["top3"], 2)
        self.assertEqual(r["all"]["○"]["top3"], 0)
        self.assertAlmostEqual(r["all"]["◎"]["exp"], 28.1)

    def test_key(self):
        races = {(15, 5): {"winner": 3, "payout": 11610, "top3": [3, 2, 1]}}
        r = pc._check_key_racer([{"venue_num": 15, "race": 5, "rank": 1, "lane": 6}], races)
        self.assertEqual((r["all"]["n"], r["all"]["win"], r["all"]["top3"]), (1, 0, 0))

    def test_empty(self):
        self.assertIsNone(pc._check_marks([], {}))


if __name__ == "__main__":
    unittest.main()

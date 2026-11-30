from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from asahi_ai import tickets


def rc(date="20261130"):
    ri = {"1": {"top1": 38.6, "top2": 45.4, "top3": 51.4}, "2": {"top1": 20.4, "top2": 43.1, "top3": 62.0},
          "3": {"top1": 11.9, "top2": 29.2, "top3": 46.2}, "4": {"top1": 22.2, "top2": 49.5, "top3": 74.5},
          "5": {"top1": 6.0, "top2": 21.1, "top3": 39.7}, "6": {"top1": 0.9, "top2": 11.7, "top3": 26.2}}
    return {"date": date, "all_danger": [
        {"venue_num": 23, "race": 9, "score": 70, "rank_index": ri,
         "featured_boats": [{"lane": 4, "mark": "◎"}, {"lane": 2, "mark": "○"}]},
        {"venue_num": 1, "race": 1, "score": 60, "rank_index": {}, "featured_boats": [{"lane": 2}]}]}


class TestFromPaper(unittest.TestCase):
    def test_karatsu_9r_example(self):
        """本人の例（唐津9R）：24-1234-12345 → 18点。"""
        r = tickets.from_paper(rc(), "20261130")
        self.assertEqual(list(r), ["202611302309"])                  # 指数が無いレースは除く
        t = r["202611302309"]["tickets"]
        exp = [f"{a}-{b}-{c}" for a in (4, 2) for b in (4, 1, 2, 3) for c in (4, 2, 1, 3, 5) if len({a, b, c}) == 3]
        self.assertEqual(sorted(t["paper_18"]), sorted(exp))
        self.assertEqual(len(t["paper_18"]), 18)
        self.assertEqual(sorted(t["paper_narrow"]),
                         sorted(f"{a}-{b}-{c}" for a in (4, 2) for b in (4, 1) for c in (4, 2, 1) if len({a, b, c}) == 3))

    def test_wrong_date(self):
        self.assertEqual(tickets.from_paper(rc("20261129"), "20261130"), {})
        self.assertEqual(tickets.from_paper(None, "20261130"), {})


class TestScore(unittest.TestCase):
    def test_score_and_ev_and_late(self):
        d = dt.date(2026, 11, 30)
        with tempfile.TemporaryDirectory() as t:
            data = Path(t)
            races = tickets.from_paper(rc(), "20261130")
            races["202611302309"]["race_closed_at"] = "2026-11-30 16:40:00"
            p = data / "tickets/2026/2026-11-30.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({"paper_fetched_at": "2026-11-30T07:50:00+09:00", "races": races}))
            pays = [{"race_id": "202611302309", "bet_type": "trifecta", "combination": "4-1-2", "payout_yen": 3080}]
            # 締切3分前のオッズ：4-1-2 は確率×オッズ ≥ 1、ほかは 1 未満
            tri = [0.0] * 120
            tri[tickets.PERMS.index("4-1-2")] = 0.05
            tri[tickets.PERMS.index("2-4-1")] = 0.05
            od = data / "odds/2026/2026-11-30/202611302309_m3.json"
            od.parent.mkdir(parents=True)
            od.write_text(json.dumps({"capture_status": "ok", "odds": {"4-1-2": 30.8, "2-4-1": 12.0}}))
            out = tickets.score(data, d, pays, {"202611302309"}, {"202611302309": {"tri": tri}})
            r = out["rules"]
            self.assertEqual((r["paper_18"]["tickets"], r["paper_18"]["pay"], r["paper_18"]["hits"]), (18, 3080, 1))
            self.assertEqual(r["paper_18_ev"]["tickets"], 1)             # 4-1-2 だけ残る
            self.assertEqual(r["paper_18_ev"]["roi"], 30.8)
            self.assertEqual(r["paper_narrow"]["pay"], 3080)
        with tempfile.TemporaryDirectory() as t:
            data = Path(t)
            races = tickets.from_paper(rc(), "20261130")
            races["202611302309"]["race_closed_at"] = "2026-11-30 07:30:00"   # 朝刊を読む前に締切 → 数えない
            p = data / "tickets/2026/2026-11-30.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({"paper_fetched_at": "2026-11-30T07:50:00+09:00", "races": races}))
            out = tickets.score(data, d, pays, {"202611302309"})
            self.assertEqual(out["skipped_after_deadline"], 1)
            self.assertEqual(out["rules"]["paper_18"]["races"], 0)


if __name__ == "__main__":
    unittest.main()

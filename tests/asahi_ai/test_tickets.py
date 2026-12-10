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


class TestPaperMismatch(unittest.TestCase):
    def test_stale_paper_is_rejected(self):
        from asahi_ai import tickets
        ds = "20261203"
        racers = {f"{ds}05{r:02d}": {l: f"{4000 + r * 10 + l}" for l in range(1, 7)} for r in range(1, 13)}
        def paper(shift):
            return {"date": ds, "all_danger": [
                {"venue_num": 5, "race": r, "featured_boats": [{"lane": 2}],
                 "rank_index": {str(l): {"top1": 1, "top2": 1, "top3": 1} for l in range(1, 7)},
                 "boats_course_st": [{"lane": l, "racer_id": 4000 + r * 10 + l + shift} for l in range(1, 7)]}
                for r in range(1, 7)]}
        self.assertFalse(tickets.paper_mismatch(paper(0), ds, racers)["stale"])
        self.assertTrue(tickets.paper_mismatch(paper(1), ds, racers)["stale"])      # 選手が全部違う＝前の日の紙面
        self.assertEqual(len(tickets.from_paper(paper(0), ds, racers)), 6)
        self.assertEqual(tickets.from_paper(paper(1), ds, racers), {})
        one = paper(0)
        one["all_danger"][0]["boats_course_st"][0]["racer_id"] = 9999                # 1艇だけの交代は許す
        self.assertFalse(tickets.paper_mismatch(one, ds, racers)["stale"])
        gone = paper(0)
        for x in gone["all_danger"]:
            x["venue_num"] = 3                                                      # 今日開催の無い場
        self.assertTrue(tickets.paper_mismatch(gone, ds, racers)["stale"])


class TestR8(unittest.TestCase):
    def test_r8_only_in_band(self):
        from asahi_ai import tickets
        from tests.asahi_ai.test_tickets import rc
        d = rc()
        x = d["all_danger"][0]
        x["ticket_candidates"] = {"all_top10": ["2-1-3"], "fav_odds_est": 27.5}
        t = tickets.from_paper(d, d["date"])
        rid = next(iter(t))
        self.assertIn("r8_fav26_30_ai10", t[rid]["tickets"])
        x["ticket_candidates"]["fav_odds_est"] = 31.0
        t = tickets.from_paper(d, d["date"])
        self.assertNotIn("r8_fav26_30_ai10", t[next(iter(t))]["tickets"])


class TestModel10(unittest.TestCase):
    def test_model_top10_recorded_and_paper_kept(self):
        """新聞に載せる新しいモデルの10点は paper_model10 に、元の all_top10 は paper_ai10 のまま（R8・R13 用）。"""
        from asahi_ai import tickets
        from tests.asahi_ai.test_tickets import rc
        d = rc()
        x = d["all_danger"][0]
        x["ticket_candidates"] = {"all_top10": ["1-2-3"], "model_top10": ["2-1-3", "3-1-2"], "fav_odds_est": 27.5}
        t = tickets.from_paper(d, d["date"])
        tk = t[next(iter(t))]["tickets"]
        self.assertEqual(tk["paper_model10"], ["2-1-3", "3-1-2"])
        self.assertEqual(tk["paper_ai10"], ["1-2-3"])
        self.assertEqual(tk["r8_fav26_30_ai10"], ["1-2-3"])

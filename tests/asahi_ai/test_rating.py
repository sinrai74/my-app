"""選手のレーティング（Project 35）。"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from asahi_ai import features


def _hist(days=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)
        for r in range(3):
            racers = rng.choice(20, 6, replace=False)
            order = rng.permutation(6) + 1
            for lane in range(1, 7):
                fp = order[lane - 1]
                rows.append({"race_id": f"{date:%Y%m%d}{r}", "date": date, "racer_no": str(racers[lane - 1]),
                             "venue": "01", "lane": lane, "win": int(fp == 1), "top2": int(fp <= 2), "top3": int(fp <= 3)})
    return pd.DataFrame(rows)


class TestRating(unittest.TestCase):
    def test_asof_and_morning_equals_training(self):
        h = _hist(days=380)   # 枠の基本の強さは最初の1年で決まるので、1年より後の日で比べる
        tgt = h[["race_id", "date", "racer_no"]].drop_duplicates().reset_index(drop=True)
        full = features.rating_features(tgt, h, lag=1)
        d = pd.Timestamp("2026-01-01") + pd.Timedelta(days=370)
        # 毎朝の形：その日より前の結果だけを渡し、その日の艇だけを計算する
        hm = h[h["date"] <= d - pd.Timedelta(days=1)]
        tm = tgt[tgt["date"] == d]
        morning = features.rating_features(tm, hm, lag=1)
        pd.testing.assert_frame_equal(morning, full.loc[tm.index])
        # その日の結果を変えても、その日の点数は変わらない（後知恵なし）
        h2 = h.copy()
        sel = h2["date"] == d
        h2.loc[sel, ["win", "top2", "top3"]] = 1 - h2.loc[sel, ["win", "top2", "top3"]].to_numpy()
        again = features.rating_features(tgt, h2, lag=1)
        pd.testing.assert_frame_equal(again.loc[tm.index], full.loc[tm.index])
        nxt = tgt["date"] == d + pd.Timedelta(days=1)
        self.assertFalse(np.allclose(again.loc[nxt, "elo_w"], full.loc[nxt, "elo_w"]))
        # lag 2 は前日の結果も使わない
        l2 = features.rating_features(tgt, h, lag=2)
        hm2 = h[h["date"] <= d - pd.Timedelta(days=2)]
        pd.testing.assert_frame_equal(features.rating_features(tm, hm2, lag=2), l2.loc[tm.index])

    def test_winner_goes_up(self):
        h = _hist(days=2)
        tgt = h[["race_id", "date", "racer_no"]].drop_duplicates().reset_index(drop=True)
        r = features.rating_features(tgt, h, lag=1)
        day2 = tgt["date"] == pd.Timestamp("2026-01-02")
        self.assertTrue((r.loc[~day2, "elo_w"] == 0).all())      # 初日はまだ 0
        winners = set(h[(h["date"] == pd.Timestamp("2026-01-01")) & (h["win"] == 1)]["racer_no"])
        w2 = r[day2 & tgt["racer_no"].isin(winners)]["elo_w"]
        if len(w2):
            self.assertTrue((w2 > 0).all())
        self.assertEqual(list(r.columns), features.RATING)


if __name__ == "__main__":
    unittest.main()


class TestWomen(unittest.TestCase):
    def test_women_set_and_features(self):
        races = pd.DataFrame({"race_id": ["a1", "a2", "b1", "c1"], "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-01", "2026-01-01"]),
                              "venue": ["01", "01", "02", "03"], "meet_day": [1, 2, 1, 1],
                              "race_name": ["予選女子", "予選", "予選", "ほぼ女子予選"]})
        ents = []
        for rid, rs in (("a1", "w1 w2 w3 w4 w5 w6"), ("a2", "w1 w2 w3 w4 w7 w8"), ("b1", "w7 m1 m2 m3 m4 m5"),
                        ("c1", "m6 m7 m8 m9 w1 w2")):
            ents += [{"race_id": rid, "racer_no": r} for r in rs.split()]
        ws = features.women_set({"races": races, "entries": pd.DataFrame(ents)})
        # a1 の6人が種。同じ節（場01・初日 1/1）の a2 も女子の割合 4/8 未満…ではなく節で数える：節の8人中6人 → 女子だけの節
        self.assertEqual(ws, {f"w{i}" for i in range(1, 9)})
        t = pd.DataFrame({"race_id": ["x"] * 3 + ["y"] * 2, "racer_no": ["w1", "m1", "w2", "w3", "w4"]})
        f = features.women_features(t, ws)
        self.assertEqual(f["woman"].tolist(), [1, 0, 1, 1, 1])
        self.assertEqual(f["n_women"].tolist(), [2, 2, 2, 2, 2])
        self.assertEqual(f["all_women"].tolist(), [0, 0, 0, 1, 1])

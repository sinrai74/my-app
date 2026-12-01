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

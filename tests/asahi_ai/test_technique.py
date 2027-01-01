"""決まり手と相性の特徴量（Project 113・114）。"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from asahi_ai import technique as T


def _data(days=40, seed=0):
    rng = np.random.default_rng(seed)
    races, res, cond, dd = [], [], [], []
    for d in range(days):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)
        dd.append({"date": date, "day_verdict": "ok"})
        for r in range(4):
            rid = f"{date:%Y%m%d}01{r + 1:02d}"
            races.append({"race_id": rid, "date": date, "race_status": "completed", "quarantined": False})
            racers, order = rng.choice(20, 6, replace=False), rng.permutation(6) + 1
            tec = "逃げ" if order[0] == 1 else str(rng.choice(["差し", "まくり", "まくり差し", "抜き"]))
            cond.append({"race_id": rid, "winning_technique": tec})
            for lane in range(1, 7):
                res.append({"race_id": rid, "date": date, "lane": lane, "racer_no": str(racers[lane - 1]), "course": lane,
                            "finish_position": order[lane - 1], "result_class": "finished"})
    return {"races": pd.DataFrame(races), "results": pd.DataFrame(res), "race_conditions": pd.DataFrame(cond), "days": pd.DataFrame(dd)}


def _cut(data, last):
    ids = set(data["races"].loc[data["races"]["date"] <= last, "race_id"])
    return {"days": data["days"], **{k: data[k][data[k]["race_id"].isin(ids)] for k in ("races", "results", "race_conditions")}}


class TestTechnique(unittest.TestCase):
    def setUp(self):
        self.data = _data()
        self.tgt = self.data["results"][["race_id", "date", "lane", "racer_no"]].reset_index(drop=True)

    def test_morning_equals_training_and_no_lookahead(self):
        for lag in (1, 2):
            full = T.technique_features(self.tgt, T.technique_history(self.data), lag)
            d = pd.Timestamp("2026-02-05")
            tm = self.tgt[self.tgt["date"] == d]
            cut = T.technique_features(tm, T.technique_history(_cut(self.data, d - pd.Timedelta(days=lag))), lag)
            pd.testing.assert_frame_equal(cut, full.loc[tm.index])

    def test_counts(self):
        h = T.technique_history(self.data)
        self.assertEqual(h["E"].shape[1], 11)
        tec = dict(zip(self.data["race_conditions"]["race_id"], self.data["race_conditions"]["winning_technique"]))
        n = sum(t in T.TEC for t in tec.values())
        self.assertEqual(len(h["E"]), 6 * n)                      # 抜きのレースは数えない
        self.assertEqual(int(h["E"][:, 1:5].sum()), n)             # 勝ちは1レースに1つ
        self.assertTrue((h["E"][:, 8:11].sum(1) <= h["E"][:, 5:8].sum(1)).all())
        self.assertEqual(float(h["E"][h["course"] == 5][:, 5:8].sum()), 0)   # 6コースは外から負けない

    def test_edge_cases(self):
        h = T.technique_history(self.data)
        t = self.tgt[self.tgt["date"] == pd.Timestamp("2026-02-05")].copy()
        t.iloc[0, t.columns.get_loc("racer_no")] = "9999"          # 知らない選手はコースの平均
        f = T.technique_features(t.drop(index=t.index[3]), h, 1)
        self.assertEqual(list(f.columns), T.COLUMNS)
        self.assertEqual(float(f["k_n"].iloc[0]), 0)
        self.assertTrue(f[T.OWN].notna().all().all())
        empty = {k: np.asarray(v)[:0] for k, v in h.items()}       # 過去の結果が無い
        self.assertEqual(len(T.technique_features(t, empty, 1)), len(t))


if __name__ == "__main__":
    unittest.main()

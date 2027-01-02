"""競走タイム・今節の足・隣との差（Project 122）。"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from asahi_ai import machine as M, speed as S


def _data(days=60, seed=0, renew=None):
    rng = np.random.default_rng(seed)
    races, res, ent, dd = [], [], [], []
    for d in range(days):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)
        dd.append({"date": date, "day_verdict": "ok"})
        for r in range(4):
            rid = f"{date:%Y%m%d}01{r + 1:02d}"
            races.append({"race_id": rid, "date": date, "race_status": "completed", "quarantined": False, "distance_m": 1800})
            racers, motors, boats = rng.choice(30, 6, False), rng.choice(20, 6, False) + 1, rng.choice(20, 6, False) + 1
            order = np.argsort(np.argsort(rng.normal(size=6) - 2.0 * (motors == 7))) + 1     # 7番のモーターは強い
            rate = 0.0 if renew is not None and renew <= d < renew + 5 else 33.0
            for i in range(6):
                res.append({"race_id": rid, "date": date, "lane": i + 1, "racer_no": str(racers[i]), "course": i + 1,
                            "finish_position": order[i], "result_class": "finished",
                            "race_time_sec": (110.0 + order[i] - (racers[i] == 3)) if order[i] <= 4 else np.nan,
                            "exhibition_time": 6.8 - 0.05 * (motors[i] == 7) + rng.normal() * 0.02})
                ent.append({"race_id": rid, "date": date, "lane": i + 1, "racer_no": str(racers[i]), "motor_no": motors[i],
                            "motor_2r": rate, "boat_no": boats[i], "boat_2r": rate})
    return {k: pd.DataFrame(v) for k, v in (("races", races), ("results", res), ("entries", ent), ("days", dd))}


def _cut(data, last):
    ids = set(data["races"].loc[data["races"]["date"] <= last, "race_id"])
    return {"days": data["days"], **{k: data[k][data[k]["race_id"].isin(ids)] for k in ("races", "results", "entries")}}


def _feat(data, tgt, entries, lag=1):
    m = M.machine_features(tgt, entries, M.machine_history(data), lag)
    return S.speed_features(tgt, entries, S.speed_history(data), m, lag)


class TestSpeed(unittest.TestCase):
    def test_morning_equals_training_and_no_lookahead(self):
        data = _data()
        tgt = data["entries"][["race_id", "date", "lane", "racer_no"]].reset_index(drop=True)
        d = pd.Timestamp("2026-02-20")
        for lag in (1, 2):
            full = _feat(data, tgt, data["entries"], lag)
            tm, today = tgt[tgt["date"] == d], data["entries"][data["entries"]["date"] == d]
            cut = _feat(_cut(data, d - pd.Timedelta(days=lag)), tm, today, lag)
            pd.testing.assert_frame_equal(cut, full.loc[tm.index])

    def test_fast_racer(self):
        data = _data()
        tgt = data["entries"][["race_id", "date", "lane", "racer_no"]].reset_index(drop=True)
        f = _feat(data, tgt, data["entries"])
        last = tgt["date"] >= pd.Timestamp("2026-02-20")
        self.assertLess(f.loc[last & (tgt["racer_no"] == "3"), "T_r_rk"].mean(), 2.5)

    def test_pair_resets_after_gap(self):
        data = _data(days=5)
        e = data["entries"]
        today = e[e["date"] == pd.Timestamp("2026-01-05")].copy()
        for day, zero in (("20260106", False), ("20260201", True)):
            x = today.copy()
            x["race_id"] = day + x["race_id"].str[8:]
            f = _feat(data, x, x)
            self.assertEqual(bool((f["P_n"] == 0).all()), zero)

    def test_neighbours_and_missing(self):
        data = _data(days=10)
        d = data["entries"]["date"] == pd.Timestamp("2026-01-10")
        today = data["entries"][d].copy()
        today.loc[today.index[0], "motor_no"] = np.nan
        res = data["results"].drop(columns=["race_time_sec"])            # タイムの無い古い写しでも落ちない
        f = _feat({**data, "results": res}, today, today)
        self.assertEqual(list(f.columns), S.COLUMNS)
        lane = today["lane"].to_numpy()
        self.assertTrue(f.loc[lane == 1, "N_M_s_in"].isna().all() and f.loc[lane == 6, "N_M_s_out"].isna().all())
        self.assertTrue(f.loc[lane > 1, "N_M_s_in"].notna().all())


if __name__ == "__main__":
    unittest.main()

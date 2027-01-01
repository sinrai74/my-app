"""モーターとボートの力（Project 115）。"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from asahi_ai import machine as M


def _data(days=60, seed=0, renew=None):
    rng = np.random.default_rng(seed)
    races, res, ent, dd = [], [], [], []
    for d in range(days):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)
        dd.append({"date": date, "day_verdict": "ok"})
        for r in range(4):
            rid = f"{date:%Y%m%d}01{r + 1:02d}"
            races.append({"race_id": rid, "date": date, "race_status": "completed", "quarantined": False})
            racers, motors, boats = rng.choice(30, 6, False), rng.choice(20, 6, False) + 1, rng.choice(20, 6, False) + 1
            order = np.argsort(np.argsort(rng.normal(size=6) - 2.0 * (motors == 7))) + 1     # 7番のモーターは強い
            rate = 0.0 if renew is not None and renew <= d < renew + 5 else 33.0
            for i in range(6):
                res.append({"race_id": rid, "date": date, "lane": i + 1, "racer_no": str(racers[i]), "course": i + 1,
                            "finish_position": order[i], "result_class": "finished",
                            "exhibition_time": 6.8 - 0.05 * (motors[i] == 7) + rng.normal() * 0.02})
                ent.append({"race_id": rid, "date": date, "lane": i + 1, "racer_no": str(racers[i]), "motor_no": motors[i],
                            "motor_2r": rate, "boat_no": boats[i], "boat_2r": rate})
    return {k: pd.DataFrame(v) for k, v in (("races", races), ("results", res), ("entries", ent), ("days", dd))}


def _cut(data, last):
    ids = set(data["races"].loc[data["races"]["date"] <= last, "race_id"])
    return {"days": data["days"], **{k: data[k][data[k]["race_id"].isin(ids)] for k in ("races", "results", "entries")}}


class TestMachine(unittest.TestCase):
    def _full(self, data, lag=1):
        tgt = data["entries"][["race_id", "date", "lane", "racer_no"]].reset_index(drop=True)
        return tgt, M.machine_features(tgt, data["entries"], M.machine_history(data), lag)

    def test_morning_equals_training_and_no_lookahead(self):
        for renew in (None, 40):
            data = _data(renew=renew)
            for lag in (1, 2):
                tgt, full = self._full(data, lag)
                d = pd.Timestamp("2026-02-20")
                tm = tgt[tgt["date"] == d]
                today = data["entries"][data["entries"]["date"] == d]
                cut = M.machine_features(tm, today, M.machine_history(_cut(data, d - pd.Timedelta(days=lag))), lag)
                pd.testing.assert_frame_equal(cut, full.loc[tm.index])

    def test_strong_motor_is_ranked_first(self):
        data = _data()
        tgt, f = self._full(data)
        last = tgt["date"] >= pd.Timestamp("2026-02-20")
        m7 = (data["entries"]["motor_no"].reset_index(drop=True) == 7) & last
        self.assertLess(f.loc[m7, "M_s_rk"].mean(), 1.5)
        self.assertLess(f.loc[m7, "M_ex_rk"].mean(), 1.5)

    def test_renewal_resets(self):
        data = _data(renew=50)
        tgt, f = self._full(data)
        first = tgt["date"] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=50)
        self.assertTrue((f.loc[first, ["M_s", "M_ex", "B_s", "M_n"]] == 0).all().all())
        self.assertTrue((f.loc[tgt["date"] == pd.Timestamp("2026-01-01") + pd.Timedelta(days=49), "M_n"] > 0).any())

    def test_missing_values(self):
        data = _data(days=10)
        d = data["entries"]["date"] == pd.Timestamp("2026-01-10")
        tm, today = data["entries"][d].copy(), data["entries"][d].copy()
        today.loc[today.index[0], ["motor_no", "boat_no", "motor_2r", "boat_2r"]] = np.nan
        tm.loc[tm.index[1], "racer_no"] = "9999"
        f = M.machine_features(tm, today, M.machine_history(data), 1)
        self.assertEqual(list(f.columns), M.COLUMNS)
        self.assertTrue(f.notna().all().all())


if __name__ == "__main__":
    unittest.main()

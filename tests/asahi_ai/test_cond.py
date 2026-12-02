"""上の着の艇番で条件を付けた2着・3着（Project 34）。"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from asahi_ai import model

HAS_LGB = importlib.util.find_spec("lightgbm") is not None


class _Fixed:
    """点数を列から計算するだけの仮のモデル。"""
    def __init__(self, fn):
        self.fn = fn

    def score(self, df):
        return self.fn(df)


def _races(n=20, absent=None, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"race_id": np.repeat([f"r{i:02d}" for i in range(n)], 6),
                      "lane": np.tile(np.arange(1, 7), n), "x": rng.normal(size=6 * n)})
    d["score"] = rng.normal(size=len(d))
    if absent is not None:
        d = d[~((d["race_id"] == "r03") & (d["lane"] == absent))]
    return d.reset_index(drop=True)


class TestCond(unittest.TestCase):
    def test_equals_stage_when_cond_is_ignored(self):
        """条件の列を使わないモデルなら、着順ごとの式（_trifecta_stage）と同じ。欠場の艇があっても合計 1。"""
        d = _races(absent=6)
        s2 = _Fixed(lambda df: 0.7 * df["x"].to_numpy())
        s3 = _Fixed(lambda df: -0.3 * df["x"].to_numpy())
        m1, m2, m3, races = model.cond_scores(d, s2, s3)
        dd = d.sort_values(["race_id", "lane"]).copy()
        dd["score2"], dd["score3"] = s2.score(dd), s3.score(dd)
        ref = model.race_probabilities_stage(dd)
        new = model.race_probabilities_cond(d, s2, s3)
        np.testing.assert_allclose(np.stack(new["tri"]), np.stack(ref["tri"]), atol=1e-12)
        np.testing.assert_allclose(new["tri_sum"], 1.0, atol=1e-9)
        t = np.stack(new["tri"])[races.index("r03")]
        self.assertTrue(np.all(t[(model.PERMS == 5).any(1)] == 0))   # 欠場の6号艇を含む組は 0

    def test_winner_changes_second(self):
        """1着が4号艇のときだけ5号艇の2着の点数が高い → 4-5 の割合が 1-5 より高い。"""
        d = _races(n=1)
        d["score"] = 0.0
        s2 = _Fixed(lambda df: np.where((df["c_w1"] == 4) & (df["c_d1"] == 1), 3.0, 0.0))
        s3 = _Fixed(lambda df: np.zeros(len(df)))
        t = np.stack(model.race_probabilities_cond(d, s2, s3)["tri"])[0]
        def p2_given(a, b):
            s = sum(t[j] for j, (x, y, z) in enumerate(model.PERMS) if x == a - 1)
            return sum(t[j] for j, (x, y, z) in enumerate(model.PERMS) if x == a - 1 and y == b - 1) / s
        self.assertGreater(p2_given(4, 5), 0.6)
        self.assertAlmostEqual(p2_given(1, 5), 0.2, places=9)

    def test_stage_data_cond(self):
        df = pd.DataFrame({"race_id": ["r"] * 6 + ["q"] * 6, "lane": list(range(1, 7)) * 2,
                           "finish_position": [3, 1, 2, 4, 5, 6] + [1, 1, 2, 3, 4, 5],
                           "result_class": ["finished"] * 12})
        d2 = model.stage_data(df, 2, cond=True)
        self.assertEqual(set(d2["race_id"]), {"r"})                # 1着が2艇のレースは除く
        self.assertTrue((d2["c_w1"] == 2).all())
        self.assertEqual(d2.loc[d2["lane"] == 5, "c_d1"].item(), 3)
        d3 = model.stage_data(df, 3, cond=True)
        self.assertTrue(((d3["c_w1"] == 2) & (d3["c_w2"] == 3)).all())
        self.assertEqual(sorted(d3["lane"]), [1, 4, 5, 6])
        self.assertEqual(d3.loc[d3["won"] == 1, "lane"].tolist(), [1])


@unittest.skipUnless(HAS_LGB, "lightgbm が無い")
class TestLoadedCond(unittest.TestCase):
    def test_load_and_predict_cond(self):
        import lightgbm as lgb
        from asahi_ai import daily
        rng = np.random.default_rng(0)
        n = 600
        X = pd.DataFrame({"x": rng.normal(size=n).astype("float32"), "lane": np.tile(np.arange(1, 7), n // 6)})
        y = (rng.random(n) < 1 / 6).astype(int)
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            meta = {"features": ["x", "lane"], "temp": 1.0, "lam": [0.6, 0.4], "stages": {}}
            b = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4}, lgb.Dataset(X, y), 5)
            b.save_model(str(d / "model.txt"))
            meta["model_sha256"] = hashlib.sha256((d / "model.txt").read_bytes()).hexdigest()
            for k in (2, 3):
                Xk = X.copy()
                for c in model.COND[k]:
                    Xk[c] = rng.integers(1, 7, size=n).astype("float32")
                b = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4, "seed": k}, lgb.Dataset(Xk, y), 5)
                b.save_model(str(d / f"model_s{k}.txt"))
                meta["stages"][str(k)] = {"file": f"model_s{k}.txt", "temp": 1.1, "cond": True,
                                          "features": ["x", "lane"] + model.COND[k],
                                          "sha256": hashlib.sha256((d / f"model_s{k}.txt").read_bytes()).hexdigest()}
            (d / "meta.json").write_text(json.dumps(meta))
            m = daily.LoadedModel.load(d)
            df = pd.DataFrame({"race_id": ["a"] * 6 + ["b"] * 5, "lane": list(range(1, 7)) + list(range(1, 6)),
                               "x": rng.normal(size=11).astype("float32")})
            pr = m.predict(df)
            np.testing.assert_allclose(pr["tri_sum"], 1.0, atol=1e-9)
            np.testing.assert_allclose(pr["win_sum"], 1.0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()


class TestCondInf(unittest.TestCase):
    def test_inf_score_boat_is_not_candidate(self):
        d = _races(n=2)
        d.loc[(d["race_id"] == "r00") & (d["lane"] == 3), "score"] = -np.inf
        s2 = _Fixed(lambda df: 0.5 * df["x"].to_numpy())
        s3 = _Fixed(lambda df: -0.2 * df["x"].to_numpy())
        pr = model.race_probabilities_cond(d, s2, s3)
        np.testing.assert_allclose(pr["tri_sum"], 1.0, atol=1e-9)
        t = np.stack(pr["tri"])[list(pr["race_id"]).index("r00")]
        self.assertTrue(np.all(t[(model.PERMS == 2).any(1)] == 0))


class TestDataStartYear(unittest.TestCase):
    def test_start_year(self):
        import datetime as dt
        from asahi_ai import daily
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "models" / "lag1"
            self.assertEqual(daily._data_start_year(Path(t), dt.date(2027, 1, 2)), 2024)   # モデルなし
            p.mkdir(parents=True)
            (p / "meta.json").write_text(json.dumps({"created_at": "2026-12-28T03:30:00+09:00"}))
            self.assertEqual(daily._data_start_year(Path(t), dt.date(2027, 1, 2)), 2023)   # 古い meta：作った日の前日の年 − 3
            (p / "meta.json").write_text(json.dumps({"data_start_year": 2022, "created_at": "2026-12-28T03:30:00+09:00"}))
            self.assertEqual(daily._data_start_year(Path(t), dt.date(2027, 1, 2)), 2022)

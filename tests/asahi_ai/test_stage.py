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


class TestStageMath(unittest.TestCase):
    def test_equals_lambda_version_when_scores_are_scaled(self):
        """2着・3着の点数が 1着の点数の λ 倍なら、今の式（λ）と同じ確率になる。"""
        rng = np.random.default_rng(1)
        s = rng.normal(size=(50, 6))
        s[3, 5] = -np.inf                                   # 5艇のレースも含める
        lam = (0.63, 0.41)
        a = model._trifecta_matrix(s, lam)
        b = model._trifecta_stage(s, lam[0] * s, lam[1] * s)
        np.testing.assert_allclose(a, b, atol=1e-12)
        np.testing.assert_allclose(b.sum(1), 1.0, atol=1e-9)

    def test_second_place_strength_matters(self):
        """1着の点数が低くても、2着の点数が高い艇は2着の確率が高くなる。"""
        m1 = np.array([[3.0, 0, 0, 0, 0, -1.0]])
        m2 = np.array([[3.0, 0, 0, 0, 0, 2.5]])
        m3 = np.zeros((1, 6))
        t = model._trifecta_stage(m1, m2, m3)[0]
        p2 = np.zeros(6)
        for j, (a, b, c) in enumerate(model.PERMS):
            p2[b] += t[j]
        self.assertGreater(p2[5], p2[1])

    def test_stage_data(self):
        df = pd.DataFrame({"race_id": ["r"] * 6, "lane": range(1, 7), "finish_position": [3, 1, 2, 4, 5, 6],
                           "result_class": ["finished"] * 5 + ["absent"]})
        d2 = model.stage_data(df, 2)
        self.assertEqual(sorted(d2["lane"]), [1, 3, 4, 5])        # 1着（2号艇）と欠場を除く
        self.assertEqual(d2.loc[d2["won"] == 1, "lane"].tolist(), [3])
        d3 = model.stage_data(df, 3)
        self.assertEqual(d3.loc[d3["won"] == 1, "lane"].tolist(), [1])


@unittest.skipUnless(HAS_LGB, "lightgbm が無い")
class TestLoadedStages(unittest.TestCase):
    def test_load_and_predict(self):
        import lightgbm as lgb
        from asahi_ai import daily
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"x": rng.normal(size=600).astype("float32"), "lane": np.tile(np.arange(1, 7), 100)})
        y = (rng.random(600) < 1 / 6).astype(int)
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            meta = {"features": ["x", "lane"], "temp": 1.0, "lam": [0.6, 0.4], "stages": {}}
            for name in ("model.txt", "model_s2.txt", "model_s3.txt"):
                b = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4, "seed": len(name)},
                              lgb.Dataset(X, y), 5)
                b.save_model(str(d / name))
            meta["model_sha256"] = hashlib.sha256((d / "model.txt").read_bytes()).hexdigest()
            for k in (2, 3):
                meta["stages"][str(k)] = {"file": f"model_s{k}.txt", "temp": 1.1,
                                          "sha256": hashlib.sha256((d / f"model_s{k}.txt").read_bytes()).hexdigest()}
            (d / "meta.json").write_text(json.dumps(meta))
            m = daily.LoadedModel.load(d)
            df = pd.DataFrame({"race_id": ["a"] * 6 + ["b"] * 6, "lane": list(range(1, 7)) * 2,
                               "x": rng.normal(size=12).astype("float32")})
            pr = m.predict(df)
            self.assertTrue(np.allclose(pr["tri_sum"], 1.0))
            self.assertEqual(len(pr["tri"][0]), 120)
            # 着順ごとのモデルが無い meta なら、今までどおり λ の式
            meta.pop("stages")
            (d / "meta.json").write_text(json.dumps(meta))
            m2 = daily.LoadedModel.load(d)
            self.assertEqual(m2.stages, {})
            self.assertTrue(np.allclose(m2.predict(df)["tri_sum"], 1.0))
            # SHA が違えば読み込まない
            meta["stages"] = {"2": {"file": "model_s2.txt", "temp": 1.0, "sha256": "x"}}
            (d / "meta.json").write_text(json.dumps(meta))
            with self.assertRaises(RuntimeError):
                daily.LoadedModel.load(d)


if __name__ == "__main__":
    unittest.main()


class TestBandCalibration(unittest.TestCase):
    def test_pav_monotone(self):
        y = model._pav(np.array([0.1, 0.3, 0.2, 0.4]), np.array([1.0, 1.0, 1.0, 1.0]))
        self.assertTrue(np.all(np.diff(y) >= 0))
        np.testing.assert_allclose(y, [0.1, 0.25, 0.25, 0.4])

    def test_fit_and_apply_fixes_flat_probs(self):
        """真の確率より「平らな」予測を、帯ごとの補正で真に近づける。"""
        rng = np.random.default_rng(3)
        n = 20000
        true = rng.dirichlet(np.full(120, 0.3), size=n)
        flat = true ** 0.8
        flat /= flat.sum(1, keepdims=True)
        act = np.array([rng.choice(120, p=t) for t in true])
        table = model.fit_band_calibration(flat[:15000], act[:15000])
        cal = model.apply_band_calibration(flat[15000:], table)
        np.testing.assert_allclose(cal.sum(1), 1.0, atol=1e-9)
        ll = lambda T: -np.log(T[np.arange(len(T)), act[15000:]]).mean()
        self.assertLess(ll(cal), ll(flat[15000:]))
        self.assertTrue(np.array_equal(model.apply_band_calibration(flat, []), flat))   # 表が無ければ元のまま

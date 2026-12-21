from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAS = all(importlib.util.find_spec(m) is not None for m in ("lightgbm", "scipy", "bs4"))


def _setup(tmp: Path, base_sha="BASE", morning_sha="BASE"):
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from asahi_ai import beforeinfo
    rng = np.random.default_rng(0)
    n = 600 * 6
    X = pd.DataFrame({"lane": np.tile(np.arange(1, 7), 600).astype("float32"),
                      "x": rng.normal(size=n).astype("float32"),
                      **{k: rng.normal(size=n).astype("float32") for k in beforeinfo.EX + beforeinfo.WAVE}})
    y = (rng.random(n) < 1 / 6).astype(int)
    b = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4}, lgb.Dataset(X, y), 5)
    mdir = tmp / "models" / "pre"
    mdir.mkdir(parents=True)
    b.save_model(str(mdir / "model.txt"))
    txt = (mdir / "model.txt").read_bytes()
    (mdir / "meta.json").write_text(json.dumps({"features": list(X.columns), "temp": 1.0, "lam": [0.65, 0.42],
                                                "model_sha256": hashlib.sha256(txt).hexdigest(),
                                                "base_model_sha256": base_sha}))
    d = dt.date(2026, 12, 1)
    pdir = tmp / "predictions" / "2026"
    pdir.mkdir(parents=True)
    (pdir / "2026-12-01.jsonl").write_text(json.dumps({"race_id": "202612010101", "model_sha256": morning_sha,
                                                       "lag_used": 1}) + "\n")
    fdir = tmp / "features" / "2026"
    fdir.mkdir(parents=True)
    f = pd.DataFrame({"race_id": ["202612010101"] * 6, "lane": range(1, 7), "racer_no": [f"{4000 + i}" for i in range(6)],
                      "x": [0.1, -0.2, 0.3, 0.0, 0.5, -0.1]})
    (fdir / "2026-12-01.csv.gz").write_bytes(gzip.compress(f.to_csv(index=False).encode()))
    return d


@unittest.skipUnless(HAS, "lightgbm・scipy・bs4 が無い")
class TestPre(unittest.TestCase):
    def setUp(self):
        from asahi_ai import pre
        pre._cache.clear()

    def test_ok(self):
        from asahi_ai import pre
        from tests.asahi_ai.test_beforeinfo import page
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            d = _setup(tmp)
            rec = pre.predict(tmp, d, "202612010101", page().encode())
            self.assertEqual(rec["status"], "ok", rec)
            self.assertTrue(rec["sum_ok"])
            self.assertEqual(len(rec["tri"]), 120)
            self.assertEqual(rec["n_ex"], 5)                        # 展示タイムが空の艇は数えない
            self.assertEqual(rec["weather"]["w_wave"], 3.0)          # 波高・風速はページの値を使う
            self.assertEqual(rec["weather"]["w_speed"], 4.0)
            self.assertEqual(pre.path_for(tmp, d, "202612010101").name, "202612010101.json")

    def test_base_mismatch_and_missing(self):
        from asahi_ai import pre
        from tests.asahi_ai.test_beforeinfo import page
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            d = _setup(tmp, base_sha="OTHER")
            self.assertEqual(pre.predict(tmp, d, "202612010101", page().encode())["status"], "base_model_mismatch")
        pre._cache.clear()
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            d = _setup(tmp)
            self.assertEqual(pre.predict(tmp, d, "202612010199", page().encode())["status"], "race_not_in_morning")
            self.assertEqual(pre.predict(tmp, d, "202612010101", b"<html></html>")["status"], "parse_failed")
            noex = page(ex=("", "", "", "", "", ""))
            r2 = pre.predict(tmp, d, "202612010101", noex.encode())
            self.assertEqual((r2["status"], r2["n_ex"]), ("no_exhibition", 0))   # 展示がまだ無いページ
        pre._cache.clear()
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(pre.predict(Path(t), dt.date(2026, 12, 1), "202612010101", b"x")["status"], "no_pre_model")

    def test_uses_pre_prev_when_retrained_after_morning(self):
        """学習が朝の予測より後に終わった日：pre は新しい元・pre_prev が朝の元 → pre_prev で作る（12/21 の止まり）。"""
        import shutil
        from asahi_ai import pre
        from tests.asahi_ai.test_beforeinfo import page
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            d = _setup(tmp, base_sha="OLD", morning_sha="OLD")
            shutil.copytree(tmp / "models" / "pre", tmp / "models" / "pre_prev")
            meta = json.loads((tmp / "models" / "pre" / "meta.json").read_text())
            meta["base_model_sha256"] = "NEW"
            (tmp / "models" / "pre" / "meta.json").write_text(json.dumps(meta))
            rec = pre.predict(tmp, d, "202612010101", page().encode())
            self.assertEqual(rec["status"], "ok", rec)
            self.assertEqual(rec["base_model_sha256"], "OLD")


if __name__ == "__main__":
    unittest.main()

"""直前の予測（締切3分前。Project 22・23）。予測の記録だけ（公開・通知はしない）。

朝の予測で保存した特徴量の写し（features/<年>/<日>.csv.gz）に、締切3分前の直前情報のページから読んだ
展示タイムの特徴量（beforeinfo.EX）を足して、直前のモデル（models/pre/）で予測する。
- 公式サイトへの新しいアクセスはしない（オッズの記録がすでに取ったページを使う）。
- 気象は波高・風速だけ使う（Project 24。波が高いレースの1号艇の見すぎを直す）。風向・天候は使わない。
- 直前のモデルは、朝のモデル（lag 1）と同じ学習の実行で、同じ特徴量に EX を足して作る（daily.train）。
  朝の予測に使ったモデルが、直前のモデルの元になったモデルと違うとき（meta の base_model_sha256）は予測しない。
- 保存先：predictions_pre/<年>/<日>/<race_id>.json（非公開のデータリポジトリ）。公開リポジトリのログには件数だけを出す。
"""
from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from . import beforeinfo

JST = dt.timezone(dt.timedelta(hours=9))


class PreUnavailable(Exception):
    """直前の予測を作れない理由（モデルが無い・元のモデルが違う など）。失敗ではなく状態として記録する。"""


class _Day:
    def __init__(self, data: Path, day: dt.date):
        from .daily import LoadedModel
        mdir = data / "models" / "pre"
        if not (mdir / "meta.json").exists():
            raise PreUnavailable("no_pre_model")
        pred = data / "predictions" / str(day.year) / f"{day.isoformat()}.jsonl"
        fcsv = data / "features" / str(day.year) / f"{day.isoformat()}.csv.gz"
        if not pred.exists() or not fcsv.exists():
            raise PreUnavailable("no_morning")
        first = json.loads(pred.read_text(encoding="utf-8").splitlines()[0])
        self.morning_sha = first.get("model_sha256")
        self.lag = first.get("lag_used")
        # 朝の予測の元のモデルに合う直前のモデルを使う。学習が朝の予測より後に終わった日（月曜）は、
        # 前の直前のモデル（models/pre_prev、学習のときに残す）が合う（2026-12-22。12/21 に全レース止まった）。
        self.model = None
        for d in (mdir, data / "models" / "pre_prev"):
            if not (d / "meta.json").exists():
                continue
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            if meta.get("base_model_sha256") == self.morning_sha:
                self.model = LoadedModel.load(d)
                break
        if self.model is None:
            raise PreUnavailable("base_model_mismatch")
        self.f = pd.read_csv(io.BytesIO(gzip.decompress(fcsv.read_bytes())), dtype={"race_id": str, "racer_no": str})
        base = [c for c in self.model.features if c not in beforeinfo.EX + beforeinfo.WAVE + beforeinfo.COURSE]
        miss = [c for c in base if c not in self.f.columns]
        if miss:
            raise PreUnavailable("feature_mismatch")


_cache: dict = {}


def _day(data: Path, day: dt.date) -> _Day:
    key = (str(data), day)
    if key not in _cache:
        try:
            _cache[key] = _Day(data, day)
        except PreUnavailable as e:
            _cache[key] = e
    v = _cache[key]
    if isinstance(v, Exception):
        raise v
    return v


def predict(data: Path, day: dt.date, race_id: str, html: bytes, now=lambda: dt.datetime.now(JST)) -> dict:
    """1レースの直前の予測の記録（dict）。作れないときも status を入れて返す（例外にしない）。"""
    rec = {"race_id": race_id, "predicted_at": now().isoformat(timespec="seconds"),
           "beforeinfo_sha256": hashlib.sha256(html).hexdigest(), "status": None}
    try:
        d = _day(data, day)
    except PreUnavailable as e:
        rec["status"] = str(e)
        return rec
    except Exception as e:  # noqa: BLE001  直前の予測の失敗でオッズの記録を止めない
        rec.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
        return rec
    rec.update(model_sha256=d.model.meta["model_sha256"], base_model_sha256=d.morning_sha, lag_used=d.lag)
    try:
        p = beforeinfo.parse(html)
        rows = d.f[d.f["race_id"] == race_id].copy()
        if rows.empty:
            rec["status"] = "race_not_in_morning"
            return rec
        ex = beforeinfo.ex_features(p["boats"])
        for k in beforeinfo.EX:
            rows[k] = [ex.get(int(ln), {}).get(k) for ln in rows["lane"]]
        wv = beforeinfo.wave_features(p["weather"])
        for k in beforeinfo.WAVE:
            if k in d.model.features:
                rows[k] = wv[k]
        rec["weather"] = {**wv, "title": p["weather"].get("title")}
        co = beforeinfo.course_features(p["start"])
        for k in beforeinfo.COURSE:
            if k in d.model.features:
                rows[k] = [co.get(int(ln), {}).get(k) for ln in rows["lane"]]
        rec["course"] = {str(k): v["course"] for k, v in co.items()}
        rows[d.model.features] = rows[d.model.features].astype("float32")
        pr = d.model.predict(rows).iloc[0]
        p1 = [float(pr[f"p_win_{i}"]) for i in range(1, 7)]
        tri = [float(x) for x in pr["tri"]]
        n_ex = sum(1 for v in ex.values() if v["ex"] is not None)
        # 展示がまだ無いページ（レースの遅れなどで、締切3分前の予定の時刻に展示が終わっていない。11/29 鳴門 6〜9R）は
        # 確率は記録するが ok にはしない（採点では別に数える）
        rec.update(status="ok" if n_ex > 0 else "no_exhibition", n_ex=n_ex,
                   ex={str(k): v["ex"] for k, v in ex.items()}, p_win=p1, tri=tri,
                   sum_ok=bool(abs(sum(p1) - 1) < 1e-6 and abs(sum(tri) - 1) < 1e-6))
    except beforeinfo.BeforeinfoError as e:
        rec.update(status="parse_failed", error=str(e)[:300])
    except Exception as e:  # noqa: BLE001
        rec.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
    return rec


def path_for(data: Path, day: dt.date, race_id: str) -> Path:
    return data / "predictions_pre" / str(day.year) / day.isoformat() / f"{race_id}.json"

"""P4：毎朝の試験運転（記録だけ。公開・通知はしない）。Project 14・18。

  python -m asahi_ai.daily train   --data DATA --end 2026-11-22 --years 3
  python -m asahi_ai.daily morning --data DATA [--date 2026-11-24]
  python -m asahi_ai.daily score   --data DATA

DATA はデータリポジトリ（asahi-ai-data）の作業ツリー。書き込むもの：
- models/lag{1,2}/model.txt・meta.json
- programs/<年>/<日>.json（朝の番組表の原本）
- predictions/<年>/<日>.jsonl（1レース1行）・features/<年>/<日>.csv.gz（特徴量の値の写し）
- scores/<年>/<日>.json（結果との突き合わせ・公式 B との照合）
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import functools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import PARSER_VERSION, archive, dataset, features, fetch, machine, model, morning, parse_b, parse_k, speed, technique
from .layout import LAYOUT_VERSION

JST = dt.timezone(dt.timedelta(hours=9))


def now_jst() -> dt.datetime:
    return dt.datetime.now(JST)


def _code_commit() -> str | None:
    return os.environ.get("ASAHI_CODE_COMMIT")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _data_start_year(data_dir: Path, d: dt.date) -> int:
    """今の朝のモデル（models/lag1）を学習した時に読み始めた年。meta に無い古いモデルは、作った日の前日の年 − 3
    （学習は --years 3、end ＝ 前日）。モデルが無ければ d.year − 3。"""
    mp = data_dir / "models" / "lag1" / "meta.json"
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return d.year - 3
    if meta.get("data_start_year"):
        return int(meta["data_start_year"])
    try:
        made = dt.datetime.fromisoformat(meta["created_at"]).date()
    except (KeyError, ValueError):
        return d.year - 3
    return (made - dt.timedelta(days=1)).year - 3


# ---------------------------------------------------------------- 学習（週1回）
def train(data_dir: Path, end: dt.date, years: int, cache: Path | None, lags=(1, 2), pre: bool = False,
          stages: bool = True) -> list[dict]:
    """end までのデータで lag ごとにモデルを作る。検証は最後の 90 日。
    pre=True なら、lag 1 の朝のモデルを保存したあと、同じ特徴量に展示タイム（beforeinfo.EX）を足した
    直前のモデルを models/pre/ に作る（Project 23。メモリのため、朝のモデルを空けてから順に学習する）。"""
    import gc
    import shutil
    import tempfile
    raw = data_dir / "raw"
    ys = list(range(end.year - years, end.year + 1))
    data = dataset.load(raw, ys, cache, slim=True)
    data.pop("payouts", None)          # 学習では使わない
    races = data["races"]
    usable = set(races[(races["race_status"] == "completed") & (~races["quarantined"].astype(bool))]["race_id"])
    stop_days = set(data["days"].loc[data["days"]["day_verdict"] == "stop", "date"].astype(str).str[:10])
    h = features.history(data)
    v0 = pd.Timestamp(end) - pd.Timedelta(days=89)
    t0 = pd.Timestamp(end.replace(year=end.year - years + 1, month=1, day=1))  # 最初の年は集計の助走
    metas = []
    # メモリのため（材料が増え、学習用の機械の 7GB を超えるので。2027-01-02）：先に全部の lag の特徴量を作って
    # ファイルに置き、元の表を捨ててから、lag ごとに読み込んで学習する。計算の中身・行の順は変わらない。
    tmp = Path(tempfile.mkdtemp(prefix="asahi_train_"))
    try:
        cols_of = {}
        for lag in lags:
            for i, (_, fy) in enumerate(features.build_years(data, lag, h, parts=3)):
                fy = fy[fy["race_id"].isin(usable) & ~fy["date"].dt.strftime("%Y-%m-%d").isin(stop_days)
                        & (fy["date"] <= pd.Timestamp(end)) & (fy["date"] >= t0)]
                cols_of[lag] = cols = features.feature_columns(fy)
                keep = ["race_id", "date", "result_class", "finish_position", "won"]
                fy = fy[keep + [c for c in cols if c not in keep]].copy()
                fy[cols] = fy[cols].astype("float32")
                fy.to_pickle(tmp / f"lag{lag}_{i:03d}.pkl")
                del fy
                gc.collect()
        results, conds = data["results"], data.get("race_conditions")
        del data, h, races
        features.release()

        def load(lag: int, valid: bool) -> pd.DataFrame:
            """学習（valid=False）か検証（True）の表。大きいので、使う直前に読み、使ったら捨てる。"""
            parts = []
            for q in sorted(tmp.glob(f"lag{lag}_*.pkl")):
                x = pd.read_pickle(q)
                parts.append(x[(x["date"] >= v0) == valid])
                del x
            return pd.concat(parts, ignore_index=True)

        for lag in lags:
            cols = cols_of[lag]
            get_tr = functools.partial(load, lag, False)
            va = load(lag, True)
            features.release()
            m = model.StrengthModel().fit(get_tr, va, cols)
            out = data_dir / "models" / f"lag{lag}"
            out.mkdir(parents=True, exist_ok=True)
            m.booster.save_model(str(out / "model.txt"), num_iteration=m.booster.best_iteration)
            txt = (out / "model.txt").read_bytes()
            meta = {"lag": lag, "features": cols, "temp": m.temp, "lam": list(m.lam),
                    "train": [str(t0.date()), str((v0 - pd.Timedelta(days=1)).date())],
                    "valid": [str(v0.date()), str(end)], "best_iter": int(m.booster.best_iteration),
                    "model_sha256": _sha(txt), "code_commit": _code_commit(), "parser_version": PARSER_VERSION,
                    "layout_version": LAYOUT_VERSION, "created_at": now_jst().isoformat(timespec="seconds"),
                    "n_train_races": m.n_train_races, "data_start_year": ys[0]}
            if stages:
                _fit_stages_and_calib(out, m, get_tr, va, cols, meta)
            del m
            gc.collect()
            (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
            metas.append(meta)
            print("TRAIN " + json.dumps({k: v for k, v in meta.items() if k != "features"}, ensure_ascii=False), flush=True)
            if pre and lag == 1:
                metas.append(_train_pre(data_dir, results, get_tr, va, cols, meta, conds))
            del va
            gc.collect()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return metas


def _fit_stages_and_calib(out: Path, m1, get_tr, va: pd.DataFrame, cols: list[str], meta: dict):
    """2着・3着のモデル（Project 28）を順に学習して保存し、検証の期間の3連単の確率から帯ごとの補正の表
    （Project 29。期待値の判断だけに使う）を作って meta に入れる。m1：学習済みの1着のモデル。get_tr：学習の表を返す関数。"""
    import gc
    v = va.sort_values(["race_id", "lane"]).reset_index(drop=True)
    v = v[v["result_class"].notna() & (v["result_class"] != "absent")].reset_index(drop=True)
    v["score"] = m1.score(v)
    meta["stages"] = {}
    sms = {}
    for k in (2, 3):
        # 上の着の艇番で条件を付ける（Project 34）
        scols = cols + model.COND[k]
        sm = model.StrengthModel().fit(lambda k=k: model.stage_data(get_tr(), k, cond=True), model.stage_data(va, k, cond=True),
                                       scols, fit_lam=False)
        fn = f"model_s{k}.txt"
        sm.booster.save_model(str(out / fn), num_iteration=sm.booster.best_iteration)
        meta["stages"][str(k)] = {"file": fn, "temp": sm.temp, "best_iter": int(sm.booster.best_iteration),
                                  "sha256": _sha((out / fn).read_bytes()), "cond": True, "features": scols}
        sms[k] = sm
        features.release()
    pr = model.race_probabilities_cond(v, sms[2], sms[3])
    del sms
    act = model.actual_trifecta(v).reindex(pr["race_id"]).to_numpy()
    act = np.where(np.isnan(act), -1, act).astype(int)
    meta["band_calibration"] = model.fit_band_calibration(np.stack(pr["tri"].to_numpy()), act)
    del v, pr
    gc.collect()


def _train_pre(data_dir: Path, results: pd.DataFrame, get_tr, va: pd.DataFrame, cols: list[str],
               base_meta: dict, conds: pd.DataFrame | None = None) -> dict:
    """朝のモデルの学習・検証の表に直前の列を足して、直前のモデルを作る。get_tr：学習の表を返す関数。"""
    import gc
    from . import beforeinfo
    ex = beforeinfo.ex_from_results(results).set_index(["race_id", "lane"])
    co = beforeinfo.course_from_results(results).set_index(["race_id", "lane"])
    wv = None if conds is None else beforeinfo.wave_from_conditions(conds).drop_duplicates("race_id").set_index("race_id")

    def add(f: pd.DataFrame) -> pd.DataFrame:
        key = pd.MultiIndex.from_arrays([f["race_id"], f["lane"].astype(int)])
        for k in beforeinfo.EX:
            f[k] = ex[k].reindex(key).to_numpy()
        if wv is not None:
            for k in beforeinfo.WAVE:
                f[k] = wv[k].reindex(f["race_id"]).to_numpy()
        # 進入コース（Project 29）：学習は K の実際の進入、本番は締切3分前のページの展示の進入（実際と約 94% 一致）
        for k in beforeinfo.COURSE:
            f[k] = co[k].reindex(key).to_numpy()
        return f

    def get_pre() -> pd.DataFrame:
        return add(get_tr())
    add(va)
    pcols = cols + beforeinfo.EX + (beforeinfo.WAVE if wv is not None else []) + beforeinfo.COURSE
    x = get_pre()[["ex", "course"]]
    cover = {k: float(pd.concat([x[k], va[k]]).notna().mean()) for k in ("ex", "course")}
    del x
    gc.collect()
    m = model.StrengthModel().fit(get_pre, va, pcols)
    out = data_dir / "models" / "pre"
    # 前の直前のモデルを models/pre_prev に残す（2026-12-22）。月曜は学習が朝の予測（6:53）より後に終わることがあり、
    # その日の朝の予測は前のモデルなので、直前の予測は前のモデル（pre_prev）で作る（pre._Day）。
    if (out / "meta.json").exists():
        import shutil
        prev = data_dir / "models" / "pre_prev"
        shutil.rmtree(prev, ignore_errors=True)
        shutil.copytree(out, prev)
    out.mkdir(parents=True, exist_ok=True)
    m.booster.save_model(str(out / "model.txt"), num_iteration=m.booster.best_iteration)
    txt = (out / "model.txt").read_bytes()
    meta = {"kind": "pre", "lag": 1, "features": pcols, "temp": m.temp, "lam": list(m.lam),
            "base_model_sha256": base_meta["model_sha256"], "train": base_meta["train"], "valid": base_meta["valid"],
            "best_iter": int(m.booster.best_iteration), "model_sha256": _sha(txt), "code_commit": _code_commit(),
            "parser_version": PARSER_VERSION, "layout_version": LAYOUT_VERSION,
            "created_at": now_jst().isoformat(timespec="seconds"), "n_train_races": m.n_train_races,
            "data_start_year": base_meta.get("data_start_year"),
            "ex_coverage": cover["ex"], "course_coverage": cover["course"]}
    _fit_stages_and_calib(out, m, get_pre, va, pcols, meta)   # 直前のモデルも着順ごと（Project 29）
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("TRAIN " + json.dumps({k: v for k, v in meta.items() if k != "features"}, ensure_ascii=False), flush=True)
    del m
    gc.collect()
    return meta


class LoadedModel(model.StrengthModel):
    @classmethod
    def load(cls, d: Path):
        import lightgbm as lgb
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        txt = (d / "model.txt").read_bytes()
        if _sha(txt) != meta["model_sha256"]:
            raise RuntimeError(f"{d} のモデルの SHA-256 が meta と違う")
        m = cls()
        m.booster = lgb.Booster(model_str=txt.decode("utf-8"))
        m.features, m.temp, m.lam, m.meta = meta["features"], meta["temp"], tuple(meta["lam"]), meta
        m.stages = {}
        for k, st in (meta.get("stages") or {}).items():   # 着順ごとのモデル（Project 28）
            t2 = (d / st["file"]).read_bytes()
            if _sha(t2) != st["sha256"]:
                raise RuntimeError(f"{d}/{st['file']} の SHA-256 が meta と違う")
            sm = cls()
            sm.booster = lgb.Booster(model_str=t2.decode("utf-8"))
            sm.features, sm.temp, sm.stages = st.get("features", m.features), st["temp"], {}
            sm.cond = bool(st.get("cond"))
            m.stages[int(k)] = sm
        return m

    def score(self, df):
        return self.temp * self.booster.predict(df[self.features])

    def predict(self, df):
        if not getattr(self, "stages", None):
            return super().predict(df)
        d = df.sort_values(["race_id", "lane"]).reset_index(drop=True)
        d["score"] = self.score(d)
        if getattr(self.stages[2], "cond", False):   # 上の着の艇番で条件を付けた2着・3着（Project 34）
            return model.race_probabilities_cond(d, self.stages[2], self.stages[3])
        d["score2"] = self.stages[2].score(d)
        d["score3"] = self.stages[3].score(d)
        return model.race_probabilities_stage(d)


# ---------------------------------------------------------------- 毎朝の予測
def _ensure_raw(data_dir: Path, kind: str, d: dt.date, purpose: str = "morning") -> bool:
    """公式の B/K が手元に無ければ取りに行く（1件・3秒の間隔は Fetcher が守る）。"""
    fe = fetch.Fetcher(data_dir / "raw")
    if fe.path_for(kind, d).exists():
        return True
    rec, raw = fe.get(kind, d)
    from . import store
    store.append_manifest(data_dir, {**rec, "purpose": purpose})
    return raw is not None


B_RETRIES = 3            # 朝に B がまだ無ければ、取り直すのは最大3回（その日だけ。公式へのアクセスは最大で +3回）
B_RETRY_WAIT_SEC = 300   # 取り直しの間隔（5分）


def _get_official_b(data_dir: Path, d: dt.date, sleep=None) -> bool:
    """当日の公式 B を取る。無ければ5分おきに最大3回取り直す。"""
    import time
    sleep = sleep or time.sleep
    wait = int(os.environ.get("ASAHI_B_RETRY_WAIT_SEC", B_RETRY_WAIT_SEC))
    for i in range(B_RETRIES + 1):
        if _ensure_raw(data_dir, "B", d):
            return True
        if i < B_RETRIES:
            print(f"MORNING_B_NOT_YET try={i + 1} wait={wait}s", flush=True)
            sleep(wait)
    return False


def _ensure_k(data_dir: Path, d: dt.date) -> bool:
    """前日の K が手元に無ければ取りに行く。"""
    return _ensure_raw(data_dir, "K", d)


def b_to_tables(b, d: dt.date) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """公式の B → 朝の番組表と同じ形の (races, entries, issues)。朝の番組表が出ないときの予備（2026-11-24 本人の承認）。
    モデルに入れる項目は、朝の番組表と B で一致することを確かめてある（Project 18）。"""
    issues = [i for i in b.issues if i.get("level") in ("stop", "quarantined")]
    races = []
    for r in b.races:
        closed = f"{d.isoformat()} {r['deadline_time']}:00" if r.get("deadline_time") else None
        races.append({"race_id": r["race_id"], "date": d.isoformat(), "venue": r["venue"], "race_no": r["race_no"],
                      "distance_m": r.get("distance_m"), "deadline_time": r.get("deadline_time"),
                      "race_closed_at": closed, "meet_day": None, "race_status": "scheduled", "quarantined": False})
    cols = ["race_id", "date", "lane", "racer_no", "age", "weight", "class", "nat_win", "nat_2r", "loc_win", "loc_2r",
            "motor_no", "motor_2r", "boat_no", "boat_2r"]
    entries = pd.DataFrame([{k: e.get(k) for k in cols} for e in b.entries], columns=cols)
    entries["date"] = d.isoformat()
    entries["series_orders"] = ""   # 朝の番組表に無い項目は、朝と同じく空にする
    return pd.DataFrame(races), entries, issues


MODEL_STALE_DAYS = 9   # 週1回の学習なので、9日を超えたら学習の失敗・未実行を疑う


def model_age_days(data_dir: Path, today: dt.date) -> int | None:
    """lag1 のモデルを作った日から何日たったか（無ければ None）。"""
    try:
        meta = json.loads((data_dir / "models" / "lag1" / "meta.json").read_text(encoding="utf-8"))
        return (today - dt.datetime.fromisoformat(meta["created_at"]).date()).days
    except Exception:  # noqa: BLE001
        return None


def run_morning(data_dir: Path, d: dt.date, cache: Path | None) -> dict:
    started = now_jst()
    out_pred = data_dir / "predictions" / str(d.year) / f"{d.isoformat()}.jsonl"
    if out_pred.exists():
        return {"date": d.isoformat(), "status": "already_done"}
    # 2026-12-15（本人「切り替えよう」）：朝の番組表は公式の B を主にする。第三者の BoatraceOpenAPI は
    # 運営者・データの利用条件が分からず、販売を考えると公式から直接取る方が権利関係がはっきりするため。
    # B が取れなければ少し待って取り直し、それでも無いときだけ BoatraceOpenAPI を使う（新聞を遅らせない）。
    races = entries = None
    status = err = None
    if _get_official_b(data_dir, d):
        body = (data_dir / "raw" / "B" / str(d.year) / f"b{d:%y%m%d}.lzh").read_bytes()
        lm = None
        source = "official B"
        races, entries, issues = b_to_tables(parse_b.parse_b(archive.extract_single(body).data, d), d)
        if races.empty or any(i["level"] == "stop" for i in issues):
            print(f"MORNING_B_STOP {issues[:3]}", flush=True)
            races = None
    if races is None:
        status, body, lm, err = morning.fetch(d)
    if races is None and body is not None:
        source = "boatraceopenapi programs v2 (fallback)"
        pdir = data_dir / "programs" / str(d.year)
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / f"{d.isoformat()}.json").write_bytes(body)
        try:
            races, entries, issues = morning.to_tables(body, d)
        except Exception as e:  # noqa: BLE001
            # 予備の番組表の形が想定と違うとき（2026-12-13 の朝、空の値で止まった）
            print(f"MORNING_PROGRAM_PARSE_ERROR {type(e).__name__}: {e}", flush=True)
            races, entries, issues = pd.DataFrame(), pd.DataFrame(), [{"level": "stop", "check": "morning_parse_error"}]
    if races is None:
        # 公式の B も予備の番組表も無い（B が取れたが検査で止まった日は、下で program_stop になる）
        if not (data_dir / "raw" / "B" / str(d.year) / f"b{d:%y%m%d}.lzh").exists():
            return {"date": d.isoformat(), "status": "no_program", "http": status, "error": err, "b": "not_available"}
        body = (data_dir / "raw" / "B" / str(d.year) / f"b{d:%y%m%d}.lzh").read_bytes()
        lm = None
        source = "official B"
        races, entries, issues = b_to_tables(parse_b.parse_b(archive.extract_single(body).data, d), d)
    if races.empty or any(i["level"] == "stop" for i in issues):
        return {"date": d.isoformat(), "status": "program_stop", "issues": issues[:5]}
    # 前日の結果を使うには K だけでなく B も要る（B が無い日の結果は「番組表なし」として過去の成績に入らない。
    # 11/24・11/27・11/28 に夜の取り込みが遅れ、K だけ取って lag 1 にした結果、前日の成績が抜けたまま
    # lag 1 のモデルで予測していた。Project 33）
    prev = d - dt.timedelta(days=1)
    b1 = _ensure_raw(data_dir, "B", prev)
    k1 = _ensure_k(data_dir, prev)
    # 学習と同じ年から読む：選手のレーティング（35）・女子の判定（37）の始まりを、今のモデルの学習とそろえるため。
    # 年が変わってから最初の学習までの間も、学習した時の年から読む（独立の点検 12/2 の指摘5）。
    data = dataset.load(data_dir / "raw", list(range(_data_start_year(data_dir, d), d.year + 1)), cache, slim=True)
    h_all = features.history(data)
    last = h_all["date"].max() if len(h_all) else None
    # 前日の成績が過去の成績に入っていることを確かめてから lag 1 にする（開催が無い日もあるので「前日以降の日がある」で判定）
    has_prev = bool(b1 and k1 and last is not None and last >= pd.Timestamp(prev))
    lag = 1 if has_prev else 2
    m = LoadedModel.load(data_dir / "models" / f"lag{lag}")
    # 過去の結果は、予測の時点で手元にあるものだけ（date ≤ d − lag）
    h = h_all[h_all["date"] <= pd.Timestamp(d - dt.timedelta(days=lag))]
    del h_all
    today = {"races": races.assign(date=pd.to_datetime(races["date"])),
             "entries": entries.assign(date=pd.to_datetime(entries["date"]))}
    f = features.program_features(today)
    f = pd.concat([f, features.window_features(f, h, lag), features.rating_features(f, h, lag),
                   features.women_features(f, features.women_set(data)),
                   technique.technique_features(f, technique.technique_history(data), lag),
                   (mach := machine.machine_features(f, entries, machine.machine_history(data), lag)),
                   speed.speed_features(f, entries, speed.speed_history(data), mach, lag)], axis=1).reset_index(drop=True)
    f = features._finish(f, pd.DataFrame(columns=["race_id", "lane", "finish_position", "result_class"]))
    missing = [c for c in m.features if c not in f.columns]
    if missing:
        return {"date": d.isoformat(), "status": "feature_mismatch", "missing": missing}
    f[m.features] = f[m.features].astype("float32")
    pr = m.predict(f)
    cutoff = now_jst()
    # 特徴量の写し
    fdir = data_dir / "features" / str(d.year)
    fdir.mkdir(parents=True, exist_ok=True)
    fcsv = f[["race_id", "lane", "racer_no"] + [c for c in m.features if c not in ("race_id", "lane", "racer_no")]
             ].to_csv(index=False).encode("utf-8")
    (fdir / f"{d.isoformat()}.csv.gz").write_bytes(gzip.compress(fcsv, mtime=0))
    k_files = sorted(p.name for p in (data_dir / "raw" / "K").rglob("*.lzh")
                     if p.stem[1:] <= f"{d - dt.timedelta(days=lag):%y%m%d}" and p.stem[1:] >= f"{d - dt.timedelta(days=760):%y%m%d}")
    rows = []
    rinfo = races.set_index("race_id")
    for r in pr.to_dict("records"):
        rid = r["race_id"]
        p1 = [float(r[f"p_win_{i}"]) for i in range(1, 7)]
        tri = [float(x) for x in r["tri"]]
        rows.append({
            "race_id": rid, "deadline_time": rinfo.at[rid, "deadline_time"], "race_closed_at": rinfo.at[rid, "race_closed_at"],
            "prediction_cutoff_at": cutoff.isoformat(timespec="seconds"),
            "started_at": started.isoformat(timespec="seconds"), "lag_used": lag,
            "history_last_date": str(h["date"].max().date()) if len(h) else None,
            "model_sha256": m.meta["model_sha256"], "model_train": m.meta["train"], "code_commit": _code_commit(),
            "parser_version": PARSER_VERSION, "layout_version": LAYOUT_VERSION,
            "program_source": source, "program_sha256": _sha(body), "program_last_modified": lm,
            "k_files_used": len(k_files), "k_latest": k_files[-1] if k_files else None,
            "feature_snapshot_sha256": _sha(fcsv),
            "p_win": p1, "tri": tri, "win_sum": float(sum(p1)), "tri_sum": float(sum(tri)),
            "sum_ok": bool(abs(sum(p1) - 1) < 1e-6 and abs(sum(tri) - 1) < 1e-6),
        })
    out_pred.parent.mkdir(parents=True, exist_ok=True)
    out_pred.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    return {"date": d.isoformat(), "status": "ok", "source": source, "races": len(rows), "lag": lag,
            "sum_ok": all(x["sum_ok"] for x in rows), "issues": len(issues),
            "cutoff": cutoff.isoformat(timespec="seconds")}


# ---------------------------------------------------------------- 毎晩の採点
def score_day(data_dir: Path, d: dt.date) -> dict | None:
    pred_p = data_dir / "predictions" / str(d.year) / f"{d.isoformat()}.jsonl"
    out = data_dir / "scores" / str(d.year) / f"{d.isoformat()}.json"
    bpath = data_dir / "raw" / "B" / str(d.year) / f"b{d:%y%m%d}.lzh"
    kpath = data_dir / "raw" / "K" / str(d.year) / f"k{d:%y%m%d}.lzh"
    if not pred_p.exists() or out.exists() or not (bpath.exists() and kpath.exists()):
        return None
    preds = [json.loads(l) for l in pred_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    from . import build, evaluate
    b = parse_b.parse_b(archive.extract_single(bpath.read_bytes()).data, d)
    k = parse_k.parse_k(archive.extract_single(kpath.read_bytes()).data, d)
    t = build.build_day(d, b, k)
    # 朝の番組表と公式 B の照合
    prog = data_dir / "programs" / str(d.year) / f"{d.isoformat()}.json"
    if prog.exists():
        _, entries, _ = morning.to_tables(prog.read_bytes(), d)
        cmp = morning.compare_with_b(entries, b.entries)
    else:
        cmp = {"matched": 0, "diff": {}, "note": "予測は公式 B で行った（照合なし）"}
    # 予測の時刻が締切より後のレースは、採点から外す（事前の予想と言えない）
    races = pd.DataFrame(t.races)
    ok_status = set(races.loc[(races["race_status"] == "completed") & (~races["quarantined"]), "race_id"])
    rows, late = [], 0
    for p in preds:
        closed = p.get("race_closed_at")
        if closed and p["prediction_cutoff_at"][:19].replace("T", " ") >= closed:
            late += 1
            continue
        if p["race_id"] in ok_status:
            rows.append(p)
    res = pd.DataFrame(t.results)
    res["won"] = (res["finish_position"] == 1).astype(int)
    pr = pd.DataFrame({"race_id": [p["race_id"] for p in rows],
                       **{f"p_win_{i}": [p["p_win"][i - 1] for p in rows] for i in range(1, 7)},
                       "tri": [np.array(p["tri"]) for p in rows]})
    te = res[res["race_id"].isin(set(pr["race_id"]))]
    met = evaluate._metrics(pr, te, pd.DataFrame(t.payouts)) if len(pr) else {}
    met.pop("calibration", None)
    rec = {"date": d.isoformat(), "scored_races": len(rows), "excluded_after_deadline": late,
           "program_vs_b": cmp, "metrics": met, "scored_at": now_jst().isoformat(timespec="seconds")}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, default=str, indent=1), encoding="utf-8")
    return rec


def score_pre_day(data_dir: Path, d: dt.date) -> dict | None:
    """直前の予測と朝の予測を、同じレースで比べる（Project 23・29）。直前の予測が ok で、締切前に作られ、
    成立したレースだけ。結果は scores_pre/<年>/<日>.json。"""
    pdir = data_dir / "predictions_pre" / str(d.year) / d.isoformat()
    pred_p = data_dir / "predictions" / str(d.year) / f"{d.isoformat()}.jsonl"
    out = data_dir / "scores_pre" / str(d.year) / f"{d.isoformat()}.json"
    bpath = data_dir / "raw" / "B" / str(d.year) / f"b{d:%y%m%d}.lzh"
    kpath = data_dir / "raw" / "K" / str(d.year) / f"k{d:%y%m%d}.lzh"
    if not pdir.exists() or not pred_p.exists() or out.exists() or not (bpath.exists() and kpath.exists()):
        return None
    from . import build, evaluate
    b = parse_b.parse_b(archive.extract_single(bpath.read_bytes()).data, d)
    k = parse_k.parse_k(archive.extract_single(kpath.read_bytes()).data, d)
    t = build.build_day(d, b, k)
    races = pd.DataFrame(t.races)
    ok_status = set(races.loc[(races["race_status"] == "completed") & (~races["quarantined"]), "race_id"])
    morning_p = {}
    for l in pred_p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            p = json.loads(l)
            closed = p.get("race_closed_at")
            if not (closed and p["prediction_cutoff_at"][:19].replace("T", " ") >= closed):
                morning_p[p["race_id"]] = p
    status: dict[str, int] = {}
    pre_rows = []
    for f in sorted(pdir.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        status[r.get("status")] = status.get(r.get("status"), 0) + 1
        closed = (morning_p.get(r["race_id"]) or {}).get("race_closed_at")
        late = bool(closed and r["predicted_at"][:19].replace("T", " ") >= closed)
        if r.get("status") == "ok" and not late and r["race_id"] in ok_status and r["race_id"] in morning_p:
            pre_rows.append(r)
    rid = [r["race_id"] for r in pre_rows]

    def frame(src):
        return pd.DataFrame({"race_id": rid, **{f"p_win_{i}": [src[x]["p_win"][i - 1] for x in rid] for i in range(1, 7)},
                             "tri": [np.array(src[x]["tri"]) for x in rid]})
    res = pd.DataFrame(t.results)
    res["won"] = (res["finish_position"] == 1).astype(int)
    te = res[res["race_id"].isin(set(rid))]
    pays = pd.DataFrame(t.payouts)
    rec = {"date": d.isoformat(), "pre_status": status, "compared_races": len(rid),
           "scored_at": now_jst().isoformat(timespec="seconds")}
    if rid:
        for name, src in (("morning", morning_p), ("pre", {r["race_id"]: r for r in pre_rows})):
            met = evaluate._metrics(frame(src), te, pays)
            met.pop("calibration", None)
            rec[name] = met
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, default=str, indent=1), encoding="utf-8")
    return rec


def score_odds2_day(data_dir: Path, d: dt.date) -> dict | None:
    """2連単・2連複の答え合わせ（Project 40）。odds2/ のページが無い日・済んだ日・B/K が無い日は何もしない。"""
    from . import build, odds2_score
    o2 = data_dir / "odds2" / str(d.year) / d.isoformat()
    pred_p = data_dir / "predictions" / str(d.year) / f"{d.isoformat()}.jsonl"
    out = data_dir / "scores_odds2" / str(d.year) / f"{d.isoformat()}.json"
    bpath = data_dir / "raw" / "B" / str(d.year) / f"b{d:%y%m%d}.lzh"
    kpath = data_dir / "raw" / "K" / str(d.year) / f"k{d:%y%m%d}.lzh"
    if not o2.exists() or not pred_p.exists() or out.exists() or not (bpath.exists() and kpath.exists()):
        return None
    b = parse_b.parse_b(archive.extract_single(bpath.read_bytes()).data, d)
    k = parse_k.parse_k(archive.extract_single(kpath.read_bytes()).data, d)
    t = build.build_day(d, b, k)
    completed = {r["race_id"] for r in t.races if r["race_status"] == "completed" and not r["quarantined"]}
    morning: dict[str, dict] = {}
    for l in pred_p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            p = json.loads(l)
            cl = p.get("race_closed_at")
            if not (cl and p["prediction_cutoff_at"][:19].replace("T", " ") >= cl):   # 締切より後の予測は使わない
                morning[p["race_id"]] = p
    pre: dict[str, dict] = {}
    pdir = data_dir / "predictions_pre" / str(d.year) / d.isoformat()
    if pdir.exists():
        for f in sorted(pdir.glob("*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            cl = (morning.get(r["race_id"]) or {}).get("race_closed_at")
            if r.get("status") == "ok" and not (cl and r["predicted_at"][:19].replace("T", " ") >= cl):
                pre[r["race_id"]] = r
    return odds2_score.score(data_dir, d, list(t.payouts), completed, morning, pre)


def score_tickets_day(data_dir: Path, d: dt.date) -> dict | None:
    """朝刊のレースの買い目の答え合わせ（Project 27）。記録が無い日・済んだ日・B/K が無い日は何もしない。"""
    from . import build, tickets
    tp = data_dir / "tickets" / str(d.year) / f"{d.isoformat()}.json"
    out = data_dir / "scores_tickets" / str(d.year) / f"{d.isoformat()}.json"
    bpath = data_dir / "raw" / "B" / str(d.year) / f"b{d:%y%m%d}.lzh"
    kpath = data_dir / "raw" / "K" / str(d.year) / f"k{d:%y%m%d}.lzh"
    if not tp.exists() or out.exists() or not (bpath.exists() and kpath.exists()):
        return None
    b = parse_b.parse_b(archive.extract_single(bpath.read_bytes()).data, d)
    k = parse_k.parse_k(archive.extract_single(kpath.read_bytes()).data, d)
    t = build.build_day(d, b, k)
    completed = {r["race_id"] for r in t.races if r["race_status"] == "completed" and not r["quarantined"]}
    pred_p = data_dir / "predictions" / str(d.year) / f"{d.isoformat()}.jsonl"
    preds = None
    if pred_p.exists():
        preds = {}
        for l in pred_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                p = json.loads(l)
                cl = p.get("race_closed_at")
                if not (cl and p["prediction_cutoff_at"][:19].replace("T", " ") >= cl):   # 締切より後の予測は使わない
                    preds[p["race_id"]] = p
    return tickets.score(data_dir, d, list(t.payouts), completed, preds)


SCORE_DIRS = ("scores", "scores_pre", "scores_tickets", "scores_odds2", "scores_paper")


def _hold_scores(data_dir: Path, d: dt.date) -> list[tuple[Path, Path]]:
    """やり直す日の採点を一時的に .held に退ける（採点は「済んだ日は何もしない」ため）。"""
    out = []
    for name in SCORE_DIRS:
        f = data_dir / name / str(d.year) / f"{d.isoformat()}.json"
        if f.exists():
            h = f.with_suffix(".json.held")
            f.rename(h)
            out.append((f, h))
    return out


def _release_scores(held: list[tuple[Path, Path]]) -> None:
    """新しい採点ができたら、前の採点を replaced に入れる。できなければ前の採点を元に戻す。"""
    for f, h in held:
        old = h.read_text(encoding="utf-8")
        if f.exists():
            rec = json.loads(f.read_text(encoding="utf-8"))
            rec["replaced"] = {"at": now_jst().isoformat(timespec="seconds"), "previous": json.loads(old)}
            f.write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            h.unlink()
            print(f"RESCORED {f}", flush=True)
        else:
            h.rename(f)
            print(f"RESCORE_KEPT_OLD {f}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="asahi_ai.daily")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--end")
    t.add_argument("--years", type=int, default=3)
    t.add_argument("--cache")
    t.add_argument("--pre", action="store_true", help="直前のモデル（models/pre/）も作る")
    mo = sub.add_parser("morning")
    mo.add_argument("--data", required=True)
    mo.add_argument("--date")
    mo.add_argument("--cache")
    sc = sub.add_parser("score")
    sc.add_argument("--data", required=True)
    sc.add_argument("--fetch-missing", action="store_true",
                    help="採点がまだの日（今日より前）の B/K が無ければ取りに行く（夜の実行が飛んだときの取り戻し）")
    sc.add_argument("--rescore", action="append", default=[], metavar="YYYY-MM-DD",
                    help="この日の採点をやり直す（手で使う。前の採点は新しい採点の replaced に残す。独立の点検 12/3 の A7）")
    a = ap.parse_args(argv)
    data = Path(a.data)
    today = now_jst().date()
    if a.cmd == "train":
        end = dt.date.fromisoformat(a.end) if a.end else today - dt.timedelta(days=1)
        train(data, end, a.years, Path(a.cache) if a.cache else None, pre=a.pre)
    elif a.cmd == "morning":
        d = dt.date.fromisoformat(a.date) if a.date else today
        r = run_morning(data, d, Path(a.cache) if a.cache else None)
        age = model_age_days(data, today)
        r = {"model_age_days": age, **r}
        if age is None or age > MODEL_STALE_DAYS:
            # 週1回の学習（月曜）が失敗・未実行のまま古いモデルで予測している（独立の点検 12/3、Project 46 A の軽）
            print(f"::warning::MODEL_STALE モデルが {age} 日前のまま（学習が失敗・未実行の可能性）", flush=True)
        print("MORNING " + json.dumps(r, ensure_ascii=False, default=str), flush=True)
        return 0 if r["status"] in ("ok", "already_done", "no_program") else 2
    elif a.cmd == "score":
        held = {d: _hold_scores(data, dt.date.fromisoformat(d)) for d in a.rescore}
        paper_stats = None
        from . import paper_compare  # noqa: F401
        for p in sorted((data / "predictions").rglob("*.jsonl")):
            day = dt.date.fromisoformat(p.stem)
            if a.fetch_missing and day < today and not (data / "scores" / str(day.year) / f"{p.stem}.json").exists():
                for kind in ("B", "K"):
                    _ensure_raw(data, kind, day, purpose="score")
            try:
                rp = score_pre_day(data, day)
                if rp:
                    print("SCORE_PRE " + json.dumps({"date": rp["date"], "races": rp["compared_races"],
                                                     "morning": (rp.get("morning") or {}).get("win_logloss"),
                                                     "pre": (rp.get("pre") or {}).get("win_logloss")}), flush=True)
            except Exception as e:  # noqa: BLE001  直前の採点の失敗で予測の採点を止めない
                print(f"SCORE_PRE_ERROR {day} {type(e).__name__}", flush=True)
            try:
                rt = score_tickets_day(data, day)
                if rt:
                    print("SCORE_TICKETS " + json.dumps({"date": rt["date"], **{k: {"races": v["races"], "roi": v["roi"]}
                                                                              for k, v in rt["rules"].items()}}), flush=True)
            except Exception as e:  # noqa: BLE001  買い目の採点の失敗で予測の採点を止めない
                print(f"SCORE_TICKETS_ERROR {day} {type(e).__name__}", flush=True)
            try:
                ro = score_odds2_day(data, day)
                if ro:
                    print("SCORE_ODDS2 " + json.dumps({"date": ro["date"], "pages": ro["pages"],
                                                       **{n: {"races": ro[n]["races"], "ll_model": ro[n]["ll_model"],
                                                              "ll_market": ro[n]["ll_market"]}
                                                          for n in ("morning", "pre")}}), flush=True)
            except Exception as e:  # noqa: BLE001  2連単の採点の失敗で予測の採点を止めない
                print(f"SCORE_ODDS2_ERROR {day} {type(e).__name__}", flush=True)
            try:
                if paper_stats is None:
                    from . import paper_compare
                    paper_stats = paper_compare.fetch_stats() or {}
                rp2 = paper_compare.score_paper_day(data, day, paper_stats)
                if rp2:
                    print("SCORE_PAPER " + json.dumps({"date": rp2["date"], "status": rp2["status"]}), flush=True)
            except Exception as e:  # noqa: BLE001  新聞との比較の失敗で予測の採点を止めない
                print(f"SCORE_PAPER_ERROR {day} {type(e).__name__}", flush=True)
            r = score_day(data, day)
            if r:
                print("SCORE " + json.dumps({k: v for k, v in r.items() if k != "program_vs_b"} |
                                            {"program_vs_b_diff": r["program_vs_b"]["diff"]}, ensure_ascii=False,
                                            default=str), flush=True)
        for d, h in held.items():
            _release_scores(h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

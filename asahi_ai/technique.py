"""決まり手と、その相性の特徴量（2027-01-01、Project 113・114。本人の承認 1/1 19:04、2/1 以降の学習から使う）。

選手×実際に入ったコースごとに、予測の日 D について date ≤ D − lag の結果だけで数える（半減期 365 日）。
- 勝った決まり手の率：逃げ・差し・まくり・まくり差し
- 外の艇に負けた決まり手の率：差され・まくられ・まくり差され と、そのとき3着以内に残った率
- 相性：攻める艇の決まり手の率 × 内の艇のその決まり手へのやられやすさ（コースの平均との比）
朝は進入が分からないので、枠番どおりのコースの値を引く。決まり手が抜き・恵まれのレースは数えない。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TEC = {"逃げ": 0, "差し": 1, "まくり": 2, "まくり差し": 3}
HALF_LIFE = 365.0
K_RATE, K_STAY = 15.0, 5.0
OWN = ["k_nige", "k_sashi", "k_mak", "k_ms", "k_vsashi", "k_vmak", "k_vms", "k_ssashi", "k_smak", "k_sms", "k_n"]
PAIRS = (("k_sashi", "k_vsashi", 4), ("k_mak", "k_vmak", 5), ("k_ms", "k_vms", 6))
L1 = ["k_nige", "k_vsashi", "k_vmak", "k_vms", "k_ssashi", "k_smak", "k_sms"]
COLUMNS = (OWN + [f"{a}_{s}" for a, _, _ in PAIRS for s in ("vs1", "vsin", "th", "thmax", "thnext")]
           + [f"l1_{c}" for c in L1])


def technique_history(data: dict) -> dict:
    """結果と決まり手から、日ごとの数え上げの元を作る。{"date", "racer", "course", "E"}（日付順）。"""
    races = data["races"]
    ok_days = set(data["days"].loc[data["days"]["day_verdict"] != "stop", "date"].astype(str).str[:10])
    rr = races[(races["race_status"] == "completed") & (~races["quarantined"].astype(bool))]
    rr = rr[pd.to_datetime(rr["date"]).dt.strftime("%Y-%m-%d").isin(ok_days)]
    r = data["results"][["race_id", "racer_no", "course", "finish_position", "result_class"]]
    r = r[(r["result_class"] != "absent") & r["race_id"].isin(set(rr["race_id"]))].copy()
    rc = data.get("race_conditions")
    tec = {} if rc is None or len(rc) == 0 else dict(zip(rc["race_id"].astype(str), rc["winning_technique"]))
    r["race_id"] = r["race_id"].astype(str)
    r["m"] = r["race_id"].map(tec).map(TEC)
    r["date"] = r["race_id"].map(dict(zip(rr["race_id"].astype(str), pd.to_datetime(rr["date"]))))
    for c in ("racer_no", "course", "finish_position"):
        r[c] = pd.to_numeric(r[c], errors="coerce")
    wc = r[r["finish_position"] == 1].drop_duplicates("race_id").set_index("race_id")["course"]
    r["wc"] = r["race_id"].map(wc)
    r = r.dropna(subset=["racer_no", "course", "m", "wc", "date"]).sort_values("date", kind="stable")
    m = r["m"].to_numpy(int)
    win = (r["finish_position"] == 1).to_numpy()
    beat = ~win & (r["wc"] > r["course"]).to_numpy() & (m >= 1)
    stay = beat & (r["finish_position"] <= 3).to_numpy()
    E = np.zeros((len(r), 11), dtype="float32")
    i = np.arange(len(r))
    E[:, 0] = 1
    E[i[win], 1 + m[win]] = 1
    E[i[beat], 4 + m[beat]] = 1
    E[i[stay], 7 + m[stay]] = 1
    return {"date": r["date"].to_numpy("datetime64[D]"), "racer": r["racer_no"].to_numpy("int64"),
            "course": r["course"].to_numpy(int) - 1, "E": E}


def technique_features(target: pd.DataFrame, th: dict, lag: int) -> pd.DataFrame:
    """target：1艇1行（race_id・date・lane・racer_no）。戻り値は target と同じ index。"""
    out = np.full((len(target), 11), np.nan)
    lane = pd.to_numeric(target["lane"], errors="coerce").to_numpy(float)
    racer = pd.to_numeric(target["racer_no"], errors="coerce").fillna(-1).to_numpy("int64")
    tday = pd.to_datetime(target["date"]).to_numpy("datetime64[D]")
    ratio = np.ones((len(target), 3))
    ids = np.unique(th["racer"])
    cur, cum = np.zeros(((len(ids) + 1) * 6, 11)), np.zeros((6, 11))
    pos = np.searchsorted(ids, racer)
    known = (pos < len(ids)) & (ids[np.minimum(pos, max(len(ids) - 1, 0))] == racer) if len(ids) else np.zeros(len(target), bool)
    pos = np.where(known, pos, len(ids))
    hkey = np.searchsorted(ids, th["racer"]) * 6 + th["course"]
    hd = th["date"]
    ok = (lane >= 1) & (lane <= 6)
    groups = pd.Series(np.flatnonzero(ok)).groupby(tday[ok]).indices if ok.any() else {}
    okpos = np.flatnonzero(ok)
    at, last = 0, None
    for day in sorted(groups):
        rows = okpos[groups[day]]
        upto = np.datetime64(day, "D") - np.timedelta64(lag, "D")   # この日までの結果を使う
        end = int(np.searchsorted(hd, upto, side="right"))
        while at < end:
            d0 = hd[at]
            e = int(np.searchsorted(hd, d0, side="right"))
            if last is not None:
                cur *= 0.5 ** (int((d0 - last) / np.timedelta64(1, "D")) / HALF_LIFE)
            np.add.at(cur, hkey[at:e], th["E"][at:e])
            np.add.at(cum, th["course"][at:e], th["E"][at:e])
            at, last = e, d0
        dec = 1.0 if last is None else 0.5 ** (max(0, int((upto - last) / np.timedelta64(1, "D"))) / HALF_LIFE)
        ln = lane[rows].astype(int) - 1
        x = cur[pos[rows] * 6 + ln] * dec
        av = cum / np.maximum(cum[:, :1], 1e-9)
        a = av[ln]
        sr = cum[:, 8:11] / np.maximum(cum[:, 5:8], 1e-9)
        out[rows, 0:4] = (x[:, 1:5] + K_RATE * a[:, 1:5]) / (x[:, :1] + K_RATE)
        out[rows, 4:7] = (x[:, 5:8] + K_RATE * a[:, 5:8]) / (x[:, :1] + K_RATE)
        out[rows, 7:10] = (x[:, 8:11] + K_STAY * sr[ln]) / (x[:, 5:8] + K_STAY)
        out[rows, 10] = x[:, 0]
        ratio[rows] = np.where(ln[:, None] == 5, 1.0, out[rows, 4:7] / np.maximum(a[:, 5:8], 1e-6))
    res = pd.DataFrame(out, index=target.index, columns=OWN)
    # レースの中の組み合わせ（欠けた艇は NaN）
    rcode, uniq = pd.factorize(target["race_id"].astype(str))
    n = len(uniq)
    li = np.where(ok, np.nan_to_num(lane, nan=1).astype(int) - 1, 0)

    def wide(v):
        w = np.full((n, 6), np.nan)
        w[rcode[ok], li[ok]] = v[ok]
        return w

    for q, (att, _vul, _k) in enumerate(PAIRS):
        X, V = wide(res[att].to_numpy()), wide(ratio[:, q])
        vs1, vsin, nxt = np.full((n, 6), np.nan), np.full((n, 6), np.nan), np.full((n, 6), np.nan)
        tot, mx = np.zeros((n, 6)), np.zeros((n, 6))
        for j in range(6):
            if j:
                vs1[:, j], vsin[:, j] = X[:, j] * V[:, 0], X[:, j] * V[:, j - 1]
            if j < 5:
                o = X[:, j + 1:] * V[:, [j]]
                tot[:, j], mx[:, j], nxt[:, j] = np.nansum(o, 1), np.nan_to_num(o).max(1), o[:, 0]
        for s, w in (("vs1", vs1), ("vsin", vsin), ("th", tot), ("thmax", mx), ("thnext", nxt)):
            res[f"{att}_{s}"] = np.where(ok, w[rcode, li], np.nan)
    for c in L1:
        res[f"l1_{c}"] = wide(res[c].to_numpy())[rcode, 0]
    return res[COLUMNS].astype("float32")

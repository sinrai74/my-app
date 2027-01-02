"""競走タイムの速さ・今節の足と調子・隣との機械の差（2027-01-02、Project 122。2/1 以降の学習から使う）。

予測の日 D について date ≤ D − lag の結果だけを、1日ずつ順に見る。
- T_r・T_m：ゴールまでのタイム（同じ日・場・距離の中央値との差、速いほどプラス）を コース・選手・モーターに分けたもの。
- G_r・G_m：同じことを、レース内の平均との差（着差）で。
- P_*：その選手×そのモーター（＝今節）の残り。タイム・着差・展示・着順（Plackett–Luce）と走数。PAIR_GAP 日より間があいたら 0 から。
- N_*：内隣・外隣との機械の差と、1号艇の機械（machine.py の値）。
5・6着はタイムが載らないことが多いので、そのレースで一番遅いタイムの1秒後とみなす。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RATED = ["T_r", "T_m", "G_r", "G_m", "P_ts", "P_tm", "P_ex", "P_pl"]
NEXT = ["M_s", "M_ex", "R_ex", "B_s"]
COLUMNS = (RATED + ["P_n"] + [f"{c}_{s}" for c in RATED for s in ("df", "rk")]
           + [f"N_{c}_{s}" for c in NEXT for s in ("in", "out", "l1")])
PAIR_GAP = 10


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("float64")


def _prep(df: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    e = entries[["race_id", "lane", "motor_no"]].copy()
    e["race_id"], e["lane"], e["motor_no"] = e["race_id"].astype(str), _num(e["lane"]), _num(e["motor_no"])
    o = pd.DataFrame({"race_id": df["race_id"].astype(str).to_numpy(), "lane": _num(df["lane"]).to_numpy(),
                      "racer": _num(df["racer_no"]).fillna(-1).to_numpy()})
    o = o.merge(e.drop_duplicates(["race_id", "lane"]), on=["race_id", "lane"], how="left")
    o["day"], o["v"] = o["race_id"].str[:8], _num(o["race_id"].str[8:10]).fillna(0)
    o["mkey"] = o["v"] * 1000 + o["motor_no"].fillna(999)
    o["pkey"] = o["mkey"] * 10000 + o["racer"]
    return o


def speed_history(data: dict) -> pd.DataFrame:
    races = data["races"]
    ok_days = set(data["days"].loc[data["days"]["day_verdict"] != "stop", "date"].astype(str).str[:10])
    rr = races[(races["race_status"] == "completed") & (~races["quarantined"].astype(bool))]
    rr = rr[pd.to_datetime(rr["date"]).dt.strftime("%Y-%m-%d").isin(ok_days)]
    r = data["results"]
    r = r[(r["result_class"] != "absent") & r["race_id"].isin(set(rr["race_id"]))]
    o = _prep(r, data["entries"])
    for c in ("course", "finish_position", "exhibition_time"):
        o[c] = _num(r[c]).to_numpy()
    rt = _num(r["race_time_sec"]).to_numpy() if "race_time_sec" in r else np.full(len(r), np.nan)
    dist = dict(zip(rr["race_id"].astype(str), _num(rr["distance_m"]))) if "distance_m" in rr else {}
    o["dist"] = o["race_id"].map(dist).fillna(0)
    t = pd.Series(rt, index=o.index).round(1)
    t = t.where(t > 60)
    last = t.groupby(o["race_id"]).transform("max")
    t = t.where(t.notna(), (last + 1).where(o["finish_position"] >= 5))
    o["ts"] = (-(t - t.groupby([o["day"], o["v"], o["dist"]]).transform("median"))).clip(-6, 6)
    o["tm"] = (-(t - t.groupby(o["race_id"]).transform("mean"))).clip(-6, 6)
    ex = o["exhibition_time"].where(o["exhibition_time"] > 5)
    o["ex"] = (-(ex - ex.groupby(o["race_id"]).transform("mean")) * 100).clip(-15, 15)
    o = o[o["course"].between(1, 6) & (o["racer"] >= 0) & o["lane"].between(1, 6)]
    return o.sort_values(["day", "race_id", "lane"], kind="stable").reset_index(drop=True)


def _index(a: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray, int]:
    codes, uniq = pd.factorize(pd.concat([a, b], ignore_index=True))
    return codes[:len(a)], codes[len(a):], len(uniq)


def _dayno(s) -> np.ndarray:
    return ((pd.to_datetime(pd.Series(s), format="%Y%m%d") - pd.Timestamp("2000-01-01")).dt.days).to_numpy()


def speed_features(target: pd.DataFrame, entries: pd.DataFrame, h: pd.DataFrame, mach: pd.DataFrame, lag: int) -> pd.DataFrame:
    """target：1艇1行。entries：target のレースの番組表。mach：machine_features の戻り値（target と同じ index）。"""
    t = _prep(target, entries)
    (hr, tr, nr), (hm, tm, nm), (hp, tp, npair) = (_index(h[c], t[c]) for c in ("racer", "mkey", "pkey"))
    base, th, dl, mo = np.zeros(6), np.zeros(nr), np.zeros((nr, 6)), np.zeros(nm)
    pf, pn, plast = np.zeros(npair), np.zeros(npair), np.full(npair, -10 ** 6)
    Y = {k: h[k].to_numpy(float) for k in ("ts", "tm", "ex")}
    A = {k: {"c": np.zeros(6), "r": np.zeros(nr), "m": np.zeros(nm), "p": np.zeros(npair)} for k in Y}
    hc, hf = h["course"].to_numpy(int) - 1, h["finish_position"].to_numpy(float)
    hrace = pd.factorize(h["race_id"])[0]
    hdays, start = np.unique(h["day"].to_numpy(str), return_index=True) if len(h) else (np.array([], str), np.array([], int))
    stop, hno = np.r_[start[1:], len(h)].astype(int), _dayno(hdays) if len(h) else np.array([], int)

    def step(a: int, b: int, dno: int) -> None:
        nonlocal base, th, dl, mo
        c, f, r, m, p = hc[a:b], hf[a:b], hr[a:b], hm[a:b], hp[a:b]
        old = np.unique(p[(dno - plast[p]) > PAIR_GAP])
        for z in [pf, pn] + [A[k]["p"] for k in A]:
            z[old] = 0
        plast[p] = dno
        rc = hrace[a:b] - hrace[a]
        n = int(rc.max()) + 1
        w0 = np.exp(base[c] + th[r] + dl[r, c] + mo[m] + 0.7 * pf[p])
        gr, alive = np.zeros(b - a), np.ones(b - a, bool)
        for q in range(1, 6):
            hit = f == q
            has = np.zeros(n, bool)
            has[rc[hit]] = True
            w = w0 * alive
            gr -= np.where(has[rc], w / np.maximum(np.bincount(rc, w, n)[rc], 1e-12), 0)
            gr[hit] += 1
            alive &= ~hit
        np.add.at(th, r, 0.06 * gr)
        np.add.at(dl, (r, c), 0.05 * gr)
        np.add.at(base, c, 0.002 * gr)
        np.add.at(mo, m, 0.02 * gr)
        np.add.at(pf, p, 0.12 * gr)
        np.add.at(pn, p, 1)
        base = base - base.mean()
        th, dl, mo = th * 0.9997, dl * 0.9995, mo * 0.998
        for k, y in Y.items():
            y, s = y[a:b], A[k]
            ok = ~np.isnan(y)
            c0, r0, m0, p0 = c[ok], r[ok], m[ok], p[ok]
            e = y[ok] - s["c"][c0] - s["r"][r0] - s["m"][m0]
            np.add.at(s["p"], p0, 0.25 * (e - s["p"][p0]))
            np.add.at(s["c"], c0, 0.002 * e)
            np.add.at(s["r"], r0, 0.03 * e)
            np.add.at(s["m"], m0, 0.03 * e)
            s["m"] *= 0.998

    out = np.full((len(t), len(RATED) + 1), np.nan)
    at = 0
    groups = t.groupby("day").indices
    for day in sorted(groups):
        upto = f"{pd.Timestamp(day) - pd.Timedelta(days=lag):%Y%m%d}"     # この日までの結果を使う
        while at < len(hdays) and hdays[at] <= upto:
            step(int(start[at]), int(stop[at]), int(hno[at]))
            at += 1
        j = groups[day]
        r, m, p = tr[j], tm[j], tp[j]
        new = (int(_dayno([day])[0]) - plast[p]) > PAIR_GAP
        pair = [np.where(new, 0, z[p]) for z in (A["ts"]["p"], A["tm"]["p"], A["ex"]["p"], pf, pn)]
        out[j] = np.c_[A["ts"]["r"][r], A["ts"]["m"][m], A["tm"]["r"][r], A["tm"]["m"][m], np.column_stack(pair)]
    res = pd.DataFrame(out.astype("float32"), columns=RATED + ["P_n"])
    g = res.groupby(t["race_id"].to_numpy())
    for c in RATED:
        res[f"{c}_df"] = res[c] - g[c].transform("mean")
        res[f"{c}_rk"] = g[c].rank(ascending=False)
    ix = pd.MultiIndex.from_arrays([t["race_id"], t["lane"]])
    for c in NEXT:
        own = mach[c].to_numpy(float)
        s = pd.Series(own, index=ix)
        s = s[~s.index.duplicated()]
        for name, off in (("in", -1), ("out", 1)):
            res[f"N_{c}_{name}"] = own - s.reindex(pd.MultiIndex.from_arrays([t["race_id"], t["lane"] + off])).to_numpy()
        res[f"N_{c}_l1"] = s.reindex(pd.MultiIndex.from_arrays([t["race_id"], np.ones(len(t))])).to_numpy()
    res.index = target.index
    return res[COLUMNS].astype("float32")

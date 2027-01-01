"""モーターとボートの力、展示タイムから見た足（2027-01-01、Project 115。本人の承認 1/1 21:17、2/1 以降の学習から使う）。

予測の日 D について date ≤ D − lag の結果だけを、1日ずつ順に見て点数を付ける。
- M_s・M_f／B_s・B_f：着順全部（Plackett–Luce）から、コースの基本・選手の力・選手のコースの得意を引いた残り。遅い更新と速い更新。
- M_ex・B_ex・R_ex：展示タイム（レース平均との差、秒×100、速いほどプラス）を 枠・選手・モーター・ボートに分けたもの。
- M_n：今の代のモーターの使用回数。
年1回の機械の入れ替え（場の2連率の平均が GEN_LOW 未満に戻った日）で、番号が同じでも別の機械として 0 から始める。
ボートの番号は当日の交換で過去の B が直されるため、2連率と使用回数は使わない（Project 20）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RATED = ["M_s", "M_f", "M_ex", "R_ex", "B_s", "B_f", "B_ex"]
COLUMNS = RATED + ["M_n"] + [f"{c}_{s}" for c in RATED for s in ("rk", "df")]
K_SLOW, K_FAST, K_RACER, K_COURSE, K_BASE = 0.02, 0.05, 0.06, 0.05, 0.002
GEN_LOW, GEN_HIGH = 5.0, 15.0


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _prep(df: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """race_id・lane・racer_no の表に、番組表のモーター・ボートの番号と2連率を付ける（行の順はそのまま）。"""
    e = entries[["race_id", "lane", "motor_no", "motor_2r", "boat_no", "boat_2r"]].copy()
    e["race_id"], e["lane"] = e["race_id"].astype(str), _num(e["lane"])
    e = e.drop_duplicates(["race_id", "lane"])
    o = pd.DataFrame({"race_id": df["race_id"].astype(str).to_numpy(), "lane": _num(df["lane"]).to_numpy(),
                      "racer": _num(df["racer_no"]).to_numpy()})
    o = o.merge(e, on=["race_id", "lane"], how="left")
    o["day"], o["v"] = o["race_id"].str[:8], _num(o["race_id"].str[8:10]).fillna(0).astype(int)
    for c in ("motor_no", "motor_2r", "boat_no", "boat_2r"):
        o[c] = _num(o[c]).astype("float64")
    return o


def _generations(tab: pd.DataFrame, col: str) -> dict:
    """{(場, 日): 機械の代}。tab は v・day・2連率の全行（過去と予測の日）。"""
    out = {}
    for v, q in tab.groupby(["v", "day"])[col].mean().reset_index().groupby("v"):
        k, low = 0, False
        for d, x in zip(q["day"], q[col]):
            if x < GEN_LOW and not low:
                k, low = k + 1, True
            elif x >= GEN_HIGH:
                low = False
            out[(v, d)] = k
    return out


def machine_history(data: dict) -> dict:
    races = data["races"]
    ok_days = set(data["days"].loc[data["days"]["day_verdict"] != "stop", "date"].astype(str).str[:10])
    rr = races[(races["race_status"] == "completed") & (~races["quarantined"].astype(bool))]
    rr = rr[pd.to_datetime(rr["date"]).dt.strftime("%Y-%m-%d").isin(ok_days)]
    r = data["results"]
    r = r[(r["result_class"] != "absent") & r["race_id"].isin(set(rr["race_id"]))]
    o = _prep(r, data["entries"])
    for c in ("course", "finish_position", "exhibition_time"):
        o[c] = _num(r[c]).to_numpy(float)
    ex = o["exhibition_time"].where(o["exhibition_time"] > 5)
    o["ex"] = (-(ex - ex.groupby(o["race_id"]).transform("mean")) * 100).clip(-15, 15)
    o = o[o["course"].between(1, 6) & o["racer"].notna() & o["lane"].between(1, 6)]
    o = o.sort_values(["day", "race_id", "lane"], kind="stable").reset_index(drop=True)
    e = data["entries"]
    means = pd.DataFrame({"race_id": e["race_id"].astype(str).to_numpy(), "motor_2r": _num(e["motor_2r"]).to_numpy(float),
                          "boat_2r": _num(e["boat_2r"]).to_numpy(float)})
    means["day"], means["v"] = means["race_id"].str[:8], _num(means["race_id"].str[8:10]).fillna(0).astype(int)
    return {"rows": o, "rates": means[["v", "day", "motor_2r", "boat_2r"]]}


def _index(hist: pd.Series, tgt: pd.Series) -> tuple[np.ndarray, np.ndarray, int]:
    codes, uniq = pd.factorize(pd.concat([hist, tgt], ignore_index=True))
    return codes[:len(hist)], codes[len(hist):], len(uniq)


def machine_features(target: pd.DataFrame, entries: pd.DataFrame, mh: dict, lag: int) -> pd.DataFrame:
    """target：1艇1行（race_id・lane・racer_no）。entries：target のレースの番組表。戻り値は target と同じ index。"""
    t, h = _prep(target, entries), mh["rows"]
    days = set(t["day"])
    rates = pd.concat([mh["rates"][~mh["rates"]["day"].isin(days)], t[["v", "day", "motor_2r", "boat_2r"]]], ignore_index=True)
    key = {}
    for no, rate in (("motor_no", "motor_2r"), ("boat_no", "boat_2r")):
        g = _generations(rates, rate)
        key[no] = [pd.Series([f"{v}-{g.get((v, d), 0)}-{n}" for v, d, n in zip(x["v"], x["day"], x[no].fillna(-1))], dtype=object)
                   for x in (h, t)]
    hm, tm, nm = _index(*key["motor_no"])
    hb, tb, nb = _index(*key["boat_no"])
    hr, tr, nr = _index(h["racer"].astype("float64"), t["racer"].fillna(-1).astype("float64"))
    base, th, dl = np.zeros(6), np.zeros(nr), np.zeros((nr, 6))
    mo, bo, cnt = np.zeros((2, nm)), np.zeros((2, nb)), np.zeros(nm)
    xl, xr, xm, xb = np.zeros(6), np.zeros(nr), np.zeros(nm), np.zeros(nb)
    lr = (K_SLOW, K_FAST)
    dec = np.array([[0.998], [0.995]])
    hc, hl = h["course"].to_numpy(int) - 1, h["lane"].to_numpy(int) - 1
    hf, hx = h["finish_position"].to_numpy(float), h["ex"].to_numpy(float)
    hrace = pd.factorize(h["race_id"])[0]
    hdays, start = np.unique(h["day"].to_numpy(str), return_index=True) if len(h) else (np.array([], dtype=str), np.array([], int))
    stop = np.r_[start[1:], len(h)].astype(int)
    out = np.full((len(t), len(RATED) + 1), np.nan)
    tidx = t.groupby("day").indices

    def step(a: int, b: int) -> None:
        nonlocal base, th, dl, mo, bo, xm, xb
        c, f, r, m, bt, x = hc[a:b], hf[a:b], hr[a:b], hm[a:b], hb[a:b], hx[a:b]
        rc = hrace[a:b] - hrace[a]
        n = int(rc.max()) + 1
        grads = []
        for q in (0, 1):
            w0 = np.exp(base[c] + th[r] + dl[r, c] + mo[q][m] + bo[q][bt])
            gr, alive = np.zeros(b - a), np.ones(b - a, bool)
            for p in range(1, 6):
                hit = f == p
                has = np.zeros(n, bool)
                has[rc[hit]] = True
                w = w0 * alive
                den = np.bincount(rc, w, n)
                gr -= np.where(has[rc], w / np.maximum(den[rc], 1e-12), 0)
                gr[hit] += 1
                alive &= ~hit
            grads.append(gr)
        for q in (0, 1):
            np.add.at(mo[q], m, lr[q] * grads[q])
            np.add.at(bo[q], bt, lr[q] * grads[q])
        np.add.at(th, r, K_RACER * grads[0])
        np.add.at(dl, (r, c), K_COURSE * grads[0])
        np.add.at(base, c, K_BASE * grads[0])
        np.add.at(cnt, m, 1)
        base = base - base.mean()
        th, dl, mo, bo = th * 0.9997, dl * 0.9995, mo * dec, bo * dec
        ok = ~np.isnan(x)
        if ok.any():
            l0, r0, m0, b0 = hl[a:b][ok], r[ok], m[ok], bt[ok]
            e = x[ok] - xl[l0] - xr[r0] - xm[m0] - xb[b0]
            np.add.at(xl, l0, 0.002 * e)
            np.add.at(xr, r0, 0.03 * e)
            np.add.at(xm, m0, 0.04 * e)
            np.add.at(xb, b0, 0.02 * e)
        xm, xb = xm * 0.998, xb * 0.998

    at = 0
    for day in sorted(tidx):
        upto = f"{pd.Timestamp(day) - pd.Timedelta(days=lag):%Y%m%d}"     # この日までの結果を使う
        while at < len(hdays) and hdays[at] <= upto:
            step(int(start[at]), int(stop[at]))
            at += 1
        j = tidx[day]
        m, b, r = tm[j], tb[j], tr[j]
        out[j] = np.c_[mo[0][m], mo[1][m], xm[m], xr[r], bo[0][b], bo[1][b], xb[b], cnt[m]]
    res = pd.DataFrame(out.astype("float32"), columns=RATED + ["M_n"])
    g = res.groupby(t["race_id"].to_numpy())
    for c in RATED:
        res[f"{c}_rk"] = g[c].rank(ascending=False)
        res[f"{c}_df"] = res[c] - g[c].transform("mean")
    res.index = target.index
    return res[COLUMNS].astype("float32")

"""特徴量（Project 11 §3）。時点の規則（05 §7・11 §2）を守る。

レース日 D の特徴量に使う過去の結果（K）は、date ≤ D − lag の日のものだけ。
窓（window）つきの集計は「累積和の差」で求める（merge_asof、日付の後ろ向き一致）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import machine, speed, technique

CLASS_MAP = {"A1": 4, "A2": 3, "B1": 2, "B2": 1}
SUM_COLS = ["n", "win", "top2", "top3", "fin_sum", "st_sum", "st_sq", "st_n", "f_cnt", "late_cnt", "mae_cnt",
            "ex_rank_sum", "ex_n", "cdiff_sum", "cdiff_n", "strank_sum"]

# (名前, キー, 窓の日数)
WINDOWS = [
    ("rv7", ["racer_no", "venue"], 7),   # 今節（同じ場の直近7日）。朝の番組表には今節成績が無いので K から作る
    ("r30", ["racer_no"], 30),
    ("r180", ["racer_no"], 180),
    ("r365", ["racer_no"], 365),
    ("rl365", ["racer_no", "lane"], 365),
    ("rv730", ["racer_no", "venue"], 730),
    ("m60", ["venue", "motor_no"], 60),
    ("m120", ["venue", "motor_no"], 120),
    ("vl365", ["venue", "lane"], 365),
    # 追加（Project 22、2026-11-29 の下調べ：2025・2026 の両方で 1着・3連単の対数損失が良くなった）
    ("r90", ["racer_no"], 90),
    ("vl90", ["venue", "lane"], 90),
    ("rl730", ["racer_no", "lane"], 730),
]


def history(data: dict) -> pd.DataFrame:
    """過去の結果の1艇1行（集計の元）。出走した艇だけ（欠場は除く）。"""
    races = data["races"]
    ok_days = set(data["days"].loc[data["days"]["day_verdict"] != "stop", "date"].astype(str).str[:10])
    rr = races[(races["race_status"] == "completed") & (~races["quarantined"].astype(bool))]
    rr = rr[rr["date"].dt.strftime("%Y-%m-%d").isin(ok_days)]  # stop の日は使わない（全日 stop なら何も使わない）
    h = data["results"].merge(rr[["race_id", "date", "venue"]], on="race_id", how="inner", suffixes=("_x", ""))
    if "date_x" in h:
        h = h.drop(columns=["date_x"])
    h = h[h["result_class"] != "absent"].copy()
    fp = pd.to_numeric(h["finish_position"], errors="coerce")
    h["n"] = 1
    h["win"] = (fp == 1).astype(int)
    h["top2"] = (fp <= 2).astype(int)
    h["top3"] = (fp <= 3).astype(int)
    h["fin_sum"] = fp.fillna(7)  # 着外は 7 として平均に入れる
    stv = pd.to_numeric(h["st_value"], errors="coerce")
    normal_st = (h["st_flag"].fillna("") == "") & stv.notna()
    h["st_sum"] = np.where(normal_st, stv, 0.0)
    h["st_sq"] = np.where(normal_st, stv ** 2, 0.0)
    h["st_n"] = normal_st.astype(int)
    # そのレースで6艇中何番目に早く出たか（普通のSTの艇の中で。今節のST順位用、Project 56）
    h["strank_sum"] = pd.Series(np.where(normal_st, stv, np.nan), index=h.index).groupby(h["race_id"]).rank(method="average").fillna(0)
    h["f_cnt"] = (h["st_flag"] == "F").astype(int)
    h["late_cnt"] = (h["st_flag"] == "L").astype(int)
    ex = pd.to_numeric(h["exhibition_time"], errors="coerce")
    h["ex_rank"] = ex.groupby(h["race_id"]).rank(method="average")
    h["ex_rank_sum"] = h["ex_rank"].fillna(0)
    h["ex_n"] = h["ex_rank"].notna().astype(int)
    course = pd.to_numeric(h["course"], errors="coerce")
    h["cdiff_sum"] = (course - h["lane"]).fillna(0)
    h["mae_cnt"] = (course < h["lane"]).astype(int)  # 前付け（艇番より内のコースに入った）
    h["cdiff_n"] = course.notna().astype(int)
    h["motor_no"] = pd.to_numeric(h["motor_no"], errors="coerce")
    # 集計に要る列だけを残す（メモリを抑える）。race_id は試験・確認のために残す
    keep = ["race_id", "date", "racer_no", "venue", "lane", "motor_no"] + SUM_COLS
    h = h[keep].copy()
    h[SUM_COLS] = h[SUM_COLS].astype("float32")
    h["lane"] = h["lane"].astype("int8")
    return h


def _cum(h: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    daily = h.groupby(keys + ["date"], sort=False)[SUM_COLS].sum().reset_index()
    daily = daily.sort_values(keys + ["date"])
    daily[SUM_COLS] = daily.groupby(keys, sort=False)[SUM_COLS].cumsum()
    return daily.sort_values("date")


def _asof(target: pd.DataFrame, cum: pd.DataFrame, keys: list[str], on: str) -> pd.DataFrame:
    """target の各行について、date ≤ target[on] の最新の累積値（無ければ 0）。"""
    t = target[keys + [on, "_row"]].dropna(subset=keys).sort_values(on).copy()
    c = cum.rename(columns={"date": on}).copy()
    for k in keys:  # キーの型をそろえる（文字列のキーと、数値のキー）
        if k in ("racer_no", "venue"):
            t[k], c[k] = t[k].astype(str), c[k].astype(str)
        else:
            t[k], c[k] = t[k].astype("float64"), c[k].astype("float64")
    t[on], c[on] = t[on].astype("datetime64[ns]"), c[on].astype("datetime64[ns]")
    m = pd.merge_asof(t, c, on=on, by=keys, direction="backward", allow_exact_matches=True)
    return m.set_index("_row")[SUM_COLS].reindex(target["_row"]).fillna(0).to_numpy()


RV7_SHRINK_K = 4.0


def window_features(target: pd.DataFrame, h: pd.DataFrame, lag: int) -> pd.DataFrame:
    """target：1艇1行（race_id・date・venue・lane・racer_no・motor_no）。"""
    t = target.copy()
    t["_row"] = np.arange(len(t))
    t["_end"] = t["date"] - pd.Timedelta(days=lag)
    out = {}
    for name, keys, days in WINDOWS:
        cum = _cum(h, keys)
        t["_start"] = t["_end"] - pd.Timedelta(days=days)
        hi = _asof(t, cum, keys, "_end")
        lo = _asof(t, cum, keys, "_start")
        s = pd.DataFrame((hi - lo).astype("float32"), columns=SUM_COLS)
        n = s["n"].replace(0, np.nan)
        out[f"{name}_n"] = s["n"]
        out[f"{name}_win"] = s["win"] / n
        out[f"{name}_top2"] = s["top2"] / n
        out[f"{name}_top3"] = s["top3"] / n
        if name in ("rv7", "r30", "r180", "r365", "rv730", "rl365"):
            out[f"{name}_fin"] = s["fin_sum"] / n
        if name in ("rv7", "r365"):   # 今節の平均ST・平均ST順位（本人 12/5、Project 56）と、比べるふだん（1年）の順位
            stn = s["st_n"].replace(0, np.nan)
            out[f"{name}_strank"] = s["strank_sum"] / stn
            if name == "rv7":
                out["rv7_st"] = s["st_sum"] / stn
        if name in ("r180", "r365"):
            stn = s["st_n"].replace(0, np.nan)
            mean = s["st_sum"] / stn
            out[f"{name}_st"] = mean
            out[f"{name}_st_sd"] = np.sqrt(np.clip(s["st_sq"] / stn - mean ** 2, 0, None))
            out[f"{name}_f"] = s["f_cnt"]
            out[f"{name}_late"] = s["late_cnt"]
            out[f"{name}_exrank"] = s["ex_rank_sum"] / s["ex_n"].replace(0, np.nan)
            out[f"{name}_cdiff"] = s["cdiff_sum"] / s["cdiff_n"].replace(0, np.nan)
            out[f"{name}_mae"] = s["mae_cnt"] / s["cdiff_n"].replace(0, np.nan)
        if name in ("m60", "m120"):
            out[f"{name}_exrank"] = s["ex_rank_sum"] / s["ex_n"].replace(0, np.nan)
    # 今節の調子：今節 − ふだん（1年）。マイナス＝今節の方が早い（Project 56）
    out["rv7_st_vs"] = np.asarray(out["rv7_st"]) - np.asarray(out["r365_st"])
    out["rv7_strank_vs"] = np.asarray(out["rv7_strank"]) - np.asarray(out["r365_strank"])
    # 今節（同じ場の7日）の率は出走数が少ないと大きくぶれるので、ふだん（1年）に寄せる：(n·今節 + K·ふだん)/(n+K)、K=4
    # （2026-12-11、本人「よろしく」。2つの期間で3連単 −0.0003・−0.0007、Project 62）
    n7 = np.nan_to_num(np.asarray(out["rv7_n"], dtype="float64"))
    for a, b in (("rv7_win", "r365_win"), ("rv7_top2", "r365_top2"), ("rv7_top3", "r365_top3"), ("rv7_fin", "r365_fin")):
        prior = pd.Series(np.asarray(out[b], dtype="float64"))
        prior = prior.fillna(prior.mean()).to_numpy()
        cur = pd.Series(np.asarray(out[a], dtype="float64")).fillna(pd.Series(prior)).to_numpy()
        out[a] = ((n7 * cur + RV7_SHRINK_K * prior) / (n7 + RV7_SHRINK_K)).astype("float32")
    # 前に走った日からの日数（休み明け）。lag の日までの最後の出走日
    last = h[["racer_no", "date"]].drop_duplicates().rename(columns={"date": "_last"})
    last["_end"] = last["_last"]
    tt = t[["racer_no", "_end", "_row"]].dropna(subset=["racer_no"]).copy()
    tt["racer_no"], last["racer_no"] = tt["racer_no"].astype(str), last["racer_no"].astype(str)
    tt["_end"], last["_end"] = tt["_end"].astype("datetime64[ns]"), last["_end"].astype("datetime64[ns]")
    m = pd.merge_asof(tt.sort_values("_end"), last.sort_values("_end"), on="_end", by="racer_no", direction="backward")
    gap = (m.set_index("_row")["_end"] - m.set_index("_row")["_last"]).dt.days
    out["rest_days"] = gap.reindex(t["_row"]).to_numpy() + lag
    # 値は位置で対応づける（target の索引が 0 から始まらなくても、ずれないように）
    return pd.DataFrame({k: np.asarray(v, dtype="float32") for k, v in out.items()}, index=target.index)


def program_features(data: dict) -> pd.DataFrame:
    """番組表（B）から、レース日の朝に分かる項目。"""
    e = data["entries"].merge(
        data["races"][["race_id", "date", "venue", "race_no", "distance_m", "meet_day", "deadline_time"]],
        on="race_id", how="inner", suffixes=("_x", ""))
    if "date_x" in e:
        e = e.drop(columns=["date_x"])
    f = pd.DataFrame(index=e.index)
    for c in ["race_id", "date", "venue", "race_no", "lane", "racer_no", "motor_no"]:
        f[c] = e[c]
    f["motor_no"] = pd.to_numeric(f["motor_no"], errors="coerce")
    f["venue_code"] = pd.to_numeric(e["venue"], errors="coerce")
    f["cls"] = e["class"].map(CLASS_MAP)
    for c in ["age", "weight", "nat_win", "nat_2r", "loc_win", "loc_2r", "motor_2r", "boat_2r",
              "distance_m", "meet_day"]:
        f[c] = pd.to_numeric(e[c], errors="coerce")
    f["deadline_hour"] = pd.to_numeric(e["deadline_time"].astype(str).str[:2], errors="coerce")
    num = [c for c in f.columns if c not in ("race_id", "date", "venue", "racer_no") and f[c].dtype == "float64"]
    f[num] = f[num].astype("float32")
    ser = e["series_orders"].fillna("").astype(str)
    digits = ser.apply(lambda s: [int(ch) for ch in s if ch.isdigit() and ch != "0"])
    f["ser_n"] = ser.str.len()
    f["ser_mean"] = digits.apply(lambda x: np.mean(x) if x else np.nan)
    f["ser_win"] = digits.apply(lambda x: sum(1 for v in x if v == 1))
    f["ser_bad"] = ser.apply(lambda s: sum(1 for ch in s if not ch.isdigit()))
    return f


RELATIVE = ["nat_win", "nat_2r", "motor_2r", "cls", "r30_top2", "r180_win", "r180_top2", "r180_st",
            "r180_fin", "rl365_top2", "r365_st", "m60_top2", "rv7_fin", "rv730_win", "rl365_win",
            "r180_exrank", "m120_top2", "rv7_st", "rv7_strank", "rv7_st_vs"]


# 隣と1号艇（Project 22）：内側の隣（艇番 −1）・外側の隣（艇番 +1）・1号艇のこの項目を、各艇の行に付ける
NEIGHBOR = ["r180_st", "r180_win", "cls", "r180_mae", "nat_win", "rl365_win"]


def neighbor_features(f: pd.DataFrame) -> pd.DataFrame:
    """レースの単位で閉じた計算（同じ race_id の番組表の艇だけを見る）。相手がいなければ NaN。"""
    base = f[["race_id", "lane"] + NEIGHBOR].copy()
    base["lane"] = pd.to_numeric(base["lane"]).astype(int)
    key = f[["race_id", "lane"]].copy()
    key["lane"] = pd.to_numeric(key["lane"]).astype(int)
    out = {}
    for off, tag in ((-1, "in"), (1, "out")):
        nb = base.copy()
        nb["lane"] = nb["lane"] - off  # 相手の艇番 = 自分の艇番 + off
        m = key.merge(nb.drop_duplicates(["race_id", "lane"]), on=["race_id", "lane"], how="left")
        for c in NEIGHBOR:
            out[f"g3_{tag}_{c}"] = m[c].to_numpy()
    l1 = base[base["lane"] == 1].drop(columns=["lane"]).drop_duplicates("race_id")
    m = key.merge(l1, on="race_id", how="left")
    for c in NEIGHBOR:
        out[f"g3_l1_{c}"] = m[c].to_numpy()
    out["g3_st_vs_in"] = f["r180_st"].to_numpy() - out["g3_in_r180_st"]
    out["g3_st_vs_l1"] = f["r180_st"].to_numpy() - out["g3_l1_r180_st"]
    return pd.DataFrame({k: np.asarray(v, dtype="float32") for k, v in out.items()}, index=f.index)


def _finish(f: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """レース内の比較と正解を付ける（レースの単位で閉じた計算なので、年ごとに分けても同じ）。"""
    f = pd.concat([f, neighbor_features(f)], axis=1)
    rel = {}
    for c in RELATIVE:
        g = f.groupby("race_id")[c]
        rel[f"{c}_rank"] = g.rank(ascending=False, method="average").astype("float32")
        rel[f"{c}_diff"] = (f[c] - g.transform("mean")).astype("float32")
    f = pd.concat([f, pd.DataFrame(rel, index=f.index)], axis=1)
    res = results[["race_id", "lane", "finish_position", "result_class"]]
    f = f.merge(res, on=["race_id", "lane"], how="left")
    f["finish_position"] = pd.to_numeric(f["finish_position"], errors="coerce")
    f["won"] = (f["finish_position"] == 1).astype("int8")
    return f


# ---------------------------------------------------------------- 選手のレーティング（Project 35）
# 枠（場×艇番の1着の割合）と相手を考えた期待と、実際の着順の差で、選手の点数を毎日上げ下げする（Plackett–Luce の勾配）。
# elo_w：1着だけで更新、elo_3：1〜3着の順で更新。予測の日 D の点数は、date ≤ D − lag の結果だけで作る。
# 始まりは h の最初の日（学習も毎朝も同じ年から読む）。枠の基本の強さは h の最初の1年の1着の割合。
RATING_K = 0.02
RATING = ["elo_w", "elo_3", "elo_n", "elo_w_rank", "elo_w_diff", "elo_3_rank", "elo_3_diff"]


def rating_features(target: pd.DataFrame, h: pd.DataFrame, lag: int, k: float = RATING_K) -> pd.DataFrame:
    """target：1艇1行（race_id・date・racer_no）。返り値は target と同じ並び・index の RATING の列。"""
    out = pd.DataFrame(index=target.index, columns=RATING, dtype="float32")
    if len(target) == 0:
        return out
    hh = h[["race_id", "date", "racer_no", "venue", "lane", "win", "top2", "top3"]].copy()
    hh["racer_no"] = hh["racer_no"].astype(str)
    hh["lane"] = hh["lane"].astype(int)
    tr = target[["race_id", "date", "racer_no"]].copy()
    tr["racer_no"] = tr["racer_no"].astype(str)
    tr["date"] = pd.to_datetime(tr["date"])
    codes, uniq = pd.factorize(pd.concat([hh["racer_no"], tr["racer_no"]], ignore_index=True))
    hh["ri"], tr["ri"] = codes[:len(hh)], codes[len(hh):]
    nR = len(uniq)
    th_w, th_3, cnt = np.zeros(nR), np.zeros(nR), np.zeros(nR)
    # 枠の基本の強さ
    if len(hh):
        first = pd.Timestamp(hh["date"].min())
        y1 = hh[hh["date"] < first + pd.Timedelta(days=365)]
        wr = y1.groupby(["venue", "lane"])["win"].mean().clip(lower=1e-3)
        beta = np.log(wr).rename("beta").reset_index()
        hh = hh.merge(beta, on=["venue", "lane"], how="left")
        hh["beta"] = hh["beta"].fillna(np.log(1 / 6))
        hh["pos"] = np.where(hh["win"] == 1, 1, np.where(hh["top2"] == 1, 2, np.where(hh["top3"] == 1, 3, 9)))
        hh = hh.sort_values(["date", "race_id", "lane"]).reset_index(drop=True)
    # 日付の型（Timestamp と numpy の datetime64）が環境で変わっても引けるように、日ごとの組を並びで持つ
    day_groups = [(pd.Timestamp(d), g) for d, g in hh.groupby("date", sort=True)] if len(hh) else []

    def update(g):
        rk = pd.factorize(g["race_id"])[0]
        R = rk.max() + 1
        ri = np.full((R, 6), -1)
        be = np.full((R, 6), -np.inf)
        po = np.full((R, 6), 9)
        ln = g["lane"].to_numpy() - 1
        ri[rk, ln] = g["ri"].to_numpy()
        be[rk, ln] = g["beta"].to_numpy()
        po[rk, ln] = g["pos"].to_numpy()
        present = ri >= 0
        gw, g3 = np.zeros(nR), np.zeros(nR)
        for th, acc, stages in ((th_w, gw, 1), (th_3, g3, 3)):
            u = np.where(present, be + th[np.where(present, ri, 0)], -np.inf)
            rem = present.copy()
            for s in range(1, stages + 1):
                is_s = (po == s) & rem
                ok = (is_s.sum(1) == 1) & (rem.sum(1) >= 2)
                if s > 1:
                    ok &= prev_ok
                uu = np.where(rem, u, -np.inf)
                mx = uu.max(1, keepdims=True)
                e = np.where(rem, np.exp(uu - np.where(np.isfinite(mx), mx, 0)), 0.0)
                p = e / np.where(e.sum(1, keepdims=True) > 0, e.sum(1, keepdims=True), 1)
                grad = (is_s.astype(float) - p) * ok[:, None]
                m = present & ok[:, None]
                np.add.at(acc, ri[m], grad[m])
                rem = rem & ~is_s
                prev_ok = ok
        th_w[:] += k * gw
        th_3[:] += k * g3
        np.add.at(cnt, g["ri"].to_numpy(), 1)

    vals = np.zeros((len(tr), 3), dtype="float64")
    pos = 0
    tr_sorted = tr.reset_index().sort_values("date")
    for d, g in tr_sorted.groupby("date", sort=True):
        cut = pd.Timestamp(d) - pd.Timedelta(days=lag)
        while pos < len(day_groups) and day_groups[pos][0] <= cut:
            update(day_groups[pos][1])
            pos += 1
        idx = tr.index.get_indexer(g["index"])
        r = g["ri"].to_numpy()
        vals[idx, 0], vals[idx, 1], vals[idx, 2] = th_w[r], th_3[r], cnt[r]
    out["elo_w"], out["elo_3"], out["elo_n"] = vals[:, 0], vals[:, 1], vals[:, 2]
    rid = target["race_id"].to_numpy()
    for c in ("elo_w", "elo_3"):
        g = out[c].astype("float64").groupby(rid)
        out[f"{c}_rank"] = g.rank(ascending=False, method="average").to_numpy()
        out[f"{c}_diff"] = (out[c].astype("float64") - g.transform("mean")).to_numpy()
    return out.astype("float32")


# ---------------------------------------------------------------- 女子選手（Project 37）
# 公式の番組表に性別の欄は無い。レース名に「女子」などがあるレース（「ほぼ女子」は除く）の選手を手がかりに、
# 女子選手の割合が 6割以上の節（場 × 節の初日）を「女子だけの節」として、その節の全選手を女子とする（繰り返す）。
# 2023〜2026 では 1,795人中 334人、女子だけの節 217（女子の割合が 6割〜99% の節は 0）。
WOMEN_NAME = "女子|レディ|ヴィーナス|クイーン|女王"
WOMEN = ["woman", "n_women", "all_women"]


def women_set(data: dict) -> set[str]:
    races, entries = data["races"], data["entries"]
    if races.empty or entries.empty or "race_name" not in races:
        return set()
    r = races[["race_id", "date", "venue", "race_name", "meet_day"]].copy()
    md = pd.to_numeric(r["meet_day"], errors="coerce").fillna(1)
    r["meet"] = r["venue"].astype(str) + "_" + (pd.to_datetime(r["date"]) - pd.to_timedelta(md - 1, unit="D")).dt.strftime("%Y%m%d")
    e = entries[["race_id", "racer_no"]].merge(r, on="race_id", how="inner")
    e["racer_no"] = e["racer_no"].astype(str)
    name = e["race_name"].fillna("").astype(str)
    w = set(e.loc[name.str.contains(WOMEN_NAME) & ~name.str.contains("ほぼ"), "racer_no"])
    parts = e.groupby("meet")["racer_no"].apply(set)
    for _ in range(10):
        allw = [s for s in parts if s and len(s & w) / len(s) >= 0.6]
        new = w.union(*allw) if allw else set(w)
        if new == w:
            break
        w = new
    return w


def women_features(target: pd.DataFrame, wset: set[str]) -> pd.DataFrame:
    """target：1艇1行（race_id・racer_no）。レースの単位で閉じた計算。"""
    woman = target["racer_no"].astype(str).isin(wset).astype("float32")
    g = woman.groupby(target["race_id"].to_numpy())
    n = g.transform("sum")
    size = g.transform("size")
    return pd.DataFrame({"woman": woman.to_numpy(), "n_women": n.to_numpy(),
                         "all_women": (n == size).astype("float32").to_numpy()},
                        index=target.index).astype("float32")


def release() -> None:
    """使い終わったメモリを OS に返す（Linux の glibc だけ。ほかの環境では何もしない）。計算には関係しない。"""
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def build_years(data: dict, lag: int, h: pd.DataFrame | None = None, parts: int = 1):
    """年ごとに特徴量を作って順に返す（メモリを抑えるため）。各年の結果は build() の該当部分と同じ。
    parts：1年をさらに月で分ける数（1・2・3・4・6・12）。分けても各行の値は同じ（2027-01-02 に学習したモデルの一致で確認）。"""
    if h is None:
        h = history(data)
    prog = program_features(data)
    rating = rating_features(prog, h, lag)
    wset = women_set(data)
    tech = technique.technique_features(prog, technique.technique_history(data), lag)   # 決まり手と相性（Project 114）
    release()
    mach = machine.machine_features(prog, data["entries"], machine.machine_history(data), lag)   # モーターとボートの力（Project 115）
    release()
    spd = speed.speed_features(prog, data["entries"], speed.speed_history(data), mach, lag)   # 競走タイム・今節の足・隣との差（Project 122）
    release()
    years, block = prog["date"].dt.year, (prog["date"].dt.month - 1) // (12 // parts)
    for y in sorted(years.unique()):
        # 勝率などの集計は、履歴の無い選手を「表の平均」で埋める所があるので、分けずに1年まとめて作る
        win = window_features(prog.loc[years == y], h, lag)
        for b in sorted(block[years == y].unique()):
            f = prog.loc[(years == y) & (block == b)]
            f = pd.concat([f, win.loc[f.index], rating.loc[f.index], women_features(f, wset),
                           tech.loc[f.index], mach.loc[f.index], spd.loc[f.index]], axis=1)
            res = data["results"][data["results"]["race_id"].isin(set(f["race_id"]))]
            f = _finish(f.reset_index(drop=True), res)
            yield int(y), f
            del f, res
            release()


def build(data: dict, lag: int, h: pd.DataFrame | None = None) -> pd.DataFrame:
    """全レースの1艇1行の特徴量と正解。"""
    return pd.concat([f for _, f in build_years(data, lag, h)], ignore_index=True)


FEATURES_EXCLUDE = {"race_id", "date", "venue", "racer_no", "motor_no", "finish_position", "result_class", "won"}
# 朝の番組表（BoatraceOpenAPI programs）では、公式の B と値が違う・無い項目（2026-11-23 の調査、Project 18）。
# 学習と毎朝の予測で同じ定義にするため、モデルには入れない。
# weight：朝は小数（その時点の体重）で B は整数。loc_win・loc_2r：約13% が違う。今節成績・節日：朝には無い。
NOT_IN_MORNING = {"weight", "loc_win", "loc_2r", "meet_day", "ser_n", "ser_mean", "ser_win", "ser_bad"}
# 公式の B が当日に出し直されて変わる項目（2026-11-25 の調査、Project 20）。過去の B は出し直し後の版なので、
# 学習には朝に分からない値（周回短縮の距離・交換後のボート）が入る。モデルには入れない（本人の承認 2026-11-25）。
CHANGES_DURING_DAY = {"distance_m", "boat_2r"}


def feature_columns(f: pd.DataFrame) -> list[str]:
    return [c for c in f.columns
            if c not in FEATURES_EXCLUDE and c not in NOT_IN_MORNING and c not in CHANGES_DURING_DAY]

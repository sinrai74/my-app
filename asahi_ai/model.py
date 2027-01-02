"""モデル（Project 11 §4）。

- LightGBM で艇ごとの点数 s を学習する。目的関数はレース内の softmax（条件付きロジット）：
  1着の確率 p_i = exp(s_i) / Σ_j exp(s_j)。勾配 p_i − y_i、ヘッセ p_i(1 − p_i)。
- 2・3着と3連単は Plackett–Luce。2着の段は exp(λ2·s)、3着の段は exp(λ3·s) で選ぶ（Harville の偏りの補正）。
  λ2・λ3 は検証の期間で、3連単の対数尤度が最大になるように合わせる。
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

PERMS = np.array(list(itertools.permutations(range(6), 3)))  # 120 通り（艇のレース内の位置）


def _group_softmax(score: np.ndarray, group_idx: np.ndarray) -> np.ndarray:
    mx = pd.Series(score).groupby(group_idx).transform("max").to_numpy()
    e = np.exp(score - mx)
    return e / pd.Series(e).groupby(group_idx).transform("sum").to_numpy()


def make_objective(group_idx: np.ndarray):
    def obj(preds, dataset):
        y = dataset.get_label()
        p = _group_softmax(preds, group_idx)
        return p - y, np.maximum(p * (1 - p), 1e-6)
    return obj


def make_metric(group_idx: np.ndarray):
    def metric(preds, dataset):
        y = dataset.get_label()
        p = _group_softmax(preds, group_idx)
        ll = -np.log(np.clip(p[y == 1], 1e-12, 1)).mean()
        return "race_logloss", ll, False
    return metric


def _valid_races(df: pd.DataFrame) -> pd.DataFrame:
    """学習・評価に使う行：出走した艇（欠場を除く）で、1着がちょうど1艇のレース。"""
    return df.iloc[_valid_order(df)].reset_index(drop=True)


def _valid_order(df: pd.DataFrame) -> np.ndarray:
    """_valid_races の行の位置（並べ替えた後の順）。大きい表の写しを何枚も作らないように、小さい列だけで決める。"""
    run = (df["result_class"].notna() & (df["result_class"] != "absent")).to_numpy()
    d = pd.DataFrame({"race_id": df["race_id"].to_numpy(), "lane": df["lane"].to_numpy(), "won": df["won"].to_numpy(),
                      "pos": np.arange(len(df))})[run]
    d = d[d.groupby("race_id")["won"].transform("sum") == 1]
    return d.sort_values(["race_id", "lane"])["pos"].to_numpy()


def _matrix(df: pd.DataFrame, rows: np.ndarray, features: list[str]) -> np.ndarray:
    """df の rows 行・features 列を、学習にそのまま渡せる行列に1列ずつ写す（表の写しを重ねて持たないため）。"""
    x = np.empty((len(rows), len(features)), dtype=np.result_type(np.float32, *{df[c].dtype for c in features}))
    for i, c in enumerate(features):
        x[:, i] = df[c].to_numpy()[rows]
    return x


class StrengthModel:
    def __init__(self, params: dict | None = None, num_rounds: int = 2000):
        # 2027-01-01（Project 121）：材料が約210個に増えたので、木ごとに見せる材料を 80%→25% に絞り、葉を 31→20、
        # 1枚の最小を 200→400、L2 を 1→10 にした。3連単の対数損失 2025年 −0.0023・2026年 −0.0043。
        self.params = {"learning_rate": 0.03, "num_leaves": 20, "min_data_in_leaf": 400,
                       "feature_fraction": 0.25, "bagging_fraction": 0.8, "bagging_freq": 1,
                       "lambda_l2": 10.0, "verbose": -1, "seed": 7, **(params or {})}
        self.num_rounds = num_rounds
        self.booster = None
        self.features: list[str] = []
        self.lam = (1.0, 1.0)
        self.temp = 1.0

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame, features: list[str], fit_lam: bool = True):
        import lightgbm as lgb
        # train は表そのものか、表を返す関数。関数なら、学習用の形に写したら表をすぐ捨てられる（メモリのため。2027-01-02）
        if callable(train):
            train = train()
        order, va = _valid_order(train), _valid_races(valid)
        self.features = features
        gtr = pd.factorize(train["race_id"].iloc[order])[0]
        ytr = train["won"].iloc[order].reset_index(drop=True)
        self.n_train_races = int(train["race_id"].nunique())
        x = _matrix(train, order, features)
        del train
        gva = pd.factorize(va["race_id"])[0]
        dtr = lgb.Dataset(x, label=ytr, feature_name=list(features), free_raw_data=True, params=dict(self.params))
        dtr.pandas_categorical = []     # 表のまま渡したときと同じ書き出しにする
        dva = lgb.Dataset(va[features], label=va["won"], reference=dtr, free_raw_data=True, params=dict(self.params))
        # 学習用の形に変えたら元の表は要らない（メモリのため）。区切りを決める乱数の種は params の seed なので、上で渡しておく
        del x
        dtr.construct()
        dva.construct()
        params = {**self.params, "objective": make_objective(gtr), "metric": "None"}
        # 検証の評価は検証の集合のグループで行う
        evals = {}

        def feval(preds, ds):
            if len(preds) == len(gva):
                return make_metric(gva)(preds, ds)
            return make_metric(gtr)(preds, ds)
        self.booster = lgb.train(params, dtr, num_boost_round=self.num_rounds, valid_sets=[dva],
                                 valid_names=["valid"], feval=feval,
                                 callbacks=[lgb.early_stopping(100, verbose=False), lgb.record_evaluation(evals)])
        raw = self.booster.predict(va[features], num_iteration=self.booster.best_iteration)
        self.temp = fit_temperature(raw, gva, va["won"].to_numpy())
        if fit_lam:
            self.lam = fit_lambda(self.score(va), va)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.temp * self.booster.predict(df[self.features], num_iteration=self.booster.best_iteration)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """df：1艇1行（同じ race_id に 6 行以内）。1着の確率と3連単120通りの確率。"""
        d = df.sort_values(["race_id", "lane"]).reset_index(drop=True)
        d["score"] = self.score(d)
        return race_probabilities(d, self.lam)


# 2着・3着の段の分母は「残っている艇の重みの和」。引き算（全体 − 1着 − 2着）は桁落ちするので使わない
_M2 = np.ones((120, 6))
_M2[np.arange(120), PERMS[:, 0]] = 0
_M3 = _M2.copy()
_M3[np.arange(120), PERMS[:, 1]] = 0


def _trifecta_matrix(s: np.ndarray, lam: tuple[float, float]) -> np.ndarray:
    """s：(レース数, 6) の点数（艇がいない所は −inf）。返り値：(レース数, 120) の確率。

    出走が3艇未満のレースは、3連単が成り立たないので全部 0（合計 0）。
    """
    a, b, c = PERMS[:, 0], PERMS[:, 1], PERMS[:, 2]
    finite = np.isfinite(s)

    def stage(weight):
        mx = np.max(np.where(finite, weight, -np.inf), axis=1, keepdims=True)
        mx = np.where(np.isfinite(mx), mx, 0.0)
        return np.where(finite, np.exp(np.where(finite, weight, 0.0) - mx), 0.0)
    w1, w2, w3 = stage(s), stage(lam[0] * s), stage(lam[1] * s)
    with np.errstate(divide="ignore", invalid="ignore"):
        p1 = w1[:, a] / w1.sum(1, keepdims=True)
        p2 = w2[:, b] / (w2 @ _M2.T)
        p3 = w3[:, c] / (w3 @ _M3.T)
        p = p1 * p2 * p3
    p = np.where(np.isfinite(p), p, 0.0)
    return p


def _to_matrix(d: pd.DataFrame, col: str) -> tuple[np.ndarray, list[str], np.ndarray]:
    races = pd.unique(d["race_id"])
    idx = pd.Index(races).get_indexer(d["race_id"])
    m = np.full((len(races), 6), -np.inf)
    lanes = d["lane"].astype(int).to_numpy() - 1
    m[idx, lanes] = d[col].to_numpy()
    return m, list(races), idx


def race_probabilities(d: pd.DataFrame, lam: tuple[float, float]) -> pd.DataFrame:
    m, races, _ = _to_matrix(d, "score")
    p1 = np.exp(m - m.max(1, keepdims=True))
    p1 = p1 / p1.sum(1, keepdims=True)
    tri = _trifecta_matrix(m, lam)
    out = pd.DataFrame({"race_id": races})
    for i in range(6):
        out[f"p_win_{i + 1}"] = p1[:, i]
    out["tri"] = list(tri)
    out["tri_sum"] = tri.sum(1)
    out["win_sum"] = p1.sum(1)
    return out


def trifecta_index(order: tuple[int, int, int]) -> int:
    """(1着, 2着, 3着) の艇番 → 120 通りの何番目か。"""
    key = tuple(x - 1 for x in order)
    return int(np.where((PERMS == key).all(1))[0][0])


def actual_trifecta(d: pd.DataFrame) -> pd.Series:
    """race_id → 実際の3連単の位置（1〜3着が1艇ずつのレースだけ。それ以外は NaN）。"""
    fin = d[d["finish_position"].isin([1, 2, 3])].sort_values(["race_id", "finish_position"])
    g = fin.groupby("race_id")
    ok = g["finish_position"].apply(lambda x: list(x) == [1, 2, 3])
    lanes = g["lane"].apply(lambda x: tuple(int(v) for v in x))
    res = {r: trifecta_index(lanes[r]) for r in ok.index if ok[r]}
    return pd.Series(res, dtype=float)


def fit_lambda(score: np.ndarray, va: pd.DataFrame) -> tuple[float, float]:
    from scipy.optimize import minimize
    d = va.copy()
    d["score"] = score
    m, races, _ = _to_matrix(d, "score")
    act = actual_trifecta(d).reindex(races).to_numpy()
    keep = ~np.isnan(act)
    m, act = m[keep], act[keep].astype(int)

    def nll(x):
        p = _trifecta_matrix(m, (x[0], x[1]))[np.arange(len(act)), act]
        return -np.log(np.clip(p, 1e-12, 1)).mean()
    r = minimize(nll, x0=[0.8, 0.6], bounds=[(0.1, 2.0), (0.1, 2.0)], method="L-BFGS-B")
    return float(r.x[0]), float(r.x[1])


def fit_temperature(raw: np.ndarray, group_idx: np.ndarray, y: np.ndarray) -> float:
    """1着の確率の較正：点数に掛ける係数 a を、検証の期間のレース内の対数損失が最小になるように決める。"""
    from scipy.optimize import minimize_scalar

    def nll(a):
        p = _group_softmax(a * raw, group_idx)
        return -np.log(np.clip(p[y == 1], 1e-12, 1)).mean()
    r = minimize_scalar(nll, bounds=(0.3, 3.0), method="bounded")
    return float(r.x)


# ---------------------------------------------------------------- 着順ごとのモデル（Project 28）
# 上の着の艇番で条件を付ける特徴量（Project 34）。c_w1：1着の艇番、c_d1：自分の艇番 − 1着の艇番。
# 3着の段は 2着の艇番（c_w2・c_d2）も使う。4号艇のまくりに5号艇が続く、などの形を学ぶため。
COND = {2: ["c_w1", "c_d1"], 3: ["c_w1", "c_w2", "c_d1", "c_d2"]}


def _add_cond(d: pd.DataFrame, k: int, w1, w2=None) -> pd.DataFrame:
    lane = d["lane"].astype(float).to_numpy()
    d["c_w1"] = np.asarray(w1, dtype="float32")
    d["c_d1"] = (lane - d["c_w1"].to_numpy()).astype("float32")
    if k == 3:
        d["c_w2"] = np.asarray(w2, dtype="float32")
        d["c_d2"] = (lane - d["c_w2"].to_numpy()).astype("float32")
    return d


def stage_data(df: pd.DataFrame, k: int, cond: bool = False) -> pd.DataFrame:
    """k 着（2 か 3）を学習するための行：k−1 着までに入った艇を除き、k 着になった艇を won=1 にする。
    1レースに k 着がちょうど1艇あるレースだけが学習に使われる（_valid_races）。
    cond=True なら、実際の上の着の艇番を COND[k] の列として足す（上の着が1艇に決まらないレースは除く）。"""
    run = (df["result_class"].notna() & (df["result_class"] != "absent")).to_numpy()
    fp = pd.to_numeric(df["finish_position"], errors="coerce").to_numpy(float)
    use = run & ~(fp < k)
    w1 = w2 = None
    if cond:
        def lane_of(pos):
            x = df.loc[run & (fp == pos), ["race_id", "lane"]]
            x = x[~x["race_id"].duplicated(keep=False)]
            return x.set_index("race_id")["lane"].astype(float)
        w1 = lane_of(1).reindex(df["race_id"]).to_numpy()
        use &= ~np.isnan(w1)
        if k == 3:
            w2 = lane_of(2).reindex(df["race_id"]).to_numpy()
            use &= ~np.isnan(w2)
    pos = np.flatnonzero(use)   # 1列ずつ写す（表の写しを重ねて持たないため）
    d = pd.DataFrame({c: df[c].array.take(pos) for c in df.columns}, index=df.index[pos], copy=False)
    if cond:
        d = _add_cond(d, k, w1[use], None if w2 is None else w2[use])
    d["won"] = (fp[use] == k).astype(int)
    return d


def _trifecta_stage(m1: np.ndarray, m2: np.ndarray, m3: np.ndarray) -> np.ndarray:
    """着順ごとの点数（各 (レース数, 6)、艇がいない所は −inf）→ 3連単120通りの確率。
    P(a-b-c) = 1着の確率(a) × 2着の点数で a を除いた中の b × 3着の点数で a・b を除いた中の c。"""
    a, b, c = PERMS[:, 0], PERMS[:, 1], PERMS[:, 2]
    finite = np.isfinite(m1)

    def w(m):
        mx = np.max(np.where(finite, m, -np.inf), axis=1, keepdims=True)
        mx = np.where(np.isfinite(mx), mx, 0.0)
        return np.where(finite, np.exp(np.where(finite, m, 0.0) - mx), 0.0)
    w1, w2, w3 = w(m1), w(m2), w(m3)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (w1[:, a] / w1.sum(1, keepdims=True)) * (w2[:, b] / (w2 @ _M2.T)) * (w3[:, c] / (w3 @ _M3.T))
    return np.where(np.isfinite(p), p, 0.0)


def race_probabilities_stage(d: pd.DataFrame) -> pd.DataFrame:
    """d：score（1着）・score2・score3 の列を持つ。1着の確率と3連単120通り（着順ごとのモデル）。"""
    m1, races, _ = _to_matrix(d, "score")
    m2, _, _ = _to_matrix(d, "score2")
    m3, _, _ = _to_matrix(d, "score3")
    p1 = np.exp(m1 - m1.max(1, keepdims=True))
    p1 = p1 / p1.sum(1, keepdims=True)
    tri = _trifecta_stage(m1, m2, m3)
    out = pd.DataFrame({"race_id": races})
    for i in range(6):
        out[f"p_win_{i + 1}"] = p1[:, i]
    out["tri"] = list(tri)
    out["tri_sum"] = tri.sum(1)
    out["win_sum"] = p1.sum(1)
    return out


def _masked_softmax(m: np.ndarray) -> np.ndarray:
    """最後の軸で softmax。−inf は確率 0。全部 −inf なら全部 0。"""
    fin = np.isfinite(m)
    mx = np.max(np.where(fin, m, -np.inf), axis=-1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    e = np.where(fin, np.exp(np.where(fin, m, 0.0) - mx), 0.0)
    s = e.sum(-1, keepdims=True)
    return np.where(s > 0, e / np.where(s > 0, s, 1), 0.0)


def cond_scores(d: pd.DataFrame, s2, s3) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """d：1艇1行（race_id・lane・score と特徴量）。s2・s3：COND の列を使う2着・3着のモデル（.score(df)）。
    → m1 (R,6)、m2 (R,6,6)＝1着が a のときの各艇の2着の点数、m3 (R,6,6,6)＝1・2着が a・b のときの3着の点数。"""
    d = d.sort_values(["race_id", "lane"]).reset_index(drop=True)
    m1, races, ri = _to_matrix(d, "score")
    R = len(races)
    li = d["lane"].astype(int).to_numpy() - 1
    present = np.isfinite(m1)
    row_ok = np.isfinite(d["score"].to_numpy(dtype=float))   # 1着の点数が無い艇は2着・3着の候補にもしない（点検の指摘7）
    m2 = np.full((R, 6, 6), -np.inf)
    m3 = np.full((R, 6, 6, 6), -np.inf)
    for a in range(6):
        sel = present[ri, a] & (li != a) & row_ok
        if sel.any():
            x = _add_cond(d.loc[sel].copy(), 2, np.full(sel.sum(), a + 1.0))
            m2[ri[sel], a, li[sel]] = s2.score(x)
        for b in range(6):
            if b == a:
                continue
            sel = present[ri, a] & present[ri, b] & (li != a) & (li != b) & row_ok
            if sel.any():
                x = _add_cond(d.loc[sel].copy(), 3, np.full(sel.sum(), a + 1.0), np.full(sel.sum(), b + 1.0))
                m3[ri[sel], a, b, li[sel]] = s3.score(x)
    return m1, m2, m3, races


def trifecta_cond(m1: np.ndarray, m2: np.ndarray, m3: np.ndarray) -> np.ndarray:
    """P(a-b-c) = 1着の確率(a) × softmax(m2[a])(b) × softmax(m3[a,b])(c)。"""
    p1 = _masked_softmax(m1)
    q2 = _masked_softmax(m2)
    q3 = _masked_softmax(m3)
    a, b, c = PERMS[:, 0], PERMS[:, 1], PERMS[:, 2]
    return p1[:, a] * q2[:, a, b] * q3[:, a, b, c]


def race_probabilities_cond(d: pd.DataFrame, s2, s3) -> pd.DataFrame:
    m1, m2, m3, races = cond_scores(d, s2, s3)
    p1 = _masked_softmax(m1)
    tri = trifecta_cond(m1, m2, m3)
    out = pd.DataFrame({"race_id": races})
    for i in range(6):
        out[f"p_win_{i + 1}"] = p1[:, i]
    out["tri"] = list(tri)
    out["tri_sum"] = tri.sum(1)
    out["win_sum"] = p1.sum(1)
    return out


# ---------------------------------------------------------------- 帯ごとの補正（Project 29。期待値の判断だけに使う）
def _pav(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """重み付きの単調増加の当てはめ（pool adjacent violators）。"""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            wt, c = wts[-2] + wts[-1], cnt[-2] + cnt[-1]
            vals[-2:], wts[-2:], cnt[-2:] = [v], [wt], [c]
    return np.repeat(vals, cnt)


def fit_band_calibration(T: np.ndarray, act: np.ndarray, n_bins: int = 40) -> list[list[float]]:
    """T：(レース数, 120) の確率、act：実際の組の番号（−1 は除く）。→ [[予測, 実際], ...]（単調増加）。"""
    ok = act >= 0
    p = T[ok].ravel()
    y = np.zeros_like(T[ok])
    y[np.arange(ok.sum()), act[ok]] = 1
    y = y.ravel()
    keep = p > 0
    p, y = p[keep], y[keep]
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    xs, ys, ws = [], [], []
    for k in range(len(edges) - 1):
        m = b == k
        if m.any():
            xs.append(float(p[m].mean())); ys.append(float(y[m].mean())); ws.append(float(m.sum()))
    ys = _pav(np.array(ys), np.array(ws))
    return [[x, max(float(v), 1e-7)] for x, v in zip(xs, ys)]


def apply_band_calibration(T: np.ndarray, table: list[list[float]]) -> np.ndarray:
    """帯ごとの補正をかけて、レースごとに足して1に直す。table が空なら元のまま。"""
    if not table:
        return T
    x = np.array([t[0] for t in table]); y = np.array([t[1] for t in table])
    Q = np.where(T > 0, np.interp(T, x, y), 0.0)
    s = Q.sum(-1, keepdims=True)
    return np.where(s > 0, Q / np.where(s > 0, s, 1), T)

"""2連単・2連複の答え合わせ（Project 40）。締切3分前に保存した odds2tf のページ（odds2/）と、朝の予測・直前の予測、
K の確定配当で、モデルの2連単の確率が市場（オッズ）より当たっているか、本命・期待値で買うとどうなるかを数える。
研究の記録だけ。結果は scores_odds2/<年>/<日>.json（非公開）。新しいアクセスは無い。"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from .model import PERMS
from .odds import load_odds2_day

EX_KEYS = [f"{a}-{b}" for a in range(1, 7) for b in range(1, 7) if a != b]
EV_RULES = (1.0, 1.2)


def exacta_probs(tri) -> dict[str, float]:
    """3連単の120通りの確率 → 2連単の30通り。"""
    out = dict.fromkeys(EX_KEYS, 0.0)
    for (a, b, _c), p in zip(PERMS, tri):
        out[f"{a + 1}-{b + 1}"] += float(p)
    return out


def quinella_probs(ex: dict[str, float]) -> dict[str, float]:
    return {f"{a}={b}": ex[f"{a}-{b}"] + ex[f"{b}-{a}"] for a in range(1, 7) for b in range(a + 1, 7)}


def _market(odds: dict[str, float]) -> dict[str, float]:
    inv = {k: 1.0 / v for k, v in odds.items() if v and v > 0}
    s = sum(inv.values())
    return {k: v / s for k, v in inv.items()} if s > 0 else {}


def _empty():
    return {"races": 0, "ll_model": 0.0, "ll_market": 0.0, "ll_races": 0,
            "ex_top": {"bet": 0, "hits": 0, "pay": 0}, "qu_top": {"bet": 0, "hits": 0, "pay": 0},
            **{f"ex_ev{t}": {"bet": 0, "hits": 0, "pay": 0, "tickets": 0} for t in EV_RULES}}


def score(data_dir: Path, d: dt.date, payouts: list[dict], completed: set[str], morning: dict[str, dict],
          pre: dict[str, dict]) -> dict:
    """morning・pre：{race_id: {"tri": [...120]}}（締切前に作られたものだけを渡す）。"""
    pages = load_odds2_day(data_dir, d)
    pay_ex: dict[str, dict[str, int]] = {}
    pay_qu: dict[str, dict[str, int]] = {}
    for x in payouts:
        if x.get("payout_kind") != "hit":
            continue
        if x.get("bet_type") == "exacta":
            pay_ex.setdefault(x["race_id"], {})[x["combination"]] = int(x["payout_yen"])
        elif x.get("bet_type") == "quinella":
            a, b = sorted(int(c) for c in x["combination"].replace("=", "-").split("-"))   # K は「1-2」
            pay_qu.setdefault(x["race_id"], {})[f"{a}={b}"] = int(x["payout_yen"])
    status: dict[str, int] = {}
    for v in pages.values():
        status[v["status"]] = status.get(v["status"], 0) + 1
    rec = {"date": d.isoformat(), "pages": status}
    for name, preds in (("morning", morning), ("pre", pre)):
        m = _empty()
        for rid, pg in pages.items():
            if pg["status"] != "ok" or rid not in completed or rid not in preds or rid not in pay_ex:
                continue
            ex_odds, qu_odds = pg["exacta"], pg["quinella"]
            ex = exacta_probs(preds[rid]["tri"])
            qu = quinella_probs(ex)
            hit_ex, hit_qu = pay_ex[rid], pay_qu.get(rid, {})
            m["races"] += 1
            win = next(iter(hit_ex))
            mk = _market(ex_odds)
            if win in mk and len(hit_ex) == 1:
                m["ll_model"] += -np.log(max(ex[win], 1e-12))
                m["ll_market"] += -np.log(max(mk[win], 1e-12))
                m["ll_races"] += 1
            for key, probs, hits, slot in ((None, ex, hit_ex, "ex_top"), (None, qu, hit_qu, "qu_top")):
                top = max(probs, key=probs.get)
                m[slot]["bet"] += 100
                if top in hits:
                    m[slot]["hits"] += 1
                    m[slot]["pay"] += hits[top]
            for t in EV_RULES:
                slot = m[f"ex_ev{t}"]
                for k, o in ex_odds.items():
                    if ex[k] * o >= t:
                        slot["tickets"] += 1
                        slot["bet"] += 100
                        if k in hit_ex:
                            slot["hits"] += 1
                            slot["pay"] += hit_ex[k]
        if m["ll_races"]:
            m["ll_model"] = round(m["ll_model"] / m["ll_races"], 4)
            m["ll_market"] = round(m["ll_market"] / m["ll_races"], 4)
        for k, v in m.items():
            if isinstance(v, dict):
                v["roi"] = round(v["pay"] / v["bet"], 4) if v["bet"] else None
        rec[name] = m
    out = data_dir / "scores_odds2" / str(d.year) / f"{d.isoformat()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec

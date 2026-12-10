"""朝刊のレースの買い目の記録と答え合わせ（Project 27。実際には買わない・公開しない）。

本人の組み方（11/30）：朝刊の注目選手を1着、2着以内指数の上位4艇を2着、3着以内指数の上位5艇を3着
（例：注目 2・4、2着 1234、3着 12345 → 24-1234-12345、18点）。
あわせて、比べるための組み方を記録する（Project 26 の追加登録 R4〜R6）：
- R4 paper_18：本人の組み方（上の通り）
- R5 paper_narrow：注目選手 − 2着以内指数の上位2艇 − 3着以内指数の上位3艇
- R6 paper_18_ev：R4 の組のうち、新しいモデルの確率 × 締切3分前のオッズ ≥ 1.0 の組だけ（採点のときに決める）
- R6c paper_18_ev_cal：R6 と同じ判定を、帯ごとの補正（Project 29）をかけた確率で行う（モデルに補正の表があるときだけ）

朝刊の出力（my-app の ranking_cache.json）は読むだけ。今の朝刊には触らない。
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

RULES = {"paper_18": (4, 5), "paper_narrow": (2, 3)}
PERMS = ["-".join(map(str, p)) for p in itertools.permutations(range(1, 7), 3)]


def _form(first: list[int], second: list[int], third: list[int]) -> list[str]:
    return [f"{a}-{b}-{c}" for a in first for b in second for c in third if len({a, b, c}) == 3]


def paper_mismatch(rc: dict, ds: str, racers: dict[str, dict[int, str]]) -> dict:
    """紙面（ranking_cache.json）の中身が今日の出走表と合っているか。racers：{race_id: {艇番: 登録番号}}（今日の予測の特徴量の写し）。
    12/2・12/3 は date が今日なのに中身が前の日の出走表だった（Project 45・46）。all_danger の boats_course_st の
    登録番号を今日の出走表と照らし、今日に無いレース・選手の違うレースを数える。"""
    races = missing = differ = 0
    for x in rc.get("all_danger", []) or []:
        try:
            rid = f"{ds}{int(x['venue_num']):02d}{int(x['race']):02d}"
        except (KeyError, TypeError, ValueError):
            continue
        races += 1
        if rid not in racers:
            missing += 1
            continue
        boats = [b for b in (x.get("boats_course_st") or []) if b.get("lane") and b.get("racer_id")]
        bad = sum(1 for b in boats if str(racers[rid].get(int(b["lane"])) or "").lstrip("0") != str(b["racer_id"]).lstrip("0"))
        if boats and bad >= 2:      # 1艇だけの違いは選手の交代（B の出し直し）もあるので許す
            differ += 1
    stale = races > 0 and (missing + differ) >= max(2, 0.2 * races)
    return {"races": races, "missing": missing, "differ": differ, "stale": stale}


def from_paper(rc: dict, ds: str, racers: dict[str, dict[int, str]] | None = None) -> dict[str, dict]:
    """ranking_cache.json → {race_id: {featured, rank_index, tickets: {rule: [...]}}}。日付が違えば空。
    racers を渡したときは、中身が今日の出走表と合わない紙面（古い紙面）も空にする。"""
    if not isinstance(rc, dict) or str(rc.get("date")) != ds:
        return {}
    if racers is not None and paper_mismatch(rc, ds, racers)["stale"]:
        return {}
    out = {}
    for x in rc.get("all_danger", []) or []:
        fb = [int(b["lane"]) for b in (x.get("featured_boats") or []) if b.get("lane")]
        ri = {int(k): v for k, v in (x.get("rank_index") or {}).items()}
        if not fb or len(ri) < 6:
            continue
        try:
            rid = f"{ds}{int(x['venue_num']):02d}{int(x['race']):02d}"
        except (KeyError, TypeError, ValueError):
            continue
        by2 = sorted(ri, key=lambda l: -float(ri[l].get("top2") or 0))
        by3 = sorted(ri, key=lambda l: -float(ri[l].get("top3") or 0))
        out[rid] = {"featured": fb, "danger_score": x.get("score"),
                    "rank_index": {str(l): {k: ri[l].get(k) for k in ("top1", "top2", "top3")} for l in sorted(ri)},
                    "tickets": {name: _form(fb, by2[:n2], by3[:n3]) for name, (n2, n3) in RULES.items()}}
        tc = x.get("ticket_candidates") or {}
        if tc.get("all_top10"):   # 新聞の AI の買い目（上位10点、12/4 から。Project 50）
            out[rid]["tickets"]["paper_ai10"] = list(tc["all_top10"])
        if tc.get("model_top10"):   # 新聞に載せる AI の買い目：新しいモデルの上位10点（2026-12-11 から、本人の承認。Project 61）
            out[rid]["tickets"]["paper_model10"] = list(tc["model_top10"])
        if tc.get("no1_top10"):   # 参考：1号艇の1着を除く上位10点
            out[rid]["tickets"]["paper_ai10_no1"] = list(tc["no1_top10"])
        if tc.get("fav_odds_est") is not None:   # 事前登録 R8：本命の目安が 26〜30倍のレースの AIの10点（Project 53）
            out[rid]["fav_odds_est"] = tc["fav_odds_est"]
            if 26 <= tc["fav_odds_est"] < 30 and tc.get("all_top10"):
                out[rid]["tickets"]["r8_fav26_30_ai10"] = list(tc["all_top10"])
    return out


def score(data_dir: Path, day, payouts: list[dict], completed: set[str],
          preds: dict[str, dict] | None = None) -> dict | None:
    """tickets/<年>/<日>.json と K の確定配当（と締切3分前のオッズ）で答え合わせ。completed：成立したレース。"""
    tp = data_dir / "tickets" / str(day.year) / f"{day.isoformat()}.json"
    if not tp.exists():
        return None
    rec = json.loads(tp.read_text(encoding="utf-8"))
    if rec.get("invalid"):          # 古い紙面から作られた記録（Project 46）は採点しない
        return None
    pays: dict[str, dict[str, int]] = {}
    for x in payouts:
        if x.get("bet_type") == "trifecta":
            pays.setdefault(x["race_id"], {})[x["combination"]] = int(x.get("payout_yen") or 0)
    done = completed
    fetched = (rec.get("paper_fetched_at") or "")[:16].replace("T", " ")
    res = {name: {"races": 0, "tickets": 0, "hits": 0, "bet": 0, "pay": 0, "payouts": []}
           for name in list(RULES) + ["paper_18_ev", "paper_18_ev_cal", "paper_ai10", "paper_ai10_no1", "paper_ai10_x", "r8_fav26_30_ai10", "paper_model10"]}
    _calib: dict = {}

    def calib_for(p):
        """その朝の予測に使ったモデルの帯ごとの補正の表（モデルの SHA が合うときだけ）。"""
        key = (p.get("lag_used"), p.get("model_sha256"))
        if key not in _calib:
            mp = data_dir / "models" / f"lag{key[0]}" / "meta.json"
            meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
            _calib[key] = meta.get("band_calibration") if meta.get("model_sha256") == key[1] else None
        return _calib[key]
    skipped_late = 0
    for rid, r in rec.get("races", {}).items():
        if rid not in pays or rid not in done:
            continue
        closed = (r.get("race_closed_at") or "")[:16]
        if closed and fetched and fetched >= closed:
            skipped_late += 1
            continue
        lists = dict(r["tickets"])
        if preds is not None:
            of = data_dir / "odds" / str(day.year) / day.isoformat() / f"{rid}_m3.json"
            p = preds.get(rid)
            if of.exists() and p:
                o = json.loads(of.read_text(encoding="utf-8"))
                if o.get("capture_status") == "ok" and o.get("odds"):
                    prob = dict(zip(PERMS, p["tri"]))
                    lists["paper_18_ev"] = [c for c in r["tickets"]["paper_18"]
                                            if o["odds"].get(c) and prob[c] * o["odds"][c] >= 1.0]
                    if r["tickets"].get("paper_ai10"):   # 本人の案（12/3 19:32）：1号艇の1着とオッズ15倍以下を除く
                        lists["paper_ai10_x"] = [c for c in r["tickets"]["paper_ai10"]
                                                 if not c.startswith("1-") and (o["odds"].get(c) or 0) > 15]
            # 帯ごとの補正をかけた確率で同じ判定（Project 29、11/30 18時台に追加登録）
            if p and "paper_18_ev" in lists and calib_for(p):
                import numpy as np
                from . import model
                q = model.apply_band_calibration(np.array([p["tri"]]), calib_for(p))[0]
                probc = dict(zip(PERMS, q))
                lists["paper_18_ev_cal"] = [c for c in r["tickets"]["paper_18"]
                                            if o["odds"].get(c) and probc[c] * o["odds"][c] >= 1.0]
        for name, tk in lists.items():
            if name not in res:
                continue
            s = res[name]
            s["races"] += 1
            s["tickets"] += len(tk)
            s["bet"] += 100 * len(tk)
            g = sum(pays[rid].get(c, 0) for c in tk)
            s["pay"] += g
            s["hits"] += g > 0
            if g:
                s["payouts"].append(g)
    for s in res.values():
        s["roi"] = round(s["pay"] / s["bet"], 4) if s["bet"] else None
    out = {"date": day.isoformat(), "skipped_after_deadline": skipped_late, "rules": res}
    op = data_dir / "scores_tickets" / str(day.year) / f"{day.isoformat()}.json"
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out

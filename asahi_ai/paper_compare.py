"""
paper_compare.py — 今の朝刊（新聞）の上位10件と、新しいモデルが選んだ上位10件の答え合わせを並べる（Project 49、2026-12-03）

本人の判断（12/3 17:44「おすすめですすめて」）：新聞はすぐには変えず、AI成績のメールに
「新しいモデルが選んでいたら」の答え合わせを並べて毎日比べる。

- 新聞の中身：my-app main の daily_stats.json（危険な1号艇・万舟警報。公開のファイル）。
- 新しいモデル：predictions/（締切より後の予測は使わない）。危険＝1 − 1号艇の1着確率、
  万舟＝1 − 3連単の上位20通りの確率の合計（odds_capture.targets と同じ）。
- 比べ方（17 と同じ）：新聞の上位10件／新聞と同じ候補から新しいモデルが選んだ上位10件／全レースから選んだ上位10件。
- 万舟は 3連単の払戻 10,000円超（AI成績と同じ）。中止・不成立などは数えない。
- 出力 scores_paper/<年>/<日>.json は件数だけ（レースの番号は入れない。公開のリポジトリから読まれるため）。
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from . import archive, parse_b, parse_k

MANSHUU_YEN = 10000
TOP_N = 10


def _rid(ds: str, x: dict) -> str | None:
    try:
        return f"{ds}{int(x['venue_num']):02d}{int(x['race']):02d}"
    except (KeyError, TypeError, ValueError):
        return None


def _same_as_prev(stats: dict, ymd: str) -> bool:
    prev = (dt.datetime.strptime(ymd, "%Y%m%d") - dt.timedelta(days=1)).strftime("%Y%m%d")
    a, b = stats.get(ymd) or {}, stats.get(prev) or {}
    ra = (a.get("danger") or {}).get("races")
    return bool(ra) and ra == (b.get("danger") or {}).get("races") and \
        (a.get("manshuu") or {}).get("races") == (b.get("manshuu") or {}).get("races")


def _count(ids: list[str], hit: dict[str, bool]) -> dict:
    done = [i for i in ids if i in hit]
    return {"done": len(done), "hit": sum(hit[i] for i in done)}


def compare(paper: dict, ds: str, preds: dict[str, dict], lost: dict[str, bool], manshuu: dict[str, bool]) -> dict:
    """paper：daily_stats.json のその日の項目。preds：race_id → 予測。lost・manshuu：race_id → 当たりか（確定したレースだけ）。"""
    danger_ids = [i for i in (_rid(ds, x) for x in (paper.get("danger") or {}).get("races", [])) if i]
    m = paper.get("manshuu") or {}
    m_ids = [i for i in (_rid(ds, x) for x in m.get("races", [])) if i]
    m_top = [i for i in (_rid(ds, x) for x in m.get("top10", [])) if i]
    dz = {i: 1 - p["p_win"][0] for i, p in preds.items()}
    up = {i: 1 - sum(sorted(p["tri"])[-20:]) for i, p in preds.items()}

    def top(score: dict, cands) -> list[str]:
        return sorted((i for i in cands if i in score), key=lambda i: -score[i])[:TOP_N]

    return {
        "danger": {"paper": _count(danger_ids[:TOP_N], lost),
                   "model_same": _count(top(dz, danger_ids), lost),
                   "model_all": _count(top(dz, preds), lost),
                   "base": {"done": len(lost), "hit": sum(lost.values())}},
        "manshuu": {"paper": _count(m_top, manshuu),
                    "model_same": _count(top(up, m_ids), manshuu),
                    "model_all": _count(top(up, preds), manshuu),
                    "base": {"done": len(manshuu), "hit": sum(manshuu.values())}},
    }


def _results(data_dir: Path, d: dt.date):
    from . import build
    bpath = data_dir / "raw" / "B" / str(d.year) / f"b{d:%y%m%d}.lzh"
    kpath = data_dir / "raw" / "K" / str(d.year) / f"k{d:%y%m%d}.lzh"
    if not (bpath.exists() and kpath.exists()):
        return None
    b = parse_b.parse_b(archive.extract_single(bpath.read_bytes()).data, d)
    k = parse_k.parse_k(archive.extract_single(kpath.read_bytes()).data, d)
    t = build.build_day(d, b, k)
    ok = {r["race_id"] for r in t.races if r["race_status"] == "completed" and not r["quarantined"]}
    winner = {r["race_id"]: r["lane"] for r in t.results if r.get("finish_position") == 1 and r["race_id"] in ok}
    tri = {x["race_id"]: x["payout_yen"] for x in t.payouts
           if x.get("bet_type") == "trifecta" and x.get("payout_kind") == "hit" and x["race_id"] in ok}
    lost = {i: w != 1 for i, w in winner.items()}
    mans = {i: (tri[i] or 0) > MANSHUU_YEN for i in winner if i in tri}
    return lost, mans


def _preds(data_dir: Path, d: dt.date) -> dict[str, dict] | None:
    p = data_dir / "predictions" / str(d.year) / f"{d.isoformat()}.jsonl"
    if not p.exists():
        return None
    out = {}
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            x = json.loads(l)
            cl = x.get("race_closed_at")
            if cl and x["prediction_cutoff_at"][:19].replace("T", " ") >= cl:
                continue  # 締切より後の予測は使わない
            out[x["race_id"]] = x
    return out


def _add(a: dict, b: dict) -> None:
    for k, v in b.items():
        if isinstance(v, dict):
            _add(a.setdefault(k, {}), v)
        else:
            a[k] = a.get(k, 0) + v


def score_paper_day(data_dir: Path, d: dt.date, stats: dict | None) -> dict | None:
    """その日の比較を scores_paper/ に書く。済んだ日・材料の無い日は何もしない（新聞の記録が無い日は後で取り直す）。"""
    out = data_dir / "scores_paper" / str(d.year) / f"{d.isoformat()}.json"
    if out.exists() or stats is None:
        return None
    ymd = f"{d:%Y%m%d}"
    paper = stats.get(ymd)
    preds = _preds(data_dir, d)
    res = _results(data_dir, d)
    if not paper or preds is None or res is None:
        return None
    rec: dict = {"date": d.isoformat(), "scored_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
                 .isoformat(timespec="seconds")}
    if paper.get("invalid") or _same_as_prev(stats, ymd):
        rec["status"] = "invalid"
    else:
        rec["status"] = "ok"
        rec.update(compare(paper, ymd, preds, *res))
    # 始めてからの合計（ok の日だけ）
    cum: dict = {}
    days = 0
    for f in sorted((data_dir / "scores_paper").rglob("*.json")):
        try:
            x = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if x.get("status") == "ok" and x.get("date") != rec["date"]:
            _add(cum, {k: x[k] for k in ("danger", "manshuu")}); days += 1
    if rec["status"] == "ok":
        _add(cum, {k: rec[k] for k in ("danger", "manshuu")}); days += 1
    rec["cumulative"] = {"days": days, **cum}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def fetch_stats() -> dict | None:
    from .odds_capture import _fetch_json
    s = _fetch_json("daily_stats.json")
    return s if isinstance(s, dict) else None

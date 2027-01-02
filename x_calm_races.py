"""今日の「万舟が出にくい4レース」と、昨日の答え合わせの X 投稿文（2027-01-02 本人「明日からでいいや 自動化できない？」）。

選び方：朝の予測（asahi-ai-data の predictions）の3連単の上位20通りの確率の合計が大きい順に4レース。
実績（検証）：2025年 92.6%・2026年 92.7%・本番の予測（2026-11-23〜12-30）93.4% で万舟なし（全レースは約84%）。Project 126・127。
公開リポジトリのログにはレース名を出さない。追加のアクセスはしない（予測と公式Kの保存分だけを読む）。
"""
from __future__ import annotations

import json
from datetime import date, timedelta

N = 4
TOP = 20
MANSHUU = 10000
START = "20270103"   # この日の朝から投稿する。これより前の日は投稿していないので答え合わせに出さない


def pick_calm(lines: list[str], date_str: str, n: int = N) -> list[dict]:
    from x_watch_races import VENUE_NAMES
    out = {}
    for line in lines:
        try:
            x = json.loads(line)
            t = [float(v) for v in (x.get("tri") or [])]
        except Exception:  # noqa: BLE001
            continue
        rid = str(x.get("race_id", ""))
        cl = x.get("race_closed_at")
        if rid[:8] != date_str or len(t) != 120 or not sum(t) > 0:
            continue
        if cl and str(x.get("prediction_cutoff_at", ""))[:19].replace("T", " ") >= cl:
            continue
        v = int(rid[8:10])
        out[rid] = {"rid": rid, "jcd": v, "venue": VENUE_NAMES.get(v, rid[8:10]), "race": int(rid[10:12]),
                    "close_time": x.get("deadline_time") or "", "calm": sum(sorted(t, reverse=True)[:TOP]) / sum(t)}
    top = sorted(out.values(), key=lambda r: (-r["calm"], r["rid"]))[:n]
    return sorted(top, key=lambda r: (r["close_time"], r["rid"]))


def today_text(rows: list[dict]) -> str:
    if len(rows) < N:
        return ""
    from x_post_set import TAGS, TAGS_LONG, _fit, _race
    return _fit(["今日の「万舟が出にくい」4レース🌊"] + [f"{'①②③④'[i]}{_race(r)}" for i, r in enumerate(rows)]
                + ["万舟は3連単1万円以上のこと。", "過去の検証では、選んだレースの約93%で万舟なしでした。", "結果はあした、外れもそのまま載せます📝"],
                [TAGS_LONG, TAGS])


def answer_text(rows: list[dict], races: dict, date_str: str) -> str:
    """races：x_paper_check.parse_k_results の races。中止・払戻なしのレースは数えない。"""
    from x_post_set import TAGS, _fit
    done = [(r, (races.get((r["jcd"], r["race"])) or {}).get("payout")) for r in rows]
    done = [(r, p) for r, p in done if p]
    if not done:
        return ""
    ok = sum(p < MANSHUU for _, p in done)
    ls = [f"昨日({int(date_str[4:6])}/{int(date_str[6:])})の「万舟が出にくい」レースの答え合わせ📝"]
    ls += [f"{'⭕' if p < MANSHUU else '❌'}{r['venue']}{r['race']}R {p:,}円" for r, p in done]
    ls += [f"➖{r['venue']}{r['race']}R 中止・不成立" for r in rows if r["rid"] not in {d["rid"] for d, _ in done}]
    ls.append(f"{len(done)}レース中{ok}レースで万舟なしでした" + ("✨" if ok == len(done) else "。外れた分も見直します💦"))
    return _fit(ls, [TAGS])


def build_calm_posts(date_str: str) -> dict:
    """{"answer": 昨日の答え合わせ, "today": 今日の4レース}。作れない方は空。"""
    import x_paper_check
    from x_watch_races import _get, _preds
    out = {"answer": "", "today": ""}
    raw = _preds(date_str)
    if raw:
        out["today"] = today_text(pick_calm(raw.decode("utf-8").splitlines(), date_str))
    d = date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:])) - timedelta(days=1)
    y = f"{d:%Y%m%d}"
    if y >= START:
        try:
            raw = _get(f"predictions/{d:%Y}/{d:%Y-%m-%d}.jsonl")
            k = x_paper_check.fetch_k_text(y)
            if raw and k:
                out["answer"] = answer_text(pick_calm(raw.decode("utf-8").splitlines(), y),
                                            x_paper_check.parse_k_results(k, y)["races"], y)
        except Exception as e:  # noqa: BLE001
            print(f"（万舟が出にくいレースの答え合わせは作れなかった：{type(e).__name__}）")
    return out

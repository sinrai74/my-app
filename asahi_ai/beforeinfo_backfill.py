"""
beforeinfo_backfill.py — 過去の直前情報のページ（スタート展示・展示・チルト・部品交換・気象）を、夜中に少しずつ集める
（本人の承認 2026-12-04 17:31「始めていい」、Project 54）

- 対象：--from〜--to の日の全レース（公式 B の番組表にあるレース）。新しい日から順に取る。
- 1件ごとに --interval 秒（既定 25秒）あける。JST の --until（既定 05:40）を過ぎたらやめる（昼のオッズの記録と重ねない）。
- 昼〜夜に起動されたら --start（既定 00:10）まで待つ（12/5：GitHub の定時が 7時間遅れて1件も取れなかったため、
  その日のオッズの記録が終わったところから起動する形にした）。持ち時間（--budget-min）を過ぎたら、続きの実行に任せる。
- 拒否（403・429）が3回続いたら、その夜の取得をやめる（オッズの記録と同じ決まり、本人 12/3）。
- すでにあるページは取らない。保存先は非公開の asahi-ai-data：beforeinfo/<年>/<日>/<race_id>_past.html.gz
  （締切3分前に取ったものは _m3。過去分はレース後に取ったものなので名前を分ける）
- 50件ごとに commit・push する。公開のログにはレースの番号を出さない（件数だけ）。
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import subprocess
import time
from pathlib import Path

from . import archive, odds, parse_b

JST = dt.timezone(dt.timedelta(hours=9))
URL = "https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={rno}&jcd={jcd}&hd={hd}"
BLOCK_CODES = {403, 429}
BLOCK_AFTER = 3
PUSH_EVERY = 50
MIN_INTERVAL = 20.0


def race_ids(data: Path, d: dt.date) -> list[str]:
    p = data / "raw" / "B" / str(d.year) / f"b{d:%y%m%d}.lzh"
    if not p.exists():
        return []
    b = parse_b.parse_b(archive.extract_single(p.read_bytes()).data, d)
    return sorted({r["race_id"] for r in b.races})


def has_start_exhibition(html: bytes) -> bool:
    return "スタート展示".encode() in html and b"table1_boatImage1Time" in html


def _git(data: Path, *args: str) -> int:
    return subprocess.run(["git", "-C", str(data), *args], capture_output=True).returncode


def push(data: Path, n: int) -> bool:
    _git(data, "add", "beforeinfo")
    if _git(data, "diff", "--cached", "--quiet") == 0:
        return True
    if _git(data, "commit", "-q", "-m", f"beforeinfo: 過去の直前情報 {n} 件") != 0:
        print("COMMIT_FAILED", flush=True)
        return False
    for _ in range(5):
        if _git(data, "pull", "-q", "--rebase") == 0 and _git(data, "push", "-q") == 0:
            return True
        time.sleep(10)
    print("PUSH_FAILED", flush=True)
    return False


def wait_until_start(start: dt.time, sleep=time.sleep, now=lambda: dt.datetime.now(JST)) -> float:
    """夜の取得の始まり（既定 00:10 JST）まで待つ。昼〜夜（12時以降）に起動されたときだけ待つ。待った秒数を返す。"""
    t = now()
    if t.hour < 12:
        return 0.0
    target = dt.datetime.combine(t.date() + dt.timedelta(days=1), start, tzinfo=JST)
    secs = (target - t).total_seconds()
    sleep(secs)
    return secs


def run(data: Path, d_from: dt.date, d_to: dt.date, until: dt.time, interval: float,
        fetch=odds.fetch_html, sleep=time.sleep, now=lambda: dt.datetime.now(JST),
        deadline: dt.datetime | None = None) -> dict:
    """deadline：この実行の持ち時間の終わり（GitHub の6時間の上限の手前）。過ぎたら stopped=budget で終わり、続きを起動してもらう。"""
    interval = max(interval, MIN_INTERVAL)
    stats = {"fetched": 0, "skipped": 0, "no_start_exhibition": 0, "failed": 0, "blocked": False, "stopped": ""}
    refused = 0
    pending = 0
    day = d_to
    while day >= d_from:
        for rid in race_ids(data, day):
            out = data / "beforeinfo" / str(day.year) / day.isoformat() / f"{rid}_past.html.gz"
            if out.exists() or out.with_name(f"{rid}_m3.html.gz").exists():
                stats["skipped"] += 1
                continue
            t = now()
            if t.time() >= until and t.hour < 12:
                stats["stopped"] = "time"
                push(data, pending)
                return stats
            if deadline is not None and t >= deadline:
                stats["stopped"] = "budget"
                push(data, pending)
                return stats
            sleep(interval)
            code, body, err = fetch(URL.format(rno=int(rid[10:12]), jcd=rid[8:10], hd=rid[:8]))
            if code in BLOCK_CODES:
                refused += 1
                stats["failed"] += 1
                if refused >= BLOCK_AFTER:
                    stats["blocked"] = True
                    stats["stopped"] = f"refused {code}"
                    push(data, pending)
                    return stats
                continue
            refused = 0
            if code != 200 or not body:
                stats["failed"] += 1
                continue
            if not has_start_exhibition(body):
                stats["no_start_exhibition"] += 1   # 中止など。空の印を残して取り直さない
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(gzip.compress(body))
            stats["fetched"] += 1
            pending += 1
            if pending >= PUSH_EVERY:
                if push(data, pending):
                    pending = 0
                print("BEFOREINFO " + json.dumps(stats), flush=True)
        day -= dt.timedelta(days=1)
    stats["stopped"] = "done"
    push(data, pending)
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--from", dest="d_from", required=True)
    ap.add_argument("--to", dest="d_to", required=True)
    ap.add_argument("--until", default="05:40")
    ap.add_argument("--interval", type=float, default=25.0)
    ap.add_argument("--start", default="00:10")
    ap.add_argument("--budget-min", type=float, default=320.0)
    ap.add_argument("--result", default="bf_result.json")
    a = ap.parse_args(argv)
    t0 = dt.datetime.now(JST)
    sh, sm = map(int, a.start.split(":"))
    waited = wait_until_start(dt.time(sh, sm))
    if waited:
        print(f"BEFOREINFO_WAITED {int(waited)}s", flush=True)
    hh, mm = map(int, a.until.split(":"))
    st = run(Path(a.data), dt.date.fromisoformat(a.d_from), dt.date.fromisoformat(a.d_to), dt.time(hh, mm), a.interval,
             deadline=t0 + dt.timedelta(minutes=a.budget_min))
    print("BEFOREINFO_DONE " + json.dumps(st), flush=True)
    Path(a.result).write_text(json.dumps(st), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

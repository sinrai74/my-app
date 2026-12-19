"""
original_ex.py — 各レース場のサイトのオリジナル展示（一周・まわり足・直線）を集める
（本人 2026-12-19 07:47「やろう」・08:57「よい」、Project 84）

- 公式サイト（boatrace.jp）ではなく、各場のサイトから取る（公式のアクセスは増えない）。
- 対象：取り方がわかった場（VENUES）。番組表（公式 B、データ側の raw/B）にあるレースだけ。
- 過去の日も取れる（多摩川で 2025-12-10 まで確認）。--from〜--to の日を新しい方から取る。
- 1件ごとに --interval 秒（最低 8秒）あける。場ごとに順番に回すので、1つのサイトへの間隔はもっと長い。
- JST の --until（既定 05:40）を過ぎたらやめる。昼〜夜に起動されたら --start（既定 00:10）まで待つ。
- ある場で拒否（403・429）が3回続いたら、その実行ではその場をやめる。
- 保存先は非公開の asahi-ai-data：original_ex/<年>/<日>/<race_id>.html.gz。すでにあるものは取らない。
  オリジナル展示が載っていないページ（中止・計測なし）も保存して、取り直さない。
- 50件ごとに commit・push。公開のログには場・レースの番号を出さない（件数だけ）。
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import archive, parse_b

JST = dt.timezone(dt.timedelta(hours=9))
UA = "Mozilla/5.0 (compatible; asahi-ai-research/1)"
BLOCK_CODES = {403, 429}
BLOCK_AFTER = 3
PUSH_EVERY = 50
MIN_INTERVAL = 8.0

# 場コード → (サイト, 直前情報のタブ)。共通の作り：/sp/ajax/ajax_yosou.php（X-Requested-With と Referer が要る）
COMMON = {
    "05": ("www.boatrace-tamagawa.com", "cyokuzen"),
    "06": ("www.boatrace-hamanako.jp", "cyokuzen"),
    "09": ("www.boatrace-tsu.com", "sttenji"),
    "13": ("www.boatrace-amagasaki.jp", "cyokuzen"),
    "14": ("www.n14.jp", "cyokuzen"),
    "18": ("www.boatrace-tokuyama.jp", "cyokuzen"),
    "19": ("www.boatrace-shimonoseki.jp", "cyokuzen"),
    "20": ("www.wmb.jp", "cyokuzen"),
    "21": ("www.boatrace-ashiya.com", "cyokuzen"),
}
OMURA = "24"
TODA = "02"   # XML（xml/kaisai/<日>/race_table_original_<2桁>.xml。rnd=一周・cnr=まわり足・str=直線・ttime=展示）
VENUES = sorted(list(COMMON) + [OMURA, TODA])
MARKERS = ("まわり足".encode(), "まわり 足".encode(), b"<rnd>")


def request_for(rid: str) -> tuple[str, dict]:
    day, jo, rno = rid[:8], rid[8:10], int(rid[10:12])
    if jo == TODA:
        return (f"https://www.boatrace-toda.jp/xml/kaisai/{day}/race_table_original_{rno:02d}.xml",
                {"User-Agent": UA, "Accept-Language": "ja"})
    if jo == OMURA:
        return (f"https://omurakyotei.jp/yosou/sp/syussou/?day={day}&race={rno:02d}",
                {"User-Agent": UA, "Accept-Language": "ja"})
    host, req = COMMON[jo]
    url = f"https://{host}/sp/ajax/ajax_yosou.php?targetday={day}&race={rno}&req={req}&run=0&jo={jo}"
    return url, {"User-Agent": UA, "Accept-Language": "ja", "X-Requested-With": "XMLHttpRequest",
                 "Referer": f"https://{host}/sp/"}


def fetch(url: str, headers: dict, timeout: float = 20) -> tuple[int | None, bytes | None]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:  # noqa: BLE001
        return None, None


def has_original(body: bytes) -> bool:
    return any(m in body for m in MARKERS)


def race_ids(data: Path, d: dt.date) -> list[str]:
    p = data / "raw" / "B" / str(d.year) / f"b{d:%y%m%d}.lzh"
    if not p.exists():
        return []
    b = parse_b.parse_b(archive.extract_single(p.read_bytes()).data, d)
    ids = sorted({r["race_id"] for r in b.races if r["race_id"][8:10] in VENUES})
    # 場ごとに順番に回す（同じサイトに続けて行かない）
    by = {}
    for rid in ids:
        by.setdefault(rid[8:10], []).append(rid)
    out = []
    while any(by.values()):
        for jo in sorted(by):
            if by[jo]:
                out.append(by[jo].pop(0))
    return out


def _git(data: Path, *args: str) -> int:
    return subprocess.run(["git", "-C", str(data), *args], capture_output=True).returncode


def push(data: Path, n: int) -> bool:
    _git(data, "add", "original_ex")
    if _git(data, "diff", "--cached", "--quiet") == 0:
        return True
    if _git(data, "commit", "-q", "-m", f"original_ex: オリジナル展示 {n} 件") != 0:
        print("COMMIT_FAILED", flush=True)
        return False
    for _ in range(5):
        if _git(data, "pull", "-q", "--rebase") == 0 and _git(data, "push", "-q") == 0:
            return True
        time.sleep(10)
    print("PUSH_FAILED", flush=True)
    return False


def wait_until_start(start: dt.time, sleep=time.sleep, now=lambda: dt.datetime.now(JST)) -> float:
    t = now()
    if t.hour < 12:
        return 0.0
    target = dt.datetime.combine(t.date() + dt.timedelta(days=1), start, tzinfo=JST)
    secs = (target - t).total_seconds()
    sleep(secs)
    return secs


def run(data: Path, d_from: dt.date, d_to: dt.date, until: dt.time, interval: float,
        fetcher=fetch, sleep=time.sleep, now=lambda: dt.datetime.now(JST),
        deadline: dt.datetime | None = None) -> dict:
    interval = max(interval, MIN_INTERVAL)
    stats = {"fetched": 0, "with_original": 0, "skipped": 0, "failed": 0, "blocked_venues": 0, "stopped": ""}
    refused: dict[str, int] = {}
    blocked: set[str] = set()
    pending = 0
    day = d_to
    while day >= d_from:
        for rid in race_ids(data, day):
            jo = rid[8:10]
            if jo in blocked:
                continue
            out = data / "original_ex" / str(day.year) / day.isoformat() / f"{rid}.html.gz"
            if out.exists():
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
            url, headers = request_for(rid)
            code, body = fetcher(url, headers)
            if code in BLOCK_CODES:
                refused[jo] = refused.get(jo, 0) + 1
                stats["failed"] += 1
                if refused[jo] >= BLOCK_AFTER:
                    blocked.add(jo)
                    stats["blocked_venues"] = len(blocked)
                continue
            refused[jo] = 0
            if code != 200 or body is None:
                stats["failed"] += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(gzip.compress(body))
            stats["fetched"] += 1
            stats["with_original"] += has_original(body)
            pending += 1
            if pending >= PUSH_EVERY:
                if push(data, pending):
                    pending = 0
                print("ORIGINAL_EX " + json.dumps(stats), flush=True)
        if len(blocked) == len(VENUES):
            stats["stopped"] = "all blocked"
            break
        day -= dt.timedelta(days=1)
    if not stats["stopped"]:
        stats["stopped"] = "done"
    push(data, pending)
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--from", dest="d_from", required=True)
    ap.add_argument("--to", dest="d_to", required=True)
    ap.add_argument("--until", default="05:40")
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--start", default="00:10")
    ap.add_argument("--budget-min", type=float, default=320.0)
    ap.add_argument("--no-wait", action="store_true", help="試しの実行：00:10 まで待たない")
    ap.add_argument("--result", default="ox_result.json")
    a = ap.parse_args(argv)
    t0 = dt.datetime.now(JST)
    if not a.no_wait:
        sh, sm = map(int, a.start.split(":"))
        waited = wait_until_start(dt.time(sh, sm))
        if waited:
            print(f"ORIGINAL_EX_WAITED {int(waited)}s", flush=True)
    hh, mm = map(int, a.until.split(":"))
    st = run(Path(a.data), dt.date.fromisoformat(a.d_from), dt.date.fromisoformat(a.d_to), dt.time(hh, mm), a.interval,
             deadline=t0 + dt.timedelta(minutes=a.budget_min))
    print("ORIGINAL_EX_DONE " + json.dumps(st), flush=True)
    Path(a.result).write_text(json.dumps(st), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""オッズの記録（公開リポジトリの Actions で動かす）。予測には使わない。Project 19。

対象：その日の予測（データリポジトリの predictions/）で、1号艇危険の上位20と荒れの上位20を合わせたレース。
加えて、今の朝刊（AI新聞）の紙面に載ったレース（2026-11-27 本人の承認、Project 21）：危険艇の上位10・万舟警報の上位10・
AIランキングの上位10・一致指数が片方だけでAランク以上（27.0・29.6）のレース。AI新聞は朝刊の作成後に公開リポジトリの
ranking_cache.json・daily_stats.json に載るので、実行中に10分ごとに読み直して対象に足す（読むだけ。今の朝刊には触らない）。
各レースの締切の 10 分前と 3 分前に、公式の3連単オッズのページを1件ずつ取得する（取得の間隔は3秒以上）。
保存先：データリポジトリ（非公開）の odds/<年>/<日>/<race_id>_m10.json・_m3.json。取得ごとに commit・push する。
m3 のときは直前情報のページ（展示・気象）も1件取り、原本を beforeinfo/<年>/<日>/<race_id>_m3.html.gz に置く（直前のモデル用、Project 21）。
m3 のときは2連単・2連複のオッズのページも1件取り、原本を odds2/<年>/<日>/<race_id>_m3.html.gz に置く（11/30 本人）。

公開リポジトリのログには、レースの番号・予想の確率・買い目を出さない（件数と時刻だけ）。

  python -m asahi_ai.odds_capture --data DATA_DIR [--date YYYY-MM-DD] [--stop-after-min 330]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import time
from pathlib import Path

from . import odds

JST = dt.timezone(dt.timedelta(hours=9))
SNAPSHOTS = (("m10", 10), ("m3", 3))
TOP_N = 20
INTERVAL = 3.0
REFRESH_MIN = 10
BLOCK_AFTER = 3            # 拒否（403・429）が3回続いたら、その日の取得をやめる（本人 12/3 20:06「3回続いたらやめる。たまたま起きる時もある」。前は 5回）
# 全レースの締切3分前の3連単のオッズを、期間を決めて試す（本人 12/3 20:02「試そう」、Project 50）。
# 印・紙面の無いレースは3連単のページだけ（締切10分前・直前情報・2連単は取らない）。この日を過ぎたら自動で元に戻る。
ALL_RACES_FROM = dt.date(2026, 12, 4)
ALL_RACES_UNTIL = dt.date(2027, 1, 3)
BLOCK_CODES = (403, 429)
PAUSE_MIN = 30            # 拒否が3回続いたら、30分待ってから1回だけ再開する。再開後にまた3回続いたら、その日は終わり（本人 12/16 08:59「そうして」）
NEWS_BASE = "https://raw.githubusercontent.com/sinrai74/my-app/main/"
MI_POINT = 25.7   # x_brand_config.MATCH_INDEX_POINTS の危険艇・万舟（同じ値）



def source_age_min(text: str | None, captured_at: str) -> int | None:
    """ページの「オッズ更新時間 HH:MM」が取得の何分前か（独立の点検 12/3 の A6）。10分を超えたら更新の止まったページを疑う。
    「締切時オッズ」・時刻の無いページは None。12/2 までで 547件中 1件だけ 10分を超えた。"""
    import re
    m = re.search(r"(\d{1,2}):(\d{2})", text or "")
    if not m:
        return None
    cap = int(captured_at[11:13]) * 60 + int(captured_at[14:16])
    return (cap - (int(m.group(1)) * 60 + int(m.group(2)))) % (24 * 60)

def _fetch_json(name: str):
    import urllib.request
    try:
        with urllib.request.urlopen(NEWS_BASE + name, timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def todays_racers(data: Path, day: dt.date) -> dict[str, dict[int, str]] | None:
    """今日の予測の特徴量の写し（features/<年>/<日>.csv.gz）→ {race_id: {艇番: 登録番号}}。無ければ None。"""
    import csv
    import gzip
    p = data / "features" / str(day.year) / f"{day.isoformat()}.csv.gz"
    if not p.exists():
        return None
    out: dict[str, dict[int, str]] = {}
    for r in csv.DictReader(gzip.decompress(p.read_bytes()).decode("utf-8").splitlines()):
        try:
            out.setdefault(r["race_id"], {})[int(float(r["lane"]))] = str(r["racer_no"]).strip()
        except (KeyError, ValueError):
            continue
    return out


def news_races(day: dt.date, fetch=_fetch_json, racers: dict | None = None) -> dict[str, list[str]]:
    """AI新聞の紙面に載ったレース → 印。読めないとき・日付が違うとき・中身が今日の出走表と合わないときは空。"""
    ds = day.strftime("%Y%m%d")
    out: dict[str, set] = {}
    rc0 = fetch("ranking_cache.json")
    if racers is not None and isinstance(rc0, dict) and str(rc0.get("date")) == ds:
        from .tickets import paper_mismatch
        if paper_mismatch(rc0, ds, racers)["stale"]:
            return {}
    fetch = (lambda name, _f=fetch, _rc=rc0: _rc if name == "ranking_cache.json" else _f(name))

    def add(vn, rno, flag):
        try:
            out.setdefault(f"{ds}{int(vn):02d}{int(rno):02d}", set()).add(flag)
        except (TypeError, ValueError):
            pass

    rc = fetch("ranking_cache.json")
    if isinstance(rc, dict) and str(rc.get("date")) == ds:
        for x in rc.get("danger_boat1", []) or []:
            add(x.get("venue_num"), x.get("race"), "news_danger")
        for x in rc.get("manshuu_alert", []) or []:
            add(x.get("venue_num"), x.get("race"), "news_manshuu")
        # 一致指数：危険艇・万舟の掲載ごとに 25.7 点、スコア 80 以上 ×1.15、60 以上 ×1.05（x_note_report._calc_match_index）
        brands: dict[tuple, dict] = {}
        for key, lst in (("danger", rc.get("all_danger", []) or []), ("manshuu", rc.get("all_manshuu", []) or [])):
            for x in lst:
                brands.setdefault((x.get("venue_num"), x.get("race")), {}).setdefault(key, x.get("score") or 0)
        for (vn, rno), b in brands.items():
            if len(b) == 1 and list(b.values())[0] >= 60:   # 片方だけで A 以上 → 27.0 または 29.6
                add(vn, rno, "news_mi27")
    st = fetch("daily_stats.json")
    if isinstance(st, dict) and isinstance(st.get(ds), dict):
        for x in (st[ds].get("ranking") or [])[:10]:
            add(x.get("venue_num"), x.get("race"), "news_rank")
    return {k: sorted(v) for k, v in out.items()}


def targets(pred_path: Path, top_n: int = TOP_N) -> list[dict]:
    rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        r["danger"] = 1 - r["p_win"][0]
        r["upset"] = 1 - sum(sorted(r["tri"])[-20:])
    d = {r["race_id"] for r in sorted(rows, key=lambda r: -r["danger"])[:top_n]}
    u = {r["race_id"] for r in sorted(rows, key=lambda r: -r["upset"])[:top_n]}
    out = []
    for r in rows:
        if r["race_id"] in d | u and r.get("race_closed_at"):
            out.append({"race_id": r["race_id"], "closed_at": r["race_closed_at"],
                        "flags": sorted((["danger"] if r["race_id"] in d else []) + (["upset"] if r["race_id"] in u else []))})
    return sorted(out, key=lambda x: x["closed_at"])


def _git(data: Path, *args):
    subprocess.run(["git", "-C", str(data), *args], check=True, capture_output=True)


def _push(data: Path, tries: int = 6, sleep=time.sleep) -> bool:
    """まだ送っていない commit を送る。ほかの実行と重なって失敗したら、間をあけてやり直す。"""
    for attempt in range(tries):
        try:
            _git(data, "pull", "-q", "--rebase", "origin", "main")
            _git(data, "push", "-q", "origin", "HEAD:main")
            return True
        except subprocess.CalledProcessError:
            subprocess.run(["git", "-C", str(data), "rebase", "--abort"], capture_output=True)
            sleep(min(5 * 2 ** attempt, 60))
    return False


BEFOREINFO = "https://www.boatrace.jp/owpc/pc/race/beforeinfo"
ODDS2TF = "https://www.boatrace.jp/owpc/pc/race/odds2tf"   # 2連単・2連複


def _save_and_push(data: Path, path: Path, rec):
    """rec が bytes ならそのまま（直前情報のページの gzip）、dict なら JSON で保存する。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(rec, bytes):
        path.write_bytes(rec)
    else:
        path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    try:
        _git(data, "add", str(path.relative_to(data)))
        _git(data, "commit", "-q", "-m", f"odds: {path.name[:2]}…")
    except subprocess.CalledProcessError:
        # commit に失敗しても記録は止めない（ファイルは残る。最後の flush で add・commit し直す。独立の点検 12/3 の中3）
        print("COMMIT_DEFERRED", flush=True)
        return
    # 送れなくても止めない（commit は手元に残り、次に送れたときに一緒に送られる。最後にもう一度送る）
    if not _push(data):
        print("PUSH_DEFERRED", flush=True)


def _pre_predict(data: Path, day: dt.date, rid: str, bhtml: bytes, now, stats: dict):
    """直前の予測（Project 23）。どんな失敗でもオッズの記録は止めない。ログには件数だけを出す（中身は出さない）。"""
    try:
        from . import pre
        rec = pre.predict(data, day, rid, bhtml, now=now)
        if rec.get("status") != "no_pre_model":   # 直前のモデルができるまで（12/7 の学習まで）は記録しない
            _save_and_push(data, pre.path_for(data, day, rid), rec)
        key = "pre_ok" if rec.get("status") == "ok" else "pre_" + str(rec.get("status"))
    except Exception:  # noqa: BLE001
        key = "pre_error"
    stats[key] = stats.get(key, 0) + 1


def run(data: Path, day: dt.date, stop_after_min: float, sleep=time.sleep, now=lambda: dt.datetime.now(JST),
        news=None, pre_enabled: bool = False, paper=None) -> dict:
    t_start = now()
    pred = data / "predictions" / str(day.year) / f"{day.isoformat()}.jsonl"
    if not pred.exists():
        return {"status": "no_predictions"}
    blocked_mark = data / "odds" / str(day.year) / day.isoformat() / "_blocked.json"
    if blocked_mark.exists():   # 今日はすでに拒否されて止めた（続きの実行も取りにいかない）
        return {"status": "blocked_today", "remaining": 0}
    pause_mark = blocked_mark.with_name("_paused.json")
    if pause_mark.exists():   # 1回目の拒否のあとの休み中なら、再開の時刻まで待つ（この実行の時間の中で待てなければ次の実行へ）
        try:
            resume_at = dt.datetime.fromisoformat(json.loads(pause_mark.read_text(encoding="utf-8"))["resume_at"])
        except Exception:  # noqa: BLE001
            resume_at = t_start
        if now() < resume_at:
            if (resume_at - t_start).total_seconds() >= stop_after_min * 60:
                return {"status": "paused", "remaining": 0}
            sleep((resume_at - now()).total_seconds())
    racers = todays_racers(data, day)
    if news is None:   # 本番：AI新聞の紙面と、買い目の元（ranking_cache.json）をネットから読む
        news = lambda: news_races(day, racers=racers)   # noqa: E731
        paper = paper or (lambda: _fetch_json("ranking_cache.json"))
    closed_of = {}
    for l in pred.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            if r.get("race_closed_at"):
                closed_of[r["race_id"]] = r["race_closed_at"]
    tg = {t["race_id"]: t for t in targets(pred)}
    jobs: dict[tuple, tuple] = {}

    all_races = ALL_RACES_FROM <= day <= ALL_RACES_UNTIL

    def merge_news():
        added = 0
        if all_races:
            for rid, cl in closed_of.items():
                tg.setdefault(rid, {"race_id": rid, "closed_at": cl, "flags": ["all"]})
        for rid, flags in news().items():
            if rid not in closed_of:
                continue
            if rid in tg:
                tg[rid]["flags"] = sorted((set(tg[rid]["flags"]) - {"all"}) | set(flags))
            else:
                tg[rid] = {"race_id": rid, "closed_at": closed_of[rid], "flags": sorted(flags)}
                added += 1
        for t in tg.values():
            closed = dt.datetime.fromisoformat(t["closed_at"]).replace(tzinfo=JST)
            for label, mins in SNAPSHOTS:
                if t["flags"] == ["all"] and label != "m3":
                    continue   # 全レースの分は締切3分前だけ
                jobs.setdefault((t["race_id"], label), (closed - dt.timedelta(minutes=mins), label, t, closed))
        return added

    def out_of(j):
        return data / "odds" / str(day.year) / day.isoformat() / f"{j[2]['race_id']}_{j[1]}.json"

    tickets_path = data / "tickets" / str(day.year) / f"{day.isoformat()}.json"

    def record_tickets():
        """朝刊の注目選手と指数から買い目を作って記録する（Project 27。1日1回、最初に読めた版）。"""
        prev_invalid = None
        if tickets_path.exists():
            try:
                prev = json.loads(tickets_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return 0
            if not isinstance(prev, dict) or not prev.get("invalid"):
                return 0
            prev_invalid = prev            # 古い紙面で作った記録（無効の印つき）は、正しい紙面で作り直す（元の記録は中に残す）
        if paper is None:
            return 0
        try:
            from . import tickets
            ds = day.strftime("%Y%m%d")
            races = tickets.from_paper(paper(), ds, racers)
            if not races:
                return 0
            for rid, r in races.items():
                r["race_closed_at"] = closed_of.get(rid)
            _save_and_push(data, tickets_path, {"date": day.isoformat(), "source": "my-app ranking_cache.json",
                                                "paper_fetched_at": now().isoformat(timespec="seconds"),
                                                "rules": {k: list(v) for k, v in tickets.RULES.items()}, "races": races,
                                                **({"replaced_invalid": prev_invalid} if prev_invalid else {})})
            return len(races)
        except Exception:  # noqa: BLE001  買い目の記録の失敗でオッズの記録を止めない
            return 0

    stats = {"targets": 0, "news_added": merge_news(), "planned": 0, "captured": 0, "parsed_120": 0, "failed": 0,
             "skipped_past": 0, "remaining": 0, "ticket_races": record_tickets()}
    last_refresh = now()
    refused = 0
    done: set = set()
    last = 0.0
    limit = t_start + dt.timedelta(minutes=stop_after_min)
    while True:
        if now() - last_refresh >= dt.timedelta(minutes=REFRESH_MIN):
            stats["news_added"] += merge_news()
            stats["ticket_races"] += record_tickets()
            last_refresh = now()
        pending = sorted((j for k, j in jobs.items() if k not in done and not out_of(j).exists()), key=lambda x: x[0])
        if not pending:
            break
        at, label, t, closed = pending[0]
        # 区切りの時刻より後に予定された取得は、区切りの時刻まで待ってから次の実行へ回す（実行の時間の上限は超えない）。
        # 待たずに回すと、夜中に起動されたときに起動→すぐ終了を何十回も繰り返す（12/3 に約119回、Project 42）。
        if max(at, now()) > limit:
            if now() < limit:
                sleep(min((limit - now()).total_seconds(), REFRESH_MIN * 60))
                continue
            stats["remaining"] = len(pending)
            break
        wait = (at - now()).total_seconds()
        if wait > 0:
            # 待つ間も AI新聞を読み直せるように、長い待ちは区切って寝る
            sleep(min(wait, REFRESH_MIN * 60))
            continue
        done.add((t["race_id"], label))
        if now() >= closed:
            stats["skipped_past"] += 1
            continue
        gap = INTERVAL - (time.time() - last)
        if gap > 0:
            sleep(gap)
        rid = t["race_id"]
        url = odds.url_for(int(rid[10:12]), rid[8:10], rid[:8])
        status, html, err = odds.fetch_html(url)
        last = time.time()
        refused = refused + 1 if status in BLOCK_CODES else 0
        captured_at = now().isoformat(timespec="seconds")
        rec = {"race_id": rid, "snapshot": label, "captured_at": captured_at, "race_closed_at": t["closed_at"],
               "minutes_before": round((closed - now()).total_seconds() / 60, 2), "flags": t["flags"],
               "source": "boatrace.jp odds3t", "http_status": status, "error": err,
               "html_sha256": hashlib.sha256(html).hexdigest() if html else None,
               "source_updated_text": odds.page_update_text(html) if html else None,
               "odds": None, "n_odds": 0, "capture_status": "fetch_failed"}
        rec["source_age_min"] = source_age_min(rec["source_updated_text"], captured_at)
        if html:
            try:
                o = odds.parse_trifecta(html)
                rec.update(odds=o, n_odds=len(o), capture_status="ok")
                stats["parsed_120"] += len(o) == 120
            except odds.OddsTableError as e:
                rec.update(capture_status="parse_failed", error=str(e))
        stats["captured"] += rec["capture_status"] == "ok"
        stats["failed"] += rec["capture_status"] != "ok"
        _save_and_push(data, out_of((at, label, t, closed)), rec)
        # 直前情報（展示タイム・展示の進入と ST・気象）の原本と直前の予測（Project 21）。
        # 2026-12-09 から全レースの分も取る（本人の承認 15:09「どちらも行う」、約 +110回/日、Project 59）。
        if label == "m3" and status not in BLOCK_CODES and refused < BLOCK_AFTER:
            bpath = data / "beforeinfo" / str(day.year) / day.isoformat() / f"{rid}_m3.html.gz"
            if not bpath.exists():
                sleep(max(0.0, INTERVAL - (time.time() - last)))
                bstatus, bhtml, _ = odds.fetch_html(f"{BEFOREINFO}?rno={int(rid[10:12])}&jcd={rid[8:10]}&hd={rid[:8]}")
                last = time.time()
                refused = refused + 1 if bstatus in BLOCK_CODES else 0
                if bhtml:
                    import gzip
                    _save_and_push(data, bpath, gzip.compress(bhtml, mtime=0))
                    stats["beforeinfo"] = stats.get("beforeinfo", 0) + 1
                    if pre_enabled:
                        _pre_predict(data, day, rid, bhtml, now, stats)
                else:
                    stats["beforeinfo_failed"] = stats.get("beforeinfo_failed", 0) + 1
            # 2連単・2連複のオッズ（同じ1ページ）。締切3分前だけ（本人の判断 11/30 16:34、アクセスは約 +44回/日）。
            # 表の形はまだ確かめていないので、原本を保存して解析はあとで手元で行う
            tpath = data / "odds2" / str(day.year) / day.isoformat() / f"{rid}_m3.html.gz"
            if t["flags"] != ["all"] and not tpath.exists() and refused < BLOCK_AFTER:   # 2連単・2連複は印のレースだけ（本人 12/7「A」）
                sleep(max(0.0, INTERVAL - (time.time() - last)))
                tstatus, thtml, _ = odds.fetch_html(f"{ODDS2TF}?rno={int(rid[10:12])}&jcd={rid[8:10]}&hd={rid[:8]}")
                last = time.time()
                refused = refused + 1 if tstatus in BLOCK_CODES else 0
                if thtml:
                    import gzip
                    _save_and_push(data, tpath, gzip.compress(thtml, mtime=0))
                    stats["odds2"] = stats.get("odds2", 0) + 1
                else:
                    stats["odds2_failed"] = stats.get("odds2_failed", 0) + 1
        print(f"ODDS {len(done)}/{len(jobs)} {label} status={rec['capture_status']} n={rec['n_odds']} "
              f"before={rec['minutes_before']}min", flush=True)
        if refused >= BLOCK_AFTER and not pause_mark.exists():
            # 1回目の拒否：30分休んでから1回だけ再開する（たまたまの拒否もある。12/12・12/14・12/15 に止まった）
            resume_at = now() + dt.timedelta(minutes=PAUSE_MIN)
            _save_and_push(data, pause_mark, {"paused_at": now().isoformat(timespec="seconds"),
                                              "resume_at": resume_at.isoformat(timespec="seconds"),
                                              "consecutive_refusals": refused, "last_status": status})
            stats["paused"] = True
            print(f"PAUSED consecutive_refusals={refused} resume_in={PAUSE_MIN}min", flush=True)
            refused = 0
            if resume_at > limit:
                stats["remaining"] = len(pending)
                break
            sleep((resume_at - now()).total_seconds())
            continue
        if refused >= BLOCK_AFTER:
            # 再開した後にまた拒否された。相手の意思に従い、今日はこれ以上取りにいかない（続きの実行も起動しない）
            _save_and_push(data, blocked_mark, {"blocked_at": now().isoformat(timespec="seconds"),
                                                "consecutive_refusals": refused, "last_status": status,
                                                "after_pause": True})
            stats["blocked"] = True
            print(f"BLOCKED consecutive_refusals={refused}", flush=True)
            break
    stats["targets"] = len(tg)
    stats["planned"] = len(jobs)
    return stats


def flush(data: Path) -> bool:
    """実行の最後に、送れていない commit を送る。"""
    try:
        subprocess.run(["git", "-C", str(data), "add", "-A"], check=True, capture_output=True)
        if subprocess.run(["git", "-C", str(data), "diff", "--cached", "--quiet"]).returncode != 0:
            _git(data, "commit", "-q", "-m", "odds: 残りをまとめて保存")
    except subprocess.CalledProcessError:
        pass
    try:
        ahead = subprocess.run(["git", "-C", str(data), "rev-list", "--count", "origin/main..HEAD"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except subprocess.CalledProcessError:
        return False
    return ahead == "0" or _push(data, tries=8)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--date")
    ap.add_argument("--stop-after-min", type=float, default=330)
    ap.add_argument("--pre", action="store_true", help="締切3分前に直前の予測も記録する（Project 23）")
    a = ap.parse_args(argv)
    day = dt.date.fromisoformat(a.date) if a.date else dt.datetime.now(JST).date()
    r = run(Path(a.data), day, a.stop_after_min, pre_enabled=a.pre)
    r["pushed"] = flush(Path(a.data))
    print("ODDS_DONE " + json.dumps(r), flush=True)
    with open("odds_result.json", "w") as f:
        json.dump(r, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

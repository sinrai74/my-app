"""
x_kresults.py — レースの結果を公式の K ファイル（競走成績）から作る（2026-12-15 販売の準備）

第三者の BoatraceOpenAPI の results（運営者・データの利用条件が不明）に頼らず、
公式の K ファイルから、OpenAPI の results と同じ形の dict を作る。

K ファイルの取り方（上から順に、取れたものを使う）：
  1. 新しいモデルが毎晩取っている公式 K を、非公開の asahi-ai-data（raw/K）から読む（公式へのアクセスは増えない）
  2. 公式サイトの K を1つ取る（x_paper_check.fetch_k_text。同じ実行の中では手元に置いて使い回す）
どちらも無いときは、呼び出し側が今までどおり OpenAPI を使う。
公開のログにはレースや値を出さない。
"""
from __future__ import annotations

import logging
import os
import tempfile
import urllib.request
from typing import Callable, Optional

log = logging.getLogger(__name__)


def fetch_k_from_data(ymd: str, opener=None) -> Optional[bytes]:
    """asahi-ai-data の raw/K/<年>/k<yymmdd>.lzh を読み、K の本文（cp932）を返す。無ければ None。"""
    token = os.getenv("ASAHI_DATA_TOKEN", "")
    if not token or len(ymd) != 8:
        return None
    url = f"https://api.github.com/repos/sinrai74/asahi-ai-data/contents/raw/K/{ymd[:4]}/k{ymd[2:8]}.lzh"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}",
                                               "Accept": "application/vnd.github.raw+json",
                                               "User-Agent": "asahi-paper"})
    try:
        import lzh_extract
        with (opener or urllib.request.urlopen)(req, timeout=30) as r:
            body = r.read()
        files = lzh_extract.extract_all(body)
        return next(v for k, v in files.items() if k.upper().endswith(".TXT"))
    except Exception as e:  # noqa: BLE001
        log.warning("[結果K] asahi-ai-data の K を読めない: %s", type(e).__name__)
        return None


def fetch_k_txt(ymd: str, data_fetcher=None, site_fetcher=None) -> Optional[bytes]:
    txt = (data_fetcher or fetch_k_from_data)(ymd)
    if txt:
        return txt
    if site_fetcher is None:
        from x_paper_check import fetch_k_text as site_fetcher
    return site_fetcher(ymd)


# 着順が数字でない艇（フライング・出遅れ・失格など）は、OpenAPI と同じく 7 以上の数で表す。
# OpenAPI の数は理由ごとに細かく分かれ、K の着順の欄だけでは同じにならないため、
# これまでの motor_history.csv で一番多かった数に合わせた（11月〜12月の照合：F→14、L→15、S0・S1→9、S2→7）。
_ABNORMAL = {"F": 14, "L": 15, "L0": 15, "L1": 15, "S0": 9, "S1": 9, "S2": 7, "K0": 16, "K1": 16}


def _abnormal_place(order) -> int:
    return _ABNORMAL.get(str(order).strip().upper(), 9)


def results_from_k(txt: bytes, ymd: str) -> dict:
    """K の本文 → OpenAPI results と同じ形 {"results": [...]}。開催日の違う場は捨てる。"""
    from x_paper_check import _RE_TRI, _ZH, parse_k_results
    from x_kfile_race_parser import parse_k_race_file

    ok = parse_k_results(txt, ymd)
    ok_venues = set(ok["venues"])

    # 3連単の組み合わせと払戻（K の払戻の行から）
    import re
    tri: dict = {}
    venue = None
    for line in txt.decode("cp932", errors="replace").split("\r\n"):
        s = line.strip()
        m = re.fullmatch(r"(\d{2})KBGN", s)
        if m:
            venue = int(m.group(1))
            continue
        if re.fullmatch(r"\d{2}KEND", s):
            venue = None
            continue
        if venue in ok_venues:
            m2 = _RE_TRI.match(line.translate(_ZH))
            if m2 and (venue, int(m2.group(1))) not in tri:
                tri[(venue, int(m2.group(1)))] = (m2.group(2), int(m2.group(3)))

    with tempfile.NamedTemporaryFile(suffix=".TXT", delete=False) as tf:
        tf.write(txt)
        tmp = tf.name
    try:
        rows = parse_k_race_file(tmp)
    finally:
        os.unlink(tmp)

    races: dict = {}
    for r in rows:
        v = int(r["venue_code"])
        if v not in ok_venues:
            continue
        key = (v, int(r["race_no"]))
        order = r["order"] if isinstance(r["order"], int) else _abnormal_place(r["order"])
        races.setdefault(key, []).append({
            "racer_boat_number": int(r["boat_no"]),
            "racer_place_number": order,
            "racer_course_number": r.get("course"),
            "racer_start_timing": r.get("start_timing"),
            "racer_number": int(r["racer_no"]) if str(r.get("racer_no", "")).isdigit() else None,
            "racer_name": r.get("racer_name", ""),
            "racer_exhibition_time": r.get("exhibition_time"),
            "racer_assigned_motor_number": r.get("motor_no"),
        })

    results = []
    for (v, rno), boats in sorted(races.items()):
        item = {"race_date": f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}", "race_stadium_number": v,
                "race_number": rno, "boats": sorted(boats, key=lambda b: b["racer_boat_number"]),
                "payouts": {}, "_source": "official_k"}
        if (v, rno) in tri:
            combo, pay = tri[(v, rno)]
            item["payouts"]["trifecta"] = [{"combination": combo, "payout": pay}]
        results.append(item)
    return {"results": results}


def results_official_first(ymd: str, openapi_fetcher: Callable[[], Optional[dict]],
                           k_fetcher=None) -> Optional[dict]:
    """結果は公式 K を主にする。K が無ければ今までどおり OpenAPI。"""
    txt = (k_fetcher or fetch_k_txt)(ymd)
    if txt:
        try:
            data = results_from_k(txt, ymd)
            if data["results"]:
                log.info("[結果K] 公式 K から %d レース (date=%s)", len(data["results"]), ymd)
                return data
        except Exception as e:  # noqa: BLE001
            log.warning("[結果K] K を読めない: %s", type(e).__name__)
    log.warning("[結果K] %s の K が無い → OpenAPI を使う", ymd)
    return openapi_fetcher()

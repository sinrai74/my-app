"""
x_program_fallback.py — 今の朝刊（x_ranking.py）の出走表の日付の確認と、公式 B ファイルからの代わりの出走表

【2026-12-03 追加】BoatraceOpenAPI の日付別の出走表（programs/v2/YYYY/YYYYMMDD.json）が 12/2 から出ておらず、
notify_arashi.fetch_programs が代わりに読む today.json が前の日のままだった。そのため 12/2・12/3 の新聞は、
中身が丸ごと前の日の出走表になっていた（12/2 に開催の無い江戸川が載った）。

ここでは：
  1. 取れた出走表のうち race_date が求める日のものだけを使う（前の日のものは捨てる）。
  2. 1つも無ければ、公式サイトの B ファイル（番組表、1日1ファイル）を取り、OpenAPI と同じ形の辞書にして使う。
  3. 直前情報（previews）も race_date が違うものは捨てる。

notify_arashi.py は変更しない（読むだけ）。B から作る出走表は、x_ranking.py が使う項目だけを持つ：
  race_date, race_stadium_number, race_number, race_closed_at, boats[racer_boat_number, racer_number, racer_name,
  racer_national_top_1_percent, racer_national_top_2_percent, racer_local_top_1_percent, racer_local_top_2_percent,
  racer_assigned_motor_number, racer_assigned_motor_top_2_percent, racer_assigned_boat_number,
  racer_assigned_boat_top_2_percent, racer_average_start_timing]
  - 級別は OpenAPI の通常の日と同じく入れない（OpenAPI からも級別の文字は来ておらず、通常の日と結果をそろえるため）。
  - 平均ST は B に無いので、fan ファイル（notify_arashi と同じもの）の全コースの平均ST を入れる。
"""
from __future__ import annotations

import logging
import re
import urllib.request
from datetime import date as _date
from typing import Optional

log = logging.getLogger(__name__)

B_URL = "http://www1.mbrace.or.jp/od2/B/{ym}/b{ymd}.lzh"
UA = "Mozilla/5.0 (compatible; x-ranking/1)"

RE_RACER = re.compile(rb"^[1-6] \d{4}")
RE_RACE = re.compile(r"^[\s　]*([０-９\d]{1,2})Ｒ\s*(.*?)\s*Ｈ([０-９\d]{3,4})ｍ\s*電話投票締切予定([０-９\d]{1,2})：([０-９\d]{2})")
RE_DATE = re.compile(r"([０-９\d]{4})年[\s　]*([０-９\d]{1,2})月[\s　]*([０-９\d]{1,2})日")
ZEN2HAN = str.maketrans("０１２３４５６７８９：", "0123456789:")
B_RACER_LEN = 79
B_COLS = ((0, 1, "lane"), (2, 6, "racer_no"), (6, 14, "racer_name"), (25, 29, "nat_win"), (30, 35, "nat_2r"),
          (36, 40, "loc_win"), (41, 46, "loc_2r"), (46, 49, "motor_no"), (49, 55, "motor_2r"),
          (55, 58, "boat_no"), (58, 64, "boat_2r"))


def _iso(race_date: str) -> str:
    return f"{race_date[:4]}-{race_date[4:6]}-{race_date[6:8]}"


def _num(s: str) -> Optional[float]:
    try:
        return float(s.strip())
    except ValueError:
        return None


def _int(s: str) -> Optional[int]:
    s = s.strip()
    return int(s) if s.isdigit() else None


def parse_b_programs(txt: bytes, race_date: str) -> list[dict]:
    """B ファイルの本文 → OpenAPI の programs と同じ形の辞書のリスト。
    場の見出しの日付が race_date と違う場（仮の場・前の日のまま等）は丸ごと捨てる。"""
    want = (int(race_date[:4]), int(race_date[4:6]), int(race_date[6:8]))
    out: list[dict] = []
    venue: Optional[int] = None
    block: list[dict] = []
    date_ok = False
    race: Optional[dict] = None
    for raw in txt.split(b"\r\n"):
        m = re.fullmatch(rb"(\d{2})BBGN", raw)
        if m:
            venue, block, date_ok, race = int(m.group(1)), [], False, None
            continue
        if re.fullmatch(rb"\d{2}BEND", raw):
            if venue is not None and date_ok:
                out.extend(p for p in block if len(p["boats"]) >= 2)
            venue, block, race = None, [], None
            continue
        if venue is None:
            continue
        if RE_RACER.match(raw):
            if race is None or len(raw) != B_RACER_LEN:
                continue
            try:
                rec = {n: raw[a:b].decode("cp932").strip(" 　") for a, b, n in B_COLS}
            except UnicodeDecodeError:
                continue
            race["boats"].append({
                "racer_boat_number": int(rec["lane"]),
                "racer_number": int(rec["racer_no"]),
                "racer_name": rec["racer_name"].replace("　", ""),
                "racer_national_top_1_percent": _num(rec["nat_win"]),
                "racer_national_top_2_percent": _num(rec["nat_2r"]),
                "racer_local_top_1_percent": _num(rec["loc_win"]),
                "racer_local_top_2_percent": _num(rec["loc_2r"]),
                "racer_assigned_motor_number": _int(rec["motor_no"]),
                "racer_assigned_motor_top_2_percent": _num(rec["motor_2r"]),
                "racer_assigned_boat_number": _int(rec["boat_no"]),
                "racer_assigned_boat_top_2_percent": _num(rec["boat_2r"]),
                "racer_average_start_timing": None,
            })
            continue
        s = raw.decode("cp932", errors="replace")
        mr = RE_RACE.match(s)
        if mr:
            no = int(mr.group(1).translate(ZEN2HAN))
            hh, mm = int(mr.group(4).translate(ZEN2HAN)), mr.group(5).translate(ZEN2HAN)
            race = {"race_date": _iso(race_date), "race_stadium_number": venue, "race_number": no,
                    "race_closed_at": f"{_iso(race_date)} {hh:02d}:{mm}:00", "race_title": "",
                    "race_subtitle": mr.group(2).replace("　", " ").strip(), "boats": [], "_source": "official_b"}
            block.append(race)
            continue
        if race is None:
            md = RE_DATE.search(s)
            if md and tuple(int(md.group(i).translate(ZEN2HAN)) for i in (1, 2, 3)) == want:
                date_ok = True
    return out


def _fill_avg_st(programs: list[dict]) -> None:
    """B に無い平均ST を、fan ファイルの全コースの平均ST で埋める（無ければ None のまま＝従来の既定値 0.18）。"""
    try:
        from notify_arashi import _get_fan_file, _load_fan_file
        fan_file = _get_fan_file()
        fan = _load_fan_file(fan_file) if fan_file else {}
    except Exception as e:  # noqa: BLE001
        log.warning("[出走表B] fan ファイルを読めない: %s", e)
        return
    for p in programs:
        for b in p["boats"]:
            st = (fan.get(str(b["racer_number"])) or {}).get("avg_st_global")
            if st:
                b["racer_average_start_timing"] = st


def fetch_b_programs(race_date: str, opener=None) -> list[dict]:
    """公式サイトの B ファイルを1つ取り、出走表の辞書にする。取れなければ []。"""
    import lzh_extract
    d = _date(int(race_date[:4]), int(race_date[4:6]), int(race_date[6:8]))
    url = B_URL.format(ym=f"{d:%Y%m}", ymd=f"{d:%y%m%d}")
    try:
        if opener is None:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read()
        else:
            body = opener(url)
        files = lzh_extract.extract_all(body)
        txt = next(iter(files.values()))
    except Exception as e:  # noqa: BLE001
        log.warning("[出走表B] 取得・解凍できない（%s）: %s", url, e)
        return []
    programs = parse_b_programs(txt, race_date)
    _fill_avg_st(programs)
    log.info("[出走表B] 公式 B から %d レース (date=%s)", len(programs), race_date)
    return programs


def _programs_from_b_body(body: bytes, race_date: str) -> list[dict]:
    import lzh_extract
    files = lzh_extract.extract_all(body)
    txt = next(iter(files.values()))
    programs = parse_b_programs(txt, race_date)
    _fill_avg_st(programs)
    return programs


def fetch_b_programs_from_data(race_date: str, opener=None) -> list[dict]:
    """新しいモデルが毎朝取った公式 B を、非公開の asahi-ai-data から読む（公式サイトへのアクセスは増えない）。
    鍵が無い・まだ無い・読めないときは []。公開のログにレースや値は出さない。"""
    import os
    token = os.getenv("ASAHI_DATA_TOKEN", "")
    if not token or len(race_date) != 8:
        return []
    url = (f"https://api.github.com/repos/sinrai74/asahi-ai-data/contents/raw/B/{race_date[:4]}/"
           f"b{race_date[2:8]}.lzh")
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}",
                                               "Accept": "application/vnd.github.raw+json",
                                               "User-Agent": "asahi-paper"})
    try:
        with (opener or urllib.request.urlopen)(req, timeout=30) as r:
            body = r.read()
        programs = _programs_from_b_body(body, race_date)
    except Exception as e:  # noqa: BLE001
        log.warning("[出走表B] asahi-ai-data の B を読めない: %s", type(e).__name__)
        return []
    log.info("[出走表B] asahi-ai-data の公式 B から %d レース (date=%s)", len(programs), race_date)
    return programs


def programs_official_first(race_date: str, openapi_fetcher, data_b_fetcher=None,
                            b_fetcher=fetch_b_programs) -> list[dict]:
    """【2026-12-15 販売の準備】出走表は公式 B を主にする。
    1. 新しいモデルが朝に取った公式 B（asahi-ai-data）
    2. 無ければ今までどおり BoatraceOpenAPI（日付を確かめる）
    3. それも無ければ公式サイトの B を1つ取る"""
    programs = (data_b_fetcher or fetch_b_programs_from_data)(race_date)
    if programs:
        return programs
    log.warning("[出走表] asahi-ai-data に %s の B が無い → OpenAPI を使う", race_date)
    return programs_for_date(openapi_fetcher(), race_date, b_fetcher)


def programs_for_date(programs: list[dict], race_date: str, b_fetcher=fetch_b_programs) -> list[dict]:
    """race_date の出走表だけを返す。OpenAPI に無ければ公式 B から作る。"""
    want = _iso(race_date)
    ok = [p for p in (programs or []) if str(p.get("race_date")) == want]
    dropped = len(programs or []) - len(ok)
    if dropped:
        dates = sorted({str(p.get("race_date")) for p in programs if str(p.get("race_date")) != want})
        log.warning("[出走表] 日付の違う出走表を %d レース捨てた（%s、求める日 %s）", dropped, ",".join(dates[:3]), want)
    if ok:
        return ok
    log.warning("[出走表] OpenAPI に %s の出走表が無い → 公式 B を使う", want)
    return b_fetcher(race_date)


def previews_for_date(previews: list[dict], race_date: str) -> list[dict]:
    want = _iso(race_date)
    ok = [p for p in (previews or []) if p.get("race_date") in (None, "") or str(p.get("race_date")) == want]
    if len(ok) != len(previews or []):
        log.warning("[直前情報] 日付の違う直前情報を %d レース捨てた", len(previews or []) - len(ok))
    return ok

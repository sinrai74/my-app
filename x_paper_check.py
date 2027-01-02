"""
x_paper_check.py — 新聞（今の朝刊）の答え合わせ（2026-12-03 追加）

AI成績は、もともと荒れ検知（notify_arashi.py）が通知したレースの記録 hit_record.csv を数えるものだったが、
その記録が保存されておらず 10月から「0/0件」が続いていた。本人の判断（12/3「おすすめで」＝案A）により、
新聞に載せたものを公式の確定結果（K ファイル）で照らす形に作り直した。荒れ検知・Release には頼らない。

照らすもの（前の日の新聞）：
  - 危険な1号艇：載せたレースで 1号艇が 1着を外したか（全掲載と上位10件）
  - 万舟警報：載せたレースで 3連単の払戻が 1万円を超えたか（全掲載と上位10件）
  - 激走・覚醒モーター：載せたモーターが、その日の出走で 3着以内に来たか
比べる目安として、その日の全レースでの率（1号艇が負けた率・万舟の率）と、3着以内の目安 50% を添える。

新聞の中身は daily_stats.json（新聞を作るときに x_note_report.py が保存する）から読む。
日付の項目に "invalid" があれば（前の日の出走表で作られた日など）答え合わせはしない。
公式 K ファイルは1日1ファイルを1回だけ取り、同じ実行の中では手元に置いて使い回す。
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import urllib.request
from datetime import date as _date
from typing import Callable, Optional

from x_brand_config import SUCCESS_PAYOUT_THRESHOLDS

log = logging.getLogger(__name__)

DAILY_STATS_JSON = "daily_stats.json"
K_URL = "http://www1.mbrace.or.jp/od2/K/{ym}/k{ymd}.lzh"
UA = "Mozilla/5.0 (compatible; x-ranking/1)"
K_CACHE_DIR = os.path.join(tempfile.gettempdir(), "x_paper_check_k")
MANSHUU_PAYOUT = SUCCESS_PAYOUT_THRESHOLDS["manshuu"]

_ZH = str.maketrans("０１２３４５６７８９－", "0123456789-")
_RE_TRI = re.compile(r"\s+(\d{1,2})R\s+(\d-\d-\d)\s+(\d+)")


# ── 公式 K ファイル ───────────────────────────────────────

def fetch_k_text(ymd: str, opener: Optional[Callable[[str], bytes]] = None) -> Optional[bytes]:
    """K ファイルの本文（cp932 のバイト列）。手元にあればそれを使う。取れなければ None。"""
    path = os.path.join(K_CACHE_DIR, f"K{ymd}.TXT")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    import lzh_extract
    if opener is None:
        # 【2026-12-15】新しいモデルが毎晩取っている K を asahi-ai-data から先に読む（公式へのアクセスを増やさない）
        from x_kresults import fetch_k_from_data
        txt = fetch_k_from_data(ymd)
        if txt:
            os.makedirs(K_CACHE_DIR, exist_ok=True)
            with open(path, "wb") as f:
                f.write(txt)
            return txt
    d = _date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8]))
    url = K_URL.format(ym=f"{d:%Y%m}", ymd=f"{d:%y%m%d}")
    try:
        if opener is None:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read()
        else:
            body = opener(url)
        files = lzh_extract.extract_all(body)
        txt = next(v for k, v in files.items() if k.upper().endswith(".TXT"))
    except Exception as e:  # noqa: BLE001
        log.warning("[答え合わせ] K ファイルを取れない（%s）: %s", url, e)
        return None
    os.makedirs(K_CACHE_DIR, exist_ok=True)
    with open(path, "wb") as f:
        f.write(txt)
    return txt


def parse_k_results(txt: bytes, ymd: str) -> dict:
    """K ファイル → {"races": {(場, R): {"winner": 艇番, "payout": 3連単の払戻 or None}},
                     "motors": {(場, モーター番号): [(R, 着順 or None), ...]}}
    開催日の見出しが ymd と違う場のブロックは捨てる。"""
    from x_kfile_race_parser import parse_k_race_file
    want = (int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8]))
    text = txt.decode("cp932", errors="replace")

    # 場ごとの開催日を確かめる
    ok_venues: set[int] = set()
    venue = None
    for line in text.split("\r\n"):
        s = line.strip()
        m = re.fullmatch(r"(\d{2})KBGN", s)
        if m:
            venue = int(m.group(1))
            continue
        if re.fullmatch(r"\d{2}KEND", s):
            venue = None
            continue
        if venue is not None and venue not in ok_venues:
            md = re.search(r"(\d{4})/\s*(\d{1,2})/\s*(\d{1,2})", line.translate(_ZH))
            if md and tuple(int(x) for x in md.groups()) == want:
                ok_venues.add(venue)

    races: dict = {}
    venue = None
    for line in text.split("\r\n"):
        s = line.strip()
        m = re.fullmatch(r"(\d{2})KBGN", s)
        if m:
            venue = int(m.group(1))
            continue
        if re.fullmatch(r"\d{2}KEND", s):
            venue = None
            continue
        if venue is None or venue not in ok_venues:
            continue
        m2 = _RE_TRI.match(line.translate(_ZH))
        if m2 and (venue, int(m2.group(1))) not in races:
            races[(venue, int(m2.group(1)))] = {"winner": None, "payout": int(m2.group(3)), "trifecta": m2.group(2)}

    motors: dict = {}
    with tempfile.NamedTemporaryFile(suffix=".TXT", delete=False) as tf:
        tf.write(txt)
        tmp = tf.name
    try:
        rows = parse_k_race_file(tmp)
    finally:
        os.unlink(tmp)
    for r in rows:
        v = int(r["venue_code"])
        if v not in ok_venues:
            continue
        order = r["order"] if isinstance(r["order"], int) else None
        key = (v, int(r["race_no"]))
        rr = races.setdefault(key, {"winner": None, "payout": None})
        if order == 1:
            rr["winner"] = int(r["boat_no"])
        if order is not None and order <= 3:
            rr.setdefault("top3", []).append(int(r["boat_no"]))
        if r.get("motor_no") is not None:
            motors.setdefault((v, int(r["motor_no"])), []).append((key[1], order))
    return {"races": races, "motors": motors, "venues": sorted(ok_venues)}


# ── 新聞の中身 ────────────────────────────────────────────

def load_paper(ymd: str, path: str = DAILY_STATS_JSON) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get(ymd)
    except Exception as e:  # noqa: BLE001
        log.warning("[答え合わせ] %s を読めない: %s", path, e)
        return None


# ── 照らし合わせ ──────────────────────────────────────────

def _rate(n: int, d: int) -> Optional[float]:
    return round(100.0 * n / d, 1) if d else None


def _check_races(keys: list[dict], races: dict, hit: Callable[[dict], bool]) -> dict:
    done, hits, no_result = 0, 0, 0
    hit_keys = []  # 当たったレース（場の番号, レース番号）。答え合わせに場の名前を出すため（2026-12-29）
    for k in keys:
        key = (int(k.get("venue_num", 0)), int(k.get("race", 0)))
        r = races.get(key)
        if not r or r.get("winner") is None:
            no_result += 1
            continue
        done += 1
        if hit(r):
            hits += 1
            hit_keys.append(key)
    return {"listed": len(keys), "done": done, "hit": hits, "rate": _rate(hits, done), "no_result": no_result,
            "hit_keys": hit_keys}


def _check_motors(items: list[dict], motors: dict) -> dict:
    runs, top3, no_result = 0, 0, 0
    for it in items:
        key = (int(it.get("venue_num", 0)), int(it.get("motor_no", 0)))
        res = motors.get(key)
        if not res:
            no_result += 1
            continue
        want = {int(x) for x in (it.get("races") or [])}
        for race, order in res:
            if want and race not in want:
                continue  # 新聞に載せたレースだけ
            if order is None:
                continue  # 欠場・失格など
            runs += 1
            top3 += order <= 3
    return {"listed": len(items), "runs": runs, "top3": top3, "rate": _rate(top3, runs), "no_result": no_result}


def _flew(r: dict) -> bool:
    return r["winner"] != 1


def _manshuu(r: dict) -> bool:
    return (r.get("payout") or 0) > MANSHUU_PAYOUT


HIGH_PAYOUT = 5000   # 50倍以上（投稿・答え合わせの画像の「50倍以上」。2027-01-02 まで万舟だけを数えていて、文と合っていなかった）


def _high(r: dict) -> bool:
    return (r.get("payout") or 0) >= HIGH_PAYOUT


def _check_marks(items: list[dict], races: dict) -> Optional[dict]:
    """注目選手（◎○▲）の1着率・3着以内の率（2026-12-18、本人「前日の注目選手の1着率もメールの結果に組み込める？」）。
    items: [{"venue_num", "race", "rank"(1〜10 の掲載順), "marks": [{"mark","lane","top1"}]}]。
    top1 は新聞に載せた1着の見込み（%）。無い印は数えない。"""
    if not items:
        return None
    out: dict = {}
    for scope, lim in (("top10", 10), ("all", None)):
        acc: dict = {}
        for it in items:
            if lim and (it.get("rank") or 99) > lim:
                continue
            r = races.get((int(it.get("venue_num", 0)), int(it.get("race", 0))))
            if not r or r.get("winner") is None:
                continue
            for m in it.get("marks") or []:
                a = acc.setdefault(m.get("mark", "?"), {"n": 0, "win": 0, "top3": 0, "exp": 0.0, "exp_n": 0})
                a["n"] += 1
                a["win"] += int(m.get("lane", 0)) == r["winner"]
                a["top3"] += int(m.get("lane", 0)) in (r.get("top3") or [])
                if m.get("top1") is not None:
                    a["exp"] += float(m["top1"])
                    a["exp_n"] += 1
        out[scope] = {k: {"n": a["n"], "win": a["win"], "win_rate": _rate(a["win"], a["n"]),
                          "top3": a["top3"], "top3_rate": _rate(a["top3"], a["n"]),
                          "exp": round(a["exp"] / a["exp_n"], 1) if a["exp_n"] else None}
                      for k, a in acc.items()}
    return out


def _check_key_racer(items: list[dict], races: dict) -> Optional[dict]:
    """万舟警報の注目選手（key_racer）の1着率・3着以内の率。items: [{"venue_num","race","rank","lane"}]"""
    if not items:
        return None
    out: dict = {}
    for scope, lim in (("top10", 10), ("all", None)):
        n = win = top3 = 0
        for it in items:
            if lim and (it.get("rank") or 99) > lim:
                continue
            r = races.get((int(it.get("venue_num", 0)), int(it.get("race", 0))))
            if not r or r.get("winner") is None or not it.get("lane"):
                continue
            n += 1
            win += int(it["lane"]) == r["winner"]
            top3 += int(it["lane"]) in (r.get("top3") or [])
        out[scope] = {"n": n, "win": win, "win_rate": _rate(win, n), "top3": top3, "top3_rate": _rate(top3, n)}
    return out


def check_day(ymd: str, paper: Optional[dict], k: Optional[dict]) -> dict:
    """前の日の新聞の答え合わせ。status: ok / no_paper / invalid / no_result"""
    out: dict = {"date": ymd, "date_disp": f"{ymd[4:6]}/{ymd[6:8]}"}
    if not paper:
        return {**out, "status": "no_paper"}
    if paper.get("invalid"):
        return {**out, "status": "invalid", "reason": str(paper.get("invalid"))}
    if not k or not k.get("races"):
        return {**out, "status": "no_result"}
    races = k["races"]
    settled = [r for r in races.values() if r.get("winner") is not None]
    danger = paper.get("danger", {})
    manshuu = paper.get("manshuu", {})
    danger_all = danger.get("races", [])
    return {
        **out, "status": "ok",
        "danger_all": _check_races(danger_all, races, _flew),
        "danger_top10": _check_races(danger_all[:10], races, _flew),
        "manshuu_all": _check_races(manshuu.get("races", []), races, _manshuu),
        "manshuu_top10": _check_races(manshuu.get("top10", []), races, _manshuu),
        "manshuu_top10_high": _check_races(manshuu.get("top10", []), races, _high),
        "hot_motor": _check_motors(paper.get("hot_motor", []), k["motors"]) if "hot_motor" in paper else None,
        "awakening_motor": (_check_motors(paper.get("awakening_motor", []), k["motors"])
                            if "awakening_motor" in paper else None),
        "danger_marks": _check_marks(paper.get("danger_marks") or [], races),
        "manshuu_key": _check_key_racer(paper.get("manshuu_key") or [], races),
        "base": {
            "races": len(settled),
            "boat1_lost_rate": _rate(sum(_flew(r) for r in settled), len(settled)),
            "manshuu_rate": _rate(sum(_manshuu(r) for r in settled if r.get("payout")),
                                  sum(1 for r in settled if r.get("payout"))),
        },
    }


def _prev_day(ymd: str) -> str:
    from datetime import timedelta
    d = _date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8])) - timedelta(days=1)
    return f"{d:%Y%m%d}"


def fetch_model_compare(ymd: str) -> Optional[dict]:
    """新しいモデルとの比較（非公開のデータの scores_paper/、件数だけ）。鍵が無い・まだ無いときは None。
    公開のログに中身を出さないため、ここでは何も表示しない。"""
    token = os.getenv("ASAHI_DATA_TOKEN", "")
    if not token:
        return None
    url = (f"https://api.github.com/repos/sinrai74/asahi-ai-data/contents/scores_paper/"
           f"{ymd[:4]}/{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}.json")
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}",
                                               "Accept": "application/vnd.github.raw+json", "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def run_check(ymd: str, stats_path: str = DAILY_STATS_JSON, opener=None) -> dict:
    paper = load_paper(ymd, stats_path)
    prev = load_paper(_prev_day(ymd), stats_path)
    if paper and not paper.get("invalid") and prev:
        same = (paper.get("danger", {}).get("races") and
                paper.get("danger", {}).get("races") == prev.get("danger", {}).get("races") and
                paper.get("manshuu", {}).get("races") == prev.get("manshuu", {}).get("races"))
        if same:  # 前の日の出走表で作られた新聞（12/2 に起きた）
            paper = dict(paper, invalid="前の日の新聞と中身が同じ（前の日の出走表で作られたとみられる）")
    if not paper or paper.get("invalid"):
        return check_day(ymd, paper, None)
    txt = fetch_k_text(ymd, opener)
    k = parse_k_results(txt, ymd) if txt else None
    return check_day(ymd, paper, k)


# ── 文面 ──────────────────────────────────────────────────

def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.0f}%"


def format_report(res: dict) -> tuple[str, str]:
    """(件名, 本文)"""
    dd = res["date_disp"]
    st = res["status"]
    if st == "no_paper":
        return (f"📊 [{dd}] AI成績 新聞の記録なし",
                f"📊【{dd} AI成績（新聞の答え合わせ）】\n\nこの日の新聞の記録がありません。")
    if st == "invalid":
        return (f"📊 [{dd}] AI成績 答え合わせなし",
                f"📊【{dd} AI成績（新聞の答え合わせ）】\n\n"
                f"この日の新聞は答え合わせをしません。\n理由：{res.get('reason', '')}")
    if st == "no_result":
        return (f"📊 [{dd}] AI成績 結果待ち",
                f"📊【{dd} AI成績（新聞の答え合わせ）】\n\n公式の確定結果をまだ取れていません。")
    da, dt = res["danger_all"], res["danger_top10"]
    ma, mt = res["manshuu_all"], res["manshuu_top10"]
    base = res["base"]
    lines = [
        f"📊【{dd} AI成績（新聞の答え合わせ）】📊",
        "",
        "━━ 危険な1号艇（1号艇が1着を外した） ━━",
        f"上位10件: {dt['hit']}/{dt['done']}件（{_pct(dt['rate'])}）",
        f"全掲載:   {da['hit']}/{da['done']}件（{_pct(da['rate'])}）",
        f"参考 全レースで1号艇が負けた率: {_pct(base['boat1_lost_rate'])}（{base['races']}レース）",
        "",
        f"━━ 万舟警報（3連単 {MANSHUU_PAYOUT:,}円超） ━━",
        f"上位10件: {mt['hit']}/{mt['done']}件（{_pct(mt['rate'])}）",
        f"全掲載:   {ma['hit']}/{ma['done']}件（{_pct(ma['rate'])}）",
        f"参考 全レースの万舟の率: {_pct(base['manshuu_rate'])}",
    ]
    for key, label in (("hot_motor", "激走モーター"), ("awakening_motor", "覚醒モーター")):
        m = res.get(key)
        if m is None:
            continue
        lines += ["", f"━━ {label}（3着以内） ━━",
                  f"{m['top3']}/{m['runs']}走（{_pct(m['rate'])}、掲載{m['listed']}機）　参考 目安 50%"]
    dm = res.get("danger_marks")
    if dm and (dm.get("all") or {}):
        lines += ["", "━━ 危険な1号艇の注目選手（1着率／3着以内） ━━"]
        for scope, label in (("top10", "上位10件"), ("all", "全掲載")):
            ms = dm.get(scope) or {}
            if not ms:
                continue
            lines.append(f"{label}:")
            for mk in ("◎", "○", "▲"):
                m = ms.get(mk)
                if not m or not m["n"]:
                    continue
                exp = f"　見込み {m['exp']:.0f}%" if m.get("exp") is not None else ""
                lines.append(f"　{mk} 1着 {m['win']}/{m['n']}（{_pct(m['win_rate'])}）{exp}"
                             f"　3着以内 {m['top3']}/{m['n']}（{_pct(m['top3_rate'])}）")
    mk_ = res.get("manshuu_key")
    if mk_ and (mk_.get("all") or {}).get("n"):
        lines += ["", "━━ 万舟警報の注目選手（1着率／3着以内） ━━"]
        for scope, label in (("top10", "上位10件"), ("all", "全掲載")):
            m = mk_.get(scope) or {}
            if m.get("n"):
                lines.append(f"{label}: 1着 {m['win']}/{m['n']}（{_pct(m['win_rate'])}）"
                             f"　3着以内 {m['top3']}/{m['n']}（{_pct(m['top3_rate'])}）")
    skipped = da["no_result"] + ma["no_result"]
    if skipped:
        lines += ["", f"※ 中止・不成立などで結果の無いレースは数えていません（危険{da['no_result']}・万舟{ma['no_result']}）"]
    mc = res.get("model_compare")
    if mc and mc.get("status") == "ok":
        def _f(x):
            return f"{x['hit']}/{x['done']}"
        cu = mc.get("cumulative") or {}
        lines += ["", "━━ 新しいモデルが選んでいたら（上位10件） ━━"]
        for key, label in (("danger", "危険な1号艇"), ("manshuu", "万舟警報")):
            d, c = mc.get(key) or {}, cu.get(key) or {}
            if not d:
                continue
            lines.append(f"{label}: 新聞 {_f(d['paper'])}　同じ候補から {_f(d['model_same'])}　全レースから {_f(d['model_all'])}")
            if c:
                lines.append(f"　{cu.get('days', 0)}日の合計: 新聞 {_pct(_rate(c['paper']['hit'], c['paper']['done']))}"
                             f"　同じ候補から {_pct(_rate(c['model_same']['hit'], c['model_same']['done']))}"
                             f"　全レースから {_pct(_rate(c['model_all']['hit'], c['model_all']['done']))}")
    lines += ["", "公式の確定結果（K ファイル）で照らしています。"]
    subject = (f"📊 [{dd}] AI成績 危険1号艇 {dt['hit']}/{dt['done']} "
               f"万舟 {mt['hit']}/{mt['done']}")
    return subject, "\n".join(lines)

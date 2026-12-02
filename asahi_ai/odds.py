"""3連単オッズの取得（公式 boatrace.jp の odds3t ページ）。予測には使わない（期待値・購入判断の研究用）。

解析は my-app の odds_fetch.py のラベル方式（2026-10 の取り違えの不具合の修正後の方式）と同じ考え方：
表の見出し（1着）と各セル（2着・3着）の艇番から組番を読む。位置だけで組番を決めない。
構造が想定と違えば例外にして、空の結果として記録する（推定で埋めない）。
"""
from __future__ import annotations

import re
import urllib.error
import urllib.request

BASE = "https://www.boatrace.jp/owpc/pc/race/odds3t"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; asahi-ai-odds/1)", "Accept-Language": "ja,en;q=0.9",
           "Referer": "https://www.boatrace.jp/"}


class OddsTableError(ValueError):
    pass


def url_for(rno: int, jcd: str, hd: str) -> str:
    return f"{BASE}?rno={int(rno)}&jcd={str(jcd).zfill(2)}&hd={hd}"


def fetch_html(url: str, timeout: float = 20) -> tuple[int | None, bytes | None, str | None]:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), None
    except urllib.error.HTTPError as e:
        return e.code, None, f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001
        return None, None, f"{type(e).__name__}: {e}"


def _odds_value(td) -> float | None:
    txt = td.get_text(strip=True).replace(",", "")
    try:
        v = float(txt)
    except ValueError:
        return None
    return v if v > 0 else None


def _boat_no(td) -> int:
    txt = td.get_text(strip=True)
    if not txt.isdigit() or not 1 <= int(txt) <= 6:
        raise OddsTableError(f"艇番のセルが不正: {txt!r}")
    return int(txt)


def parse_trifecta(html: bytes | str) -> dict[str, float]:
    """3連単の表 → {"1-2-3": 47.2, ...}。数値でないセル（欠場・発売前など）の組番は含めない。
    表が無い・構造が違うときは OddsTableError。"""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    tables = [t for t in soup.find_all("table") if t.find("td", class_="oddsPoint")]
    if len(tables) != 1:
        raise OddsTableError(f"oddsPoint を含む表が {len(tables)} 個ある")
    table = tables[0]
    firsts = [int(th.get_text(strip=True)) for th in table.select("thead th") if th.get_text(strip=True).isdigit()]
    if sorted(firsts) != [1, 2, 3, 4, 5, 6]:
        raise OddsTableError(f"thead の1着艇番が不正: {firsts}")
    n = len(firsts)
    second: list[int | None] = [None] * n
    left = [0] * n
    seen: set[str] = set()
    out: dict[str, float] = {}
    rows = table.select("tbody tr")
    if not rows:
        raise OddsTableError("tbody に行がない")
    for tr in rows:
        tds = tr.find_all("td")
        i = 0
        for col in range(n):
            if left[col] == 0:
                if i >= len(tds):
                    raise OddsTableError("2着のセルが足りない")
                cell = tds[i]
                try:
                    span = int(cell.get("rowspan", "1"))
                except ValueError as e:
                    raise OddsTableError("rowspan が数値でない") from e
                second[col] = _boat_no(cell)
                left[col] = span
                i += 1
            if i + 1 >= len(tds):
                raise OddsTableError("3着・オッズのセルが足りない")
            third_td, odds_td = tds[i], tds[i + 1]
            if "oddsPoint" not in (odds_td.get("class") or []):
                raise OddsTableError("オッズのセルの位置が想定と違う")
            a, b, c = firsts[col], second[col], _boat_no(third_td)
            if len({a, b, c}) != 3:
                raise OddsTableError(f"組番が不正: {a}-{b}-{c}")
            combo = f"{a}-{b}-{c}"
            if combo in seen:
                raise OddsTableError(f"組番が重複: {combo}")
            seen.add(combo)
            v = _odds_value(odds_td)
            if v is not None:
                out[combo] = v
            i += 2
            left[col] -= 1
        if i != len(tds):
            raise OddsTableError("行のセル数が想定と違う")
    if len(seen) != 120:
        raise OddsTableError(f"組番が120通りでない: {len(seen)}")
    return out


def page_update_text(html: bytes | str) -> str | None:
    """ページに表示されるオッズの更新時刻（例「オッズ更新時間 14:52」「締切時オッズ」）の文字。無ければ None。"""
    s = html.decode("utf-8", errors="replace") if isinstance(html, bytes) else html
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s)
    m = re.search(r"(締切時オッズ|オッズ更新時間[^0-9]{0,10}\d{1,2}:\d{2}|\d{1,2}:\d{2}\s*現在)", s)
    return m.group(1) if m else None


# ---------------------------------------------------------------- 2連単・2連複（odds2tf のページ、Project 40）
def _table_after(soup, label: str):
    """見出し（title7_mainLabel）が label の直後にある、oddsPoint を含む表。"""
    for sp in soup.find_all("span", class_="title7_mainLabel"):
        if sp.get_text(strip=True) == label:
            t = sp.find_next("table")
            if t is not None and t.find("td", class_="oddsPoint"):
                return t
    raise OddsTableError(f"「{label}」の表が無い")


def _pairs_table(table, quinella: bool) -> tuple[dict[str, float], set[str]]:
    firsts = [int(th.get_text(strip=True)) for th in table.select("thead th") if th.get_text(strip=True).isdigit()]
    if sorted(firsts) != [1, 2, 3, 4, 5, 6]:
        raise OddsTableError(f"thead の艇番が不正: {firsts}")
    out: dict[str, float] = {}
    seen: set[str] = set()
    rows = table.select("tbody tr")
    if not rows:
        raise OddsTableError("tbody に行がない")
    for tr in rows:
        tds = tr.find_all("td")
        if len(tds) != 12:
            raise OddsTableError(f"行のセル数が 12 でない: {len(tds)}")
        for col in range(6):
            b_td, o_td = tds[2 * col], tds[2 * col + 1]
            if "is-disabled" in (b_td.get("class") or []):
                if not quinella or "is-disabled" not in (o_td.get("class") or []):
                    raise OddsTableError("空きのセルの位置が想定と違う")
                continue
            if "oddsPoint" not in (o_td.get("class") or []):
                raise OddsTableError("オッズのセルの位置が想定と違う")
            a, b = firsts[col], _boat_no(b_td)
            if a == b:
                raise OddsTableError(f"組番が不正: {a}-{b}")
            if quinella:
                if not a < b:
                    raise OddsTableError(f"2連複の組番の向きが想定と違う: {a}={b}")
                combo = f"{a}={b}"
            else:
                combo = f"{a}-{b}"
            if combo in seen:
                raise OddsTableError(f"組番が重複: {combo}")
            seen.add(combo)
            v = _odds_value(o_td)
            if v is not None:
                out[combo] = v
    return out, seen


def parse_exacta_quinella(html: bytes | str) -> dict[str, dict[str, float]]:
    """2連単・2連複のページ → {"exacta": {"1-2": 9.7, ...}, "quinella": {"1=2": 8.7, ...}}。
    数値でないセル（欠場・発売前など）の組番は含めない。表が無い・構造が違うときは OddsTableError。"""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    ex, ex_seen = _pairs_table(_table_after(soup, "2連単オッズ"), quinella=False)
    qu, qu_seen = _pairs_table(_table_after(soup, "2連複オッズ"), quinella=True)
    if len(ex_seen) != 30:
        raise OddsTableError(f"2連単の組番が30通りでない: {len(ex_seen)}")
    if len(qu_seen) != 15:
        raise OddsTableError(f"2連複の組番が15通りでない: {len(qu_seen)}")
    return {"exacta": ex, "quinella": qu}


def load_odds2_day(data_dir, day) -> dict[str, dict]:
    """odds2/<年>/<日>/<race_id>_m3.html.gz を読んで {race_id: {"exacta":…, "quinella":…, "update": 文字 | None,
    "status": "ok" | "canceled" | "parse_failed"}} を返す（保存しているページだけ。新しいアクセスは無い）。"""
    import gzip
    from pathlib import Path
    d = Path(data_dir) / "odds2" / str(day.year) / day.isoformat()
    out: dict[str, dict] = {}
    for p in sorted(d.glob("*_m3.html.gz")):
        rid = p.name.split("_")[0]
        html = gzip.decompress(p.read_bytes())
        try:
            r = parse_exacta_quinella(html)
            r["status"] = "ok"
        except OddsTableError as e:
            canceled = "該当レースは中止" in html.decode("utf-8", errors="replace")
            r = {"exacta": {}, "quinella": {}, "status": "canceled" if canceled else "parse_failed",
                 "error": str(e)[:200]}
        r["update"] = page_update_text(html)
        out[rid] = r
    return out

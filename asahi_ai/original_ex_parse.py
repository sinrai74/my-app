"""
original_ex_parse.py — 保存したオリジナル展示のページ（original_ex/）から、艇ごとの 一周・まわり足・直線 を読み取る（Project 84）

- 共通の作り（多摩川など、/sp/ajax/ajax_yosou.php）：「一周」「まわり足」の見出しのある表の、6艇の行を読む。
- 大村（/yosou/sp/syussou/）：「直前予想・展示情報」の表（ST・展示タイム・一周・まわり足・直線・チルト・プロペラ・展示評価）。
- 桐生は半周（場によって測り方が違うので、使うときはレースの中の順位・差に直す）。直線の無い場（尼崎・徳山）は None。
- 計測できなかった値は「-」で、None にする。
"""
from __future__ import annotations

import gzip
import re

NUM = re.compile(r"^-?\d+(?:\.\d+)?$")


def _text_cells(tr) -> list[str]:
    return [re.sub(r"\s+", "", td.get_text()) for td in tr.find_all(["td", "th"])]


def _num(s: str) -> float | None:
    s = s.replace("F", "").replace("L", "")
    return float(s) if NUM.match(s) else None


def parse(html: bytes | str) -> dict[int, dict]:
    """{艇番: {"lap": 一周(半周), "turn": まわり足, "straight": 直線, "ex": 展示タイム(あれば), "eval": 展示評価(大村)}}。
    読めなければ {}。"""
    from bs4 import BeautifulSoup
    if isinstance(html, bytes):
        if html[:2] == b"\x1f\x8b":
            html = gzip.decompress(html)
        html = html.decode("utf-8", errors="replace")
    if "<record>" in html and "<rnd>" in html:   # 戸田の XML
        out = {}
        for rec in re.findall(r"<record>(.*?)</record>", html, re.S):
            def tag(t):
                m = re.search(rf"<{t}>([^<]*)</{t}>", rec)
                return _num(m.group(1).strip()) if m else None
            b = tag("teiban")
            if b and 1 <= b <= 6:
                out[int(b)] = {"lap": tag("rnd"), "turn": tag("cnr"), "straight": tag("str"), "ex": tag("ttime"), "eval": None}
        return out if len(out) >= 5 else {}
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        head = re.sub(r"\s+", "", table.get_text())
        if "まわり" not in head or ("一周" not in head and "半周" not in head):
            continue
        # 見出しの行を探して列の位置を決める
        rows = table.find_all("tr")
        cols = None
        for tr in rows:
            cells = _text_cells(tr)
            joined = "|".join(cells)
            if "まわり" in joined and ("一周" in joined or "半周" in joined):
                cols = cells
                break
        if cols is None:
            continue

        def idx(*names):
            for i, c in enumerate(cols):
                if any(n in c for n in names):
                    return i
            return None
        i_lap, i_turn, i_str = idx("一周", "半周"), idx("まわり"), idx("直線")
        i_ex, i_eval = idx("展示タイム", "展示"), idx("評価")
        out: dict[int, dict] = {}
        for tr in rows:
            cells = _text_cells(tr)
            if not cells or not cells[0].isdigit() or not 1 <= int(cells[0]) <= 6:
                continue
            # 見出しと行で列の数がずれる場合（枠の列が見出しに無い等）、右端そろえで合わせる
            off = len(cells) - len(cols)

            def get(i):
                if i is None:
                    return None
                j = i + off
                return _num(cells[j]) if 0 <= j < len(cells) else None
            out[int(cells[0])] = {"lap": get(i_lap), "turn": get(i_turn), "straight": get(i_str),
                                  "ex": get(i_ex), "eval": get(i_eval)}
        if len(out) >= 5:
            return out
    return {}

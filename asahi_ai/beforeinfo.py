"""直前情報のページ（公式 boatrace.jp の beforeinfo）の読み取り。直前のモデルの材料（Project 22・23）。

オッズの記録が締切3分前に保存しているページの原本（asahi-ai-data の beforeinfo/<年>/<日>/<race_id>_m3.html.gz）を読む。
新しく取りに行くことはしない（公式サイトへのアクセスは増やさない）。

読み取るもの：
- 艇ごと：展示タイム・チルト・体重（表 table.is-w748 の各 tbody の1行目）
- スタート展示：コースごとの艇番と ST（表 table.is-w238）
- 気象：見出し（「水面気象情報　2R時点」のように、前のレースの時点のことがある）・天候・風速・波高・風向の画像の番号
読めない・形が違うときは推定で埋めずに BeforeinfoError にする。展示タイムが空の艇（展示の前・欠場など）は None。
"""
from __future__ import annotations

import gzip
import re


class BeforeinfoError(ValueError):
    pass


def _num(txt: str) -> float | None:
    """「52.5kg」「4m」「3cm」「-0.5」「6.70」→ 数値。数値でなければ None。"""
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*(kg|cm|m|℃)?\s*", txt or "")
    return float(m.group(1)) if m else None


def _st(txt: str) -> tuple[float | None, str | None]:
    """スタート展示の ST。「.06」→0.06、「F.05」→-0.05（フライング）、「L」→None と印。"""
    t = (txt or "").strip()
    if not t:
        return None, None
    if t.upper().startswith("F"):
        v = _num("0" + t[1:]) if t[1:].startswith(".") else _num(t[1:])
        return (-v if v is not None else None), "F"
    if t.upper().startswith("L"):
        return None, "L"
    v = _num("0" + t) if t.startswith(".") else _num(t)
    return v, None


def parse(html: bytes | str) -> dict:
    from bs4 import BeautifulSoup
    if isinstance(html, bytes):
        if html[:2] == b"\x1f\x8b":
            html = gzip.decompress(html)
        html = html.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")
    t = soup.select_one("table.is-w748")
    if t is None:
        raise BeforeinfoError("展示の表（is-w748）が無い")
    bodies = t.find_all("tbody")
    if len(bodies) != 6:
        raise BeforeinfoError(f"展示の表の艇の数が {len(bodies)}")
    boats = {}
    for tb in bodies:
        tds = tb.find("tr").find_all("td")
        if len(tds) < 6:
            raise BeforeinfoError("展示の表の列が足りない")
        lane_txt = tds[0].get_text(strip=True)
        if not lane_txt.isdigit() or not 1 <= int(lane_txt) <= 6:
            raise BeforeinfoError(f"艇番が不正: {lane_txt!r}")
        lane = int(lane_txt)
        if lane in boats:
            raise BeforeinfoError(f"艇番が重複: {lane}")
        ex = _num(tds[4].get_text(strip=True))
        boats[lane] = {"ex_time": ex if ex and ex > 0 else None,
                       "tilt": _num(tds[5].get_text(strip=True)),
                       "weight": _num(tds[3].get_text(strip=True))}
    start = []
    t2 = soup.select_one("table.is-w238")
    if t2 is not None:
        for course, tr in enumerate(t2.select("tbody tr"), 1):
            no = tr.select_one(".table1_boatImage1Number")
            tm = tr.select_one(".table1_boatImage1Time")
            if no is None:
                continue
            nt = no.get_text(strip=True)
            st, flag = _st(tm.get_text(strip=True) if tm else "")
            start.append({"course": course, "lane": int(nt) if nt.isdigit() else None, "st": st, "st_flag": flag})
    w = {}
    wt = soup.select_one(".weather1_title")
    if wt is not None:
        w["title"] = wt.get_text(strip=True)
        for unit in soup.select(".weather1_bodyUnit"):
            cls = unit.get("class") or []
            title = unit.select_one(".weather1_bodyUnitLabelTitle")
            data = unit.select_one(".weather1_bodyUnitLabelData")
            img = unit.select_one(".weather1_bodyUnitImage")
            if "is-weather" in cls and title is not None:
                w["weather"] = title.get_text(strip=True)
            elif "is-wind" in cls and data is not None:
                w["wind_speed_m"] = _num(data.get_text(strip=True))
            elif "is-wave" in cls and data is not None:
                w["wave_cm"] = _num(data.get_text(strip=True))
            elif "is-windDirection" in cls and img is not None:
                m = re.search(r"is-wind(\d+)", " ".join(img.get("class") or []))
                w["wind_dir_icon"] = int(m.group(1)) if m else None
    return {"boats": boats, "start": start, "weather": w}


EX = ["ex", "ex_rank", "ex_diff", "ex_gap_best"]
# 波高・風速（Project 24）：波が高いとモデルは1号艇を高く見すぎる（6〜9cm で約 −4〜−6pt）。特徴量に入れると ±1pt ほどに縮む。
# 学習は K（レースの時点）の値、本番は締切3分前のページの値（ずれがあるので、たまったら照合する）。
WAVE = ["w_wave", "w_speed"]
# 進入コース（Project 29）：course（進入コース）・course_shift（進入 − 艇番。前付けはマイナス）・n_moved（艇番と違うコースの艇の数）
COURSE = ["course", "course_shift", "n_moved"]


def ex_features(boats: dict) -> dict[int, dict]:
    """展示タイムの特徴量（学習で K から作るものと同じ定義）：値・レース内の順位（速い順、同着は平均）・平均との差・最速との差。"""
    vals = {ln: b["ex_time"] for ln, b in boats.items() if b.get("ex_time")}
    out = {ln: {k: None for k in EX} for ln in boats}
    if not vals:
        return out
    mean = sum(vals.values()) / len(vals)
    best = min(vals.values())
    srt = sorted(vals.values())
    for ln, v in vals.items():
        lo = srt.index(v) + 1
        hi = len(srt) - srt[::-1].index(v)
        out[ln] = {"ex": v, "ex_rank": (lo + hi) / 2, "ex_diff": v - mean, "ex_gap_best": v - best}
    return out


def ex_from_results(results):
    """学習用：公式の結果（K）の展示タイムから、ex_features と同じ定義の特徴量を作る（pandas の表）。"""
    import pandas as pd
    r = results[["race_id", "lane", "exhibition_time"]].copy()
    r["ex"] = pd.to_numeric(r["exhibition_time"], errors="coerce").where(lambda s: s > 0)
    g = r.groupby("race_id")["ex"]
    r["ex_rank"] = g.rank(method="average")
    r["ex_diff"] = r["ex"] - g.transform("mean")
    r["ex_gap_best"] = r["ex"] - g.transform("min")
    out = r[["race_id", "lane"] + EX].copy()
    out[EX] = out[EX].astype("float32")
    return out


def wave_from_conditions(conds):
    """学習用：公式の結果（K）の気象から WAVE を作る（レース単位の表）。"""
    import pandas as pd
    c = conds[["race_id", "wave_cm", "wind_speed_m"]].copy()
    c["w_wave"] = pd.to_numeric(c["wave_cm"], errors="coerce").astype("float32")
    c["w_speed"] = pd.to_numeric(c["wind_speed_m"], errors="coerce").astype("float32")
    return c[["race_id"] + WAVE]


def wave_features(weather: dict) -> dict:
    """本番用：直前情報のページの気象から WAVE を作る。"""
    return {"w_wave": weather.get("wave_cm"), "w_speed": weather.get("wind_speed_m")}


def course_from_results(results):
    """学習用：K の実際の進入コースから COURSE を作る。"""
    import pandas as pd
    r = results[["race_id", "lane", "course"]].copy()
    r["course"] = pd.to_numeric(r["course"], errors="coerce").astype("float32")
    r["course_shift"] = (r["course"] - r["lane"].astype(int)).astype("float32")
    r["n_moved"] = r.groupby("race_id")["course_shift"].transform(lambda s: float((s.fillna(0) != 0).sum())).astype("float32")
    return r[["race_id", "lane"] + COURSE]


def course_features(start: list[dict]) -> dict[int, dict]:
    """本番用：スタート展示（parse の start）から COURSE を作る。読めない艇は None。"""
    lanes = {s["lane"]: s["course"] for s in start if s.get("lane") and s.get("course")}
    if len(set(lanes.values())) != len(lanes):   # 同じコースに2艇（読み違い）なら使わない
        lanes = {}
    moved = float(sum(1 for ln, c in lanes.items() if c != ln)) if lanes else None
    out = {}
    for ln in range(1, 7):
        c = lanes.get(ln)
        out[ln] = {"course": float(c) if c else None, "course_shift": float(c - ln) if c else None,
                   "n_moved": moved if c else None}
    return out

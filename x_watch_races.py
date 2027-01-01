"""検証中の買い方（事前登録 R31・R32）の、今日の対象レースの一覧（2026-12-29 本人「Aで行く」）。

朝刊メールの先頭に足す、いとうさんだけが読む一覧。読者向けの紙面には入れない。
条件は asahi-ai-data の prereg/r31・prereg/r32 の README と同じ（補正前の朝の予測の3連単の確率を合計1にして使う）：
  R31 ：1位の目の確率 0.15 以上 かつ その目の2着が4〜6号艇
  R32a：女子戦（features の n_women が 6）かつ 1〜4R かつ 1位の目の確率 0.15 以上
  R32b：R31 のうち、1着艇の展示タイムが6艇で一番速いとき（朝には分からないので注意書きだけ）
公開リポジトリのログにはレース名・買い目を出さない（件数だけ）。
"""
from __future__ import annotations

import gzip
import io
import itertools
import json
import os
import urllib.request

PS = ["-".join(map(str, p)) for p in itertools.permutations(range(1, 7), 3)]
VENUE_NAMES = {1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖", 7: "蒲郡", 8: "常滑",
               9: "津", 10: "三国", 11: "びわこ", 12: "住之江", 13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島",
               17: "宮島", 18: "徳山", 19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村"}
P_MIN = 0.15


def _day(date_str: str) -> str:
    """見出し用の日付（例：12/31（木））。過去の日の一覧を今日の分と取り違えないように。"""
    import datetime as _dt
    d = _dt.date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
    return f"{d.month}/{d.day}（{'月火水木金土日'[d.weekday()]}）"


def _get(path: str, opener=None) -> bytes | None:
    token = os.getenv("ASAHI_DATA_TOKEN", "")
    if not token:
        return None
    req = urllib.request.Request(f"https://api.github.com/repos/sinrai74/asahi-ai-data/contents/{path}",
                                 headers={"Authorization": f"Bearer {token}",
                                          "Accept": "application/vnd.github.raw+json", "User-Agent": "asahi-paper"})
    try:
        with (opener or urllib.request.urlopen)(req, timeout=60) as r:
            return r.read()
    except Exception:  # noqa: BLE001
        return None


_PRED_CACHE: dict = {}


def _preds(date_str: str, opener=None) -> bytes | None:
    """その日の朝の予測（asahi-ai-data の predictions）。まだ無ければ、できるまで待つ（2026-12-31：GitHub の遅れで
    朝の予測とメールが同時に動き、メールが2分早かったため一覧が全部空になった）。
    待つのは鍵があるときだけ、60秒ごと、最大 WATCH_WAIT_MIN 分（既定 20 分。ジョブの上限 40 分の内側）。一度読めたら4つの一覧で使い回す。"""
    if date_str in _PRED_CACHE:
        return _PRED_CACHE[date_str]
    path = f"predictions/{date_str[:4]}/{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}.jsonl"
    raw = _get(path, opener)
    if raw is None and os.getenv("ASAHI_DATA_TOKEN") and opener is None:
        import time
        wait_min = float(os.getenv("WATCH_WAIT_MIN", "20"))
        end = time.time() + wait_min * 60
        while raw is None and time.time() < end:
            time.sleep(60)
            raw = _get(path, opener)
        print(f"（朝の予測を待った：{'読めた' if raw else '読めなかった'}）")
    if raw is not None:
        _PRED_CACHE[date_str] = raw
    return raw


def _women(date_str: str, opener=None) -> dict:
    """{race_id: 女子の人数}。features が無い・列が無いときは空。"""
    iso = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
    raw = _get(f"features/{date_str[:4]}/{iso}.csv.gz", opener)
    if not raw:
        return {}
    try:
        import csv
        text = gzip.decompress(raw).decode("utf-8")
        out = {}
        for row in csv.DictReader(io.StringIO(text)):
            if "n_women" not in row:
                return {}
            v = row.get("n_women")
            if v not in (None, ""):
                out[str(row["race_id"]).split(".")[0]] = int(float(v))
        return out
    except Exception:  # noqa: BLE001
        return {}


def _motor_top3(date_str: str, opener=None) -> dict:
    """{race_id: モーターの120日1着率（features の m120_win）が上位3の艇番の集合}。同じ値は内側の艇を上にする。
    値の無い艇は上位に入れない。R34（prereg/r34、Project 111）の集計と同じ決め方。"""
    iso = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
    raw = _get(f"features/{date_str[:4]}/{iso}.csv.gz", opener)
    if not raw:
        return {}
    try:
        import csv
        v: dict = {}
        for row in csv.DictReader(io.StringIO(gzip.decompress(raw).decode("utf-8"))):
            x = row.get("m120_win")
            if x not in (None, "") and x.lower() != "nan":
                v.setdefault(str(row["race_id"]).split(".")[0], []).append((-float(x), int(float(row["lane"]))))
        return {rid: {lane for _, lane in sorted(a)[:3]} for rid, a in v.items()}
    except Exception:  # noqa: BLE001
        return {}


def pick(preds_lines: list[str], women: dict, date_str: str, motor: dict | None = None) -> list[dict]:
    """朝の予測の行から、R31・R32a・R34 の対象を返す（締切順）。"""
    out = []
    for line in preds_lines:
        try:
            x = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        rid = str(x.get("race_id", ""))
        if rid[:8] != date_str:
            continue
        cl = x.get("race_closed_at")
        if cl and str(x.get("prediction_cutoff_at", ""))[:19].replace("T", " ") >= cl:
            continue
        t = [float(v) for v in (x.get("tri") or [])]
        tot = sum(t)
        if len(t) != 120 or tot <= 0:
            continue
        i = max(range(120), key=lambda j: t[j])
        p = t[i] / tot
        if p < P_MIN:
            continue
        combo = PS[i]
        rno = int(rid[10:12])
        r31 = int(combo[2]) >= 4
        r32a = women.get(rid) == 6 and rno <= 4
        r34 = {int(c) for c in combo.split("-")} == (motor or {}).get(rid)
        if not (r31 or r32a or r34):
            continue
        out.append({"rid": rid, "venue": VENUE_NAMES.get(int(rid[8:10]), rid[8:10]), "rno": rno,
                    "deadline": x.get("deadline_time") or "", "combo": combo, "p": p,
                    "rules": [n for n, ok in (("R31", r31), ("R32a", r32a), ("R34", r34)) if ok], "head": int(combo[0])})
    out.sort(key=lambda r: (r["deadline"], r["rid"]))
    return out


def build_watch_block(date_str: str, opener=None) -> str:
    raw = _preds(date_str, opener)
    sep = "━━━━━━━━━━━━━━"
    head = f"{sep}\n📅{_day(date_str)}　🎯 検証中の買い方：対象レース（いとうさん用・紙面には載せない）\n{sep}\n"
    if not raw:
        return head + "朝の予測が読めなかったので、今日は一覧を出せません。\n\n"
    rows = pick(raw.decode("utf-8").splitlines(), _women(date_str, opener), date_str, _motor_top3(date_str, opener))
    if not rows:
        return head + "今日は対象のレースがありません。\n\n"
    lines = []
    for r in rows:
        note = ""
        if "R31" in r["rules"]:
            note = f"（{r['head']}号艇の展示タイムが一番速ければ R32b にも当たる）"
        lines.append(f"{r['deadline']} {r['venue']}{r['rno']}R　{r['combo']}　確率{r['p'] * 100:.0f}%　"
                     f"[{'・'.join(r['rules'])}]{note}")
    return (head + "\n".join(lines) + "\n\n"
            "・どれも3連単1点（1位の目）。まだ確かめ中の買い方で、過去2年の作り直した予測で回収率105%前後。偶然の可能性も残る。\n"
            "・R31：1位の目15%以上で2着が4〜6号艇／R32a：女子戦の1〜4Rで1位の目15%以上／R32b：R31のうち1着艇の展示タイムが一番速い／"
            "R34：1位の目15%以上で、3艇ともモーターの直近120日の1着率がレース内で上位3。\n\n")


# ── 荒れやすいレース 20（2026-12-30 本人「その20レースに1着になりそうな選手を載せて、そこからはこっちで確認する」）──
# 荒れやすさ＝1 − 3連単の上位20通りの確率の合計（補正前の朝の予測）。過去2年で、この上位20レースは
# 3連単30倍以上が69%（全体44%）・万舟24%。ただし買い目を機械的に買うと回収率は77%前後（Project 100）。
UPSET_N = 20


def _names(date_str: str) -> dict:
    """{(場, レース): {艇番: 選手名}}。asahi-ai-data の公式 B から。読めなければ空。"""
    try:
        from x_program_fallback import fetch_b_programs_from_data
        out = {}
        for p in fetch_b_programs_from_data(date_str) or []:
            out[(int(p["race_stadium_number"]), int(p["race_number"]))] = {
                int(b["racer_boat_number"]): str(b.get("racer_name") or "").replace("　", "").replace(" ", "")
                for b in p.get("boats") or []}
        return out
    except Exception:  # noqa: BLE001
        return {}


def pick_upset(preds_lines: list[str], date_str: str, n: int = UPSET_N) -> list[dict]:
    out = []
    for line in preds_lines:
        try:
            x = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        rid = str(x.get("race_id", ""))
        if rid[:8] != date_str:
            continue
        cl = x.get("race_closed_at")
        if cl and str(x.get("prediction_cutoff_at", ""))[:19].replace("T", " ") >= cl:
            continue
        t = [float(v) for v in (x.get("tri") or [])]
        tot = sum(t)
        if len(t) != 120 or tot <= 0:
            continue
        t = [v / tot for v in t]
        pw = [sum(t[i] for i in range(120) if PS[i][0] == str(L)) for L in range(1, 7)]
        p3 = [sum(t[i] for i in range(120) if str(L) in PS[i].split("-")) for L in range(1, 7)]
        out.append({"rid": rid, "vn": int(rid[8:10]), "venue": VENUE_NAMES.get(int(rid[8:10]), rid[8:10]),
                    "rno": int(rid[10:12]), "deadline": x.get("deadline_time") or "",
                    "upset": 1.0 - sum(sorted(t)[-20:]), "pw": pw, "p3": p3})
    out.sort(key=lambda r: -r["upset"])
    top = out[:n]
    top.sort(key=lambda r: (r["deadline"], r["rid"]))
    return top


def _maetsuke(date_str: str, opener=None) -> set:
    """3〜6号艇に前付けの多い選手（features の r365_mae（全出走に対する前付けの割合）が 0.25 以上。深川真二は 0.46）がいるレースの race_id。"""
    iso = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
    raw = _get(f"features/{date_str[:4]}/{iso}.csv.gz", opener)
    out = set()
    if not raw:
        return out
    try:
        import csv
        for row in csv.DictReader(io.StringIO(gzip.decompress(raw).decode("utf-8"))):
            v = row.get("r365_mae")
            if v not in (None, "") and int(float(row.get("lane") or 0)) >= 3 and float(v) >= 0.25:
                out.add(str(row["race_id"]).split(".")[0])
    except Exception:  # noqa: BLE001
        return set()
    return out


def build_upset_block(date_str: str, opener=None, names: dict | None = None) -> str:
    raw = _preds(date_str, opener)
    sep = "━━━━━━━━━━━━━━"
    head = f"{sep}\n📅{_day(date_str)}　🌊 荒れやすいレース {UPSET_N}（1着になりそうな選手つき・いとうさん用）\n{sep}\n"
    if not raw:
        return head + "朝の予測が読めなかったので、今日は一覧を出せません。\n\n"
    rows = pick_upset(raw.decode("utf-8").splitlines(), date_str)
    nm = names if names is not None else _names(date_str)
    mae = _maetsuke(date_str, opener)
    lines = []
    for r in rows:
        order = sorted(range(6), key=lambda i: -r["pw"][i])[:3]
        who = "\n　".join(f"{i + 1}号艇{nm.get((r['vn'], r['rno']), {}).get(i + 1, '')}　1着{r['pw'][i] * 100:.0f}%・3着以内{r['p3'][i] * 100:.0f}%"
                          for i in order)
        warn = "　⚠前付けの選手あり" if r["rid"] in mae else ""
        x = order[0] + 1
        if x == 3:
            warn += "　★1着予想が3号艇（配当が付きやすい）"
        elif x >= 4:
            warn += "　△1着予想が外（モデルは強めに見がち）"
        lines.append(f"{r['deadline']} {r['venue']}{r['rno']}R（荒れ{r['upset'] * 100:.0f}%）{warn}\n　{who}")
    return (head + "\n".join(lines) + "\n\n"
            "・荒れ＝3連単の上位20通り以外で決まる見込み。過去2年、この20レースは30倍以上が約7割・万舟が約4分の1。\n"
            "・⚠前付け＝3〜6号艇に前付けの多い選手がいる（進入が変わり、予想が外れやすい）。\n"
            "・1着の見込みが高い順に3艇（1着の確率と、3着以内に入る確率）。モデルの上位の目を機械的に買うと回収率は77%前後なので、展示や気配を見て選ぶ前提。\n"
            "【判断のめやす（過去2年の作り直した予測から、Project 101）】\n"
            "・出やすいのは30〜200倍の中穴（30倍以上が約7割）。300倍以上の大穴は増えない。\n"
            "・★1着予想が3号艇のレースは、どの買い方でも配当が付きやすかった（回収率85〜90%。ほかのレースは77〜80%。100%は超えない）。\n"
            "・△1着予想が4〜6号艇のときは、モデルが2ポイントほど強く見すぎ。その艇が3着以内に来ない目は配当が付きやすい。\n"
            "・1着予想の艇の展示タイムが1位なら良く、4位以下なら悪い。\n"
            "・荒れた水面（直前情報の風速5m以上か波高5cm以上。全レースの約2割）では外の艇がモデルの見込みより6〜9%多く勝つ。1号艇の頭は割に合わない。\n"
            "・締切直前に中穴が売れてオッズが下がりやすい（荒れやすいレースは100〜300倍でも約5%下がる）。3分前より少し下がる前提で。\n\n")


TWO_MIN = 0.40
TWO_EV = 1.1


def pick_two(preds_lines: list[str], date_str: str, th: float = TWO_MIN) -> list[dict]:
    """1-2=3 型の2点（頭X、2・3着がYとZの順不同）で、2点の確率の合計が th 以上のレース。
    確率は補正前の朝の予測の3連単を合計1にしたもの（98・Project 102 の計算と同じ）。"""
    idx = {p: i for i, p in enumerate(PS)}
    out = []
    for line in preds_lines:
        try:
            x = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        rid = str(x.get("race_id", ""))
        if rid[:8] != date_str:
            continue
        cl = x.get("race_closed_at")
        if cl and str(x.get("prediction_cutoff_at", ""))[:19].replace("T", " ") >= cl:
            continue
        t = [float(v) for v in (x.get("tri") or [])]
        tot = sum(t)
        if len(t) != 120 or tot <= 0:
            continue
        t = [v / tot for v in t]
        best = None
        for a in range(1, 7):
            for b, c in itertools.combinations([v for v in range(1, 7) if v != a], 2):
                k1, k2 = f"{a}-{b}-{c}", f"{a}-{c}-{b}"
                sp = t[idx[k1]] + t[idx[k2]]
                if best is None or sp > best[0]:
                    best = (sp, a, b, c, t[idx[k1]], t[idx[k2]])
        if best and best[0] >= th:
            sp, a, b, c, p1, p2 = best
            out.append({"rid": rid, "venue": VENUE_NAMES.get(int(rid[8:10]), rid[8:10]), "rno": int(rid[10:12]),
                        "deadline": x.get("deadline_time") or "", "p": sp, "a": a, "b": b, "c": c, "p1": p1, "p2": p2})
    out.sort(key=lambda r: (r["deadline"], r["rid"]))
    return out


def build_two_block(date_str: str, opener=None) -> str:
    raw = _preds(date_str, opener)
    sep = "━━━━━━━━━━━━━━"
    head = f"{sep}\n📅{_day(date_str)}　🎯 2点で当てにいくレース（確率の合計{TWO_MIN * 100:.0f}%以上・いとうさん用）\n{sep}\n"
    if not raw:
        return head + "朝の予測が読めなかったので、今日は一覧を出せません。\n\n"
    rows = pick_two(raw.decode("utf-8").splitlines(), date_str)
    if not rows:
        body = "今日は該当レースなし（ふだんは1日0〜2本）。\n"
    else:
        body = "\n".join(
            f"{r['deadline']} {r['venue']}{r['rno']}R　{r['a']}-{r['b']}={r['c']}（{r['a']}-{r['b']}-{r['c']} {r['p1'] * 100:.0f}%・"
            f"{r['a']}-{r['c']}-{r['b']} {r['p2'] * 100:.0f}%、合計{r['p'] * 100:.0f}%）　"
            f"2点とも{2 * TWO_EV / r['p']:.1f}倍以上なら買い"
            for r in rows) + "\n"
    return (head + body + "\n"
            "・過去2年：合計40%以上は1日0.8本・的中率48%・回収率97%（2025 101.6／2026 92.0）。展示や水面で絞っても100%は安定して超えない。\n"
            f"・買うのは締切前のオッズがモデルより高いときだけ：（確率×オッズ）の2点の平均が{TWO_EV}以上。"
            "2点のオッズが違うときは、各点の 確率×オッズ を足して2で割る。\n"
            "・このオッズの条件はまだ確かめていない（レース前のオッズは12/4からしかない）。買ったレースとオッズを記録して、数か月後に確かめる。\n\n")


ONE_MIN = 0.15
ONE_EV = 1.1


def pick_one(preds_lines: list[str], date_str: str, th: float = ONE_MIN) -> list[dict]:
    """R33 の朝の側：3連単の1位の目の確率（補正前の朝の予測、合計1）が th 以上のレース。買うかは締切前のオッズで決める。"""
    out = []
    for line in preds_lines:
        try:
            x = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        rid = str(x.get("race_id", ""))
        if rid[:8] != date_str:
            continue
        cl = x.get("race_closed_at")
        if cl and str(x.get("prediction_cutoff_at", ""))[:19].replace("T", " ") >= cl:
            continue
        t = [float(v) for v in (x.get("tri") or [])]
        tot = sum(t)
        if len(t) != 120 or tot <= 0:
            continue
        t = [v / tot for v in t]
        top = sorted(range(120), key=lambda j: -t[j])[:3]
        for k, i in enumerate(top):
            if t[i] >= th:
                out.append({"rid": rid, "venue": VENUE_NAMES.get(int(rid[8:10]), rid[8:10]), "rno": int(rid[10:12]),
                            "deadline": x.get("deadline_time") or "", "combo": PS[i], "p": t[i], "rank": k + 1})
    out.sort(key=lambda r: (r["deadline"], r["rid"], r["rank"]))
    return out


def build_one_block(date_str: str, opener=None) -> str:
    raw = _preds(date_str, opener)
    sep = "━━━━━━━━━━━━━━"
    head = f"{sep}\n📅{_day(date_str)}　🎯 1点で狙うレース（R33・オッズが下限以上のときだけ・いとうさん用）\n{sep}\n"
    if not raw:
        return head + "朝の予測が読めなかったので、今日は一覧を出せません。\n\n"
    rows = pick_one(raw.decode("utf-8").splitlines(), date_str)
    if not rows:
        body = "今日は該当レースなし。\n"
    else:
        body = "\n".join(f"{r['deadline']} {r['venue']}{r['rno']}R　{r['combo']}（確率{r['p'] * 100:.0f}%）　"
                         f"{ONE_EV / r['p']:.1f}倍以上なら買い" + ("" if r["rank"] == 1 else f"　［{r['rank']}番手・参考］")
                         for r in rows) + "\n"
    return (head + body + "\n"
            f"・買うのは締切前の3連単のオッズが下限（{ONE_EV}÷確率）以上のときだけ。下限より低ければ見送り。\n"
            "・［2番手・参考］［3番手・参考］は、2〜3番手の目でも確率15%以上のもの（R33の判定には入れない。11/23〜12/29 で同じ条件は1日約1点増え、上位3番手まで合わせて 136%）。\n・登録のときの数字（11/23〜12/30）：条件に合ったのは1日3〜4本、的中率約23%、回収率133%（上位3本除く113%）。"
            "まだ確かめ中（R33、1/1〜3/31、4/2に判定）。偶然の可能性も大きいので少額で。\n\n")

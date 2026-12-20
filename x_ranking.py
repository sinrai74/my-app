#!/usr/bin/env python3
"""
x_ranking.py  ── 競艇 X 自動投稿用ランキング生成

Usage:
    python x_ranking.py --generate             # 今日のランキング生成
    python x_ranking.py --generate --date 20260627
    python x_ranking.py --update-history       # 前日のモーター履歴を蓄積
    python x_ranking.py --update-history --date 20260626
    python x_ranking.py --generate --output today_tweets.txt
    python x_ranking.py --generate --split     # 4ファイルに分けて出力

notify_arashi.py の fetch_programs / fetch_previews / _extract_boats_from_program /
VENUE_NAMES / _safe_get / RESULTS_URL を再利用する。
【朝刊AI】previews由来（展示・気象）データはスコア計算に使用せず、
x_asahi_scoring.py の共通エンジンで朝データのみから評価する。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import math
import statistics
import sys
from datetime import datetime, timedelta, timezone
from typing import Optional

# ── notify_arashi.py から必要な関数・定数を再利用 ─────────────────────────
from notify_arashi import (
    VENUE_NAMES,
    RESULTS_URL,
    _safe_get,
    fetch_programs,
    fetch_previews,
    _extract_boats_from_program,
    _extract_preview_raw,
    _PREVIEW_RAW_CACHE,
    BoatInfo,
    WeatherInfo,
    # 【一時措置】is_local_racer は notify_arashi.py 側のVer4全面刷新
    # (③地元選手機能を含まない形で書き換えられた) により失われたため、
    # importから外す。③機能を再実装する際に戻すこと。
)

# 【朝刊AI】共通スコアリングエンジン（previews由来データ不使用）
from x_asahi_scoring import (
    calc_danger_score_v2,
    calculate_upset_score_v2,
    load_asahi_config,
    get_model_version as _asahi_model_version,
    calc_rank_index_v2,
    select_featured_boats,
)

# ════════════════════════════════════════════════════════════
# 定数・設定
# ════════════════════════════════════════════════════════════

JST = timezone(timedelta(hours=9))
log = logging.getLogger("x_ranking")

MOTOR_HISTORY = "motor_history.csv"
RANKING_CACHE = "ranking_cache.json"

MOTOR_HISTORY_FIELDS = [
    "date", "venue_num", "venue", "motor_no", "racer_no",
    "racer_name", "lane", "place", "ex_time", "start_timing", "race_number",
]

DIVIDER = "=" * 50


# ════════════════════════════════════════════════════════════
# ユーティリティ
# ════════════════════════════════════════════════════════════

def _today_jst() -> str:
    return datetime.now(JST).strftime("%Y%m%d")


def _yesterday_jst() -> str:
    return (datetime.now(JST) - timedelta(days=1)).strftime("%Y%m%d")


def _boat_motor_no(boat_raw: dict) -> Optional[int]:
    """
    出走表の boat 辞書からモーター番号を取得する。
    【バグ修正】実際のBoatraceOpenAPIのフィールド名は
    "racer_assigned_motor_number" だが、旧実装は "motor_number" /
    "racer_motor_number" しか見ておらず、常に None を返していた
    （motor_seen が常に空になり、激走・覚醒モーター判定に使う
    「今日出走するモーター一覧」が機能していなかった）。
    正しいフィールド名を優先しつつ、旧フィールド名も後方互換で残す。
    """
    val = (
        boat_raw.get("racer_assigned_motor_number")
        or boat_raw.get("motor_number")
        or boat_raw.get("racer_motor_number")
    )
    try:
        return int(val) if val is not None else None
    except (ValueError, TypeError):
        return None


def _boat_racer_no(boat_raw: dict) -> str:
    return str(
        boat_raw.get("racer_number")
        or boat_raw.get("racer_registration_number")
        or ""
    )


def _is_valid_ex(val) -> bool:
    try:
        return float(val) > 0
    except (ValueError, TypeError):
        return False


# ════════════════════════════════════════════════════════════
# モーター履歴管理
# ════════════════════════════════════════════════════════════

def load_motor_history() -> dict[tuple[int, int], list[dict]]:
    """motor_history.csv を読み込んで {(venue_num, motor_no): [rows]} を返す"""
    history: dict[tuple[int, int], list[dict]] = {}
    if not os.path.exists(MOTOR_HISTORY):
        log.info("[履歴] %s が見つかりません（初回起動）", MOTOR_HISTORY)
        return history
    with open(MOTOR_HISTORY, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                key = (int(row["venue_num"]), int(row["motor_no"]))
            except (KeyError, ValueError):
                continue
            history.setdefault(key, []).append(row)
    log.info("[履歴] 読み込み: %d モーター", len(history))
    return history


MOTOR_SWAPS = "motor_swaps.json"
SWAP_MIN_GAP_DAYS = 60   # 入れ替えは年1回。60日以内の再検出は同じ入れ替えとみなす


def load_motor_swaps() -> dict[str, str]:
    """{場コード2桁: 最新の入れ替え日 YYYYMMDD}。無ければ空。"""
    try:
        with open(MOTOR_SWAPS, encoding="utf-8") as f:
            return dict(json.load(f).get("swaps", {}))
    except (OSError, ValueError):
        return {}


def detect_motor_swaps(motor_seen: dict, race_date: str, swaps: dict[str, str]) -> list[str]:
    """今日の出走表で、ある場のモーターの半分以上（6基以上を見たとき）が2連率0%なら、今日を入れ替え日にする。
    変わった場のコードを返す（swaps はその場で書き換える）。"""
    by_vn: dict[int, list] = {}
    for (vn, _mno), info in motor_seen.items():
        if info.get("motor_2rate") is not None:
            by_vn.setdefault(vn, []).append(info["motor_2rate"])
    changed = []
    today = datetime.strptime(race_date, "%Y%m%d")
    for vn, rates in by_vn.items():
        if len(rates) < 6 or sum(1 for r in rates if r == 0) / len(rates) < 0.5:
            continue
        key = f"{vn:02d}"
        prev = swaps.get(key)
        if prev and (today - datetime.strptime(prev, "%Y%m%d")).days < SWAP_MIN_GAP_DAYS:
            continue
        swaps[key] = race_date
        changed.append(key)
    return changed


def save_motor_swaps(swaps: dict[str, str]) -> None:
    data = {"_note": "各場の最新のモーター入れ替え日（番組表でモーターの半分以上が2連率0%になった日）。"
                     "激走・覚醒モーターはこの日より前の記録を数えない（2026-12-19、Project 85）",
            "swaps": dict(sorted(swaps.items()))}
    with open(MOTOR_SWAPS, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def history_after_swaps(history: dict, swaps: dict[str, str]) -> dict:
    """入れ替え日より前の記録を除いた履歴（同じ番号でも別のモーターの成績を混ぜない）。"""
    out = {}
    for (vn, mno), rows in history.items():
        since = swaps.get(f"{int(vn):02d}")
        out[(vn, mno)] = [r for r in rows if not since or str(r.get("date", "")) >= since] if since else rows
    return out


def update_motor_history(race_date: str) -> int:
    """
    指定日の結果データからモーター履歴を motor_history.csv に追記する。
    追記件数を返す。
    """
    # 結果：公式 K を主にし、無ければ OpenAPI（2026-12-15 販売の準備）
    def _openapi_results():
        d = _safe_get(f"{RESULTS_URL}/{race_date[:4]}/{race_date}.json")
        if not d and race_date == _today_jst():
            d = _safe_get(f"{RESULTS_URL}/today.json")
        return d
    from x_kresults import results_official_first
    data = results_official_first(race_date, _openapi_results)
    from_k = bool(data and data.get("results") and data["results"][0].get("_source") == "official_k")
    if not data:
        log.warning("[履歴] 結果取得失敗: %s", race_date)
        return 0

    # 出走表からモーター番号・選手番号を引く（日付の違う出走表は捨て、無ければ公式 B。2026-12-03）
    from x_program_fallback import programs_official_first
    programs = programs_official_first(race_date, lambda: fetch_programs(race_date))
    prog_map: dict[tuple[int, int], dict[int, dict]] = {}
    for p in programs:
        vn  = p.get("race_stadium_number")
        rno = p.get("race_number")
        if vn is None or rno is None:
            continue
        boat_dict: dict[int, dict] = {}
        for b in p.get("boats", []):
            if not isinstance(b, dict):
                continue
            bn = b.get("racer_boat_number")
            if bn is not None:
                boat_dict[int(bn)] = b
        prog_map[(int(vn), int(rno))] = boat_dict

    # 直前情報から展示タイムを引く（K から作った日は K の展示タイムを使い、OpenAPI の直前情報は読まない）
    previews = [] if from_k else fetch_previews(race_date)
    prev_ex: dict[tuple[int, int], dict[int, Optional[float]]] = {}
    for pv in previews:
        vn  = pv.get("race_stadium_number")
        rno = pv.get("race_number")
        if vn is None or rno is None:
            continue
        ex_map: dict[int, Optional[float]] = {}
        boats_raw = pv.get("boats", {})
        pb_list = list(boats_raw.values()) if isinstance(boats_raw, dict) else boats_raw
        for pb in pb_list:
            if not isinstance(pb, dict):
                continue
            bn = pb.get("racer_boat_number")
            et = pb.get("racer_exhibition_time")
            if bn is not None:
                try:
                    ex_map[int(bn)] = float(et) if et and float(et) > 0 else None
                except (ValueError, TypeError):
                    ex_map[int(bn)] = None
        prev_ex[(int(vn), int(rno))] = ex_map

    # 結果データを走査してレコード構築
    rows: list[dict] = []
    for r in data.get("results", []):
        vn  = r.get("race_stadium_number")
        rno = r.get("race_number")
        if vn is None or rno is None:
            continue
        vn, rno = int(vn), int(rno)
        venue = VENUE_NAMES.get(vn, f"場{vn}")
        prog_boats = prog_map.get((vn, rno), {})
        ex_map     = prev_ex.get((vn, rno), {})
        if from_k:
            ex_map = {int(b["racer_boat_number"]): (b.get("racer_exhibition_time") or None)
                      for b in r.get("boats", []) if isinstance(b, dict) and b.get("racer_boat_number") is not None}

        for b in r.get("boats", []):
            if not isinstance(b, dict):
                continue
            boat_no = b.get("racer_boat_number")
            place   = b.get("racer_place_number")   # v2.8 修正済みフィールド名
            lane    = b.get("racer_course_number", boat_no)
            st      = b.get("racer_start_timing")

            if boat_no is None or place is None:
                continue
            boat_no = int(boat_no)

            prog_b     = prog_boats.get(boat_no, {})
            motor_no   = _boat_motor_no(prog_b)
            if motor_no is None and b.get("racer_assigned_motor_number") is not None:
                motor_no = int(b["racer_assigned_motor_number"])   # K にあるモーター番号
            racer_name = b.get("racer_name") or prog_b.get("racer_name", "")
            racer_no   = _boat_racer_no(b) or _boat_racer_no(prog_b)
            ex_time    = ex_map.get(boat_no)

            if motor_no is None:
                continue  # モーター番号不明はスキップ

            rows.append({
                "date":         race_date,
                "venue_num":    vn,
                "venue":        venue,
                "motor_no":     motor_no,
                "racer_no":     racer_no,
                "racer_name":   racer_name,
                "lane":         int(lane) if lane is not None else "",
                "place":        int(place),
                "ex_time":      ex_time if ex_time is not None else "",
                "start_timing": float(st) if st is not None else "",
                "race_number":  rno,
            })

    if not rows:
        log.info("[履歴] 追記レコードなし: %s", race_date)
        return 0
    return _replace_history_day(race_date, rows)


def _history_key(r: dict) -> tuple:
    return tuple(str(r.get(k, "")) for k in ("date", "venue_num", "race_number", "motor_no", "racer_no", "lane", "place"))


def _replace_history_day(race_date: str, rows: list[dict]) -> int:
    """その日の行を入れ替える（何度動かしても同じ結果。2026-12-03：同じ日の分を二重に書いていた）。
    手元の行の方が多いとき（結果の API が途中までしか返さない）は入れ替えない。同じ行の重複も取り除く。"""
    old_rows: list[dict] = []
    if os.path.exists(MOTOR_HISTORY):
        with open(MOTOR_HISTORY, "r", encoding="utf-8") as f:
            old_rows = list(csv.DictReader(f))
    have = [r for r in old_rows if r.get("date") == race_date]
    seen: set = set()
    new_day = []
    for r in rows:
        k = _history_key(r)
        if k not in seen:
            seen.add(k)
            new_day.append(r)
    have_n = len({_history_key(r) for r in have})
    if have_n >= len(new_day):
        log.info("[履歴] %s：手元 %d 行 ≥ 今回 %d 行 → 入れ替えない", race_date, have_n, len(new_day))
        return 0
    keep = [r for r in old_rows if r.get("date") != race_date] + new_day
    keep.sort(key=lambda r: (str(r.get("date", "")), int(r.get("venue_num") or 0), int(r.get("race_number") or 0)))
    tmp = MOTOR_HISTORY + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MOTOR_HISTORY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(keep)
    os.replace(tmp, MOTOR_HISTORY)
    log.info("[履歴] %s：%d 行 → %d 行に入れ替え", race_date, have_n, len(new_day))
    return len(new_day) - have_n


# ════════════════════════════════════════════════════════════
# ① 危険な1号艇ランキング
# ════════════════════════════════════════════════════════════

def _calc_danger_breakdown(
    boat1: Optional[BoatInfo],
    all_boats: list[BoatInfo],
    weather: Optional[WeatherInfo] = None,
) -> dict:
    """
    危険度スコアの内訳を辞書で返す（【朝刊AI】共通スコアリングエンジン使用）。
    x_asahi_scoring.calc_danger_score_v2 に委譲し、朝データのみで算出する。
    weather 引数は互換性のため残すが使用しない（previews由来のため）。
    note レポートのスコア内訳表示・AIコメント生成に使用。

    【バグ修正】calc_danger_score_v2 が Ver4 に更新され、breakdownの
    キー構成・値の形が旧実装から変わっていた
    （旧: {"win_rate_low": 数値, ...} 固定6キー
     新: {"win_rate": {"weighted":.., "kind":"relative", ...},
          "win_rate_low": {"weighted":.., "kind":"solo"}, ...} 可変キー）。
    旧実装は cfg["danger_score"]["weights"] という、Ver4では存在しない
    キーを直接参照しておりKeyErrorになっていた。Ver4のrelative_weights/
    solo_weights を使い、キー名を固定せず動的に処理するよう修正する。

    戻り値: {"総合": {kind別のキー名}: (raw_100, weighted), ..., "total": int}
    キー構成はレースごとに variable（該当した項目のみ含まれる）。
    """
    if not boat1:
        return {"total": 0}

    total, raw_breakdown = calc_danger_score_v2(boat1, all_boats)

    cfg = load_asahi_config()
    ds_cfg = cfg.get("danger_score", {})
    RW = ds_cfg.get("relative_weights", {})
    SW = ds_cfg.get("solo_weights", {})

    result: dict = {"total": round(total)}
    for key, info in raw_breakdown.items():
        if not isinstance(info, dict):
            continue
        weighted = info.get("weighted", 0.0)
        if info.get("kind") == "relative":
            max_w = RW.get(key, {}).get("max_weight", 1) or 1
        else:
            max_w = SW.get(key, {}).get("weight", 1) or 1
        raw_100 = round(weighted / max_w * 100) if max_w else 0
        result[key] = (raw_100, weighted)
    return result


def calc_danger_score(
    boat1: Optional[BoatInfo],
    all_boats: list[BoatInfo],
    weather: Optional[WeatherInfo] = None,
) -> int:
    """1号艇の危険度スコアを 0〜100 で返す（【朝刊AI】共通エンジン使用）"""
    return _calc_danger_breakdown(boat1, all_boats, weather)["total"]


def _score_to_rank(score: int) -> str:
    """スコアをS/A/Bランクに変換"""
    if score >= 80: return "🔴 S 危険"
    if score >= 65: return "🟠 A 注意"
    return "🟡 B やや危険"


def _score_to_rank_short(score: int) -> str:
    """画像・テキスト用の短いランク表示"""
    if score >= 80: return "🔴S"
    if score >= 65: return "🟠A"
    return "🟡B"


def _danger_reason(boat1: Optional[BoatInfo], all_boats: list[BoatInfo]) -> str:
    """危険理由を比較対象付き数字で返す（A. 改善）"""
    if not boat1:
        return "不明"
    reasons: list[str] = []
    n = len(all_boats)

    # ── ST: 6艇中何位か（【朝刊AI】平均ST実績・コース別ST実績のみ使用）───
    avg_st = boat1.avg_st or 0.0
    course_st_1c = (
        boat1.course_st[0]
        if boat1.course_st and boat1.course_nyuko and boat1.course_nyuko[0] > 0
        else None
    )
    st_vals = [b.avg_st for b in all_boats if b.avg_st and b.avg_st > 0]
    if st_vals and avg_st > 0:
        # STは大きい方が遅い → 大きい順でランク付け
        # 遅さランク: 自分より速い(小さい)艇が多いほど遅い順位が下がる
        st_worst_rank = sum(1 for s in st_vals if s < avg_st) + 1  # 1=最も遅い
        if avg_st >= 0.20:
            reasons.append(f"平均ST{avg_st:.2f}（{n}艇中{st_worst_rank}位・大幅遅れ）")
        elif avg_st >= 0.18:
            st_str = f"平均ST{avg_st:.2f}（{n}艇中{st_worst_rank}位）"
            if course_st_1c and course_st_1c >= 0.18:
                st_str += f" コース実績{course_st_1c:.2f}"
            reasons.append(st_str)
        elif course_st_1c and course_st_1c >= 0.19:
            reasons.append(f"1コースST実績{course_st_1c:.2f}（遅れリスク）")

    # ── 等級 ─────────────────────────────────────────
    if boat1.racer_class in ("B1", "B2"):
        reasons.append(boat1.racer_class)

    # ── モーター2連率: 平均との比較 ──────────────────
    motor_vals = [b.motor for b in all_boats if b.motor and b.motor > 0]
    if boat1.motor and motor_vals:
        avg_motor = sum(motor_vals) / len(motor_vals)
        diff = boat1.motor - avg_motor
        if boat1.motor <= 30:
            reasons.append(f"モーター{boat1.motor:.0f}%（平均比{diff:+.0f}%）")

    # ── 勝率: 6艇平均との比較 ────────────────────────
    wr_vals = [b.win_rate for b in all_boats if b.win_rate and b.win_rate > 0]
    if boat1.win_rate and wr_vals and boat1.win_rate < 4.5:
        avg_wr = sum(wr_vals) / len(wr_vals)
        diff = boat1.win_rate - avg_wr
        reasons.append(f"勝率{boat1.win_rate:.1f}（平均比{diff:+.1f}）")

    # ── 相手にA1が多い ────────────────────────────────
    others = [b for b in all_boats if b.lane != 1]
    a1_count = sum(1 for b in others if b.racer_class == "A1")
    if a1_count >= 2:
        best_wr = max((b.win_rate or 0) for b in others if b.racer_class == "A1")
        reasons.append(f"A1×{a1_count}人（最高勝率{best_wr:.1f}）")

    return " / ".join(reasons) if reasons else "総合判定"


# ══════════════════════════════════════════════════════
# B. AI評価軸★を算出する関数
# ══════════════════════════════════════════════════════

STAR_WORDS = {"ST": "スタート遅め", "機力": "モーター弱め", "近況": "近況不調", "相手": "相手が強い"}


def star_worries(stars: dict) -> list[str]:
    """★の評価（★が多い＝1号艇に不利）から、はっきり不利な項目（★4つ以上）だけを言葉で返す（2026-12-11、本人の判断：
    ★は「多いほど良い」と読まれて分かりにくいため、画像・投稿は言葉にする）。"""
    out = []
    for k, w in STAR_WORDS.items():
        if str(stars.get(k, "")).count("★") >= 4:
            out.append(w)
    return out


def _calc_stars(boat1: Optional[BoatInfo], all_boats: list[BoatInfo]) -> dict[str, str]:
    """
    B. AI評価軸を★1〜5で返す
    {
      "ST":   "★★★★☆",
      "機力":  "★★☆☆☆",
      "近況":  "★★★☆☆",
      "相手":  "★★★★★",
    }
    ★が多い = 1号艇が危ない（飛びやすい）
    """
    def stars(n: int) -> str:
        n = max(0, min(5, n))
        return "★" * n + "☆" * (5 - n)

    if not boat1:
        return {"ST": stars(3), "機力": stars(3), "近況": stars(3), "相手": stars(3)}

    # ST危険度 (遅いほど★多、【朝刊AI】平均ST実績・コース別ST実績を使用)
    avg_st = boat1.avg_st or 0.17
    course_st_1c = (
        boat1.course_st[0]
        if boat1.course_st and boat1.course_nyuko and boat1.course_nyuko[0] > 0
        else avg_st
    )
    st_score = (
        5 if avg_st >= 0.20 else
        4 if avg_st >= 0.18 else
        3 if avg_st >= 0.17 else
        2 if avg_st >= 0.16 else 1
    )
    if course_st_1c >= 0.20: st_score = min(5, st_score + 1)

    # 機力（モーター2連率が低いほど★多）
    m2 = boat1.motor or 32.0
    motor_score = (
        5 if m2 <= 20 else
        4 if m2 <= 25 else
        3 if m2 <= 30 else
        2 if m2 <= 35 else 1
    )

    # 近況（勝率・等級が低いほど★多）
    wr = boat1.win_rate or 5.0
    cls = boat1.racer_class or "A2"
    grade_penalty = {"A1": 0, "A2": 1, "B1": 2, "B2": 3}.get(cls, 1)
    recent_score = (
        5 if wr < 4.0 else
        4 if wr < 4.5 else
        3 if wr < 5.0 else
        2 if wr < 5.5 else 1
    )
    recent_score = min(5, recent_score + grade_penalty)

    # 相手強度（強い相手が多いほど★多）
    others = [b for b in all_boats if b.lane != 1]
    a1_count = sum(1 for b in others if b.racer_class == "A1")
    best_rival_wr = max((b.win_rate or 0) for b in others) if others else 0
    rival_score = (
        5 if a1_count >= 3 else
        4 if a1_count >= 2 else
        3 if best_rival_wr > wr + 1.5 else
        2 if best_rival_wr > wr + 0.5 else 1
    )

    return {
        "ST":  stars(st_score),
        "機力": stars(motor_score),
        "近況": stars(recent_score),
        "相手": stars(rival_score),
    }


# ════════════════════════════════════════════════════════════
# ② 激走モーターランキング
# ════════════════════════════════════════════════════════════

def _place_score(place: int) -> int:
    return {1: 100, 2: 70, 3: 40, 4: 15, 5: 5, 6: 0}.get(int(place), 0)


def calc_hot_motor(
    venue_num: int,
    motor_no: int,
    motor_2rate: Optional[float],
    history: dict[tuple[int, int], list[dict]],
) -> Optional[int]:
    """
    激走モーター指数を 0〜100 で返す。データ不足（<10走）は None。

    【朝刊AI: データ区分の明記】
    ここで使う `history`（motor_history.csv）は、過去に開催済みの
    レースで既に確定した実績データ（着順・展示タイム等）である。
    未来情報を一切含まないため、当日朝の時点でも安定して参照でき、
    特徴量として使用してよい（過去実績データ）。

    一方、当日これから行われるレースの previews API 由来データ
    （当日の展示タイム・展示ST・展示順位・風速・風向・波高など、
    リアルタイムデータ）は、本関数はもちろん朝刊AI全体で一切使用しない。
    過去実績データと当日リアルタイムデータを混在させないこと。
    """
    rows = history.get((venue_num, motor_no), [])
    if len(rows) < 10:
        return None

    recent10 = rows[-10:]
    recent20 = rows[-20:] if len(rows) >= 20 else rows

    # 直近10走・20走の着順スコア平均
    r10 = sum(_place_score(r["place"]) for r in recent10) / len(recent10)
    r20 = sum(_place_score(r["place"]) for r in recent20) / len(recent20)

    # 【過去実績データ】展示タイム偏差（直近10走 vs 全履歴平均、いずれも確定済みの過去実績）
    ex10  = [float(r["ex_time"]) for r in recent10 if _is_valid_ex(r.get("ex_time"))]
    ex_all = [float(r["ex_time"]) for r in rows    if _is_valid_ex(r.get("ex_time"))]
    if ex10 and ex_all:
        avg_all    = sum(ex_all) / len(ex_all)
        avg_recent = sum(ex10)   / len(ex10)
        ex_dev = min(100, max(0, (avg_all - avg_recent) * 500 + 50))
    else:
        ex_dev = 50

    # 公式2連率との乖離
    r10_2rate = sum(1 for r in recent10 if int(r["place"]) <= 2) / len(recent10) * 100
    official  = motor_2rate or 32.0
    gap = min(100, max(0, (r10_2rate - official) * 2 + 50))

    total = r10 * 0.35 + r20 * 0.20 + ex_dev * 0.25 + gap * 0.20
    return round(min(100, max(0, total)))


# ════════════════════════════════════════════════════════════
# ③ 万舟警報ランキング
# ════════════════════════════════════════════════════════════

def calc_upset_index(
    boats: list[BoatInfo],
    weather: Optional[WeatherInfo] = None,
) -> int:
    """
    万舟警報指数を 0〜100 で返す（【朝刊AI】展示差・気象リスクを除外）。
    weather 引数は互換性のため残すが使用しない（previews由来のため）。
    展示差・気象リスク分(30%)を除外した分、朝データのみの4項目に
    比例配分して重みを再正規化する（元合計75% → 100%へ ×1.333）。
    """
    if len(boats) < 4:
        return 0

    boat1 = next((b for b in boats if b.lane == 1), None)
    if not boat1:
        return 0

    # イン信頼度逆転
    wr1 = boat1.win_rate or 5.0
    in_score = min(100, max(0, 100 - wr1 * 10))
    if boat1.racer_class in ("B1", "B2"):
        in_score = min(100, in_score + 20)

    # 実力接近度（6艇の勝率σ）
    win_rates = [b.win_rate or 4.5 for b in boats]
    sigma = statistics.stdev(win_rates) if len(win_rates) > 1 else 1.0
    if   sigma < 0.5: close_score = 100
    elif sigma < 0.8: close_score = 70
    elif sigma < 1.0: close_score = 40
    else:             close_score = 10

    # STばらつき（【朝刊AI】平均ST実績のみ使用）
    sts = [b.avg_st or 0.17 for b in boats]
    st_sigma = statistics.stdev(sts) if len(sts) > 1 else 0.02
    if   st_sigma >= 0.04: st_var = 100
    elif st_sigma >= 0.03: st_var = 60
    else:                  st_var = 20

    # モーター格差（BoatInfo.motor = 2連率）
    motors    = [b.motor or 32.0 for b in boats]
    motor_gap = max(motors) - min(motors)
    if   motor_gap >= 20: mg_score = 100
    elif motor_gap >= 15: mg_score = 70
    elif motor_gap >= 10: mg_score = 40
    else:                 mg_score = 10

    # 【朝刊AI】展示差・気象リスクは previews 由来のため使用しない。
    # 元の重み(展示15%+気象10%=25%)を残り4項目へ比例配分して100%に正規化。
    total = (
        in_score    * 0.333 +
        close_score * 0.267 +
        st_var      * 0.200 +
        mg_score    * 0.200
    )
    return round(min(100, max(0, total)))



# ════════════════════════════════════════════════════════════
# ③ 万舟警報: キー選手ピックアップ
# ════════════════════════════════════════════════════════════

def _upset_reasons(boats: list, boat1) -> list[str]:
    """
    ③ 万舟警報: 「荒れる理由」を最大3つ返す。
    画像・テキスト両方で使う。
    例: ["🔥 5号艇が展示1位(6.68)", "🔥 1号艇より高勝率が2人", "🔥 モーター41%の強機あり"]
    """
    others = [b for b in boats if b.lane != 1]
    if not others:
        return ["データなし"]

    reasons: list[str] = []

    # 【朝刊AI】コース別ST実績: 1号艇以外で最も速い艇（展示タイムの代替）
    course_st_valid = [
        b for b in boats
        if b.course_nyuko and b.course_nyuko[0] > 0 and b.course_st[0] > 0
    ]
    if course_st_valid:
        all_sorted = sorted(course_st_valid, key=lambda b: b.course_st[0])
        fastest = all_sorted[0]
        if fastest.lane != 1:
            reasons.append(f"🔥 {fastest.lane}号艇が1コースST実績{fastest.course_st[0]:.2f}で最速")
        elif len(all_sorted) > 1 and all_sorted[1].lane != 1:
            second = all_sorted[1]
            reasons.append(f"🔥 {second.lane}号艇が1コースST実績{second.course_st[0]:.2f}で2番手")

    # 1号艇より勝率上の選手
    wr1 = boat1.win_rate or 0 if boat1 else 0
    stronger = [b for b in others if (b.win_rate or 0) > wr1]
    if stronger:
        best = max(stronger, key=lambda b: b.win_rate or 0)
        if len(stronger) >= 2:
            reasons.append(f"🔥 1号艇より高勝率が{len(stronger)}人(最高{best.win_rate:.1f})")
        else:
            reasons.append(f"🔥 {best.lane}号艇が勝率{best.win_rate:.1f}で上回る")

    # 高モーター艇
    high_motor = [b for b in others if (b.motor or 0) >= 40]
    if high_motor:
        best_m = max(high_motor, key=lambda b: b.motor or 0)
        reasons.append(f"🔥 {best_m.lane}号艇モーター{best_m.motor:.0f}%の強機")

    # 1号艇のST遅れ（【朝刊AI】平均ST実績・コース別ST実績を使用）
    if boat1 and boat1.avg_st and boat1.avg_st >= 0.19:
        course_st_1c = (
            boat1.course_st[0]
            if boat1.course_st and boat1.course_nyuko and boat1.course_nyuko[0] > 0
            else None
        )
        st_str = f"🔥 1号艇ST{boat1.avg_st:.2f}（遅れリスク）"
        if course_st_1c and course_st_1c >= 0.19:
            st_str = f"🔥 1号艇ST{boat1.avg_st:.2f}/1コース実績{course_st_1c:.2f}（遅れリスク）"
        reasons.append(st_str)

    # モーター格差
    motors = [b.motor or 32 for b in boats]
    if max(motors) - min(motors) >= 20:
        reasons.append(f"🔥 モーター格差{max(motors)-min(motors):.0f}pt（荒れやすい）")

    return reasons[:3] if reasons else ["🔥 複合要因で荒れ判定"]


def _pick_key_racer(boats: list, boat1) -> tuple:
    """後方互換用: upset_reasonsの結果をキー選手形式に変換"""
    others = [b for b in boats if b.lane != 1]
    if not others:
        return ("不明", "データなし")

    # 【朝刊AI】コース別ST実績を展示の代替として使用
    course_st_valid = [
        b for b in others
        if b.course_nyuko and b.course_nyuko[0] > 0 and b.course_st[0] > 0
    ]
    ex_best  = min(course_st_valid, key=lambda b: b.course_st[0]) if course_st_valid else None
    wr_best  = max(others, key=lambda b: b.win_rate or 0)
    motor_best = max(others, key=lambda b: b.motor or 0)

    votes: dict = {}
    for c in [ex_best, wr_best, motor_best]:
        if c:
            votes[c.lane] = votes.get(c.lane, 0) + 1
    best_lane = max(votes, key=lambda k: (votes[k], k))
    key_boat  = next((b for b in others if b.lane == best_lane), others[0])

    reasons_raw = _upset_reasons(boats, boat1)
    reason_str  = " / ".join(r.replace("🔥 ", "") for r in reasons_raw)
    return (f"{key_boat.lane}号艇 {key_boat.name}", reason_str)

# ════════════════════════════════════════════════════════════
# ④ 覚醒モーターランキング
# ════════════════════════════════════════════════════════════

def calc_awakening(
    venue_num: int,
    motor_no: int,
    history: dict[tuple[int, int], list[dict]],
) -> Optional[int]:
    """
    覚醒モーター指数を 0〜100 で返す。データ不足（<20走）は None。

    【朝刊AI: データ区分の明記】
    calc_hot_motor と同様、`history`（motor_history.csv）は過去に
    確定済みのレース実績データであり、未来情報を含まないため使用する
    （過去実績データ）。当日これから行われるレースの previews API
    由来データ（当日リアルタイムの展示タイム・展示ST等）は一切使用しない。
    """
    rows = history.get((venue_num, motor_no), [])
    if len(rows) < 20:
        return None

    recent10 = rows[-10:]
    recent50 = rows[-50:] if len(rows) >= 50 else rows
    recent5  = rows[-5:]
    recent20 = rows[-20:]

    # 短期トレンド（着順平均: 小さいほど良い）
    avg10 = sum(int(r["place"]) for r in recent10) / len(recent10)
    avg50 = sum(int(r["place"]) for r in recent50) / len(recent50)
    trend = min(100, max(0, (avg50 - avg10) * 30 + 50))

    # 勝ち上がり速度
    rate10 = sum(1 for r in recent10 if int(r["place"]) <= 2) / len(recent10)
    rate50 = sum(1 for r in recent50 if int(r["place"]) <= 2) / len(recent50)
    climb  = min(100, max(0, (rate10 - rate50) * 500 + 50))

    # 【過去実績データ】展示改善度（速く＝小さくなるほど改善。いずれも確定済みの過去実績）
    ex5  = [float(r["ex_time"]) for r in recent5  if _is_valid_ex(r.get("ex_time"))]
    ex20 = [float(r["ex_time"]) for r in recent20 if _is_valid_ex(r.get("ex_time"))]
    if ex5 and ex20:
        avg_ex5  = sum(ex5)  / len(ex5)
        avg_ex20 = sum(ex20) / len(ex20)
        ex_improve = min(100, max(0, (avg_ex20 - avg_ex5) * 1000 + 50))
    else:
        ex_improve = 50

    total = trend * 0.40 + climb * 0.30 + ex_improve * 0.30
    return round(min(100, max(0, total)))


# ════════════════════════════════════════════════════════════
# メイン: 全ランキング生成
# ════════════════════════════════════════════════════════════


_PAPER_RANK_CFG = None


def _paper_rank_config() -> dict:
    """asahi_config.json に、新聞だけの2着・3着の上書き（asahi_paper_rank.json）をかぶせた設定。
    asahi_config.json 自体（荒れ検知と共有）は変えない。上書きが読めなければ元の設定のまま。"""
    global _PAPER_RANK_CFG
    if _PAPER_RANK_CFG is not None:
        return _PAPER_RANK_CFG
    import copy
    from x_asahi_scoring import load_asahi_config
    cfg = copy.deepcopy(load_asahi_config())
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "asahi_paper_rank.json"),
                  encoding="utf-8") as f:
            ov = json.load(f)
        lrs = cfg["lane_rank_scores"]
        for lane, v in ov.get("lane_base_rate", {}).items():
            lrs["lane_base_rate"].setdefault(lane, {}).update(v)
        for lane, v in ov.get("lane_base_rate_first", {}).items():
            lrs["lane_base_rate"].setdefault(lane, {})["first"] = v
        for k in ("first_place", "second_place", "third_place"):
            lrs[k].update(ov.get(k, {}))
        if "lane6_normal_suppress_ratio" in ov:
            lrs["lane6_first_place_conditions"]["normal_suppress_ratio"] = ov["lane6_normal_suppress_ratio"]
        cfg["_paper_trifecta_table"] = ov.get("trifecta_table")
        log.info("[新聞の指数] 1着・2着・3着は asahi_paper_rank.json の上書きを使う")
    except Exception as e:  # noqa: BLE001
        log.warning("[新聞の指数] 上書きを読めない（元の設定のまま）: %s", e)
    _PAPER_RANK_CFG = cfg
    return cfg


def _ticket_candidates(rank_index: dict, table: dict | None) -> dict:
    """新聞の1着・2着・3着の指数と出目の表（asahi_paper_rank.json）から、3連単の確率の高い順の買い目（Project 50）。
    all_top10：全部から上位10点（新聞に載せる。本人 12/3 19:32 切り替え）。no1_top10：1号艇の1着を除いた上位10点。
    all_top18：全部から上位18点。"""
    import itertools
    import math
    if not table or len(rank_index) < 6:
        return {}
    p1 = {l: max(rank_index[l]["top1"], 0.01) / 100 for l in rank_index}
    p2 = {l: max(rank_index[l]["top2"] - rank_index[l]["top1"], 0.01) / 100 for l in rank_index}
    p3 = {l: max(rank_index[l]["top3"] - rank_index[l]["top2"], 0.01) / 100 for l in rank_index}
    t12, t13, t23 = table["pair12"], table["pair13"], table["pair23"]
    z = {}
    for a, b, c in itertools.permutations(sorted(rank_index), 3):
        z[(a, b, c)] = (math.log(p1[a]) + math.log(p2[b]) + math.log(p3[c])
                        + t12[a - 1][b - 1] + t13[a - 1][c - 1] + t23[b - 1][c - 1])
    order = sorted(z, key=lambda k: -z[k])
    fmt = lambda k: f"{k[0]}-{k[1]}-{k[2]}"  # noqa: E731
    top = z[order[0]]
    fav_prob = 1.0 / sum(math.exp(v - top) for v in z.values())   # 一番来やすい目の確率
    extra = {"fav_prob": round(fav_prob, 5), "fav_odds_est": round(0.75 / fav_prob, 2)}   # 事前登録 R8（Project 53）
    return {"all_top10": [fmt(k) for k in order[:10]],
            "no1_top10": [fmt(k) for k in order if k[0] != 1][:10], "all_top18": [fmt(k) for k in order[:18]], **extra}


MANSHUU_TOP_N_TRI = 20
# 新しいモデルの予測の 3連単 tri の並び（asahi_ai.tickets.PERMS と同じ：1-2-3, 1-2-4, …）
MODEL_PERMS = ["-".join(map(str, p)) for p in __import__("itertools").permutations(range(1, 7), 3)]


def _fetch_model_upset(race_date: str, opener=None) -> dict:
    """新しいモデルの「荒れやすさ」（1 − 3連単の上位20通りの確率の合計）を {(場, レース): 値} で返す（2026-12-05、本人の承認。Project 58・49）。"""
    return {k: v["upset"] for k, v in _fetch_model_preds(race_date, opener).items()}


def _fetch_model_preds(race_date: str, opener=None) -> dict:
    """新しいモデルの朝の予測から {(場, レース): {"upset": 荒れやすさ, "p1": 1号艇の1着確率}} を返す（2026-12-09）。
    非公開の asahi-ai-data の朝の予測を読む。鍵が無い・予測がまだ無い・読めないときは空。
    公開のログに中身を出さないため、レースや値は表示しない。締切より後の予測は使わない。"""
    import urllib.request
    token = os.getenv("ASAHI_DATA_TOKEN", "")
    if not token or len(race_date) != 8:
        return {}
    url = (f"https://api.github.com/repos/sinrai74/asahi-ai-data/contents/predictions/"
           f"{race_date[:4]}/{race_date[:4]}-{race_date[4:6]}-{race_date[6:8]}.jsonl")
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}",
                                               "Accept": "application/vnd.github.raw+json",
                                               "User-Agent": "asahi-paper"})
    try:
        with (opener or urllib.request.urlopen)(req, timeout=30) as r:
            text = r.read().decode("utf-8")
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for line in text.splitlines():
        try:
            x = json.loads(line)
            cl = x.get("race_closed_at")
            if cl and str(x["prediction_cutoff_at"])[:19].replace("T", " ") >= cl:
                continue
            rid = str(x["race_id"])
            if rid[:8] != race_date:
                continue
            raw_tri = x["tri"]
            tri, p_win = _calibrate_lane1(raw_tri, x.get("p_win"))
            tri, p_win = _adjust_mark4(tri, p_win)
            top10 = [MODEL_PERMS[i] for i in sorted(range(len(tri)), key=lambda i: -tri[i])[:10]] if len(tri) == 120 else []
            out[(int(rid[8:10]), int(rid[10:12]))] = {
                # 荒れやすさは補正前の確率のまま（高配当の確率の式 HIGH_PAY_* は補正前で決めたため）
                "upset": 1.0 - sum(sorted(raw_tri)[-MANSHUU_TOP_N_TRI:]),
                "p1": float(p_win[0]) if p_win else None,
                "p_win": [float(v) for v in p_win] if p_win else None,
                "in2": _place_probs(tri, 2), "in3": _place_probs(tri, 3),
                "top10": top10}
        except Exception:  # noqa: BLE001
            continue
    return out


# 1号艇の1着確率の補正（2026-12-17、本人「補正入れていいよ」。Project 80）。
# 朝のモデルは、1号艇をやや弱いと見たレース（20〜45%）で1号艇を1〜3ポイント低く見ていた。
# 2025年9〜12月・2026年9〜11月（学習に使っていない 30,702 レース）で、帯ごとの「実際−予測」を出し、
# 帯の中心の間を直線でつないで足す（単調のまま＝危険な1号艇の並び順は変わらない）。
# 本番 11/23〜12/16（3,681 レース）で確かめ：1着の対数損失 1.1508→1.1493、20〜32% の帯 予測26.4・実際32.6→補正後28.4。
LANE1_CAL_X = [0.0623, 0.1586, 0.2631, 0.3864, 0.5296, 0.6767, 0.8020]
LANE1_CAL_D = [0.0435, 0.0077, 0.0227, 0.0185, 0.0024, 0.0002, -0.0050]


def _lane1_cal(p1: float) -> float:
    xs, ds = LANE1_CAL_X, LANE1_CAL_D
    if p1 <= xs[0]:
        d = ds[0]
    elif p1 >= xs[-1]:
        d = ds[-1]
    else:
        i = max(j for j in range(len(xs)) if xs[j] <= p1)
        d = ds[i] + (ds[i + 1] - ds[i]) * (p1 - xs[i]) / (xs[i + 1] - xs[i])
    return min(max(p1 + d, 0.005), 0.995)


def _calibrate_lane1(tri: list, p_win: list | None) -> tuple[list, list | None]:
    """1号艇の1着確率を補正し、3連単と1着の確率をそれに合わせて直す。
    1号艇が1着の目は 新p1/旧p1 倍、それ以外の目は (1−新p1)/(1−旧p1) 倍（合計は1のまま、他の艇どうしの比は変えない）。"""
    if len(tri) != 120:
        return tri, p_win
    p1 = sum(p for perm, p in zip(MODEL_PERMS, tri) if perm[0] == "1")
    if not (0 < p1 < 1):
        return tri, p_win
    q1 = _lane1_cal(p1)
    a, b = q1 / p1, (1 - q1) / (1 - p1)
    new_tri = [p * (a if perm[0] == "1" else b) for perm, p in zip(MODEL_PERMS, tri)]
    new_pw = None
    if p_win and len(p_win) == 6:
        new_pw = [q1] + [float(v) * b for v in p_win[1:]]
    return new_tri, new_pw


# ◎（1号艇以外で1着確率が一番高い艇）が4号艇のときの補正（2026-12-20、Project 90）。
# 1号艇の1着が50%以下のレースで、◎が4号艇だと 1着が2〜3ポイント・3連対が1〜5ポイント見込みより低かった
# （2025年9〜12月・2026年9〜11月・本番11/23〜12/16 の3期間とも同じ向き。ほかの印×枠は向きがそろわない）。
# 4号艇が1着の目を exp(MARK4_A) 倍、2・3着の目を exp(MARK4_B) 倍にし、1号艇が1着の目の合計は変えずに残りを合わせ直す。
MARK4_A = -0.183
MARK4_B = -0.077


def _adjust_mark4(tri: list, p_win: list | None) -> tuple[list, list | None]:
    if len(tri) != 120 or not p_win or len(p_win) != 6:
        return tri, p_win
    p1 = float(p_win[0])
    if p1 > 0.5 or max(range(1, 6), key=lambda i: p_win[i]) != 3:
        return tri, p_win
    wa, wb = math.exp(MARK4_A), math.exp(MARK4_B)
    new = []
    for perm, p in zip(MODEL_PERMS, tri):
        b = perm.split("-")
        new.append(p if b[0] == "1" else p * (wa if b[0] == "4" else wb if "4" in b[1:] else 1.0))
    h1 = sum(p for perm, p in zip(MODEL_PERMS, tri) if perm[0] == "1")
    rest_old = sum(tri) - h1
    rest_new = sum(p for perm, p in zip(MODEL_PERMS, new) if perm[0] != "1")
    if rest_new <= 0:
        return tri, p_win
    s = rest_old / rest_new
    new = [p if perm[0] == "1" else p * s for perm, p in zip(MODEL_PERMS, new)]
    head_old = [sum(p for perm, p in zip(MODEL_PERMS, tri) if perm[0] == str(i + 1)) for i in range(6)]
    head_new = [sum(p for perm, p in zip(MODEL_PERMS, new) if perm[0] == str(i + 1)) for i in range(6)]
    new_pw = [float(p_win[0])] + [float(p_win[i]) * (head_new[i] / head_old[i] if head_old[i] > 0 else 1.0) for i in range(1, 6)]
    return new, new_pw


def _place_probs(tri: list, k: int) -> list | None:
    """3連単120通りの確率から、各艇が k 着以内に入る確率（1〜6号艇の順）。"""
    if len(tri) != 120:
        return None
    out = [0.0] * 6
    for perm, p in zip(MODEL_PERMS, tri):
        for b in perm.split("-")[:k]:
            out[int(b) - 1] += p
    return out


def _model_featured(d: dict, pr: dict) -> list | None:
    """危険な1号艇の注目選手（◎○▲）を新しいモデルの確率で選ぶ（2026-12-17、本人「調整し直せる？」）。
    1号艇以外で1着の確率が高い順に3艇。11/23〜12/16 の危険艇 470 レースで、◎の1着率 33.4%（見込み 34.6%）。
    今までの指数の◎は 29.8%（見込み 22.4%）で、見込みが低く出ていた。"""
    pw, in2, in3 = pr.get("p_win"), pr.get("in2"), pr.get("in3")
    if not pw or not in2 or not in3:
        return None
    names = {int(b.get("lane")): b.get("name", "") for b in (d.get("boats_course_st") or [])}
    for fb in d.get("featured_boats") or []:
        names.setdefault(int(fb["lane"]), fb.get("name", ""))
    lanes = sorted(range(2, 7), key=lambda l: -pw[l - 1])[:3]
    return [{"lane": l, "name": names.get(l, ""), "mark": m, "composite": round(100 * pw[l - 1], 1),
             "top1": round(100 * pw[l - 1], 1), "top2": round(100 * in2[l - 1], 1), "top3": round(100 * in3[l - 1], 1),
             "source": "model"}
            for m, l in zip("◎○▲", lanes)]


def _order_manshuu(upset_list: list, model_upset: dict) -> tuple[list, str]:
    """万舟警報の並べ方（2026-12-05、本人の承認「おすすめで全て進めちゃって」。Project 49・58）：
    候補（荒れ指数 40 以上）の中で、新しいモデルの荒れやすさの高い順。11/23〜12/4 の比較で上位10件の万舟が
    新聞の順 21%（23/109）→ 新しいモデルの順 26%（28/109）、P3 の長い期間の評価でも 19.1%→23.7%。
    朝の予測がまだ無い・候補の8割に値が無いときは、今までどおり荒れ指数の順にする。"""
    by_score = sorted(upset_list, key=lambda x: -x["score"])
    if not upset_list or not model_upset:
        return by_score, "index"
    have = [u for u in upset_list if (int(u["venue_num"]), int(u["race"])) in model_upset]
    if len(have) < 0.8 * len(upset_list):
        return by_score, "index"
    def key(u):
        v = model_upset.get((int(u["venue_num"]), int(u["race"])))
        return (0 if v is not None else 1, -(v or 0.0), -u["score"])
    return sorted(upset_list, key=key), "model"


def _order_danger(danger_list: list, model_p1: dict) -> tuple[list, str]:
    """危険な1号艇の並べ方（2026-12-09、本人の承認「切り替えよう」。Project 49・59）：
    候補（危険の点数 40 以上）の中で、新しいモデルの1号艇の1着確率が低い順。11/23〜12/8 の比較で上位10件の
    1号艇の負けが 新聞の順 71%（104/147）→ 新しいモデルの順 78%（116/148）。
    朝の予測がまだ無い・候補の8割に値が無いときは、今までどおり直した指数の順（_danger_order）にする。"""
    by_index = sorted(danger_list, key=_danger_order)
    if not danger_list or not model_p1:
        return by_index, "index"
    k = lambda d: (int(d["venue_num"]), int(d["race"]))
    have = [d for d in danger_list if model_p1.get(k(d)) is not None]
    if len(have) < 0.8 * len(danger_list):
        return by_index, "index"
    def key(d):
        v = model_p1.get(k(d))
        return (0 if v is not None else 1, v if v is not None else 0.0, _danger_order(d))
    return sorted(danger_list, key=key), "model"


# 万舟警報の「高配当（3連単50倍以上）の確率」：荒れやすさ u の対数オッズの1変数ロジスティック
# （2026/9〜11の全レース 13,623件で決めた。9〜10月で決めた式で11月を確かめ、帯ごとの予測と実際がほぼ一致。Project 59）
HIGH_PAY_A = -0.1392
HIGH_PAY_B = 0.8079


def _high_pay_prob(upset: float) -> float:
    import math
    u = min(max(upset, 1e-6), 1 - 1e-6)
    return 1.0 / (1.0 + math.exp(-(HIGH_PAY_A + HIGH_PAY_B * math.log(u / (1 - u)))))


LOSE_PROB_MAX = 90   # 危険な1号艇の「1号艇が負ける確率」の表示の上限（%）


def _apply_model_scores(danger_list: list, upset_list: list, preds: dict, danger_order: str, manshuu_order: str) -> None:
    """表示の点数を新しいモデルの確率にそろえる（2026-12-09、本人「分かりやすく変更しようか」。Project 59）。
    並び順・棒グラフ・S/A/Bのランクが一致するように、score を置き換え、元の点数は paper_score に残す。
    - 危険な1号艇：score＝1号艇が負ける確率（%）。S（80以上）＝負ける確率80%以上。lose_prob にも同じ値。
    - 万舟警報：high_pay_prob＝高配当（3連単50倍以上）の確率（%）。score はそれを 0〜100 に換算
      （50%→80＝S、40%→65＝A、30%→50＝B）。
    その日の並べ方が model のときだけ置き換える（index のときは今までの点数のまま）。"""
    k = lambda x: (int(x["venue_num"]), int(x["race"]))
    if danger_order == "model":
        for d in danger_list:
            top10 = (preds.get(k(d)) or {}).get("top10")
            if top10:   # 新聞の AIの買い目（2026-12-11、本人「承認」。元の all_top10 は R8・R13 の記録用にそのまま残す）
                d.setdefault("ticket_candidates", {})["model_top10"] = list(top10)
            p1 = (preds.get(k(d)) or {}).get("p1")
            if p1 is None:
                continue
            d["paper_score"] = d.get("score")
            # 表示は最大 90%（2026-12-14、本人「おすすめで」。Project 75：1号艇の1着を10%未満と見たレースは、
            # 2025・2026 の両方の期間で実際は約10%勝っていた。並び順は p1 のまま）
            d["lose_prob"] = min(int(round(100 * (1 - p1))), LOSE_PROB_MAX)
            d["score"] = d["lose_prob"]
            fb = _model_featured(d, preds.get(k(d)) or {})
            if fb:
                d["featured_boats_index"] = d.get("featured_boats")   # 今までの指数の印（記録用）
                d["featured_boats"] = fb
                pr = preds.get(k(d)) or {}
                d["model_place"] = {str(l): {"top1": round(100 * pr["p_win"][l - 1], 1),
                                             "top2": round(100 * pr["in2"][l - 1], 1),
                                             "top3": round(100 * pr["in3"][l - 1], 1)} for l in range(1, 7)}
    if manshuu_order == "model":
        for u in upset_list:
            up = (preds.get(k(u)) or {}).get("upset")
            if up is None:
                continue
            q = _high_pay_prob(up)
            u["paper_score"] = u.get("score")
            u["high_pay_prob"] = int(round(100 * q))
            u["score"] = int(min(99, max(0, round(50 + (q - 0.30) * 150))))


def model_prob_line(item: dict, kind: str) -> str:
    """投稿・新聞の文に添える確率の1行（無ければ空）。"""
    if kind == "danger" and item.get("lose_prob") is not None:
        return f"1号艇が負ける確率 {item['lose_prob']}%"
    if kind == "manshuu" and item.get("high_pay_prob") is not None:
        return f"高配当（3連単50倍以上）の確率 {item['high_pay_prob']}%"
    return ""


def _danger_order(x: dict):
    """危険な1号艇の並べ方（2026-12-04、本人の承認。Project 51）：候補（危険の点数 40 以上）の中で、
    直した1着の指数（asahi_paper_rank.json）の1号艇の1着確率が低い順。同じなら危険の点数の高い順。
    検証（10/1〜12/1、620件）で上位10件の1号艇が負けた率 73.1% → 77.4%。指数が無いときは危険の点数の順の後ろに置く。"""
    ri = x.get("rank_index") or {}
    r1 = ri.get(1) or ri.get("1") or {}
    t1 = r1.get("top1")
    return (0 if t1 is not None else 1, t1 if t1 is not None else 0.0, -x.get("score", 0))

def generate_all_rankings(race_date: Optional[str] = None) -> dict:
    """全4ランキングを生成して辞書で返す"""
    if not race_date:
        race_date = _today_jst()

    # 【2026-12-03】日付の違う出走表（OpenAPI の today.json が前の日のまま）を捨て、無ければ公式 B から作る
    # 【2026-12-15】販売の準備：出走表は公式 B（新しいモデルが朝に取ったもの）を主にし、無ければ OpenAPI
    from x_program_fallback import programs_official_first, previews_for_date
    programs = programs_official_first(race_date, lambda: fetch_programs(race_date))
    previews = previews_for_date(fetch_previews(race_date), race_date)

    if not programs:
        log.warning("[ランキング] 出走表なし: %s", race_date)
        return {
            "date": race_date,
            "danger_boat1": [], "hot_motor": [],
            "manshuu_alert": [], "awakening_motor": [],
        }

    # preview を (venue_num, race_number) で引けるようにする
    preview_map: dict[tuple, dict] = {}
    for pv in previews:
        key = (pv.get("race_stadium_number"), pv.get("race_number"))
        preview_map[key] = pv

    history = load_motor_history()

    danger_list: list[dict] = []
    upset_list:  list[dict] = []
    motor_seen:  dict[tuple, dict] = {}   # (venue_num, motor_no) → info

    for prog in programs:
        vn  = prog.get("race_stadium_number")
        rno = prog.get("race_number")
        if vn is None or rno is None:
            continue
        vn, rno = int(vn), int(rno)
        venue_name = VENUE_NAMES.get(vn, f"場{vn}")
        close_time = str(prog.get("race_closed_at") or "")[11:16]   # 締切予定の時刻 HH:MM（2026-12-11、本人の依頼）

        boats = _extract_boats_from_program(prog)
        if not boats:
            continue

        # 【朝刊AI】previews（展示・気象）は予想には使わない。
        # 生データは教師データとしてキャッシュに保存するのみ。
        preview = preview_map.get((vn, rno))
        if preview:
            try:
                _PREVIEW_RAW_CACHE[(vn, rno)] = _extract_preview_raw(preview)
            except Exception:
                pass
        weather: Optional[WeatherInfo] = WeatherInfo()

        boat1 = next((b for b in boats if b.lane == 1), None)

        # ── ① 危険な1号艇（【朝刊AI】共通エンジンで算出）────
        breakdown  = _calc_danger_breakdown(boat1, boats, weather)
        d_score    = breakdown["total"]
        if d_score >= 40:
            # コース別ST情報をまとめる（新聞表示・ST順位計算用）
            boats_course_st = []
            for b in boats:
                boats_course_st.append({
                    "lane":        b.lane,
                    "name":        b.name,
                    "racer_id":    b.racer_id,
                    "course_st":   b.course_st,
                    "course_nyuko": b.course_nyuko,
                    "course_rank": b.course_rank,
                    "avg_st":      b.avg_st,
                    # 【朝刊AI】ex_st は previews 由来のため使用しない（常にNone）
                })

            # 1号艇の1コースSTが全6艇中何位か計算
            # （1コース以外の選手も「1コースでのST」で比較）
            st_1c_list = [
                (b.lane, b.course_st[0])
                for b in boats
                if b.course_nyuko[0] > 0
            ]
            if st_1c_list and boat1 and boat1.course_nyuko[0] > 0:
                st_1c_sorted = sorted(st_1c_list, key=lambda x: x[1])
                boat1_1c_rank = next(
                    (i+1 for i, (lane, _) in enumerate(st_1c_sorted) if lane == 1), None
                )
            else:
                boat1_1c_rank = None

            # ── 上位進出指数（0-100、各艇のtop1/top2/top3）と注目選手 ──
            # 【復元】x_asahi_scoring.calc_rank_index_v2/select_featured_boats
            # は既に存在していたが、x_ranking.py側でimport・呼び出しされて
            # いなかったため、danger_listに一切反映されていなかった。
            # 【2026-12-03】新聞の2着・3着の指数は新聞だけの上書き（asahi_paper_rank.json、Project 48）
            paper_cfg = _paper_rank_config()
            rank_index = calc_rank_index_v2(boats, config=paper_cfg)
            featured_boats = select_featured_boats(boats, rank_index, d_score, config=paper_cfg)
            try:
                ticket_cands = _ticket_candidates(rank_index, paper_cfg.get("_paper_trifecta_table"))
            except Exception as e:  # noqa: BLE001
                log.warning("[買い目] 作れない: %s", e)
                ticket_cands = {}

            danger_list.append({
                "venue":        venue_name,
                "close_time":   close_time,
                "venue_num":    vn,
                "race":         rno,
                "score":        d_score,
                "racer":        boat1.name if boat1 else "?",
                "racer_class":  boat1.racer_class if boat1 else "",
                "win_rate":     boat1.win_rate    if boat1 else 0,
                "motor":        boat1.motor       if boat1 else 0,
                "avg_st":       boat1.avg_st      if boat1 else 0,
                # 【③地元選手・情報表示のみ】1号艇が開催場の地元支部所属かどうか。
                # スコア・ランキングには一切影響しない。
                # 【一時措置】is_local(地元選手判定)はnotify_arashi.pyの
                # Ver4刷新でbranchフィールド自体が失われたため、常にFalse。
                # ③機能を再実装する際にis_local_racer(vn, boat1.branch)へ戻すこと。
                "is_local":     False,
                # 【朝刊AI】ex_time は previews 由来のため保存しない
                "reason":       _danger_reason(boat1, boats),
                "stars":        _calc_stars(boat1, boats),
                "breakdown":    breakdown,
                # コース別ST情報（新聞の危険艇速報で表示）
                "boats_course_st":  boats_course_st,
                "boat1_1c_st":      boat1.course_st[0] if boat1 and boat1.course_nyuko[0] > 0 else None,
                "boat1_1c_rank":    boat1_1c_rank,      # 6艇中の1コースST順位
                "boat1_1c_nyuko":   boat1.course_nyuko[0] if boat1 else 0,
                # 上位進出指数（各艇: top1/top2/top3、0-100）と注目選手
                "rank_index":     rank_index,
                "ticket_candidates": ticket_cands,
                "featured_boats": featured_boats,
            })

        # ── ③ 万舟警報 ───────────────────────────────────
        u_score = calc_upset_index(boats, weather)
        if u_score >= 40:
            key_racer, key_reason = _pick_key_racer(boats, boat1)
            upset_list.append({
                "venue":      venue_name,
                "close_time":   close_time,
                "venue_num":  vn,
                "race":       rno,
                "score":      u_score,
                "key_racer":  key_racer,
                "key_reason": key_reason,
            })

        # ── ②④ 用のモーター情報収集 ──────────────────────
        for b_raw in prog.get("boats", []):
            if not isinstance(b_raw, dict):
                continue
            motor_no = _boat_motor_no(b_raw)
            if motor_no is None:
                continue
            key = (vn, motor_no)
            if key not in motor_seen:
                m2rate_raw = b_raw.get("racer_assigned_motor_top_2_percent")
                try:
                    m2rate: Optional[float] = float(m2rate_raw) if m2rate_raw else None
                except (ValueError, TypeError):
                    m2rate = None
                motor_seen[key] = {
                    "venue":      venue_name,
                    "venue_num":  vn,
                    "motor_no":   motor_no,
                    "motor_2rate": m2rate,
                    "races_today": [],   # 【②今日の出走レース追加】このモーターが今日出走する全レース番号
                }
            # 同じモーターが同日複数レースに出走することがあるため、
            # 遭遇したレース番号を毎回（初回含め）蓄積する。重複防止のためset的に扱う。
            if rno not in motor_seen[key]["races_today"]:
                motor_seen[key]["races_today"].append(rno)

    # 【②今日の出走レース追加】表示用に昇順ソート＋"8R・12R"形式の文字列化
    for info in motor_seen.values():
        info["races_today"] = sorted(info["races_today"])
        info["races_today_str"] = "・".join(f"{r}R" for r in info["races_today"])

    # 【2026-12-19】モーターの入れ替え日より前の記録は数えない（同じ番号でも別のモーター。Project 85）
    try:
        swaps = load_motor_swaps()
        changed = detect_motor_swaps(motor_seen, race_date, swaps)
        if changed:
            log.info("[モーター入れ替え] 今日から新しいモーター: %s", ",".join(changed))
            save_motor_swaps(swaps)
        history = history_after_swaps(history, swaps)
    except Exception as e:  # noqa: BLE001
        log.warning("[モーター入れ替え] 確かめられない: %s", e)

    # ── ② 激走モーター ───────────────────────────────────
    hot_list: list[dict] = []
    for (vn, mno), info in motor_seen.items():
        score = calc_hot_motor(vn, mno, info["motor_2rate"], history)
        if score is not None and score >= 50:
            rows = history.get((vn, mno), [])
            recent5_places = [str(int(r["place"])) for r in rows[-5:]]
            recent10_2rate = (
                sum(1 for r in rows[-10:] if int(r["place"]) <= 2) / min(len(rows), 10) * 100
                if rows else 0
            )
            official_2rate = info["motor_2rate"] or 32.0
            hot_list.append({
                **info,
                "score":           score,
                "recent5":         "-".join(recent5_places) if recent5_places else "---",
                "recent10_2rate":  round(recent10_2rate, 1),
                "official_2rate":  official_2rate,
                "gap":             round(recent10_2rate - official_2rate, 1),
            })

    # ── ④ 覚醒モーター ───────────────────────────────────
    awake_list: list[dict] = []
    for (vn, mno), info in motor_seen.items():
        score = calc_awakening(vn, mno, history)
        if score is not None and score >= 50:
            rows = history.get((vn, mno), [])
            recent10 = rows[-10:]
            recent10_places = [str(int(r["place"])) for r in recent10]
            # 直近展示タイム平均
            ex10 = [float(r["ex_time"]) for r in recent10 if _is_valid_ex(r.get("ex_time"))]
            ex_avg = round(sum(ex10) / len(ex10), 2) if ex10 else None
            # 直近10走 vs 前半10走の2連率比較
            old10 = rows[-20:-10] if len(rows) >= 20 else []
            old_2rate = (sum(1 for r in old10 if int(r["place"]) <= 2) / len(old10) * 100) if old10 else None
            new_2rate = (sum(1 for r in recent10 if int(r["place"]) <= 2) / len(recent10) * 100) if recent10 else None
            awake_list.append({
                **info,
                "score":         score,
                "recent10":      "-".join(recent10_places) if recent10_places else "---",
                "ex_avg":        ex_avg,
                "old_2rate":     round(old_2rate, 1) if old_2rate is not None else None,
                "new_2rate":     round(new_2rate,  1) if new_2rate  is not None else None,
            })

    model_preds = _fetch_model_preds(race_date)
    manshuu_sorted, manshuu_order = _order_manshuu(upset_list, {k: v["upset"] for k, v in model_preds.items()})
    danger_sorted, danger_order = _order_danger(danger_list, {k: v["p1"] for k, v in model_preds.items()})
    log.info("危険な1号艇の並べ方: %s（候補 %d件）", danger_order, len(danger_list))
    _apply_model_scores(danger_list, upset_list, model_preds, danger_order, manshuu_order)
    log.info("万舟警報の並べ方: %s（候補 %d件）", manshuu_order, len(upset_list))
    result = {
        "date":            race_date,
        "danger_boat1":    danger_sorted[:10],
        "danger_order":    danger_order,    # model：新しいモデルの順 / index：直した指数の順（朝の予測がまだ無かった）
        "hot_motor":       sorted(hot_list,    key=lambda x: -x["score"])[:20],
        "manshuu_alert":   manshuu_sorted[:10],
        "manshuu_order":   manshuu_order,   # model：新しいモデルの順 / index：荒れ指数の順（朝の予測がまだ無かった）
        "awakening_motor": sorted(awake_list,  key=lambda x: -x["score"])[:10],
        # note用: スコア40以上の全レース（ランク問わず）
        "all_danger":      danger_sorted,   # 新聞・AI成績の上位10件もこの順（Project 59）
        "all_manshuu":     manshuu_sorted,   # 新聞・AI成績の上位10件もこの順（Project 58）
        # 出走表の元と日付（後から「どの出走表で作ったか」を確かめるため。独立の精査 12/3 の B8）
        "program_source":    "official_b" if any(p.get("_source") == "official_b" for p in programs) else "openapi",
        "program_race_dates": sorted({str(p.get("race_date")) for p in programs}),
    }

    # ranking_cache.json に保存
    try:
        with open(RANKING_CACHE, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        log.info("[キャッシュ] 保存: %s", RANKING_CACHE)
    except OSError as e:
        log.warning("[キャッシュ] 保存失敗: %s", e)

    # ── ranking_filter.json に通知対象レースを保存 ──────────────
    # notify_arashi.py がこれを参照して送信可否を判断する
    try:
        allowed: list[dict] = []
        for d in result["danger_boat1"]:
            allowed.append({
                "venue_num": d["venue_num"],
                "race":      d["race"],
                "reason":    "danger",
                "venue":     d["venue"],
            })
        for u in result["manshuu_alert"]:
            key = (u["venue_num"], u["race"])
            if not any(a["venue_num"] == key[0] and a["race"] == key[1] for a in allowed):
                allowed.append({
                    "venue_num": u["venue_num"],
                    "race":      u["race"],
                    "reason":    "manshuu",
                    "venue":     u["venue"],
                })
        # 激走モーターは場単位なのでその場の全レースを許可
        hot_venues = set(m["venue_num"] for m in result["hot_motor"])
        for prog_vn in hot_venues:
            # その場の全レース番号を追加（1〜12R）
            for rno in range(1, 13):
                key = (prog_vn, rno)
                if not any(a["venue_num"] == key[0] and a["race"] == key[1] for a in allowed):
                    vname = next((m["venue"] for m in result["hot_motor"] if m["venue_num"] == prog_vn), f"場{prog_vn}")
                    allowed.append({
                        "venue_num": prog_vn,
                        "race":      rno,
                        "reason":    "hot_motor",
                        "venue":     vname,
                    })

        filter_data = {
            "date":    race_date,
            "allowed": allowed,
        }
        with open("ranking_filter.json", "w", encoding="utf-8") as f:
            json.dump(filter_data, f, ensure_ascii=False, indent=2)
        log.info("[フィルタ] 保存: ranking_filter.json (%d件)", len(allowed))
    except OSError as e:
        log.warning("[フィルタ] 保存失敗: %s", e)

    return result


# ════════════════════════════════════════════════════════════
# 投稿テキスト生成
# ════════════════════════════════════════════════════════════

def format_danger_tweet(data: dict) -> str:
    """⑥ 危険な1号艇: ワースト1位を主役にした投稿文"""
    date_str = f"{data['date'][4:6]}/{data['date'][6:8]}"
    items = data.get("danger_boat1", [])

    if not items:
        return f"⚠️【{date_str} 危険な1号艇】⚠️\n\n本日は該当レースなし\n#競艇 #ボートレース"

    top = items[0]
    rank = _score_to_rank(top["score"])

    stars = top.get("stars", {})
    lines = [
        f"🚨 AI危険艇速報 {date_str}",
        "",
        f"【{rank}】{top['venue']}{top['race']}R",
        f"{top['racer']}",
        f"▶ {top['reason']}",
    ]
    if model_prob_line(top, "danger"):
        lines.append(f"▶ {model_prob_line(top, 'danger')}")
    lines.append("")
    worries = star_worries(stars) if stars else []
    if worries:
        lines += ["── 1号艇の不安 ──", "⚠ " + "・".join(worries), ""]

    if len(items) > 1:
        lines.append("── 他の注目レース ──")
        for d in items[1:6]:
            r = _score_to_rank_short(d["score"])
            lines.append(f"{r} {d['venue']}{d['race']}R {d['racer']}")
        lines.append("")

    # 昨日の答え合わせを差し込む
    try:
        from x_verification import get_yesterday_summary, format_yesterday_oneliner
        yday = format_yesterday_oneliner(get_yesterday_summary())
        if yday:
            lines += ["", "─" * 20, yday, "─" * 20]
    except Exception:
        pass

    lines += [
        "あなたが今日気になるレースはどこですか？💬",
        "#競艇 #ボートレース #競艇予想 #1号艇 #荒れ予想",
    ]
    return "\n".join(lines)


def format_hot_motor_tweet(data: dict) -> str:
    """⑥ 激走モーター: 直近走行と上昇率を表示"""
    date_str = f"{data['date'][4:6]}/{data['date'][6:8]}"
    items = data.get("hot_motor", [])

    if not items:
        return (f"🔥【{date_str} 激走モーターTOP10】🔥\n\n"
                "データ蓄積中...\n#競艇 #ボートレース #モーター")

    lines = [f"🔥 AI激走モーター {date_str}", ""]

    for i, m in enumerate(items[:10], 1):
        recent = m.get("recent5", "---")
        gap    = m.get("gap", 0)
        gap_str = f"+{gap:.0f}%" if gap > 0 else f"{gap:.0f}%"
        races = m.get("races_today_str", "")
        race_txt = f"　本日{races}" if races else ""
        lines.append(f"{i}位 {m['venue']}{m['motor_no']}号機{race_txt}")
        lines.append(f"   直近5走: {recent}  公式比{gap_str}")

    lines += [
        "",
        "公式2連率を大きく上回る激走モーター🔧",
        "今節乗っている選手に注目！",
        "",
        "あなたのお気に入りモーターはありましたか？💬",
        "#競艇 #ボートレース #モーター #競艇予想",
    ]
    return "\n".join(lines)


def format_manshuu_tweet(data: dict) -> str:
    """⑥ 万舟警報: 荒れる理由を前面に出した投稿文"""
    date_str = f"{data['date'][4:6]}/{data['date'][6:8]}"
    items = data.get("manshuu_alert", [])

    if not items:
        return (f"🚨【{date_str} 万舟警報】🚨\n\n本日は該当なし\n#競艇 #ボートレース")

    top = items[0]
    rank = _score_to_rank(top["score"])
    reasons = top.get("key_reason", "").split(" / ")

    lines = [
        f"💰 AI万舟警報 {date_str}",
        "",
        f"【{rank}】{top['venue']}{top['race']}R",
    ]
    if model_prob_line(top, "manshuu"):
        lines.append(f"▶ {model_prob_line(top, 'manshuu')}")
    lines.append("")
    for r in reasons[:3]:
        lines.append(r if r.startswith("🔥") else f"🔥 {r}")
    lines.append("")

    if len(items) > 1:
        lines.append("── 他の警戒レース ──")
        for u in items[1:5]:
            r = _score_to_rank_short(u["score"])
            lines.append(f"{r} {u['venue']}{u['race']}R")
        lines.append("")

    lines += [
        "高配当が出そうなレースに注目💰",
        "どのレースが気になりますか？💬",
        "#競艇 #ボートレース #万舟 #荒れ予想 #穴予想",
    ]
    return "\n".join(lines)


def format_awakening_tweet(data: dict) -> str:
    """⑥ 覚醒モーター: 急変の証拠を数字で示す"""
    date_str = f"{data['date'][4:6]}/{data['date'][6:8]}"
    items = data.get("awakening_motor", [])

    if not items:
        return (f"⚡【{date_str} 覚醒モーターTOP10】⚡\n\n"
                "データ蓄積中...\n#競艇 #ボートレース #モーター")

    lines = [f"⚡ AI覚醒モーター {date_str}", ""]

    for i, a in enumerate(items[:10], 1):
        recent  = a.get("recent10", "---")
        old_r   = a.get("old_2rate")
        new_r   = a.get("new_2rate")
        ex_avg  = a.get("ex_avg")
        races = a.get("races_today_str", "")
        race_txt = f"　本日{races}" if races else ""
        lines.append(f"{i}位 {a['venue']}{a['motor_no']}号機{race_txt}")
        detail = []
        if old_r is not None and new_r is not None:
            detail.append(f"2連率 {old_r:.0f}%→{new_r:.0f}%")
        if ex_avg:
            detail.append(f"展示平均{ex_avg:.2f}秒")
        lines.append(f"   直近10走: {recent}")
        if detail:
            lines.append(f"   {'  '.join(detail)}")

    lines += [
        "",
        "急に仕上がってきたモーターは狙い目📈",
        "",
        "どのモーターが気になりましたか？💬",
        "#競艇 #ボートレース #モーター #覚醒 #競艇予想",
    ]
    return "\n".join(lines)


# ════════════════════════════════════════════════════════════
# エントリポイント
# ════════════════════════════════════════════════════════════

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    parser = argparse.ArgumentParser(description="競艇 X 自動投稿用ランキング生成")
    parser.add_argument("--date",           help="対象日 YYYYMMDD（省略時は今日）")
    parser.add_argument("--update-history", action="store_true",
                        help="モーター履歴を蓄積（通常は前日分）")
    parser.add_argument("--generate",       action="store_true",
                        help="ランキング生成＋ツイートテキスト出力")
    parser.add_argument("--output",         default="today_tweets.txt",
                        help="ツイートテキストをまとめて出力するファイル名（デフォルト: today_tweets.txt）")
    parser.add_argument("--split",          action="store_true",
                        help="4種類のツイートを別ファイルに分けて出力")
    args = parser.parse_args()

    race_date = args.date or _today_jst()

    # ── モーター履歴蓄積 ──────────────────────────────────────
    if args.update_history:
        # 指定日（省略時は昨日）から3日分を毎回入れ替える。結果が後から埋まった日も直る（2026-12-03）
        base = datetime.strptime(args.date or _yesterday_jst(), "%Y%m%d")
        for back in range(3):
            target_date = (base - timedelta(days=back)).strftime("%Y%m%d")
            try:
                n = update_motor_history(target_date)
                log.info("[履歴更新] %s: %+d 行", target_date, n)
            except Exception as e:  # noqa: BLE001
                log.warning("[履歴更新] %s: 失敗 %s", target_date, e)

    # ── ランキング生成 ────────────────────────────────────────
    if args.generate:
        data = generate_all_rankings(race_date)

        tweets = [
            format_danger_tweet(data),
            format_hot_motor_tweet(data),
            format_manshuu_tweet(data),
            format_awakening_tweet(data),
        ]
        split_names = [
            "danger_tweet.txt",
            "hot_motor_tweet.txt",
            "manshuu_tweet.txt",
            "awakening_tweet.txt",
        ]

        if args.split:
            for name, text in zip(split_names, tweets):
                with open(name, "w", encoding="utf-8") as f:
                    f.write(text + "\n")
                log.info("[出力] %s", name)
        else:
            combined = ("\n" + DIVIDER + "\n").join(tweets)
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(combined + "\n")
            log.info("[出力] %s", args.output)

        # 標準出力にも表示
        for text in tweets:
            print(DIVIDER)
            print(text)
        print(DIVIDER)

        log.info(
            "[完了] 危険1号艇:%d件 激走モーター:%d件 万舟警報:%d件 覚醒モーター:%d件",
            len(data["danger_boat1"]),
            len(data["hot_motor"]),
            len(data["manshuu_alert"]),
            len(data["awakening_motor"]),
        )


if __name__ == "__main__":
    main()

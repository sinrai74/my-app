"""
x_midashi.py — note の毎日の記事の見出し画像（1280×670）を作る（2026-12-15 本人「見出し画像は毎日送るようにして」）

  左：日付（〇月〇日号）・題字「1マーク朝刊」・一言
  右：看板キャラクター ミナモ（assets/minamo_bust.jpg）
朝刊のメール（x_note_report.send_note_report）に添付する。
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)

W, H = 1280, 670
BG = (253, 245, 236)
NAVY = (29, 58, 102)
ORANGE = (242, 140, 40)
ORANGE_D = (217, 98, 43)
WAVE1 = (214, 238, 248)
WAVE2 = (191, 228, 242)
CHAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "minamo_bust.jpg")


def _wave(draw, y: float, color) -> None:
    import math
    pts = [(x, y + 11 * math.sin(x / 80 * math.pi)) for x in range(0, W + 1, 8)]
    draw.polygon(pts + [(W, H), (0, H)], fill=color)


def generate_midashi(date_str: str, output_path: str) -> str | None:
    """date_str: YYYYMMDD。作れたら output_path、作れなければ None（朝刊の送信は止めない）。"""
    try:
        from PIL import Image, ImageDraw
        from x_image import _get_font
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        _wave(d, H - 90, WAVE1)
        _wave(d, H - 50, WAVE2)

        if os.path.exists(CHAR):
            ch = Image.open(CHAR).convert("RGB")
            ch_h = int(H * 0.92)
            ch = ch.resize((int(ch.width * ch_h / ch.height), ch_h), Image.LANCZOS)
            mask = Image.new("L", ch.size, 255)
            fade = 110
            for x in range(fade):
                mask.paste(int(255 * x / fade), (x, 0, x + 1, ch.height))
            img.paste(ch, (W - ch.width, H - ch.height), mask)

        m, dd = int(date_str[4:6]), int(date_str[6:8])
        f_date = _get_font(34, bold=True)
        label = f"{m}月{dd}日号"
        tw = d.textlength(label, font=f_date)
        x0, y0 = 70, 148
        d.rounded_rectangle((x0, y0, x0 + tw + 52, y0 + 62), radius=31, fill=NAVY)
        d.text((x0 + 26, y0 + 9), label, font=f_date, fill=(255, 255, 255))

        f_name = _get_font(96, bold=True)
        y1 = y0 + 92
        d.text((x0, y1), "1", font=f_name, fill=ORANGE)
        d.text((x0 + d.textlength("1", font=f_name), y1), "マーク朝刊", font=f_name, fill=NAVY)

        f_tag = _get_font(32, bold=True)
        d.text((x0, y1 + 130), "今日の崩れそうな1号艇と", font=f_tag, fill=ORANGE_D)
        d.text((x0, y1 + 176), "荒れそうなレース", font=f_tag, fill=ORANGE_D)

        img.save(output_path, quality=92)
        log.info("[見出し画像] 保存: %s", output_path)
        return output_path
    except Exception as e:  # noqa: BLE001
        log.warning("[見出し画像] 作れなかった: %s", e)
        return None


def generate_top3(data: dict, date_str: str, output_path: str) -> str | None:
    """X に付ける「今日の注目」画像（1200×675）。危ない1号艇の上位3件と荒れそうなレース3件だけを載せる。"""
    try:
        from PIL import Image, ImageDraw
        from x_image import _get_font
        w, h = 1200, 675
        img = Image.new("RGB", (w, h), BG)
        d = ImageDraw.Draw(img)
        import math
        for y0, col in ((h - 80, WAVE1), (h - 42, WAVE2)):
            pts = [(x, y0 + 10 * math.sin(x / 80 * math.pi)) for x in range(0, w + 1, 8)]
            d.polygon(pts + [(w, h), (0, h)], fill=col)
        if os.path.exists(CHAR):
            ch = Image.open(CHAR).convert("RGB")
            ch_h = int(h * 0.88)
            ch = ch.resize((int(ch.width * ch_h / ch.height), ch_h), Image.LANCZOS)
            mask = Image.new("L", ch.size, 255)
            for x in range(110):
                mask.paste(int(255 * x / 110), (x, 0, x + 1, ch.height))
            img.paste(ch, (w - ch.width + 60, h - ch.height), mask)
        x0 = 56
        f_s = _get_font(28, bold=True)
        label = f"{int(date_str[4:6])}月{int(date_str[6:8])}日　1マーク朝刊"
        d.text((x0, 44), label, font=f_s, fill=NAVY)
        f_h = _get_font(46, bold=True)
        d.text((x0, 96), "危険艇速報 上位3件", font=f_h, fill=ORANGE_D)
        f_r = _get_font(44, bold=True)
        f_t = _get_font(28)
        y = 176
        for i, r in enumerate((data.get("all_danger") or [])[:3]):
            d.ellipse((x0, y + 4, x0 + 48, y + 52), fill=NAVY)
            d.text((x0 + 24, y + 28), str(i + 1), font=_get_font(30, bold=True), fill=(255, 255, 255), anchor="mm")
            name = f"{r.get('venue', '')}{r.get('race', '')}R"
            d.text((x0 + 66, y), name, font=f_r, fill=NAVY)
            if r.get("close_time"):
                d.text((x0 + 76 + d.textlength(name, font=f_r), y + 14), f"{r['close_time']}締切", font=f_t, fill=(90, 81, 112))
            y += 76
        man = (data.get("all_manshuu") or [])[:3]
        if man:
            y += 14
            d.text((x0, y), "万舟警報", font=_get_font(30, bold=True), fill=ORANGE_D)
            d.text((x0 + 140, y), "・".join(f"{m.get('venue', '')}{m.get('race', '')}R" for m in man),
                   font=_get_font(30, bold=True), fill=NAVY)
        img.save(output_path, quality=92)
        log.info("[注目画像] 保存: %s", output_path)
        return output_path
    except Exception as e:  # noqa: BLE001
        log.warning("[注目画像] 作れなかった: %s", e)
        return None


def generate_answer(summary: dict, output_path: str) -> str | None:
    """X の「昨日の答え合わせ」に付ける画像（1200×675、2026-12-18 本人「Xに投稿するのよ」）。
    危険艇速報・万舟警報の上位10件の結果と、注目選手（◎○▲・万舟の注目）の1着・3着以内。"""
    if not summary or not summary.get("boat1_total"):
        return None
    try:
        from PIL import Image, ImageDraw
        from x_image import _get_font
        import math
        w, h = 1200, 675
        img = Image.new("RGB", (w, h), BG)
        d = ImageDraw.Draw(img)
        for y0, col in ((h - 64, WAVE1), (h - 32, WAVE2)):
            pts = [(x, y0 + 9 * math.sin(x / 80 * math.pi)) for x in range(0, w + 1, 8)]
            d.polygon(pts + [(w, h), (0, h)], fill=col)
        if os.path.exists(CHAR):
            ch = Image.open(CHAR).convert("RGB")
            ch_h = int(h * 0.80)
            ch = ch.resize((int(ch.width * ch_h / ch.height), ch_h), Image.LANCZOS)
            mask = Image.new("L", ch.size, 255)
            for x in range(110):
                mask.paste(int(255 * x / 110), (x, 0, x + 1, ch.height))
            img.paste(ch, (w - ch.width + 90, h - ch.height), mask)
        GRAY = (90, 81, 112)
        WHITE = (255, 255, 255)
        x0 = 52
        dd = summary.get("date_disp", "")
        try:
            mm, dy = (int(v) for v in dd.split("/"))
            dd = f"{mm}月{dy}日"
        except Exception:  # noqa: BLE001
            pass
        d.text((x0, 34), "1マーク朝刊", font=_get_font(26, bold=True), fill=NAVY)
        d.text((x0, 72), f"{dd}の答え合わせ", font=_get_font(48, bold=True), fill=ORANGE_D)

        def pill(x, y, text, fill):
            f = _get_font(26, bold=True)
            tw = d.textlength(text, font=f)
            d.rounded_rectangle((x, y, x + tw + 30, y + 42), radius=21, fill=fill)
            d.text((x + 15, y + 6), text, font=f, fill=WHITE)
            return x + tw + 44

        f_big = _get_font(34, bold=True)
        f_row = _get_font(30, bold=True)
        f_num = _get_font(30)
        y = 160
        x = pill(x0, y, "危険艇速報 上位10件", NAVY)
        d.text((x, y + 2), f"1号艇が負けた {summary['boat1_flew']}/{summary['boat1_total']}", font=f_big, fill=NAVY)
        y += 60
        marks = ((summary.get("danger_marks") or {}).get("top10") or {})
        if marks:
            cols = (x0 + 30, x0 + 110, x0 + 400)
            d.text((cols[1], y), "1着", font=_get_font(24, bold=True), fill=GRAY)
            d.text((cols[2], y), "3着以内", font=_get_font(24, bold=True), fill=GRAY)
            y += 34
            for mk in ("◎", "○", "▲"):
                m = marks.get(mk)
                if not m or not m.get("n"):
                    continue
                d.text((cols[0], y), mk, font=f_row, fill=ORANGE_D)
                d.text((cols[1], y), f"{m['win']}/{m['n']}", font=f_row, fill=NAVY)
                d.text((cols[1] + 92, y + 2), f"（{m['win_rate']:.0f}%）", font=f_num, fill=GRAY)
                d.text((cols[2], y), f"{m['top3']}/{m['n']}", font=f_row, fill=NAVY)
                d.text((cols[2] + 92, y + 2), f"（{m['top3_rate']:.0f}%）", font=f_num, fill=GRAY)
                y += 44
        y += 22
        if summary.get("manshuu_total"):
            x = pill(x0, y, "万舟警報 上位10件", ORANGE_D)
            d.text((x, y + 2), f"50倍以上 {summary['manshuu_count']}/{summary['manshuu_total']}", font=f_big, fill=NAVY)
            y += 60
            k = ((summary.get("manshuu_key") or {}).get("top10") or {})
            if k.get("n"):
                d.text((x0 + 30, y), "注目選手", font=_get_font(26, bold=True), fill=GRAY)
                d.text((x0 + 170, y - 2), f"1着 {k['win']}/{k['n']}　3着以内 {k['top3']}/{k['n']}",
                       font=f_row, fill=NAVY)
        img.save(output_path, quality=92)
        log.info("[答え合わせ画像] 保存: %s", output_path)
        return output_path
    except Exception as e:  # noqa: BLE001
        log.warning("[答え合わせ画像] 作れなかった: %s", e)
        return None


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    generate_midashi(sys.argv[1] if len(sys.argv) > 1 else "20261216", "midashi.jpg")


# ── 前日の注目選手（◎○▲）の結果の画像（2026-12-22 本人「前日の朝刊の注目選手(◎〇▲)とそのレースの結果と配当を
#    画像でメールで送るようにできる？文字だと文字数制限の関係であまり載せられない」）──
VENUE_NAMES = {1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖", 7: "蒲郡", 8: "常滑",
               9: "津", 10: "三国", 11: "びわこ", 12: "住之江", 13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島",
               17: "宮島", 18: "徳山", 19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村"}
# 艇の色（1白 2黒 3赤 4青 5黄 6緑）と文字の色
LANE_COLORS = {1: ((255, 255, 255), (20, 20, 20)), 2: ((30, 30, 30), (255, 255, 255)),
               3: ((214, 40, 40), (255, 255, 255)), 4: ((30, 90, 200), (255, 255, 255)),
               5: ((245, 200, 20), (20, 20, 20)), 6: ((30, 150, 70), (255, 255, 255))}
MARKS_PER_IMAGE = 10
MARKS_MAX_IMAGES = 4   # X の1投稿に付けられる枚数


def marks_result_rows(paper: dict, k: dict) -> list[dict]:
    """前日の紙面の危険な1号艇（記事に載ったレース、順位順）の ◎○▲ と結果。結果の無いレースは外す。"""
    races = (k or {}).get("races") or {}
    rows = []
    items = sorted((paper or {}).get("danger_marks") or [], key=lambda x: x.get("rank", 999))
    # 新聞の記事に載ったレースだけ（12/22 本人「40レース分もいらない 朝刊に載ってないし」）。
    # 載ったかの印（shown）が無い古い日は、記事の上限の20件まで。
    if any("shown" in it for it in items):
        items = [it for it in items if it.get("shown")]
    else:
        items = items[:20]
    for it in items:
        key = (int(it.get("venue_num", 0)), int(it.get("race", 0)))
        r = races.get(key)
        if not r or r.get("winner") is None:
            continue
        top3 = [int(x) for x in (r.get("top3") or [])[:3]]
        marks = [(m["mark"], int(m["lane"])) for m in it.get("marks") or []]
        rows.append({"rank": it.get("rank"), "venue": VENUE_NAMES.get(key[0], str(key[0])), "race": key[1],
                     "marks": marks, "top3": top3, "payout": int(r.get("payout") or 0)})
    return rows


def ranking_result_rows(paper: dict, k: dict) -> list[dict]:
    """前日の注目ランキング（上位10、順位どおり）の ◎○▲ と結果。◎○▲ は危険な1号艇の記録から引く。"""
    races = (k or {}).get("races") or {}
    marks_by = {(int(it.get("venue_num", 0)), int(it.get("race", 0))): it.get("marks") or []
                for it in (paper or {}).get("danger_marks") or []}
    rows = []
    for i, it in enumerate(((paper or {}).get("ranking") or [])[:10], 1):
        key = (int(it.get("venue_num", 0)), int(it.get("race", 0)))
        r = races.get(key)
        if not r or r.get("winner") is None:
            continue
        rows.append({"rank": i, "venue": VENUE_NAMES.get(key[0], str(key[0])), "race": key[1],
                     "marks": [(x["mark"], int(x["lane"])) for x in marks_by.get(key, [])],
                     "top3": [int(x) for x in (r.get("top3") or [])[:3]], "payout": int(r.get("payout") or 0)})
    return rows


def generate_marks_results(rows: list[dict], date_disp: str, output_prefix: str,
                           heading: str = "危険な1号艇") -> list[str]:
    """10レースずつの画像（最大4枚）。作れたパスのリスト（作れなければ空。朝刊の送信は止めない）。"""
    if not rows:
        return []
    paths = []
    try:
        from PIL import Image, ImageDraw
        from x_image import _get_font
        rows = rows[:MARKS_PER_IMAGE * MARKS_MAX_IMAGES]
        pages = [rows[i:i + MARKS_PER_IMAGE] for i in range(0, len(rows), MARKS_PER_IMAGE)][:MARKS_MAX_IMAGES]
        n_win = sum(1 for r in rows if r["marks"] and r["top3"] and r["marks"][0][1] == r["top3"][0])
        n_any = sum(1 for r in rows if r["top3"] and any(l == r["top3"][0] for _, l in r["marks"]))
        GRAY, WHITE, GOLD, PALE = (90, 81, 112), (255, 255, 255), (255, 196, 40), (150, 200, 240)
        try:
            mm, dy = (int(v) for v in date_disp.split("/"))
            dd = f"{mm}月{dy}日"
        except Exception:  # noqa: BLE001
            dd = date_disp
        for pi, page in enumerate(pages):
            w, row_h, top = 1200, 62, 190
            h = top + row_h * len(page) + 70
            img = Image.new("RGB", (w, h), BG)
            d = ImageDraw.Draw(img)
            d.text((44, 26), "1マーク朝刊", font=_get_font(26, bold=True), fill=NAVY)
            title = f"{dd}の{heading}の結果"
            if len(pages) > 1:
                title += f"（{pi + 1}/{len(pages)}）"
            d.text((44, 60), title, font=_get_font(44, bold=True), fill=ORANGE_D)
            d.text((44, 120), f"{heading} {len(rows)}レース　注目選手 ◎が1着 {n_win}　◎○▲のどれかが1着 {n_any}",
                   font=_get_font(26, bold=True), fill=NAVY)
            cols = {"rank": 44, "race": 120, "marks": 330, "result": 700, "pay": 1150}
            fh = _get_font(22, bold=True)
            y = top - 34
            d.text((cols["rank"], y), "順位", font=fh, fill=GRAY)
            d.text((cols["race"], y), "レース", font=fh, fill=GRAY)
            d.text((cols["marks"], y), "注目選手", font=fh, fill=GRAY)
            d.text((cols["result"], y), "結果（1-2-3着）", font=fh, fill=GRAY)
            d.text((cols["pay"] - d.textlength("3連単", font=fh), y), "3連単", font=fh, fill=GRAY)
            f_row, f_lane, f_mark = _get_font(30, bold=True), _get_font(26, bold=True), _get_font(24, bold=True)

            def lane_chip(x, yy, lane, ring=None):
                bg, fg = LANE_COLORS.get(lane, ((200, 200, 200), (0, 0, 0)))
                if ring:
                    d.ellipse((x - 5, yy - 5, x + 47, yy + 47), fill=ring)
                d.ellipse((x, yy, x + 42, yy + 42), fill=bg, outline=(120, 120, 120))
                t = str(lane)
                d.text((x + 21 - d.textlength(t, font=f_lane) / 2, yy + 5), t, font=f_lane, fill=fg)

            for i, r in enumerate(page):
                yy = top + i * row_h
                if i % 2 == 0:
                    d.rectangle((24, yy - 8, w - 24, yy + row_h - 8), fill=(250, 236, 220))
                win = r["top3"][0] if r["top3"] else None
                d.text((cols["rank"], yy + 6), f"{r['rank']}", font=f_row, fill=NAVY)
                d.text((cols["race"], yy + 6), f"{r['venue']}{r['race']}R", font=f_row, fill=NAVY)
                x = cols["marks"]
                for mk, lane in r["marks"][:3]:
                    ring = GOLD if lane == win else (PALE if lane in r["top3"] else None)
                    d.text((x, yy + 9), mk, font=f_mark, fill=ORANGE_D)
                    lane_chip(x + 30, yy + 2, lane, ring)
                    x += 120
                x = cols["result"]
                for j, lane in enumerate(r["top3"]):
                    lane_chip(x, yy + 2, lane)
                    x += 50
                    if j < len(r["top3"]) - 1:
                        d.text((x - 4, yy + 6), "-", font=f_row, fill=GRAY)
                        x += 18
                pay = f"{r['payout']:,}円"
                d.text((cols["pay"] - d.textlength(pay, font=f_row), yy + 6), pay, font=f_row,
                       fill=ORANGE_D if r["payout"] >= 10000 else NAVY)
            note = "金のわく＝その印の艇が1着　水色のわく＝2・3着　オレンジの配当＝万舟"
            d.text((44, h - 50), note, font=_get_font(22), fill=GRAY)
            path = f"{output_prefix}_{pi + 1}.jpg"
            img.save(path, quality=92)
            paths.append(path)
    except Exception as e:  # noqa: BLE001
        log.warning("[注目選手の結果画像] 作れない: %s", e)
    return paths

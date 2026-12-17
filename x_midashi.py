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


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    generate_midashi(sys.argv[1] if len(sys.argv) > 1 else "20261216", "midashi.jpg")

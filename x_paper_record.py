#!/usr/bin/env python3
"""
x_paper_record.py ── 新聞（1マーク朝刊）の実績を、毎日の紙面の記録（daily_stats.json）と公式 K で集計する。

【2026-12-20】週間レポートと実績ページは、荒れ検知の記録（hit_record.csv。7月から保存されていない）を
読んでいたため、ずっと「0件・データなし」と表示されていた（本人「週間レポートと実績ページがちゃんと
表示されないの直せる？」）。毎朝の答え合わせ（x_paper_check）と同じ材料で集計し直す。

- 結果は asahi-ai-data の K だけを読む（公式サイトへは取りに行かない。無い日は数えない）。
- 数えるもの：危険な1号艇（上位10・全掲載）の1号艇の負け、万舟警報（上位10）の万舟、
  注目選手（◎○▲）の1着・3着以内、AIランキング上位10の1号艇の負けと配当。
"""
from __future__ import annotations

import html
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

import x_paper_check as PC

log = logging.getLogger(__name__)
JST = timezone(timedelta(hours=9))
VENUE_NAMES = {1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖", 7: "蒲郡", 8: "常滑",
               9: "津", 10: "三国", 11: "びわこ", 12: "住之江", 13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島",
               17: "宮島", 18: "徳山", 19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村"}


def _days_back(end: str, n: int) -> list[str]:
    d = datetime.strptime(end, "%Y%m%d")
    return [(d - timedelta(days=i)).strftime("%Y%m%d") for i in range(n)][::-1]


def _load_stats(path: str = PC.DAILY_STATS_JSON) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        log.warning("[実績] %s を読めない: %s", path, e)
        return {}


def _k_from_data(ymd: str) -> Optional[dict]:
    """asahi-ai-data の K だけ（手元の写しがあればそれ）。公式サイトには行かない。"""
    path = os.path.join(PC.K_CACHE_DIR, f"K{ymd}.TXT")
    txt = None
    if os.path.exists(path):
        with open(path, "rb") as f:
            txt = f.read()
    else:
        from x_kresults import fetch_k_from_data
        txt = fetch_k_from_data(ymd)
        if txt:
            os.makedirs(PC.K_CACHE_DIR, exist_ok=True)
            with open(path, "wb") as f:
                f.write(txt)
    if not txt:
        return None
    try:
        return PC.parse_k_results(txt, ymd)
    except Exception as e:  # noqa: BLE001
        log.warning("[実績] K を読めない（%s）: %s", ymd, type(e).__name__)
        return None


def day_record(ymd: str, paper: Optional[dict], k: Optional[dict]) -> Optional[dict]:
    """1日分。紙面か結果が無い日は None。"""
    if not paper or paper.get("invalid") or not k or not k.get("races"):
        return None
    res = PC.check_day(ymd, paper, k)
    if res.get("status") != "ok" or not res["danger_top10"]["done"]:
        return None
    races = k["races"]
    ranking = []
    for i, it in enumerate((paper.get("ranking") or [])[:10], 1):
        key = (int(it.get("venue_num", 0)), int(it.get("race", 0)))
        r = races.get(key)
        if not r or r.get("winner") is None:
            continue
        ranking.append({"rank": i, "venue": VENUE_NAMES.get(key[0], str(key[0])), "race": key[1],
                        "result": "-".join(str(x) for x in (r.get("top3") or [])[:3]),
                        "payout": int(r.get("payout") or 0), "flew": r["winner"] != 1})
    return {"date": ymd, "date_disp": res["date_disp"], "danger_top10": res["danger_top10"],
            "danger_all": res["danger_all"], "manshuu_top10": res["manshuu_top10"],
            "marks": (res.get("danger_marks") or {}).get("top10") or {},
            "base": res["base"], "ranking": ranking}


# 新聞の危険な1号艇・万舟警報の並びが新しいモデルになった日（main f40f642、12/10 の新聞から）。
# それより前は古いルールの紙面なので、実績には数えない（本人 12/21「旧モデルの分を含むので消すか…」）。
MODEL_START = "20261210"


def collect(end: str, days: int, stats: Optional[dict] = None,
            k_loader: Callable[[str], Optional[dict]] = _k_from_data) -> list[dict]:
    stats = _load_stats() if stats is None else stats
    out = []
    for ymd in _days_back(end, days):
        if ymd < MODEL_START:
            continue
        paper = stats.get(ymd)
        if not paper:
            continue
        rec = day_record(ymd, paper, k_loader(ymd))
        if rec:
            out.append(rec)
    return out


def _sum(recs: list[dict], key: str) -> tuple[int, int]:
    return sum(r[key]["hit"] for r in recs), sum(r[key]["done"] for r in recs)


def summarize(recs: list[dict]) -> dict:
    dh, dn = _sum(recs, "danger_top10")
    ah, an = _sum(recs, "danger_all")
    mh, mn = _sum(recs, "manshuu_top10")
    marks: dict = {}
    for r in recs:
        for m, v in r["marks"].items():
            a = marks.setdefault(m, {"n": 0, "win": 0, "top3": 0})
            a["n"] += v["n"]; a["win"] += v["win"]; a["top3"] += v["top3"]
    base_l = [(r["base"]["boat1_lost_rate"], r["base"]["races"]) for r in recs if r["base"]["boat1_lost_rate"] is not None]
    base_m = [(r["base"]["manshuu_rate"], r["base"]["races"]) for r in recs if r["base"]["manshuu_rate"] is not None]
    wavg = lambda xs: round(sum(a * b for a, b in xs) / sum(b for a, b in xs), 1) if xs and sum(b for a, b in xs) else None
    rk = [x for r in recs for x in r["ranking"]]
    best = max(rk, key=lambda x: x["payout"], default=None)
    best_date = next((r["date_disp"] for r in recs for x in r["ranking"] if x is best), "")
    return {
        "days": len(recs),
        "danger": {"hit": dh, "done": dn, "rate": PC._rate(dh, dn)},
        "danger_all": {"hit": ah, "done": an, "rate": PC._rate(ah, an)},
        "manshuu": {"hit": mh, "done": mn, "rate": PC._rate(mh, mn)},
        "base_lost": wavg(base_l), "base_manshuu": wavg(base_m),
        "marks": {m: {**a, "win_rate": PC._rate(a["win"], a["n"]), "top3_rate": PC._rate(a["top3"], a["n"])}
                  for m, a in marks.items()},
        "ranking": {"n": len(rk), "flew": sum(x["flew"] for x in rk),
                    "flew_rate": PC._rate(sum(x["flew"] for x in rk), len(rk)),
                    "avg_payout": int(sum(x["payout"] for x in rk) / len(rk)) if rk else 0,
                    "best": best, "best_date": best_date},
    }


# ── 表示 ──────────────────────────────────────────────────

def _p(x) -> str:
    return "—" if x is None else f"{x:.1f}%"


def _mark_frac(v: Optional[dict]) -> str:
    return f"{v['win']}/{v['n']}" if v else "—"


def _frac(d: dict) -> str:
    return f'{d["hit"]}/{d["done"]}' if d["done"] else "—"


CSS = """
:root{--bg:#0d0f1a;--card:#161a2e;--line:#2a3050;--text:#e8eaf6;--sub:#9aa3c7;--acc:#4fc3f7;--good:#66bb6a;--warn:#ffb74d}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:'Hiragino Sans','Noto Sans JP','Meiryo',sans-serif;line-height:1.6}
.wrap{max-width:760px;margin:0 auto;padding:20px 16px 40px}
h1{font-size:24px;margin:0;color:var(--acc);text-align:center}
.meta{text-align:center;color:var(--sub);font-size:13px;margin:4px 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:14px}
.card h2{font-size:17px;margin:0 0 10px;color:var(--acc)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.kpi{background:#10142a;border-radius:10px;padding:12px;text-align:center}
.kpi .v{font-size:26px;font-weight:700}.kpi .l{font-size:12px;color:var(--sub)}.kpi .s{font-size:12px;color:var(--sub)}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:7px 6px;border-bottom:1px solid var(--line);text-align:center}
th{color:var(--sub);font-weight:500;font-size:12px}td.l,th.l{text-align:left}
.up{color:var(--good)}.note{font-size:12px;color:var(--sub);margin-top:8px}
"""


def render_html(target: str, periods: dict, daily: list[dict], public: bool = False) -> str:
    """periods: {"今日": summary, "7日": ..., "30日": ..., "12/10から": ...}。daily: 新しい順の日ごとの記録。"""
    today = periods.get("今日") or {}
    t_disp = f"{target[4:6]}/{target[6:8]}"
    gen = datetime.now(JST).strftime("%m/%d %H:%M")

    def kpi(v, l, s=""):
        return f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div><div class="s">{s}</div></div>'

    if today.get("days"):
        d, m = today["danger"], today["manshuu"]
        top = (kpi(_frac(d), "危険な1号艇 上位10", f'1号艇が負け {_p(d["rate"])}（全レース {_p(today["base_lost"])}）')
               + kpi(_frac(m), "万舟警報 上位10", f'万舟 {_p(m["rate"])}（全レース {_p(today["base_manshuu"])}）'))
        mk = today["marks"].get("◎")
        if mk:
            top += kpi(f'{mk["win"]}/{mk["n"]}', "◎の1着（上位10）", f'3着以内 {_p(mk["top3_rate"])}')
        today_html = f'<div class="kpis">{top}</div>'
    else:
        today_html = '<p class="note">この日の結果はまだありません（結果がそろった翌朝に集計します）。</p>'

    rows = []
    for label, s in periods.items():
        if not s or not s.get("days"):
            rows.append(f'<tr><td class="l">{label}</td><td colspan="5">—</td></tr>')
            continue
        mk = s["marks"].get("◎") or {}
        rows.append(
            f'<tr><td class="l">{label}（{s["days"]}日）</td>'
            f'<td>{_p(s["danger"]["rate"])}<br><small>{_frac(s["danger"])}</small></td>'
            f'<td>{_p(s["base_lost"])}</td>'
            f'<td>{_p(s["manshuu"]["rate"])}<br><small>{_frac(s["manshuu"])}</small></td>'
            f'<td>{_p(s["base_manshuu"])}</td>'
            f'<td>{_p(mk.get("win_rate"))}</td></tr>')
    period_html = ('<table><tr><th class="l">期間</th><th>危険な1号艇<br>1号艇が負け</th><th>全レース</th>'
                   '<th>万舟警報<br>万舟</th><th>全レース</th><th>◎の1着</th></tr>' + "".join(rows) + '</table>'
                   '<p class="note">危険な1号艇・万舟警報は、それぞれ紙面の上位10レース。「全レース」は、紙面に載せていないレースも含めた、その日に行われた全部のレースでの割合（くらべる目安）。'
                   f'{MODEL_START[4:6]}/{MODEL_START[6:8]}（今のAIの紙面になった日）より前は数えていません。</p>')

    s30 = periods.get("30日") or {}
    mark_rows = "".join(
        f'<tr><td>{m}</td><td>{v["n"]}</td><td>{_p(v["win_rate"])}</td><td>{_p(v["top3_rate"])}</td></tr>'
        for m, v in sorted((s30.get("marks") or {}).items(), key=lambda kv: "◎○▲".find(kv[0])))
    marks_html = ('<table><tr><th>印</th><th>レース</th><th>1着</th><th>3着以内</th></tr>' + mark_rows + '</table>'
                  if mark_rows else '<p class="note">データなし</p>')

    rk_today = daily[0]["ranking"] if daily and daily[0]["date"] == target else []
    rk_rows = "".join(
        f'<tr><td>{x["rank"]}位</td><td class="l">{html.escape(x["venue"])}{x["race"]}R</td><td>{x["result"]}</td>'
        f'<td>{x["payout"]:,}円</td><td>{"○" if x["flew"] else ""}</td></tr>' for x in rk_today)
    rk_html = ('<table><tr><th>順位</th><th class="l">レース</th><th>結果</th><th>3連単</th><th>1号艇が負け</th></tr>'
               + rk_rows + '</table>') if rk_rows else '<p class="note">データなし</p>'

    day_rows = "".join(
        f'<tr><td class="l">{r["date_disp"]}</td><td>{_frac(r["danger_top10"])}</td><td>{_frac(r["manshuu_top10"])}</td>'
        f'<td>{_mark_frac(r["marks"].get("◎"))}</td>'
        f'<td>{max((x["payout"] for x in r["ranking"]), default=0):,}円</td></tr>' for r in daily[:14])
    day_html = ('<table><tr><th class="l">日付</th><th>危険な1号艇<br>1号艇が負け</th><th>万舟警報<br>万舟</th>'
                '<th>◎の1着</th><th>AIランキング<br>最高配当</th></tr>' + day_rows + '</table>') if day_rows else '<p class="note">データなし</p>'

    title = "実績ページ" + ("" if public else "（詳細）")
    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} {t_disp}</title><style>{CSS}</style></head>
<body><div class="wrap">
<h1>📊 {title}</h1><div class="meta">{t_disp}分 ／ 作成 {gen} ／ 公式の競走成績で答え合わせ</div>
<div class="card"><h2>{t_disp} の結果</h2>{today_html}</div>
<div class="card"><h2>期間ごとの成績</h2>{period_html}</div>
<div class="card"><h2>注目選手（◎○▲）の成績（30日）</h2>{marks_html}
<p class="note">危険な1号艇の上位10レースの注目選手。</p></div>
<div class="card"><h2>{t_disp} のAIランキング</h2>{rk_html}</div>
<div class="card"><h2>日ごとの成績（直近14日）</h2>{day_html}</div>
<div class="meta">1マーク朝刊</div>
</div></body></html>"""


def build_periods(target: str, stats: Optional[dict] = None, k_loader=_k_from_data) -> tuple[dict, list[dict]]:
    recs = collect(target, 90, stats, k_loader)
    by = {r["date"]: r for r in recs}
    def within(n):
        return [by[d] for d in _days_back(target, n) if d in by]
    since = f"{MODEL_START[4:6]}/{MODEL_START[6:8]}"
    periods = {"今日": summarize(within(1)), "7日": summarize(within(7)),
               "30日": summarize(within(30)), f"{since}から": summarize(recs)}
    return periods, sorted(recs, key=lambda r: r["date"], reverse=True)


# ── 週間レポートの画像 ────────────────────────────────────

def weekly_image(week: dict, daily: list[dict], since: str, to: str, path: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    W, H = 1200, 800
    BG, CARD, HEAD = (14, 16, 28), (28, 32, 56), (26, 35, 126)
    WHITE, SUB, ACC, GOOD = (240, 242, 250), (160, 168, 200), (79, 195, 247), (102, 187, 106)

    def font(size, bold=False):
        names = (["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"] if bold else
                 ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]) + [
            "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"]
        for p in names:
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, size)
                except Exception:  # noqa: BLE001
                    pass
        return ImageFont.load_default()

    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)

    def center(text, x0, x1, y, f, col):
        w = dr.textlength(text, font=f)
        dr.text((x0 + (x1 - x0 - w) / 2, y), text, font=f, fill=col)

    dr.rectangle([0, 0, W, 104], fill=HEAD)
    center(f"週間レポート  {since}〜{to}", 0, W, 8, font(40, True), WHITE)
    center("1マーク朝刊の答え合わせ（公式の競走成績）", 0, W, 70, font(20), SUB)

    cards = []
    d, m = week["danger"], week["manshuu"]
    cards.append(("危険な1号艇（上位10）", _p(d["rate"]), f'1号艇が負け {_frac(d)}', f'全レース {_p(week["base_lost"])}'))
    cards.append(("万舟警報（上位10）", _p(m["rate"]), f'万舟 {_frac(m)}', f'全レース {_p(week["base_manshuu"])}'))
    mk = week["marks"].get("◎") or {}
    cards.append(("◎の1着", _p(mk.get("win_rate")), f'{mk.get("win", 0)}/{mk.get("n", 0)}', f'3着以内 {_p(mk.get("top3_rate"))}'))
    gap, cw, ch, top = 24, (W - 24 * 4) // 3, 210, 120
    for i, (t, v, s1, s2) in enumerate(cards):
        x0 = gap + i * (cw + gap)
        dr.rounded_rectangle([x0, top, x0 + cw, top + ch], 14, fill=CARD)
        center(t, x0, x0 + cw, top + 14, font(24, True), SUB)
        center(v, x0, x0 + cw, top + 52, font(64, True), ACC)
        center(s1, x0, x0 + cw, top + 136, font(24), WHITE)
        center(s2, x0, x0 + cw, top + 170, font(20), SUB)

    # 日別
    y0 = top + ch + 24
    dr.rounded_rectangle([gap, y0, W - gap, H - 70], 14, fill=CARD)
    cols = [("日付", 90), ("危険な1号艇", 330), ("万舟警報", 560), ("◎の1着", 770), ("AIランキング最高配当", 1010)]
    fh, fr = font(20, True), font(22)
    for name, x in cols:
        center(name, x - 110, x + 110, y0 + 14, fh, SUB)
    rows = sorted(daily, key=lambda r: r["date"])[-7:]
    for j, r in enumerate(rows):
        y = y0 + 50 + j * 38
        mkr = r["marks"].get("◎")
        vals = [r["date_disp"], _frac(r["danger_top10"]), _frac(r["manshuu_top10"]),
                f'{mkr["win"]}/{mkr["n"]}' if mkr else "—",
                f'{max((x["payout"] for x in r["ranking"]), default=0):,}円']
        for (name, x), v in zip(cols, vals):
            center(v, x - 110, x + 110, y, fr, WHITE)
    best = week["ranking"].get("best")
    foot = (f'週の最高配当  {week["ranking"]["best_date"]} {best["venue"]}{best["race"]}R  {best["payout"]:,}円'
            if best else "1マーク朝刊")
    center(foot, 0, W, H - 54, font(24, True), GOOD)
    img.save(path)


def weekly_text(week: dict, since: str, to: str) -> str:
    d, m = week["danger"], week["manshuu"]
    mk = week["marks"].get("◎") or {}
    lines = [f"📊【週間レポート {since}〜{to}】", "",
             "━━ 危険な1号艇（上位10）━━",
             f"1号艇が負け：{_frac(d)}（{_p(d['rate'])}）", f"全レースでは {_p(week['base_lost'])}", "",
             "━━ 万舟警報（上位10）━━",
             f"万舟：{_frac(m)}（{_p(m['rate'])}）", f"全レースでは {_p(week['base_manshuu'])}", "",
             "━━ 注目選手 ◎ ━━",
             f"1着：{mk.get('win', 0)}/{mk.get('n', 0)}（{_p(mk.get('win_rate'))}）・3着以内 {_p(mk.get('top3_rate'))}"]
    best = week["ranking"].get("best")
    if best:
        lines += ["", f"🏆 AIランキングの週の最高配当：{week['ranking']['best_date']} {best['venue']}{best['race']}R {best['payout']:,}円"]
    lines += ["", "#競艇 #ボートレース #競艇予想 #1マーク朝刊"]
    return "\n".join(lines)


# ── メール ────────────────────────────────────────────────

def send_mail(subject: str, body: str, attachments: list[tuple[str, str, str]], mail_to: str,
              dry_run: bool = False) -> bool:
    """attachments: [(パス, MIME の主type, 副type)]"""
    import smtplib
    from email import encoders
    from email.mime.base import MIMEBase
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText
    if dry_run:
        print("=" * 60)
        print(f"[DRY RUN] 件名: {subject}")
        print(body)
        print("=" * 60)
        return True
    addr, pw = os.getenv("GMAIL_ADDRESS", ""), os.getenv("GMAIL_APP_PASS", "")
    if not addr or not pw:
        log.error("GMAIL_ADDRESS / GMAIL_APP_PASS が未設定")
        return False
    msg = MIMEMultipart()
    msg["Subject"], msg["From"], msg["To"] = subject, addr, mail_to
    msg.attach(MIMEText(body, "plain", "utf-8"))
    for path, main, sub in attachments:
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                part = MIMEBase(main, sub)
                part.set_payload(f.read())
            encoders.encode_base64(part)
            part.add_header("Content-Disposition", "attachment", filename=os.path.basename(path))
            msg.attach(part)
    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as smtp:
            smtp.ehlo(); smtp.starttls()
            smtp.login(addr, pw)
            smtp.sendmail(addr, mail_to, msg.as_string())
        log.info("[送信] 成功: %s", subject)
        return True
    except smtplib.SMTPException as e:
        log.error("[送信] 失敗: %s", e)
        return False


def results_pages(target: str, mail_to: str, dry_run: bool = False, public: bool = True) -> bool:
    """実績ページ（詳細・公開用）を作って送る。"""
    periods, daily = build_periods(target)
    t = f"{target[4:6]}/{target[6:8]}"
    with open("results.html", "w", encoding="utf-8") as f:
        f.write(render_html(target, periods, daily, public=False))
    log.info("[実績] HTML保存: results.html（%d日分）", len(daily))
    today, s7 = periods["今日"], periods["7日"]
    def line(s, label):
        if not s.get("days"):
            return f"{label}：結果なし"
        return (f"{label}：危険な1号艇 {_frac(s['danger'])}（{_p(s['danger']['rate'])}）"
                f"・万舟警報 {_frac(s['manshuu'])}（{_p(s['manshuu']['rate'])}）")
    body = (f"実績ページ {t} を添付します（公式の競走成績で答え合わせ）。\n\n"
            f"{line(today, t)}\n{line(s7, '直近7日')}\n{line(periods['30日'], '直近30日')}\n")
    ok = send_mail(f"📊 実績ページ {t}", body, [("results.html", "text", "html")], mail_to, dry_run)
    if public:
        with open("ai_result_public.html", "w", encoding="utf-8") as f:
            f.write(render_html(target, periods, daily, public=True))
        log.info("[公開用実績] HTML保存: ai_result_public.html")
        send_mail(f"📊 【公開用】実績ページ {t}", body + "\nX・noteでの公開用にご利用ください。\n",
                  [("ai_result_public.html", "application", "octet-stream")], mail_to, dry_run)
    return ok


def weekly_report(mail_to: str, dry_run: bool = False, end: Optional[str] = None,
                  image_path: str = "weekly_report.png") -> bool:
    """週間レポート（前の日までの7日）。"""
    end = end or (datetime.now(JST) - timedelta(days=1)).strftime("%Y%m%d")
    recs = collect(end, 7)
    days = _days_back(end, 7)
    since, to = f"{days[0][4:6]}/{days[0][6:8]}", f"{end[4:6]}/{end[6:8]}"
    week = summarize(recs)
    log.info("[週次] %d日分 危険な1号艇 %s 万舟警報 %s", week["days"], _frac(week["danger"]), _frac(week["manshuu"]))
    try:
        weekly_image(week, recs, since, to, image_path)
        log.info("[週次] 画像保存: %s", image_path)
    except Exception as e:  # noqa: BLE001
        log.warning("[週次] 画像生成失敗: %s", e)
    text = weekly_text(week, since, to)
    body = text + "\n\n" + "=" * 50 + "\n▶ X投稿用テキスト（コピペ用）\n\n" + text
    subject = (f"📊 週間レポート {since}〜{to} 危険な1号艇 {_p(week['danger']['rate'])}"
               f"・万舟警報 {_p(week['manshuu']['rate'])}")
    return send_mail(subject, body, [(image_path, "image", "png")], mail_to, dry_run)

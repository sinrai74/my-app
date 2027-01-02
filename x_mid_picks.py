"""新聞の「中穴10点」（2027-01-02 本人「いいよ」）。20倍以上が付きそうな目だけで10点を組む。

選び方：朝の予測（3連単120通り）のうち、0.75÷確率 が20倍以上の目だけを残し、確率の高い順に10点。
その10点の確率の合計が大きい順に1日10レース。
検証（新しいAI・1日10R）：的中 2025年 30.7%・2026年 30.5%、当たりの配当の真ん中 約2,450円、回収率 82〜84%（Project 132b）。
新しいAIに切り替わる 2027-02-01 の新聞から出す。公式サイトへのアクセスはしない。公開ログに買い目を出さない。
"""
from __future__ import annotations

import html
import itertools
import json
from datetime import date, timedelta

START = "20270201"
PRIVATE_START = "20270103"   # 本人宛てのメールにだけ出す日（2027-01-02 23:30 本人「よろしく」。新聞に載る START の前日まで）
N_RACES = 10
N_PICKS = 10
MIN_ODDS = 20
COMBOS = ["-".join(map(str, p)) for p in itertools.permutations(range(1, 7), 3)]


def pick_mid(lines: list[str], date_str: str) -> list[dict]:
    from x_watch_races import VENUE_NAMES
    out = {}
    for line in lines:
        try:
            x = json.loads(line)
            t = [float(v) for v in (x.get("tri") or [])]
        except Exception:  # noqa: BLE001
            continue
        rid = str(x.get("race_id", ""))
        cl = x.get("race_closed_at")
        if rid[:8] != date_str or len(t) != 120 or not sum(t) > 0:
            continue
        if cl and str(x.get("prediction_cutoff_at", ""))[:19].replace("T", " ") >= cl:
            continue
        s = sum(t)
        c = sorted(((v / s, COMBOS[i]) for i, v in enumerate(t) if 0 < v / s <= 0.75 / MIN_ODDS), key=lambda a: (-a[0], a[1]))[:N_PICKS]
        if len(c) < N_PICKS:
            continue
        v = int(rid[8:10])
        out[rid] = {"rid": rid, "jcd": v, "venue": VENUE_NAMES.get(v, rid[8:10]), "race": int(rid[10:12]),
                    "close_time": str(x.get("deadline_time") or "")[:5], "picks": [b for _, b in c], "p": sum(a for a, _ in c)}
    top = sorted(out.values(), key=lambda r: (-r["p"], r["rid"]))[:N_RACES]
    return sorted(top, key=lambda r: (r["close_time"], r["rid"]))


def section_html(rows: list[dict], date_str: str) -> str:
    if not rows:
        return ""
    e = html.escape
    td = 'style="padding:6px 8px;border-bottom:1px solid rgba(128,128,128,.4);text-align:left;vertical-align:top"'
    body = "".join(
        f'<tr><td {td}>{e(r["close_time"])}</td><td {td}><b>{e(r["venue"])}{r["race"]}R</b></td>'
        f'<td {td}>{e("　".join(r["picks"][:5]))}<br>{e("　".join(r["picks"][5:]))}</td></tr>' for r in rows)
    return f"""
<section id="mid" style="break-inside:avoid;page-break-inside:avoid">
  <h2>🎯 中穴10点（{int(date_str[4:6])}月{int(date_str[6:])}日）</h2>
  <div class="section-comment">20倍以上が付きそうな3連単だけを10点にしぼりました。過去の検証では、約3レースに1本の的中で、当たったときの配当の真ん中は約2,400円でした。回収率は100%に届いていないので、買えば増えるものではありません。オッズは直前に変わります。</div>
  <table style="width:100%;border-collapse:collapse"><tr><th {td}>締切</th><th {td}>レース</th><th {td}>買い目（来やすい順）</th></tr>{body}</table>
</section>"""


def build_section(date_str: str) -> str:
    if date_str < START:
        return ""
    from x_watch_races import _preds
    raw = _preds(date_str)
    return section_html(pick_mid(raw.decode("utf-8").splitlines(), date_str), date_str) if raw else ""


def answer_text(rows: list[dict], races: dict, date_str: str) -> str:
    """races：x_paper_check.parse_k_results の races。中止・払戻なしは数えない。"""
    from x_post_set import TAGS, _fit
    done = [(r, k) for r in rows if (k := races.get((r["jcd"], r["race"])) or {}).get("payout") and k.get("trifecta")]
    if not done:
        return ""
    hit = [(r, k) for r, k in done if k["trifecta"] in r["picks"]]
    ls = [f"昨日({int(date_str[4:6])}/{int(date_str[6:])})の「中穴10点」の答え合わせ📝",
          f"{len(done)}レース中{len(hit)}レース的中（外れ{len(done) - len(hit)}）"]
    show = sorted(hit, key=lambda a: -a[1]["payout"])[:5]
    ls += [f"🎯{r['venue']}{r['race']}R {k['trifecta']} {k['payout']:,}円" for r, k in show]
    if not hit:
        ls.append("昨日は1本も届きませんでした。見直します💦")
    return _fit(ls, [TAGS])


def build_private_block(date_str: str) -> str:
    """本人宛てのメールの先頭に入れる一覧（新聞・X には出さない。旋回展示の記録用）。"""
    if not PRIVATE_START <= date_str < START:
        return ""
    from x_watch_races import _preds
    raw = _preds(date_str)
    rows = pick_mid(raw.decode("utf-8").splitlines(), date_str) if raw else []
    sep = "━━━━━━━━━━━━━━"
    day = f"{int(date_str[4:6])}月{int(date_str[6:])}日"
    ls = [sep, f"🎯 {day}の中穴10点（いとうさん用・記録用）", sep,
          "今のAIでは的中 約27%・回収率 68%なので、買わずに旋回展示の記録に使ってください。", ""]
    if not rows:
        ls += ["（朝の予測が読めなかったため、今日は出せません）", ""]
        return "\n".join(ls) + "\n"
    for r in rows:
        ls += [f"■ {r['close_time']}締切　{r['venue']}{r['race']}R", "　" + "　".join(r["picks"][:5]), "　" + "　".join(r["picks"][5:]), ""]
    ls += ["【記録の送り方】締切前に Claude へ。例：" + f"{rows[0]['venue']}{rows[0]['race']}R 良3 悪1（差が無ければ「全部普通」）", ""]
    try:
        a = build_answer(date_str, PRIVATE_START)
    except Exception:  # noqa: BLE001
        a = ""
    if a:
        ls += ["【昨日の中穴10点の結果】", "\n".join(x for x in a.split("\n") if not x.startswith("#")), ""]
    return "\n".join(ls) + "\n"


def build_answer(date_str: str, start: str | None = None) -> str:
    """昨日の分の答え合わせ（start 以降に載せた日だけ。既定は新聞に載せた日）。"""
    d = date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:])) - timedelta(days=1)
    y = f"{d:%Y%m%d}"
    if y < (start or START):
        return ""
    import x_paper_check
    from x_watch_races import _get
    raw = _get(f"predictions/{d:%Y}/{d:%Y-%m-%d}.jsonl")
    k = x_paper_check.fetch_k_text(y)
    if not raw or not k:
        return ""
    return answer_text(pick_mid(raw.decode("utf-8").splitlines(), y), x_paper_check.parse_k_results(k, y)["races"], y)

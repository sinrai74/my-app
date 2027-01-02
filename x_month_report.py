"""前の月の成績の X 投稿文（2027-01-02 本人「ひと月に1回前月の全体の結果」「直していい」）。

毎月1日の朝刊メールの投稿セットに入れる。悪い月も同じ形で出す。
読むのは保存してある新聞の記録（daily_stats.json）・公式 K・朝の予測（asahi-ai-data）だけで、公式サイトには取りに行かない。
"""
from __future__ import annotations

from datetime import date, timedelta

MANSHUU = 10000


def month_days(date_str: str) -> list[str]:
    """date_str の前の月の全部の日。"""
    end = date(int(date_str[:4]), int(date_str[4:6]), 1) - timedelta(days=1)
    return [f"{end:%Y%m}{d:02d}" for d in range(1, end.day + 1)]


def collect(days: list[str], get_k=None, get_paper=None, get_pred=None) -> dict:
    import x_calm_races as calm
    import x_paper_check as pc
    if get_k is None:
        from x_kresults import fetch_k_from_data as get_k
    get_paper = get_paper or pc.load_paper
    if get_pred is None:
        from x_watch_races import _get

        def get_pred(y):
            return _get(f"predictions/{y[:4]}/{y[:4]}-{y[4:6]}-{y[6:]}.jsonl")
    a = {"days": len(days), "danger": [0, 0], "manshuu": [0, 0], "calm": [0, 0], "lost": [0, 0], "base": [0, 0], "skip": []}

    def add(k, hit, n):
        a[k][0] += hit
        a[k][1] += n
    for y in days:
        txt = get_k(y)
        k = pc.parse_k_results(txt, y) if txt else None
        races = (k or {}).get("races") or {}
        won = [r for r in races.values() if r.get("winner") is not None]
        add("lost", sum(r["winner"] != 1 for r in won), len(won))
        paid = [r["payout"] for r in races.values() if r.get("payout")]
        add("base", sum(p >= MANSHUU for p in paid), len(paid))
        res = pc.check_day(y, get_paper(y), k)
        if res["status"] == "ok":
            add("danger", res["danger_top10"]["hit"], res["danger_top10"]["done"])
            add("manshuu", res["manshuu_top10"]["hit"], res["manshuu_top10"]["done"])
        else:
            a["skip"].append(y)
        if y >= calm.START and races:   # 投稿を始めた日より前は数えない
            raw = get_pred(y)
            if raw:
                ps = [(races.get((r["jcd"], r["race"])) or {}).get("payout")
                      for r in calm.pick_calm(raw.decode("utf-8").splitlines(), y)]
                ps = [p for p in ps if p]
                add("calm", sum(p < MANSHUU for p in ps), len(ps))
    return a


def _pct(v: list[int]) -> str:
    return f"{100 * v[0] / v[1]:.0f}%"


def month_text(a: dict, month: int) -> str:
    """半分以上の日が集計できないときは出さない。"""
    if not a["danger"][1] or not a["manshuu"][1] or len(a["skip"]) * 2 > a["days"]:
        return ""
    from x_post_set import TAGS, _fit
    d, m, c = a["danger"], a["manshuu"], a["calm"]
    ls = [f"📊1マーク朝刊 {month}月の成績",
          f"危険艇10件：{d[1]}レース中{d[0]}回、1号艇が負け（{_pct(d)}）",
          f"※全部のレースだと{_pct(a['lost'])}",
          f"万舟警報10件：{m[1]}レース中{m[0]}回が万舟（{_pct(m)}）",
          f"※全部のレースだと{_pct(a['base'])}"]
    if c[1]:
        ls.append(f"万舟が出にくい：{c[1]}レース中{c[0]}回が万舟なし（{_pct(c)}）")
    if a["skip"]:
        ls.append("※" + "・".join(f"{int(y[6:])}日" for y in a["skip"][:5]) + ("など" if len(a["skip"]) > 5 else "") + "は集計できず除外")
    return _fit(ls, [TAGS])


def build_month_post(date_str: str) -> str:
    """毎月1日だけ文を返す。ほかの日は空。"""
    if date_str[6:] != "01":
        return ""
    days = month_days(date_str)
    return month_text(collect(days), int(days[0][4:6]))

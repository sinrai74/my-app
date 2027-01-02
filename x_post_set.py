"""
x_post_set.py — 毎朝の「投稿セット」（そのままコピペできる文面）を作る（2026-12-15 本人「文言はコピペで行けるように」「口調がかたすぎないように」）

朝刊のメール（x_note_report.send_note_report）の本文の先頭に入れる。
  X① 昨日の答え合わせ
  X② 今日の注目（見出し画像を付ける）
  X③ ②への返信（noteのURLだけ自分で入れる）
  note のタイトル・ハッシュタグ
話し手は看板キャラクターのミナモ。必勝・確実などの言葉は使わない。
"""
from __future__ import annotations

TAGS = "#競艇 #ボートレース"
TAGS_LONG = "#競艇 #ボートレース #競艇予想"
SEP = "━━━━━━━━━━━━━━"


def x_weight(text: str) -> int:
    """X の文字数の数え方（半角1・全角2。上限280）。"""
    return sum(1 if ord(ch) < 0x1100 else 2 for ch in text)


def _fit(lines: list[str], tags_options: list[str], names: list[str] | None = None, names_head: str = "",
         names_at: int | None = None) -> str:
    """タグを付けて 280 に収める。収まらなければタグを短くし、それでも長ければタグを外す。
    names があれば names_at の位置に「names_head＋名前・名前…」の行を入れる。タグを残せるだけ名前を減らし、
    1つも入らないときはタグを外してでも入れる（2026-12-29 場の名前は検索のため）。"""
    def build(n, tags):
        ls = list(lines)
        if names and n:
            more = f" ほか{len(names) - n}" if n < len(names) else ""
            ls.insert(names_at if names_at is not None else len(ls), names_head + "・".join(names[:n]) + more)
        return "\n".join(ls + ([tags] if tags else []))
    counts = list(range(len(names), 0, -1)) if names else [0]
    for tags in tags_options + [""]:
        for n in counts:
            text = build(n, tags)
            if x_weight(text) <= 280:
                return text
    return build(0, "")


def _race(d: dict) -> str:
    t = f" {d['close_time']}" if d.get("close_time") else ""
    return f"{d.get('venue', '')}{d.get('race', '')}R{t}"


# 【2026-12-19】Sランクの実績と読者向けの一言（本人「よい」、Project 85）。
# 実績は新聞の危険艇に載ったレースで、今の基準（補正後の1号艇が負ける確率80%以上）を当てはめて数えた。月に1回見直す。
S_RANK_RECORD = {"period": "9/20〜12/18", "races": 549, "lost": 474}


def s_rank_line() -> str:
    r = S_RANK_RECORD
    return (f"危険艇のSランク（1号艇が負ける確率80%以上）は、{r['period']}の{r['races']}レースで"
            f"1号艇が{r['lost']}回負けました（{100 * r['lost'] / r['races']:.0f}%）")


def reader_tips() -> list[str]:
    return [
        "📊 " + s_rank_line(),
        # 12/22 本人「朝刊のこれいらない」：💡 の3行（点数を絞る・大穴・倍賭け）を外した
    ]


FREE_OPEN_AFTER_MIN = 20  # 最後の締切から何分後に無料公開してよいか（結果の確定を待つ）


def free_open_time(data: dict | None) -> str | None:
    """新聞に載せたレース（危険艇速報・万舟警報の全掲載）の一番遅い締切 + 20分（5分単位に切り上げ）。
    2026-12-18 本人「朝刊に乗ってる最後のレースが終わったら無料公開してもいいかな？」→「よろしく」。"""
    times = []
    for key in ("all_danger", "all_manshuu"):
        for r in (data or {}).get(key) or []:
            t = str(r.get("close_time") or "")
            if len(t) >= 4 and ":" in t:
                try:
                    h, m = (int(v) for v in t.split(":")[:2])
                    times.append(h * 60 + m)
                except ValueError:
                    pass
    if not times:
        return None
    v = max(times) + FREE_OPEN_AFTER_MIN
    v = -(-v // 5) * 5
    if v >= 24 * 60:  # ミッドナイトの最終レースのあと
        v -= 24 * 60
        return f"翌{v // 60}:{v % 60:02d}"
    return f"{v // 60}:{v % 60:02d}"


def free_open_notice(data: dict | None) -> str:
    t = free_open_time(data)
    if t:
        return f"※ この記事は、今日の最後のレースが終わったあと（{t}ごろ）に全部無料で公開します。"
    return "※ この記事は、今日の最後のレースが終わったあとに全部無料で公開します。"


def answer_post(summary: dict) -> str:
    if not summary:
        return ""
    lines = [
        "おはようございます、ミナモです☀️",
        f"昨日({summary['date_disp']})の答え合わせです📝",
        f"危険艇速報：{summary['boat1_total']}件中{summary['boat1_flew']}件で1号艇が負けました",
    ]
    if summary.get("manshuu_total"):
        lines.append(f"万舟警報：{summary['manshuu_total']}件中{summary['high_count']}件が50倍以上でした")
    mk = ((summary.get("danger_marks") or {}).get("top10") or {}).get("◎")
    if mk and mk.get("n"):
        lines.append(f"注目の◎は1着{mk['win']}回・3着以内{mk['top3']}回（{mk['n']}レース）")
    if summary["boat1_total"] and summary["boat1_flew"] / summary["boat1_total"] < 0.6:
        lines.append("昨日はちょっと読み違えました…今日も見直してがんばります💦")
    names = _hit_names(summary)
    if not names and not (summary["boat1_total"] and summary["boat1_flew"] / summary["boat1_total"] < 0.6):
        lines.append("外れたレースもぜんぶ公開しています")
    # 場の名前（2026-12-29 本人「検索に引っかかるから」）。文字数のため「外れたレースも…」の行と入れ替える
    return _fit(lines, [TAGS], names=names, names_head="📍", names_at=len(lines))


def _hit_names(summary: dict) -> list[str]:
    """答え合わせで当たったレースの場の名前（危険艇→万舟の順、重ならないように）。
    X は文字数が少ないので、レース番号を外して場の名前だけにする（検索に効くのは場の名前）。"""
    import re
    out = []
    for nm in (summary.get("danger_hit_races") or []) + (summary.get("high_hit_races") or []):
        v = re.sub(r"\d+R$", "", nm)
        if v and v not in out:
            out.append(v)
    return out


def today_post(data: dict) -> str:
    danger = (data.get("all_danger") or [])[:3]
    manshuu = (data.get("all_manshuu") or [])[:3]
    if not danger:
        return ""
    lines = ["今朝の水面、読んできました🌊", "危険艇速報の上位3つはこちら👇"]
    for i, d in enumerate(danger):
        lines.append(f"{'①②③'[i]}{_race(d)}")
    if manshuu:
        lines.append("万舟警報は " + "・".join(f"{m.get('venue', '')}{m.get('race', '')}R" for m in manshuu))
    lines.append("ぜんぶの注目レースと買い目はnoteにまとめました📰")
    return _fit(lines, [TAGS_LONG, TAGS])


def reply_post() -> str:
    return "今日の1マーク朝刊はこちらです👇\n【ここにnoteの記事のURL】"


def note_title(date_str: str) -> str:
    return f"1マーク朝刊 {int(date_str[4:6])}月{int(date_str[6:8])}日号｜崩れそうな1号艇と荒れそうなレース"


def build_post_set(data: dict | None, date_str: str, summary: dict | None = None, calm: dict | None = None,
                   month: str = "", mid: str = "") -> str:
    data = data or {}
    if summary is None:
        try:
            from x_verification import get_yesterday_summary
            summary = get_yesterday_summary()
        except Exception:  # noqa: BLE001
            summary = {}
    parts = [SEP, "✍️ 今日の投稿セット（そのままコピペでOK）", SEP]
    a = answer_post(summary or {})
    ah = "【X ① 昨日の答え合わせ】"
    if a and summary.get("danger_marks"):
        ah += f"画像：x_answer_{date_str}.jpg を付ける"
    parts += [ah, a if a else "（昨日の答え合わせはまだできていません。今日はお休みでOK）", ""]
    t = today_post(data)
    if t:
        parts += [f"【X ② 今日の注目】画像：x_top3_{date_str}.jpg を付ける", t, ""]
    parts += ["【X ③ ②への返信】", reply_post(), ""]
    # 万舟が出にくい4レース（2027-01-02 本人の依頼、x_calm_races）
    calm = calm or {}
    if calm.get("answer"):
        parts += ["【X ④ 昨日の「万舟が出にくい」の答え合わせ】画像なし", calm["answer"], ""]
    if calm.get("today"):
        parts += ["【X ⑤ 今日の「万舟が出にくい」4レース】画像なし", calm["today"], ""]
    if month:
        parts += ["【X ⑥ 先月の成績（月に1回）】画像なし", month, ""]
    if mid:
        parts += ["【X ⑦ 昨日の「中穴10点」の答え合わせ】画像なし", mid, ""]
    parts += ["【note タイトル】", note_title(date_str), ""]
    parts += ["【note ハッシュタグ】", "#競艇 #ボートレース #競艇予想 #1マーク朝刊", ""]
    parts += ["【note 本文（無料部分）ここから下をそのまま貼る】", free_section_text(data, summary), ""]
    parts += ["【note 有料ラインの下】", "今日の新聞（全部の注目レースと買い目）はこちらです👇",
              "（newspaper.pdf を添付。PCで読む人向けに note.html も付けてOK）",
              "無料で出す期間は、有料ラインを入れずにそのまま公開でOKです。", ""]
    fo = free_open_time(data)
    parts += ["【夜の無料公開】",
              (f"今日は {fo} 以降なら無料公開してOK（新聞のレースの最終締切の20分後）。" if fo
               else "締切の時刻が分からないので、全場の最終レースが終わってから無料公開してください。"),
              "note の記事を編集して、有料ラインを外して更新するだけです。", SEP, ""]
    return "\n".join(parts)


def free_section_html(data: dict | None, summary: dict | None = None) -> str:
    """note の無料部分（新聞の先頭に置く）。note に貼っても崩れないよう、見出し・段落・箇条書きだけで作る。"""
    import html as _h
    data = data or {}
    if summary is None:
        try:
            from x_verification import get_yesterday_summary
            summary = get_yesterday_summary()
        except Exception:  # noqa: BLE001
            summary = {}
    e = _h.escape
    out = ['<section id="free">', "<h2>今日のピックアップ</h2>",
           "<p>おはようございます、記者のミナモです☀️ 今朝の水面、読んできました。</p>"]
    if summary:
        out.append(f"<h3>昨日（{e(summary['date_disp'])}）の答え合わせ</h3><ul>")
        dn = summary.get("danger_hit_races") or []
        mn = summary.get("high_hit_races") or []
        out.append(f"<li>危険艇速報：{summary['boat1_total']}件中{summary['boat1_flew']}件で1号艇が負けました"
                   + (f"（{e('・'.join(dn))}）" if dn else "") + "</li>")
        if summary.get("manshuu_total"):
            out.append(f"<li>万舟警報：{summary['manshuu_total']}件中{summary['high_count']}件が50倍以上でした"
                       + (f"（{e('・'.join(mn))}）" if mn else "") + "</li>")
        out.append("</ul>")
    danger = (data.get("all_danger") or [])[:3]
    if danger:
        out.append("<h3>危険艇速報 上位3件（1号艇が危ないレース）</h3><ul>")
        for d in danger:
            t = f"（{e(d['close_time'])}締切）" if d.get("close_time") else ""
            p = f"　負ける確率 {d['lose_prob']}%" if d.get("lose_prob") is not None else ""
            out.append(f"<li><b>{e(str(d.get('venue', '')))}{d.get('race', '')}R</b>{t} 1号艇 {e(str(d.get('racer', '')))}{p}"
                       f"<br>{e(str(d.get('reason', '')))}</li>")
        out.append("</ul>")
    manshuu = (data.get("all_manshuu") or [])[:3]
    if manshuu:
        out.append("<h3>万舟警報 上位3件（荒れそうなレース）</h3><ul>")
        for m in manshuu:
            t = f"（{e(m['close_time'])}締切）" if m.get("close_time") else ""
            out.append(f"<li><b>{e(str(m.get('venue', '')))}{m.get('race', '')}R</b>{t}<br>{e(str(m.get('key_reason', '')))}</li>")
        out.append("</ul>")
    out.append(f"<p>{e(s_rank_line())}📊</p>")
    out.append(f"<p>{e(free_open_notice(data))}</p>")
    out.append("<p>的中は保証しません。舟券は20歳から、無理のない範囲で楽しんでくださいね。</p>")
    out.append("</section>")
    return "\n".join(out)


def free_section_text(data: dict | None, summary: dict | None = None) -> str:
    """note の本文に貼る無料部分（文章だけ）。"""
    data = data or {}
    if summary is None:
        try:
            from x_verification import get_yesterday_summary
            summary = get_yesterday_summary()
        except Exception:  # noqa: BLE001
            summary = {}
    L = ["おはようございます、記者のミナモです☀️", "今朝の水面、読んできました🌊", ""]
    if summary:
        L.append(f"【昨日（{summary['date_disp']}）の答え合わせ】")
        dn = summary.get("danger_hit_races") or []
        mn = summary.get("high_hit_races") or []
        L.append(f"・危険艇速報：{summary['boat1_total']}件中{summary['boat1_flew']}件で1号艇が負けました"
                 + (f"（{'・'.join(dn)}）" if dn else ""))
        if summary.get("manshuu_total"):
            L.append(f"・万舟警報：{summary['manshuu_total']}件中{summary['high_count']}件が50倍以上でした"
                     + (f"（{'・'.join(mn)}）" if mn else ""))
        L.append("")
    danger = (data.get("all_danger") or [])[:3]
    if danger:
        L.append("【今日の危険艇速報 上位3件（1号艇が危ないレース）】")
        for i, d in enumerate(danger):
            t = f"（{d['close_time']}締切）" if d.get("close_time") else ""
            p = f"　負ける確率 {d['lose_prob']}%" if d.get("lose_prob") is not None else ""
            L.append(f"{'①②③'[i]}{d.get('venue', '')}{d.get('race', '')}R{t}　1号艇 {d.get('racer', '')}{p}")
            if d.get("reason"):
                L.append(f"　{d['reason']}")
        L.append("")
    manshuu = (data.get("all_manshuu") or [])[:3]
    if manshuu:
        L.append("【今日の万舟警報 上位3件（荒れそうなレース）】")
        for i, m in enumerate(manshuu):
            t = f"（{m['close_time']}締切）" if m.get("close_time") else ""
            L.append(f"{'①②③'[i]}{m.get('venue', '')}{m.get('race', '')}R{t}")
            if m.get("key_reason"):
                L.append(f"　{m['key_reason']}")
        L.append("")
    L.append(s_rank_line() + "📊")
    L.append("ぜんぶの注目レースと買い目は、有料部分の新聞（PDF）にまとめています📰")
    L.append(free_open_notice(data))
    L.append("的中は保証しません。舟券は20歳から、無理のない範囲で楽しんでくださいね。")
    return "\n".join(L)

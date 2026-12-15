"""
x_brand_text.py — 読者に見える文字の名前をそろえる（2026-12-15 本人「1マーク朝刊」に変える・AI を前に出さない）

新聞・X投稿候補・実績ページ・週次レポート・答え合わせのメールなど、読者や本人に届く文字を
出す直前にここを通す。コードの中の名前（ブランドの鍵・関数・ログ）は変えない
（notify_arashi.py や採点の仕組みが同じ文字を鍵に使っているため）。

名前を変えたいときは PAPER_NAME だけを直す。
"""
from __future__ import annotations

import re

PAPER_NAME = "1マーク朝刊"

# 長いもの・文として直すものを先に置く（上から順に置き換える）
_REPLACE: list[tuple[str, str]] = [
    ("AI競艇データメディア", PAPER_NAME),
    ("朝版AI競艇新聞", PAPER_NAME),
    ("AI競艇新聞", PAPER_NAME),
    ("朝刊AI", PAPER_NAME),
    ("競艇AI", PAPER_NAME),
    (" #AI予想", ""),
    ("#AI予想 ", ""),
    ("#AI予想", ""),
    # 文として直すもの
    ("信頼できるAIかどうか", "信頼できるかどうか"),
    ("あなたのAI選びの参考に", "予想選びの参考に"),
    ("改善を続けるAIです", "改善を続けています"),
    ("このAIの精度", "この予想の精度"),
    ("今日のAI予想", "今日の予想"),
    ("AIを活用してください", "データを活用してください"),
    ("複数のAIが", "複数の指標が"),
    ("今日AIが最も注目しているのは", "今日いちばん注目しているのは"),
    ("AIが見送った", "見送った"),
    ("AIが予想する", "予測モデルによる"),
    ("AIの本日成績", "本日の成績"),
    ("新しいAIの予測", "新しい予測モデル"),
    ("AIの予測", "予測モデル"),
    ("AIの買い目", "買い目"),
    ("AIの成績", "成績"),
    ("AIが", "データで"),
    # 見出し・名前
    ("AIランキング", "注目ランキング"),
    ("AI一致指数", "一致指数"),
    ("AI一致", "一致"),
    ("AI編集部", "編集部"),
    ("AI開催場", "開催場"),
    ("AI危険艇", "危険艇"),
    ("AI万舟", "万舟"),
    ("AI激走", "激走"),
    ("AI覚醒", "覚醒"),
    ("AI実績", "実績"),
    ("AI成績", "成績"),
    ("AI総評", "総評"),
    ("AIコメント", "コメント"),
    ("AIイチオシ", "イチオシ"),
    ("AIスコア", "スコア"),
    ("AI信頼度", "信頼度"),
    ("AIコンディション", "コンディション"),
    ("AI週間", "週間"),
    ("AI週次", "週次"),
    ("AI予測", "予測"),
    ("AI予想", "予想"),
    ("AI分析", "データ分析"),
    ("各AIブランド", "各ブランド"),
    ("AI Engine", "Engine"),
    ("AI Version", "Version"),
]


def rebrand(text):
    """読者に見える文字の名前をそろえる。文字列でなければそのまま返す。"""
    if not isinstance(text, str):
        return text
    for a, b in _REPLACE:
        if a in text:
            text = text.replace(a, b)
    # 「AI46件の危険艇」のように数字の前に残った AI を外す
    return re.sub(r"(?<![A-Za-z])AI(?=[0-9０-９])", "", text)


_IMAGE_PATCHED = False


def install_image_rebrand() -> None:
    """画像に描く文字も同じ名前にそろえる（Pillow の描画を1回だけ包む）。"""
    global _IMAGE_PATCHED
    if _IMAGE_PATCHED:
        return
    try:
        from PIL import ImageDraw
    except Exception:  # noqa: BLE001
        return
    D = ImageDraw.ImageDraw
    for name in ("text", "textbbox", "textlength", "multiline_text", "multiline_textbbox"):
        orig = getattr(D, name, None)
        if orig is None:
            continue

        def wrap(self, xy_or_text, *args, __orig=orig, __name=name, **kw):
            if __name == "textlength":
                return __orig(self, rebrand(xy_or_text), *args, **kw)
            if args:
                args = (rebrand(args[0]),) + tuple(args[1:])
            elif "text" in kw:
                kw["text"] = rebrand(kw["text"])
            return __orig(self, xy_or_text, *args, **kw)
        setattr(D, name, wrap)
    _IMAGE_PATCHED = True

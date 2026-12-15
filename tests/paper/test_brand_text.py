"""読者に見える名前をそろえる（2026-12-15「1マーク朝刊」）。"""
from x_brand_text import PAPER_NAME, rebrand


def test_names():
    assert rebrand("📰本日のAI競艇新聞を公開しました") == f"📰本日の{PAPER_NAME}を公開しました"
    assert rebrand("【朝版】AI競艇新聞") == f"【朝版】{PAPER_NAME}"
    assert rebrand("今日のAIランキング") == "今日の注目ランキング"
    assert rebrand("AI46件の危険艇") == "46件の危険艇"
    assert rebrand("#競艇 #AI予想 #note") == "#競艇 #note"
    assert rebrand("1号艇が崩れやすいレースをAIが選びました") == "1号艇が崩れやすいレースをデータで選びました"


def test_keeps_other_text():
    for s in ["GMAIL_ADDRESS", "MAIL", "AIR", "", None, 3]:
        assert rebrand(s) == s

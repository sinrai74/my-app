"""毎朝の投稿セット・note の無料部分（2026-12-15）。"""
import json
import os

import x_post_set as ps

SM = {"date_disp": "12/14", "boat1_total": 10, "boat1_flew": 8, "manshuu_total": 10, "manshuu_count": 2, "high_count": 5}
D = {"all_danger": [{"venue": "浜名湖", "race": 8, "close_time": "13:54", "racer": "山崎 善庸", "lose_prob": 90,
                     "reason": "平均ST遅れ"}] * 4,
     "all_manshuu": [{"venue": "常滑", "race": 3, "key_reason": "6号艇が強い"}] * 4}


def test_posts_fit_x():
    for t in (ps.answer_post(SM), ps.today_post(D), ps.reply_post()):
        assert t and ps.x_weight(t) <= 280
    for bad in ("必勝", "確実", "絶対"):
        assert bad not in ps.build_post_set(D, "20261216", summary=SM)


def test_answer_uses_50x_count():
    assert "10件中5件が50倍以上" in ps.answer_post(SM) and "10件中5件が50倍以上" in ps.free_section_text(D, summary=SM)


def test_today_only_top3():
    t = ps.today_post(D)
    assert t.count("浜名湖8R") == 3 and "④" not in t


def test_answer_soft_when_bad_day():
    t = ps.answer_post({**SM, "boat1_flew": 3})
    assert "読み違え" in t


def test_free_section_no_marker():
    h = ps.free_section_html(D, summary=SM)
    assert "ここから有料" not in h and h.count("<li><b>浜名湖8R") == 3


def test_free_text_in_post_set():
    t = ps.free_section_text(D, summary=SM)
    assert t.count("浜名湖8R") == 3 and "<" not in t
    assert t in ps.build_post_set(D, "20261216", summary=SM)


def test_note_html_has_free_section(tmp_path, monkeypatch):
    import x_note_report as xn
    import x_verification
    monkeypatch.setattr(x_verification, "get_yesterday_summary", lambda: SM)
    data = json.load(open(os.path.join(os.path.dirname(xn.__file__), "ranking_cache.json"), encoding="utf-8"))
    out = tmp_path / "note.html"
    xn.generate_html(data, str(out))
    s = out.read_text(encoding="utf-8")
    assert s.index("今日のピックアップ") < s.index('<nav class="toc">') and "ここから有料" not in s

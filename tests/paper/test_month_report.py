"""先月の成績の投稿文（2027-01-02）。"""
import x_month_report as m
from x_post_set import build_post_set, x_weight

A = {"days": 31, "danger": [249, 299], "manshuu": [69, 300], "calm": [113, 122], "lost": [2158, 5001], "base": [805, 5001],
     "skip": ["20270102"]}


def test_days_and_only_first():
    d = m.month_days("20270201")
    assert d[0] == "20270101" and d[-1] == "20270131" and len(d) == 31
    assert m.month_days("20270101")[0] == "20261201"
    assert m.build_month_post("20270202") == ""


def test_text_fits():
    t = m.month_text(A, 1)
    assert x_weight(t) <= 280 and "83%" in t and "全部のレースだと43%" in t and "2日は集計" in t and "平均" not in t
    assert t in build_post_set({}, "20270201", summary={}, month=t)
    assert m.month_text({**A, "skip": ["x"] * 16}, 1) == ""
    assert "出にくい" not in m.month_text({**A, "calm": [0, 0]}, 1)

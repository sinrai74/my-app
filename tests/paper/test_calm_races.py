"""万舟が出にくい4レースの投稿文（2027-01-02）。"""
import json

import x_calm_races as c
import x_post_set as ps


def _line(rid, conc, close="2027-01-03 23:00:00"):
    t = [conc / 20] * 20 + [(1 - conc) / 100] * 100
    return json.dumps({"race_id": rid, "tri": t, "deadline_time": "1%s:00" % rid[-1], "race_closed_at": close,
                       "prediction_cutoff_at": "2027-01-03T06:57:00+09:00"})


L = [_line(f"202701030{1 + i % 3}0{i}", .5 + i / 20) for i in range(1, 8)]


def test_pick_and_text():
    late = _line("202701030109", .99, "2027-01-03 06:00:00")
    r = c.pick_calm(L + [late, "{"], "20270103")
    assert sorted(x["race"] for x in r) == [4, 5, 6, 7]
    t = c.today_text(r)
    assert ps.x_weight(t) <= 280 and "④" in t and "#競艇" in t
    assert c.today_text(r[:3]) == ""


def test_answer_counts_only_settled():
    r = c.pick_calm(L, "20270103")
    pay = {(x["jcd"], x["race"]): {"payout": p} for x, p in zip(r, (980, 10000, None, 2340))}
    t = c.answer_text(r, pay, "20270103")
    assert "3レース中2レース" in t and t.count("❌") == 1 and t.count("中止") == 1 and ps.x_weight(t) <= 280
    assert c.answer_text(r, {}, "20270103") == ""


def test_not_answer_before_start(monkeypatch):
    import x_watch_races as w
    monkeypatch.setattr(w, "_preds", lambda d: "\n".join(L).encode())
    monkeypatch.setattr(w, "_get", lambda p: (_ for _ in ()).throw(AssertionError))
    o = c.build_calm_posts("20270103")
    assert o["today"] and o["answer"] == ""
    s = ps.build_post_set({}, "20270103", summary={}, calm=o)
    assert o["today"] in s and "【X ④" not in s

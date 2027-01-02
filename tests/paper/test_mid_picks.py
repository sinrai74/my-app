"""新聞の中穴10点（2027-01-02）。"""
import json

import x_mid_picks as m
import x_post_set as ps


def _line(rid, top, close="2027-02-01 23:00:00", day="2027-02-01"):
    """1番目の目は確率が高すぎる（安目）ので外れ、2〜11番目の目が選ばれる。"""
    t = [.2] + [top] * 10 + [(.8 - 10 * top) / 109] * 109
    return json.dumps({"race_id": rid, "tri": t, "deadline_time": "1%s:30:00" % rid[-1], "race_closed_at": close,
                       "prediction_cutoff_at": day + "T06:57:00+09:00"})


L = [_line(f"20270201{j:02d}0{i}", .02 + i / 1000 + j / 10000) for j in (1, 2) for i in range(1, 8)]


def test_only_over_20x_and_ten_races():
    r = m.pick_mid(L + [_line("202702010309", .035, "2027-02-01 06:00:00"), "{"], "20270201")
    assert len(r) == 10 and all(x["picks"] == m.COMBOS[1:11] for x in r)
    assert all(x["race"] >= 3 for x in r) and "1-2-3" not in r[0]["picks"]
    assert [x["close_time"] for x in r] == sorted(x["close_time"] for x in r)
    h = m.section_html(r, "20270201")
    assert "2月1日" in h and h.count("<tr>") == 11 and "100%に届いていない" in h


def test_starts_on_feb_1(monkeypatch):
    import x_watch_races as w
    monkeypatch.setattr(w, "_preds", lambda d: (_ for _ in ()).throw(AssertionError))
    assert m.build_section("20270131") == "" and m.build_answer("20270201") == ""


def test_answer():
    r = m.pick_mid(L, "20270201")
    races = {(x["jcd"], x["race"]): {"payout": p, "trifecta": c} for x, p, c in
             zip(r, (2450, 900, None), (m.COMBOS[3], m.COMBOS[0], None))}
    t = m.answer_text(r, races, "20270201")
    assert "2レース中1レース的中（外れ1）" in t and "2,450円" in t and ps.x_weight(t) <= 280
    assert m.answer_text(r, {}, "20270201") == ""
    assert t in ps.build_post_set({}, "20270202", summary={}, mid=t)


def test_private_block_only_before_feb(monkeypatch):
    import x_watch_races as w
    jan = [x.replace("20270201", "20270103").replace("2027-02-01", "2027-01-03") for x in L]
    monkeypatch.setattr(w, "_preds", lambda d: "\n".join(jan).encode())
    monkeypatch.setattr(w, "_get", lambda p: (_ for _ in ()).throw(AssertionError))
    b = m.build_private_block("20270103")
    assert "1月3日の中穴10点" in b and b.count("■") == 10 and "買わずに" in b and "昨日の中穴" not in b
    assert m.build_private_block("20270102") == "" and m.build_private_block("20270201") == ""
    monkeypatch.setattr(w, "_preds", lambda d: None)
    assert "出せません" in m.build_private_block("20270103")

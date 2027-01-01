import json
import x_watch_races as W


def _line(rid, top_idx, p=0.2, deadline="10:00"):
    t = [(1 - p) / 119] * 120
    t[top_idx] = p
    return json.dumps({"race_id": rid, "deadline_time": deadline, "race_closed_at": "2026-12-29 23:00:00",
                       "prediction_cutoff_at": "2026-12-29T07:00:00+09:00", "tri": t})


def test_r31_and_r32a():
    i145 = W.PS.index("1-4-5"); i123 = W.PS.index("1-2-3")
    lines = [_line("202612290701", i145, 0.2, "11:00"),          # R31
             _line("202612290702", i123, 0.2, "10:30"),          # 女子戦の2R → R32a
             _line("202612290703", i123, 0.2, "11:30"),          # 女子戦でない → 対象外
             _line("202612290705", i123, 0.2, "12:00"),          # 女子戦でも5R → 対象外
             _line("202612290706", i145, 0.10, "12:30")]         # 確率が足りない
    women = {"202612290702": 6, "202612290705": 6}
    rows = W.pick(lines, women, "20261229")
    assert [(r["rid"], r["rules"]) for r in rows] == [("202612290702", ["R32a"]), ("202612290701", ["R31"])]


def test_no_token_message(monkeypatch):
    monkeypatch.delenv("ASAHI_DATA_TOKEN", raising=False)
    assert "読めなかった" in W.build_watch_block("20261229")


def test_upset_top_and_names():
    import itertools
    lines = []
    for r in range(1, 13):
        t = [1.0] * 120
        if r <= 3:      # 1〜3R は固い（1-2-3 に集中）
            t[W.PS.index("1-2-3")] = 500.0
        lines.append(json.dumps({"race_id": f"202612300{r + 100:03d}"[:10] + f"{r:02d}", "deadline_time": f"{8 + r:02d}:00",
                                 "race_closed_at": "2026-12-30 23:00:00", "prediction_cutoff_at": "2026-12-30T07:00:00+09:00",
                                 "tri": t}))
    rows = W.pick_upset(lines, "20261230", n=5)
    assert len(rows) == 5 and all(r["rno"] >= 4 for r in rows)
    assert [r["deadline"] for r in rows] == sorted(r["deadline"] for r in rows)


def test_two_point():
    t = [0.5 / 118] * 120
    t[W.PS.index("1-2-3")] = 0.26; t[W.PS.index("1-3-2")] = 0.24
    t[W.PS.index("1-2-3")] -= 0  # 合計 0.50
    weak = [1 / 120] * 120
    base = {"race_closed_at": "2026-12-29 23:00:00", "prediction_cutoff_at": "2026-12-29T07:00:00+09:00"}
    lines = [json.dumps({**base, "race_id": "202612290401", "deadline_time": "10:00", "tri": t}),
             json.dumps({**base, "race_id": "202612290402", "deadline_time": "10:30", "tri": weak})]
    rows = W.pick_two(lines, "20261229")
    assert [(r["rid"], r["a"], r["b"], r["c"]) for r in rows] == [("202612290401", 1, 2, 3)]
    assert abs(rows[0]["p"] - 0.50) < 0.01


def test_one_point():
    base = {"race_closed_at": "2026-12-29 23:00:00", "prediction_cutoff_at": "2026-12-29T07:00:00+09:00"}
    lines = [json.dumps({**base, "race_id": "202612290401", "deadline_time": "10:00", "tri": json.loads(_line("x", W.PS.index("1-2-3"), 0.2))["tri"]}),
             json.dumps({**base, "race_id": "202612290402", "deadline_time": "10:30", "tri": json.loads(_line("x", W.PS.index("1-2-3"), 0.1))["tri"]})]
    rows = W.pick_one(lines, "20261229")
    assert [(r["rid"], r["combo"]) for r in rows] == [("202612290401", "1-2-3")]


def test_r34_motor_top3():
    import gzip as _gz
    csvt = "race_id,lane,m120_win\n" + "".join(f"202612290401,{l},{v}\n" for l, v in ((1, .2), (2, .1), (3, .2), (4, .1), (5, ""), (6, .05)))
    old = W._get
    W._get = lambda path, opener=None: _gz.compress(csvt.encode())
    try:
        m = W._motor_top3("20261229")
    finally:
        W._get = old
    assert m == {"202612290401": {1, 2, 3}}  # 同じ値は内側が上、値なしは入れない
    base = {"race_closed_at": "2026-12-29 23:00:00", "prediction_cutoff_at": "2026-12-29T07:00:00+09:00", "race_id": "202612290401"}
    t = [0.8 / 119] * 120
    t[W.PS.index("1-3-2")] = 0.2
    line = json.dumps({**base, "tri": t})
    assert W.pick([line], {}, "20261229", m)[0]["rules"] == ["R34"]
    assert W.pick([line], {}, "20261229", {"202612290401": {1, 2, 4}}) == []
    assert W.pick([line], {}, "20261229") == []

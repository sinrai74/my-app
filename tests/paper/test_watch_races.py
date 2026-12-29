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

import datetime as dt, json
from asahi_ai import morning


def _boat(lane, no):
    return {"racer_boat_number": lane, "racer_number": no, "racer_class_number": 3,
            "racer_national_top_1_percent": 5.0, "racer_national_top_2_percent": 30.0}


def test_missing_boat_fields_quarantine_race_only():
    d = dt.date(2026, 12, 13)
    good = {"race_date": "2026-12-13", "race_stadium_number": 1, "race_number": 1,
            "race_closed_at": "2026-12-13 10:00:00", "boats": [_boat(i, 4000 + i) for i in range(1, 7)]}
    bad = {"race_date": "2026-12-13", "race_stadium_number": 1, "race_number": 2,
           "race_closed_at": "2026-12-13 10:30:00", "boats": [_boat(i, 4000 + i) for i in range(1, 6)] + [_boat(6, None)]}
    nov = {"race_date": "2026-12-13", "race_stadium_number": None, "race_number": 3, "boats": []}
    races, entries, issues = morning.to_tables(json.dumps({"programs": [good, bad, nov]}).encode(), d)
    assert list(races["race_id"]) == ["202612130101"]
    assert len(entries) == 6
    checks = {i["check"] for i in issues}
    assert {"morning_boat_missing", "morning_race_missing"} <= checks
    assert not any(i["level"] == "stop" for i in issues)

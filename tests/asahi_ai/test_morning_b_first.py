"""朝の番組表は公式 B を主にし、無いときだけ BoatraceOpenAPI を使う（2026-12-15）。"""
import datetime as dt

import pandas as pd
import pytest

from asahi_ai import daily

D = dt.date(2026, 12, 16)


class Stop(Exception):
    pass


def _b_file(tmp_path):
    p = tmp_path / "raw" / "B" / "2026" / "b261216.lzh"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def test_retry_then_give_up(monkeypatch):
    calls, waits = [], []
    monkeypatch.setattr(daily, "_ensure_raw", lambda data, kind, d, purpose="morning": calls.append(kind) or False)
    assert daily._get_official_b(None, D, sleep=waits.append) is False
    assert calls == ["B"] * (daily.B_RETRIES + 1)
    assert len(waits) == daily.B_RETRIES


def test_retry_succeeds_on_second_try(monkeypatch):
    res = iter([False, True])
    waits = []
    monkeypatch.setattr(daily, "_ensure_raw", lambda *a, **k: next(res))
    assert daily._get_official_b(None, D, sleep=waits.append) is True
    assert len(waits) == 1


def _patch_b(monkeypatch, races, issues):
    monkeypatch.setattr(daily.archive, "extract_single", lambda b: type("X", (), {"data": b})())
    monkeypatch.setattr(daily.parse_b, "parse_b", lambda data, d: None)
    monkeypatch.setattr(daily, "b_to_tables", lambda b, d: (races, pd.DataFrame(), issues))


def test_b_first_does_not_touch_openapi(monkeypatch, tmp_path):
    _b_file(tmp_path)
    monkeypatch.setattr(daily, "_get_official_b", lambda data, d: True)
    _patch_b(monkeypatch, pd.DataFrame({"race_id": ["r1"]}), [])

    def no_fetch(d):
        raise AssertionError("BoatraceOpenAPI を読んではいけない")
    monkeypatch.setattr(daily.morning, "fetch", no_fetch)
    monkeypatch.setattr(daily, "_ensure_raw", lambda *a, **k: True)

    def stop(*a, **k):
        raise Stop
    monkeypatch.setattr(daily.dataset, "load", stop)
    with pytest.raises(Stop):   # B で番組表が作れて、その先（過去の成績の読み込み）まで進んだ
        daily.run_morning(tmp_path, D, None)


def test_openapi_only_when_b_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(daily, "_get_official_b", lambda data, d: False)
    fetched = []
    monkeypatch.setattr(daily.morning, "fetch", lambda d: fetched.append(d) or (404, None, None, "not found"))
    r = daily.run_morning(tmp_path, D, None)
    assert fetched == [D]
    assert r["status"] == "no_program"


def test_b_stop_then_openapi_missing_is_program_stop(monkeypatch, tmp_path):
    _b_file(tmp_path)
    monkeypatch.setattr(daily, "_get_official_b", lambda data, d: True)
    _patch_b(monkeypatch, pd.DataFrame(), [{"level": "stop", "check": "x"}])
    monkeypatch.setattr(daily.morning, "fetch", lambda d: (404, None, None, "not found"))
    r = daily.run_morning(tmp_path, D, None)
    assert r["status"] == "program_stop"

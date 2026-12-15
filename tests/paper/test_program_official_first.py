"""出走表は公式 B（asahi-ai-data に新しいモデルが朝に取ったもの）を主にする（2026-12-15 販売の準備）。"""
import x_program_fallback as xp


def _prog(date="2026-12-16", src=None):
    p = {"race_date": date, "race_stadium_number": 1, "race_number": 1, "boats": []}
    if src:
        p["_source"] = src
    return p


def test_data_b_first_skips_openapi():
    def no_openapi():
        raise AssertionError("OpenAPI を読んではいけない")
    out = xp.programs_official_first("20261216", no_openapi, data_b_fetcher=lambda d: [_prog(src="official_b")],
                                     b_fetcher=lambda d: [])
    assert len(out) == 1 and out[0]["_source"] == "official_b"


def test_openapi_when_no_data_b():
    out = xp.programs_official_first("20261216", lambda: [_prog()], data_b_fetcher=lambda d: [],
                                     b_fetcher=lambda d: (_ for _ in ()).throw(AssertionError("公式サイトは取らない")))
    assert len(out) == 1 and "_source" not in out[0]


def test_official_site_last():
    called = []
    out = xp.programs_official_first("20261216", lambda: [_prog("2026-12-15")], data_b_fetcher=lambda d: [],
                                     b_fetcher=lambda d: called.append(d) or [_prog(src="official_b")])
    assert called == ["20261216"] and out[0]["_source"] == "official_b"


def test_data_fetch_without_token_is_empty(monkeypatch):
    monkeypatch.delenv("ASAHI_DATA_TOKEN", raising=False)
    assert xp.fetch_b_programs_from_data("20261216") == []


def test_data_fetch_error_is_empty(monkeypatch):
    monkeypatch.setenv("ASAHI_DATA_TOKEN", "x")

    def boom(req, timeout=30):
        raise OSError("down")
    assert xp.fetch_b_programs_from_data("20261216", opener=boom) == []

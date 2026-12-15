"""結果は公式 K を主にする（2026-12-15 販売の準備）。"""
import os

import pytest

import x_kresults as xk

REAL_K = "/home/claude/asahi-ai-data/raw/K/2026/k261214.lzh"


def test_openapi_when_no_k():
    out = xk.results_official_first("20261214", lambda: {"results": ["oa"]}, k_fetcher=lambda d: None)
    assert out == {"results": ["oa"]}


def test_openapi_when_k_broken():
    out = xk.results_official_first("20261214", lambda: {"results": ["oa"]}, k_fetcher=lambda d: b"broken")
    assert out == {"results": ["oa"]}


def test_k_fetch_order():
    calls = []
    txt = xk.fetch_k_txt("20261214", data_fetcher=lambda d: calls.append("data") or None,
                         site_fetcher=lambda d: calls.append("site") or b"x")
    assert txt == b"x" and calls == ["data", "site"]
    calls.clear()
    assert xk.fetch_k_txt("20261214", data_fetcher=lambda d: b"y",
                          site_fetcher=lambda d: calls.append("site")) == b"y"
    assert calls == []


def test_no_token_no_data(monkeypatch):
    monkeypatch.delenv("ASAHI_DATA_TOKEN", raising=False)
    assert xk.fetch_k_from_data("20261214") is None


@pytest.mark.skipif(not os.path.exists(REAL_K), reason="手元に K が無い")
def test_real_k_matches_places():
    import lzh_extract
    import x_results_common as xc
    body = open(REAL_K, "rb").read()
    txt = next(v for k, v in lzh_extract.extract_all(body).items() if k.upper().endswith(".TXT"))
    data = xk.results_official_first("20261214", lambda: None, k_fetcher=lambda d: txt)
    rs = data["results"]
    assert len(rs) > 100
    for r in rs:
        t = r["payouts"]["trifecta"][0]
        top3 = sorted((b for b in r["boats"] if b["racer_place_number"] in (1, 2, 3)),
                      key=lambda b: b["racer_place_number"])
        assert "-".join(str(b["racer_boat_number"]) for b in top3) == t["combination"]
        assert xc.find_race_result(data, r["race_stadium_number"], r["race_number"])["payout"] == t["payout"]

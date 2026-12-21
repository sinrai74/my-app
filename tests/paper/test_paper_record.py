import x_paper_record as R


def _k(winners, payouts):
    return {"races": {(2, i + 1): {"winner": w, "payout": p, "top3": [w, 9, 8]}
                      for i, (w, p) in enumerate(zip(winners, payouts))}, "motors": {}}


def _paper():
    races = [{"venue_num": 2, "race": i} for i in range(1, 11)]
    return {"danger": {"races": races}, "manshuu": {"races": races, "top10": races},
            "ranking": [{"venue_num": 2, "race": i} for i in range(1, 11)],
            "danger_marks": [{"venue_num": 2, "race": i, "rank": i,
                              "marks": [{"mark": "◎", "lane": 2, "top1": 30.0}]} for i in range(1, 11)]}


def test_collect_and_summarize():
    R.MODEL_START = "20261201"
    stats = {"20261219": _paper(), "20261218": _paper()}
    k = _k([1, 2, 2, 3, 1, 2, 4, 1, 2, 5], [500, 12000, 3000, 40000, 900, 2000, 15000, 700, 2500, 8000])
    recs = R.collect("20261219", 7, stats, k_loader=lambda d: k)
    assert len(recs) == 2
    s = R.summarize(recs)
    assert s["danger"] == {"hit": 14, "done": 20, "rate": 70.0}
    assert s["manshuu"]["hit"] == 6
    assert s["marks"]["◎"]["win"] == 8
    assert s["ranking"]["best"]["payout"] == 40000
    html = R.render_html("20261219", {"今日": R.summarize(recs[-1:]), "7日": s}, sorted(recs, key=lambda r: r["date"], reverse=True))
    assert "7/10" in html and "40,000円" in html


def test_missing_result_day_is_skipped():
    R.MODEL_START = "20261201"
    stats = {"20261219": _paper()}
    assert R.collect("20261219", 7, stats, k_loader=lambda d: None) == []

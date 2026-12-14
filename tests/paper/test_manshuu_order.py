import io, json, os, unittest
import x_ranking as xr


def u(vn, r, s):
    return {"venue_num": vn, "race": r, "score": s}


class T(unittest.TestCase):
    def test_model_order(self):
        L = [u(1, 1, 90), u(2, 3, 50), u(3, 5, 70)]
        out, how = xr._order_manshuu(L, {(1, 1): 0.5, (2, 3): 0.8, (3, 5): 0.6})
        self.assertEqual(how, "model")
        self.assertEqual([x["race"] for x in out], [3, 5, 1])

    def test_fallback(self):
        L = [u(1, 1, 90), u(2, 3, 50), u(3, 5, 70)]
        self.assertEqual(xr._order_manshuu(L, {})[1], "index")
        out, how = xr._order_manshuu(L, {(2, 3): 0.9})   # 8割に値が無い
        self.assertEqual(how, "index")
        self.assertEqual([x["score"] for x in out], [90, 70, 50])

    def test_fetch(self):
        tri = [1 / 120] * 120
        lines = [{"race_id": "202612050101", "prediction_cutoff_at": "2026-12-05T07:00:00+09:00",
                  "race_closed_at": "2026-12-05 10:00:00", "tri": tri},
                 {"race_id": "202612050102", "prediction_cutoff_at": "2026-12-05T11:00:00+09:00",
                  "race_closed_at": "2026-12-05 10:30:00", "tri": tri}]
        body = "\n".join(json.dumps(x) for x in lines).encode()

        class R(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): pass
        os.environ["ASAHI_DATA_TOKEN"] = "x"
        try:
            got = xr._fetch_model_upset("20261205", opener=lambda req, timeout: R(body))
        finally:
            del os.environ["ASAHI_DATA_TOKEN"]
        self.assertEqual(list(got), [(1, 1)])   # 締切後の予測は使わない
        os.environ["ASAHI_DATA_TOKEN"] = "x"
        try:
            full = xr._fetch_model_preds("20261205", opener=lambda req, timeout: R(body))
        finally:
            del os.environ["ASAHI_DATA_TOKEN"]
        self.assertIsNone(full[(1, 1)]["p1"])   # p_win が無い行は None
        self.assertAlmostEqual(got[(1, 1)], 1 - 20 / 120)
        self.assertEqual(xr._fetch_model_upset("20261205"), {})   # 鍵が無い


class D(unittest.TestCase):
    def d(self, vn, r, s, t1):
        return {"venue_num": vn, "race": r, "score": s, "rank_index": {1: {"top1": t1}}}

    def test_model_order(self):
        L = [self.d(1, 1, 90, 0.2), self.d(2, 3, 50, 0.5), self.d(3, 5, 70, 0.3)]
        out, how = xr._order_danger(L, {(1, 1): 0.4, (2, 3): 0.1, (3, 5): 0.3})
        self.assertEqual(how, "model")
        self.assertEqual([x["race"] for x in out], [3, 5, 1])

    def test_fallback(self):
        L = [self.d(1, 1, 90, 0.2), self.d(2, 3, 50, 0.5), self.d(3, 5, 70, 0.3)]
        out, how = xr._order_danger(L, {(1, 1): 0.4})
        self.assertEqual(how, "index")
        self.assertEqual([x["race"] for x in out], [1, 5, 3])   # 直した指数の1号艇1着確率が低い順
        self.assertEqual(xr._order_danger(L, {})[1], "index")


class Scores(unittest.TestCase):
    def test_apply(self):
        D = [{"venue_num": 1, "race": 1, "score": 55}, {"venue_num": 2, "race": 2, "score": 70}]
        M = [{"venue_num": 1, "race": 1, "score": 45}]
        preds = {(1, 1): {"p1": 0.18, "upset": 0.55}, (2, 2): {"p1": 0.40, "upset": 0.2}}
        xr._apply_model_scores(D, M, preds, "model", "model")
        self.assertEqual(D[0]["score"], 82); self.assertEqual(D[0]["paper_score"], 55)
        self.assertEqual(D[1]["lose_prob"], 60)
        self.assertTrue(40 <= M[0]["high_pay_prob"] <= 60)
        self.assertLessEqual(abs(M[0]["score"] - (50 + (M[0]["high_pay_prob"] / 100 - 0.30) * 150)), 1.5)
        self.assertIn("82%", xr.model_prob_line(D[0], "danger"))

    def test_model_top10_tickets(self):
        D = [{"venue_num": 1, "race": 1, "score": 55, "ticket_candidates": {"all_top10": ["1-2-3"]}}]
        xr._apply_model_scores(D, [], {(1, 1): {"p1": 0.2, "upset": 0.5, "top10": ["2-1-3", "3-2-1"]}}, "model", "index")
        self.assertEqual(D[0]["ticket_candidates"]["model_top10"], ["2-1-3", "3-2-1"])
        self.assertEqual(D[0]["ticket_candidates"]["all_top10"], ["1-2-3"])   # 元の10点は残す

    def test_star_worries(self):
        self.assertEqual(xr.star_worries({"ST": "★★★★★", "機力": "★★☆☆☆", "近況": "★★★☆☆", "相手": "★★★★☆"}),
                         ["スタート遅め", "相手が強い"])
        self.assertEqual(xr.star_worries({"ST": "★★★☆☆"}), [])

    def test_index_keeps(self):
        D = [{"venue_num": 1, "race": 1, "score": 55}]
        xr._apply_model_scores(D, [], {(1, 1): {"p1": 0.2, "upset": 0.5}}, "index", "index")
        self.assertEqual(D[0]["score"], 55); self.assertNotIn("lose_prob", D[0])
        self.assertEqual(xr.model_prob_line(D[0], "danger"), "")

    def test_monotone(self):
        self.assertLess(xr._high_pay_prob(0.2), xr._high_pay_prob(0.4))


if __name__ == "__main__":
    unittest.main()


def test_lose_prob_display_capped_at_90():
    import x_ranking as xr
    d = [{"venue_num": 1, "race": 1, "score": 70}, {"venue_num": 1, "race": 2, "score": 60}]
    preds = {(1, 1): {"p1": 0.03}, (1, 2): {"p1": 0.25}}
    xr._apply_model_scores(d, [], preds, "model", "index")
    assert d[0]["lose_prob"] == 90 and d[0]["score"] == 90
    assert d[1]["lose_prob"] == 75

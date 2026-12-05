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
        self.assertAlmostEqual(got[(1, 1)], 1 - 20 / 120)
        self.assertEqual(xr._fetch_model_upset("20261205"), {})   # 鍵が無い


if __name__ == "__main__":
    unittest.main()

"""2連単・2連複のページの読み取り（Project 40）。"""
from __future__ import annotations

import datetime as dt
import gzip
import importlib.util
import tempfile
import unittest
from pathlib import Path

from asahi_ai import odds

HAS_BS4 = importlib.util.find_spec("bs4") is not None


def _head():
    return "<thead><tr>" + "".join(f'<th>{i}</th><th>名前{i}</th>' for i in range(1, 7)) + "</tr></thead>"


def _exacta(val=lambda a, b: f"{a}{b}.0"):
    rows = []
    for r in range(5):
        cells = []
        for a in range(1, 7):
            seconds = [b for b in range(1, 7) if b != a]
            b = seconds[r]
            cells.append(f'<td class="is-fs14">{b}</td><td class="oddsPoint ">{val(a, b)}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<span class="title7_mainLabel">2連単オッズ</span><table>{_head()}<tbody>{"".join(rows)}</tbody></table>'


def _quinella():
    rows = []
    for b in range(2, 7):
        cells = []
        for a in range(1, 7):
            if a < b:
                cells.append(f'<td class="is-fs14">{b}</td><td class="oddsPoint ">{a}.{b}</td>')
            else:
                cells.append('<td class="is-disabled"> </td><td class="is-disabled"> </td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<span class="title7_mainLabel">2連複オッズ</span><table>{_head()}<tbody>{"".join(rows)}</tbody></table>'


@unittest.skipUnless(HAS_BS4, "bs4 が無い")
class TestOdds2(unittest.TestCase):
    def test_parse(self):
        html = "<html><p>オッズ更新時間 15:19</p>" + _exacta() + _quinella() + "</html>"
        r = odds.parse_exacta_quinella(html)
        self.assertEqual(len(r["exacta"]), 30)
        self.assertEqual(len(r["quinella"]), 15)
        self.assertEqual(r["exacta"]["1-2"], 12.0)
        self.assertEqual(r["exacta"]["6-5"], 65.0)
        self.assertEqual(r["quinella"]["2=5"], 2.5)
        self.assertNotIn("5=2", r["quinella"])

    def test_missing_value_and_broken(self):
        html = _exacta(lambda a, b: "欠場" if 3 in (a, b) else "5.0") + _quinella()
        r = odds.parse_exacta_quinella(html)
        self.assertEqual(len(r["exacta"]), 20)        # 3号艇を含む10通りは数値でないので含めない
        with self.assertRaises(odds.OddsTableError):
            odds.parse_exacta_quinella(_exacta())        # 2連複の表が無い
        with self.assertRaises(odds.OddsTableError):
            odds.parse_exacta_quinella(_exacta().replace('<td class="is-fs14">2</td>', '<td class="is-fs14">9</td>', 1)
                                       + _quinella())

    def test_load_day_status(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "odds2" / "2026" / "2026-12-02"
            d.mkdir(parents=True)
            (d / "202612020101_m3.html.gz").write_bytes(gzip.compress((_exacta() + _quinella()).encode()))
            (d / "202612020102_m3.html.gz").write_bytes(gzip.compress(
                '<span class="title7_mainLabel">2連単オッズ</span><p>※ 該当レースは中止になりました。</p>'.encode()))
            (d / "202612020103_m3.html.gz").write_bytes(gzip.compress(b"<html></html>"))
            r = odds.load_odds2_day(t, dt.date(2026, 12, 2))
            self.assertEqual({k: v["status"] for k, v in r.items()},
                             {"202612020101": "ok", "202612020102": "canceled", "202612020103": "parse_failed"})


if __name__ == "__main__":
    unittest.main()


class TestOdds2Score(unittest.TestCase):
    def test_probs_and_score(self):
        import json
        import numpy as np
        from asahi_ai import odds2_score
        from asahi_ai.model import PERMS
        tri = np.full(120, 1 / 120)
        tri[[i for i, (a, b, c) in enumerate(PERMS) if (a, b) == (0, 1)]] += 0.01   # 1-2 を少し高く
        tri = tri / tri.sum()
        ex = odds2_score.exacta_probs(tri)
        self.assertAlmostEqual(sum(ex.values()), 1.0)
        self.assertEqual(max(ex, key=ex.get), "1-2")
        qu = odds2_score.quinella_probs(ex)
        self.assertAlmostEqual(sum(qu.values()), 1.0)
        self.assertAlmostEqual(qu["1=2"], ex["1-2"] + ex["2-1"])
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "odds2" / "2026" / "2026-12-02"
            d.mkdir(parents=True)
            (d / "202612020101_m3.html.gz").write_bytes(gzip.compress((_exacta(lambda a, b: "40.0") + _quinella()).encode()))
            pays = [{"race_id": "202612020101", "bet_type": "exacta", "combination": "1-2", "payout_yen": 4000, "payout_kind": "hit"},
                    {"race_id": "202612020101", "bet_type": "quinella", "combination": "1-2", "payout_yen": 1500, "payout_kind": "hit"}]
            r = odds2_score.score(Path(t), dt.date(2026, 12, 2), pays, {"202612020101"}, {"202612020101": {"tri": list(tri)}}, {})
            m = r["morning"]
            self.assertEqual(m["races"], 1)
            self.assertEqual(m["ex_top"], {"bet": 100, "hits": 1, "pay": 4000, "roi": 40.0})
            self.assertEqual(m["qu_top"]["hits"], 1)
            self.assertEqual(m["ex_ev1.0"]["tickets"], 30)              # 確率 1/30 前後 × 40倍 ≥ 1 → 全部
            self.assertEqual(r["pre"]["races"], 0)
            self.assertTrue((Path(t) / "scores_odds2" / "2026" / "2026-12-02.json").exists())
            json.loads((Path(t) / "scores_odds2" / "2026" / "2026-12-02.json").read_text())

from __future__ import annotations

import gzip
import importlib.util
import unittest

HAS_BS4 = importlib.util.find_spec("bs4") is not None
from asahi_ai import beforeinfo  # noqa: E402


def page(ex=("6.70", "6.83", "6.75", "6.75", "", "6.90"), order=(1, 2, 3, 4, 5, 6),
         st=(".06", ".15", "F.02", ".07", "L", ".25"), n=6):
    bodies = []
    for ln in range(1, n + 1):
        bodies.append(f"""<tbody><tr><td class="is-boatColor{ln}">{ln}</td><td></td><td>選手{ln}</td>
<td>52.{ln}kg</td><td>{ex[ln - 1]}</td><td>-0.5</td><td></td><td></td><td>R</td><td></td></tr>
<tr><td>進入</td><td></td></tr></tbody>""")
    rows = "".join(f"""<tr><td colspan="3"><div class="table1_boatImage1">
<span class="table1_boatImage1Number is-type1">{lane}</span><span class="table1_boatImage1Time">{s}</span></div></td></tr>"""
                   for lane, s in zip(order, st))
    return f"""<html><body>
<div class="weather1"><p class="weather1_title">水面気象情報　2R時点</p><div class="weather1_body">
<div class="weather1_bodyUnit is-direction"><p class="weather1_bodyUnitImage is-direction14"></p></div>
<div class="weather1_bodyUnit is-weather"><p class="weather1_bodyUnitImage is-weather1"></p>
<div class="weather1_bodyUnitLabel"><span class="weather1_bodyUnitLabelTitle">晴</span></div></div>
<div class="weather1_bodyUnit is-wind"><div class="weather1_bodyUnitLabel"><span class="weather1_bodyUnitLabelTitle">風速</span>
<span class="weather1_bodyUnitLabelData">4m</span></div></div>
<div class="weather1_bodyUnit is-windDirection"><p class="weather1_bodyUnitImage is-wind10"></p></div>
<div class="weather1_bodyUnit is-wave"><div class="weather1_bodyUnitLabel"><span class="weather1_bodyUnitLabelTitle">波高</span>
<span class="weather1_bodyUnitLabelData">3cm</span></div></div></div></div>
<table class="is-w748">{''.join(bodies)}</table>
<table class="is-w238"><thead><tr><th>コース</th></tr></thead><tbody>{rows}</tbody></table>
</body></html>"""


@unittest.skipUnless(HAS_BS4, "bs4 が無い")
class TestParse(unittest.TestCase):
    def test_normal_and_gzip(self):
        p = beforeinfo.parse(gzip.compress(page().encode()))
        self.assertEqual(sorted(p["boats"]), [1, 2, 3, 4, 5, 6])
        self.assertEqual(p["boats"][1]["ex_time"], 6.70)
        self.assertIsNone(p["boats"][5]["ex_time"])           # 空の展示タイムは None（推定で埋めない）
        self.assertEqual(p["boats"][2]["weight"], 52.2)
        self.assertEqual([s["lane"] for s in p["start"]], [1, 2, 3, 4, 5, 6])
        self.assertEqual(p["start"][2]["st"], -0.02)
        self.assertEqual(p["start"][2]["st_flag"], "F")
        self.assertIsNone(p["start"][4]["st"])
        self.assertEqual(p["start"][4]["st_flag"], "L")
        self.assertEqual(p["weather"], {"title": "水面気象情報　2R時点", "weather": "晴", "wind_speed_m": 4.0,
                                        "wind_dir_icon": 10, "wave_cm": 3.0})

    def test_course_order(self):
        p = beforeinfo.parse(page(order=(2, 1, 3, 4, 5, 6)))
        self.assertEqual(p["start"][0], {"course": 1, "lane": 2, "st": 0.06, "st_flag": None})

    def test_structure_errors(self):
        with self.assertRaises(beforeinfo.BeforeinfoError):
            beforeinfo.parse("<html></html>")
        with self.assertRaises(beforeinfo.BeforeinfoError):
            beforeinfo.parse(page(n=5))


class TestExFeatures(unittest.TestCase):
    def test_same_definition_as_training(self):
        boats = {1: {"ex_time": 6.70}, 2: {"ex_time": 6.83}, 3: {"ex_time": 6.75}, 4: {"ex_time": 6.75},
                 5: {"ex_time": None}, 6: {"ex_time": 6.90}}
        f = beforeinfo.ex_features(boats)
        mean = (6.70 + 6.83 + 6.75 + 6.75 + 6.90) / 5
        self.assertEqual(f[1]["ex_rank"], 1)
        self.assertEqual(f[3]["ex_rank"], 2.5)                # 同じタイムは平均の順位（pandas の rank average と同じ）
        self.assertAlmostEqual(f[2]["ex_diff"], 6.83 - mean)
        self.assertAlmostEqual(f[6]["ex_gap_best"], 0.20)
        self.assertEqual(f[5], {k: None for k in beforeinfo.EX})

    def test_matches_pandas(self):
        import pandas as pd
        boats = {i: {"ex_time": v} for i, v in enumerate([6.8, 6.7, None, 6.7, 6.9, 6.85], 1)}
        f = beforeinfo.ex_features(boats)
        s = pd.Series({i: b["ex_time"] for i, b in boats.items()}, dtype=float)
        for ln in boats:
            if boats[ln]["ex_time"] is None:
                continue
            self.assertAlmostEqual(f[ln]["ex_rank"], s.rank(method="average")[ln])
            self.assertAlmostEqual(f[ln]["ex_diff"], s[ln] - s.mean())
            self.assertAlmostEqual(f[ln]["ex_gap_best"], s[ln] - s.min())


if __name__ == "__main__":
    unittest.main()


class TestCourse(unittest.TestCase):
    def test_course_features(self):
        start = [{"course": 1, "lane": 2}, {"course": 2, "lane": 1}] + [{"course": c, "lane": c} for c in range(3, 7)]
        f = beforeinfo.course_features(start)
        self.assertEqual(f[2], {"course": 1.0, "course_shift": -1.0, "n_moved": 2.0})   # 2号艇が前付けでイン
        self.assertEqual(f[3]["course_shift"], 0.0)

    def test_duplicate_course_is_ignored(self):
        start = [{"course": 1, "lane": 1}, {"course": 1, "lane": 2}]
        self.assertIsNone(beforeinfo.course_features(start)[1]["course"])

    def test_course_from_results_matches(self):
        import pandas as pd
        r = pd.DataFrame({"race_id": ["r"] * 6, "lane": range(1, 7), "course": [2, 1, 3, 4, 5, 6]})
        c = beforeinfo.course_from_results(r).set_index("lane")
        live = beforeinfo.course_features([{"course": int(cc), "lane": ln} for ln, cc in zip(range(1, 7), [2, 1, 3, 4, 5, 6])])
        for ln in range(1, 7):
            for k in beforeinfo.COURSE:
                self.assertEqual(float(c.loc[ln, k]), live[ln][k])   # 学習と本番で同じ定義

import unittest
from asahi_ai import original_ex_parse as P

HTML = """<table><tr><th>枠</th><th>体重</th><th>展示</th><th>一周</th><th>まわり足</th><th>直線</th></tr>
<tr><td>1</td><td>52.0</td><td>6.58</td><td>35.90</td><td>5.60</td><td>6.60</td></tr>
<tr><td>2</td><td>51.5</td><td>6.65</td><td>36.42</td><td>5.58</td><td>-</td></tr>
<tr><td>3</td><td>52.3</td><td>6.72</td><td>36.70</td><td>5.67</td><td>6.87</td></tr>
<tr><td>4</td><td>45.5</td><td>6.63</td><td>37.20</td><td>5.63</td><td>6.90</td></tr>
<tr><td>5</td><td>53.5</td><td>6.67</td><td>37.50</td><td>5.70</td><td>6.97</td></tr>
<tr><td>6</td><td>52.0</td><td>6.59</td><td>36.55</td><td>5.45</td><td>6.92</td></tr></table>"""


class TestParse(unittest.TestCase):
    def test_basic(self):
        r = P.parse(HTML)
        self.assertEqual(len(r), 6)
        self.assertEqual(r[1]["lap"], 35.9)
        self.assertEqual(r[1]["turn"], 5.6)
        self.assertIsNone(r[2]["straight"])   # 「-」は計測できなかった

    def test_toda_xml(self):
        x = "<table>" + "".join(f"<record><teiban>{i}</teiban><ttime>6.68</ttime><str>6.9{i}</str><cnr>5.1{i}</cnr><rnd>35.8{i}</rnd></record>" for i in range(1, 7)) + "</table>"
        r = P.parse(x)
        self.assertEqual(r[1], {"lap": 35.81, "turn": 5.11, "straight": 6.91, "ex": 6.68, "eval": None})

    def test_none(self):
        self.assertEqual(P.parse("<table><tr><td>1</td></tr></table>"), {})


if __name__ == "__main__":
    unittest.main()

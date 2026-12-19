import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from asahi_ai import original_ex as ox

JST = ox.JST


class TestOriginalEx(unittest.TestCase):
    def test_request(self):
        u, h = ox.request_for("202612180512")
        self.assertIn("boatrace-tamagawa.com/sp/ajax/ajax_yosou.php?targetday=20261218&race=12&req=cyokuzen", u)
        self.assertEqual(h["X-Requested-With"], "XMLHttpRequest")
        u, _ = ox.request_for("202612150912")
        self.assertIn("req=sttenji", u)
        u, h = ox.request_for("202612182403")
        self.assertEqual(u, "https://omurakyotei.jp/yosou/sp/syussou/?day=20261218&race=03")
        self.assertNotIn("X-Requested-With", h)
        u, _ = ox.request_for("202612190201")
        self.assertEqual(u, "https://www.boatrace-toda.jp/xml/kaisai/20261219/race_table_original_01.xml")

    def _run(self, codes, ids):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            calls = []

            def fetcher(url, headers):
                calls.append(url)
                c = codes.pop(0) if codes else 200
                return c, ("一周 まわり足 直線".encode() if c == 200 else None)
            with mock.patch.object(ox, "race_ids", lambda data, day: ids if day == dt.date(2026, 12, 18) else []), \
                 mock.patch.object(ox, "push", lambda data, n: True):
                st = ox.run(data, dt.date(2026, 12, 18), dt.date(2026, 12, 18), dt.time(5, 40), 10,
                            fetcher=fetcher, sleep=lambda s: None,
                            now=lambda: dt.datetime(2026, 12, 19, 1, 0, tzinfo=JST))
            return st, calls

    def test_block_one_venue(self):
        ids = ["202612180501", "202612181401", "202612180502", "202612181402", "202612180503", "202612181403", "202612180504"]
        st, calls = self._run([403, 200, 403, 200, 403, 200], ids)
        self.assertEqual(st["blocked_venues"], 1)
        self.assertEqual(st["fetched"], 3)
        self.assertEqual(sum("tamagawa" in u for u in calls), 3)   # 3回拒否で多摩川はやめる

    def test_time_stop(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(ox, "race_ids", lambda data, day: ["202612180501"]), \
                 mock.patch.object(ox, "push", lambda data, n: True):
                st = ox.run(Path(d), dt.date(2026, 12, 18), dt.date(2026, 12, 18), dt.time(5, 40), 10,
                            fetcher=lambda u, h: (200, b""), sleep=lambda s: None,
                            now=lambda: dt.datetime(2026, 12, 19, 6, 0, tzinfo=JST))
            self.assertEqual(st["stopped"], "time")

    def test_interleave(self):
        import types
        b = types.SimpleNamespace(races=[{"race_id": r} for r in
                                         ["202612180501", "202612180502", "202612181401", "202612181402", "202612180101"]])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "raw" / "B" / "2026"
            p.mkdir(parents=True)
            (p / "b261218.lzh").write_bytes(b"x")
            with mock.patch.object(ox.archive, "extract_single", lambda x: types.SimpleNamespace(data=b"")), \
                 mock.patch.object(ox.parse_b, "parse_b", lambda data, day: b):
                ids = ox.race_ids(Path(d), dt.date(2026, 12, 18))
        self.assertEqual(ids, ["202612180501", "202612181401", "202612180502", "202612181402"])


if __name__ == "__main__":
    unittest.main()

"""過去の直前情報の収集（Project 54）のテスト。ネットにはつながない。"""
import datetime as dt
import shutil
import tempfile
import unittest
from pathlib import Path

from asahi_ai import beforeinfo_backfill as bb

SRC = Path("/home/claude/adw/raw/B/2026/b261201.lzh")
PAGE = "<th>スタート展示</th><span class='table1_boatImage1Time'>.05</span>".encode()


@unittest.skipUnless(SRC.exists(), "B ファイルが無い")
class TestBackfill(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "raw" / "B" / "2026").mkdir(parents=True)
        shutil.copy(SRC, self.tmp / "raw" / "B" / "2026" / SRC.name)
        self.clock = {"t": dt.datetime(2026, 12, 5, 0, 10, tzinfo=bb.JST)}
        bb.push = lambda data, n: True

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _sleep(self, s):
        self.clock["t"] += dt.timedelta(seconds=s)

    def test_fetch_skip_and_interval(self):
        calls = []
        def fetch(url):
            calls.append(url)
            return 200, PAGE, None
        st = bb.run(self.tmp, dt.date(2026, 12, 1), dt.date(2026, 12, 1), dt.time(5, 40), 5,
                    fetch=fetch, sleep=self._sleep, now=lambda: self.clock["t"])
        n = len(bb.race_ids(self.tmp, dt.date(2026, 12, 1)))
        self.assertEqual(st["fetched"], n)
        self.assertEqual(st["stopped"], "done")
        # 間隔は最低 20秒
        self.assertGreaterEqual((self.clock["t"] - dt.datetime(2026, 12, 5, 0, 10, tzinfo=bb.JST)).total_seconds(), 20 * n)
        st2 = bb.run(self.tmp, dt.date(2026, 12, 1), dt.date(2026, 12, 1), dt.time(23, 59), 20,
                     fetch=fetch, sleep=self._sleep, now=lambda: dt.datetime(2026, 12, 5, 1, 0, tzinfo=bb.JST))
        self.assertEqual(st2["fetched"], 0)
        self.assertEqual(st2["skipped"], n)

    def test_stop_after_three_refusals(self):
        calls = []
        def fetch(url):
            calls.append(url)
            return 403, None, "HTTP 403"
        st = bb.run(self.tmp, dt.date(2026, 12, 1), dt.date(2026, 12, 1), dt.time(5, 40), 20,
                    fetch=fetch, sleep=self._sleep, now=lambda: self.clock["t"])
        self.assertTrue(st["blocked"])
        self.assertEqual(len(calls), 3)

    def test_stop_at_time(self):
        st = bb.run(self.tmp, dt.date(2026, 12, 1), dt.date(2026, 12, 1), dt.time(5, 40), 20,
                    fetch=lambda u: (200, PAGE, None), sleep=self._sleep,
                    now=lambda: dt.datetime(2026, 12, 5, 6, 0, tzinfo=bb.JST))
        self.assertEqual(st["stopped"], "time")
        self.assertEqual(st["fetched"], 0)

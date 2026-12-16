"""朝の番組表は公式 B を主にし、無いときだけ BoatraceOpenAPI を使う（2026-12-15）。"""
import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from asahi_ai import daily

D = dt.date(2026, 12, 16)


class Stop(Exception):
    pass


def _b_file(tmp):
    p = Path(tmp) / "raw" / "B" / "2026" / "b261216.lzh"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def _patch_b(races, issues):
    return [mock.patch.object(daily.archive, "extract_single", lambda b: type("X", (), {"data": b})()),
            mock.patch.object(daily.parse_b, "parse_b", lambda data, d: None),
            mock.patch.object(daily, "b_to_tables", lambda b, d: (races, pd.DataFrame(), issues))]


class MorningBFirst(unittest.TestCase):
    def test_retry_then_give_up(self):
        calls, waits = [], []
        with mock.patch.object(daily, "_ensure_raw", lambda data, kind, d, purpose="morning": calls.append(kind) or False):
            self.assertFalse(daily._get_official_b(None, D, sleep=waits.append))
        self.assertEqual(calls, ["B"] * (daily.B_RETRIES + 1))
        self.assertEqual(len(waits), daily.B_RETRIES)

    def test_retry_succeeds_on_second_try(self):
        res = iter([False, True])
        waits = []
        with mock.patch.object(daily, "_ensure_raw", lambda *a, **k: next(res)):
            self.assertTrue(daily._get_official_b(None, D, sleep=waits.append))
        self.assertEqual(len(waits), 1)

    def test_b_first_does_not_touch_openapi(self):
        def no_fetch(d):
            raise AssertionError("BoatraceOpenAPI を読んではいけない")

        def stop(*a, **k):
            raise Stop
        with tempfile.TemporaryDirectory() as tmp:
            _b_file(tmp)
            ps = _patch_b(pd.DataFrame({"race_id": ["r1"]}), []) + [
                mock.patch.object(daily, "_get_official_b", lambda data, d: True),
                mock.patch.object(daily.morning, "fetch", no_fetch),
                mock.patch.object(daily, "_ensure_raw", lambda *a, **k: True),
                mock.patch.object(daily.dataset, "load", stop)]
            for p in ps:
                p.start()
            try:
                with self.assertRaises(Stop):   # B で番組表が作れて、その先（過去の成績の読み込み）まで進んだ
                    daily.run_morning(Path(tmp), D, None)
            finally:
                for p in ps:
                    p.stop()

    def test_openapi_only_when_b_missing(self):
        fetched = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(daily, "_get_official_b", lambda data, d: False), \
                mock.patch.object(daily.morning, "fetch", lambda d: fetched.append(d) or (404, None, None, "not found")):
            r = daily.run_morning(Path(tmp), D, None)
        self.assertEqual(fetched, [D])
        self.assertEqual(r["status"], "no_program")

    def test_b_stop_then_openapi_missing_is_program_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            _b_file(tmp)
            ps = _patch_b(pd.DataFrame(), [{"level": "stop", "check": "x"}]) + [
                mock.patch.object(daily, "_get_official_b", lambda data, d: True),
                mock.patch.object(daily.morning, "fetch", lambda d: (404, None, None, "not found"))]
            for p in ps:
                p.start()
            try:
                r = daily.run_morning(Path(tmp), D, None)
            finally:
                for p in ps:
                    p.stop()
        self.assertEqual(r["status"], "program_stop")


if __name__ == "__main__":
    unittest.main()

"""3連単オッズの解析（ラベル方式）と記録の試験。合成 HTML（各セルに組番を埋め込み、取り違えを検出できる形）。"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HAS_BS4 = importlib.util.find_spec("bs4") is not None
from asahi_ai import odds, odds_capture  # noqa: E402


def _pairs(first, order):
    pairs = [(b, c) for b in range(1, 7) for c in range(1, 7) if len({first, b, c}) == 3]
    if order == "rev":
        pairs.sort(key=lambda x: (x[0], -x[1]))
    return pairs


def page(firsts=(1, 2, 3, 4, 5, 6), order="lex", absent=(), override=None, with_thead=True, dup=False):
    override = override or {}
    h = ['<html><body><p>オッズ更新時間 14:52</p><table class="dummy"><tbody><tr><td>1R</td></tr></tbody></table><table>']
    if with_thead:
        h.append("<thead><tr>" + "".join(f'<th>{a}</th><th colspan="2">選手{a}</th>' for a in firsts) + "</tr></thead>")
    h.append("<tbody>")
    for r in range(20):
        h.append("<tr>")
        for a in firsts:
            b, c = _pairs(a, order)[r]
            if dup and r == 1 and a == firsts[0]:
                b, c = _pairs(a, order)[0]
            if r % 4 == 0:
                h.append(f'<td rowspan="4">{b}</td>')
            h.append(f"<td>{c}</td>")
            if {a, b, c} & set(absent):
                h.append('<td class="oddsPoint is-miss">欠場</td>')
            else:
                h.append(f'<td class="oddsPoint">{override.get((a, b, c), f"{a}{b}{c}.5")}</td>')
        h.append("</tr>")
    h.append("</tbody></table></body></html>")
    return "".join(h)


def expected(absent=()):
    return {f"{a}-{b}-{c}": float(f"{a}{b}{c}.5") for a in range(1, 7) for b in range(1, 7) for c in range(1, 7)
            if len({a, b, c}) == 3 and not ({a, b, c} & set(absent))}


@unittest.skipUnless(HAS_BS4, "bs4 が無い")
class TestParse(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(odds.parse_trifecta(page()), expected())

    def test_order_follows_labels(self):
        self.assertEqual(odds.parse_trifecta(page(firsts=(6, 5, 4, 3, 2, 1), order="rev")), expected())

    def test_absent(self):
        got = odds.parse_trifecta(page(absent=(2, 5)))
        self.assertEqual(got, expected(absent=(2, 5)))
        self.assertEqual(len(got), 24)

    def test_non_numeric(self):
        got = odds.parse_trifecta(page(override={(1, 2, 3): "1,234.5", (2, 1, 3): "-", (3, 1, 2): "0.0"}))
        self.assertEqual((got["1-2-3"], "2-1-3" in got, "3-1-2" in got, len(got)), (1234.5, False, False, 118))

    def test_structure_errors(self):
        for kw in ({"dup": True}, {"with_thead": False}, {"firsts": (1, 2, 3, 4, 5, 5)}):
            with self.assertRaises(odds.OddsTableError):
                odds.parse_trifecta(page(**kw))
        with self.assertRaises(odds.OddsTableError):
            odds.parse_trifecta("<html>発売前</html>")

    def test_update_text(self):
        self.assertEqual(odds.page_update_text(page()), "オッズ更新時間 14:52")


class TestCapture(unittest.TestCase):
    def _pred(self, tmp, n=30):
        p = Path(tmp) / "predictions" / "2026" / "2026-11-24.jsonl"
        p.parent.mkdir(parents=True)
        rows = []
        for i in range(n):
            pw = [0.9 - i * 0.02] + [(0.1 + i * 0.02) / 5] * 5
            tri = [1 / 120] * 120
            rows.append({"race_id": f"202611240{i % 9 + 1}{i // 9 + 1:02d}", "p_win": pw, "tri": tri,
                         "race_closed_at": f"2026-11-24 {10 + i // 6:02d}:{(i * 7) % 60:02d}:00"})
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return p

    def test_targets_union_top20(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = odds_capture.targets(self._pred(tmp), top_n=5)
            self.assertLessEqual(len(t), 10)
            self.assertTrue(all("danger" in x["flags"] or "upset" in x["flags"] for x in t))
            self.assertEqual([x["closed_at"] for x in t], sorted(x["closed_at"] for x in t))

    @unittest.skipUnless(HAS_BS4, "bs4 が無い")
    def test_run_waits_and_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._pred(tmp, n=6)
            clock = {"t": dt.datetime(2026, 11, 24, 8, 0, tzinfo=odds_capture.JST)}
            def now():
                return clock["t"]
            def sleep(s):
                clock["t"] += dt.timedelta(seconds=s)
            saved = []
            with mock.patch.object(odds, "fetch_html", return_value=(200, page().encode(), None)), \
                    mock.patch.object(odds_capture, "_save_and_push", side_effect=lambda d, p, r: (saved.append(r) if isinstance(r, dict) else None, p.parent.mkdir(parents=True, exist_ok=True), p.write_text("x"))):
                st = odds_capture.run(Path(tmp), dt.date(2026, 11, 24), 600, sleep=sleep, now=now, news=lambda: {})
            self.assertEqual(st["targets"], 6)
            self.assertEqual(st["captured"], 12)                     # 6レース × 2回
            self.assertTrue(all(r["n_odds"] == 120 for r in saved))
            self.assertTrue(all(2.9 <= r["minutes_before"] <= 10.1 for r in saved))  # 締切の 10 分前・3 分前
            self.assertEqual({r["snapshot"] for r in saved}, {"m10", "m3"})
            self.assertEqual(st["beforeinfo"], 6)                    # 直前情報は m3 のときに1回
            self.assertEqual(st["odds2"], 6)                         # 2連単・2連複のページも m3 のときに1回
            self.assertEqual(len(list(Path(tmp).glob("odds2/2026/2026-11-24/*_m3.html.gz"))), 6)
            self.assertEqual(len(list(Path(tmp).glob("beforeinfo/2026/2026-11-24/*_m3.html.gz"))), 6)

    @unittest.skipUnless(HAS_BS4, "bs4 が無い")
    def test_stop_before_long_wait_and_resume(self):
        """区切りの時刻より後の取得は待たずに残し（実行の時間の上限を超えない）、次の実行で続きを取る。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._pred(tmp, n=6)   # 締切 10:00〜10:35 → 取得の予定は 09:50〜10:32
            clock = {"t": dt.datetime(2026, 11, 24, 8, 0, tzinfo=odds_capture.JST)}
            def now():
                return clock["t"]
            def sleep(s):
                clock["t"] += dt.timedelta(seconds=s)
            saved = []
            with mock.patch.object(odds, "fetch_html", return_value=(200, page().encode(), None)), \
                    mock.patch.object(odds_capture, "_save_and_push", side_effect=lambda d, p, r: (saved.append(r) if isinstance(r, dict) else None, p.parent.mkdir(parents=True, exist_ok=True), p.write_text("x"))):
                st = odds_capture.run(Path(tmp), dt.date(2026, 11, 24), 150, sleep=sleep, now=now, news=lambda: {})   # 区切り 10:30
                self.assertEqual(st["remaining"], 1)
                self.assertLessEqual(clock["t"], dt.datetime(2026, 11, 24, 10, 31, tzinfo=odds_capture.JST))
                st2 = odds_capture.run(Path(tmp), dt.date(2026, 11, 24), 150, sleep=sleep, now=now, news=lambda: {})
            self.assertEqual(st["captured"] + st2["captured"], 12)
            self.assertEqual(st2["remaining"], 0)
            self.assertEqual(len({(r["race_id"], r["snapshot"]) for r in saved}), 12)

    @unittest.skipUnless(HAS_BS4, "bs4 が無い")
    def test_long_wait_beyond_limit_sleeps_until_limit(self):
        """夜中に起動して最初の取得が区切りより後なら、区切りの時刻まで待ってから次の実行へ回す（すぐ終わって起動を繰り返さない）。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._pred(tmp, n=6)   # 取得の予定は 09:50〜
            clock = {"t": dt.datetime(2026, 11, 24, 2, 0, tzinfo=odds_capture.JST)}
            def sleep(s):
                clock["t"] += dt.timedelta(seconds=s)
            st = odds_capture.run(Path(tmp), dt.date(2026, 11, 24), 330, sleep=sleep, now=lambda: clock["t"], news=lambda: {})
            self.assertEqual(st["remaining"], 12)
            self.assertEqual(st["captured"], 0)
            self.assertEqual(clock["t"], dt.datetime(2026, 11, 24, 7, 30, tzinfo=odds_capture.JST))   # 区切り（2:00＋330分）まで待った
            # 次の実行（7:30 起動、区切り 13:00）で全部取れる
            with mock.patch.object(odds, "fetch_html", return_value=(200, page().encode(), None)), \
                    mock.patch.object(odds_capture, "_save_and_push", side_effect=lambda d, p, r: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text("x"))):
                st2 = odds_capture.run(Path(tmp), dt.date(2026, 11, 24), 330, sleep=sleep, now=lambda: clock["t"], news=lambda: {})
            self.assertEqual(st2["remaining"], 0)
            self.assertEqual(st2["captured"], 12)

    def test_news_races(self):
        rc = {"date": "20261124",
              "danger_boat1": [{"venue_num": 1, "race": 1}], "manshuu_alert": [{"venue_num": 2, "race": 3}],
              "all_danger": [{"venue_num": 1, "race": 1, "score": 50}, {"venue_num": 4, "race": 5, "score": 65},
                             {"venue_num": 6, "race": 7, "score": 90}],
              "all_manshuu": [{"venue_num": 6, "race": 7, "score": 70}, {"venue_num": 8, "race": 9, "score": 85},
                              {"venue_num": 2, "race": 3, "score": 40}]}
        st = {"20261124": {"ranking": [{"venue_num": 6, "race": 7}]}}
        got = odds_capture.news_races(dt.date(2026, 11, 24), fetch=lambda n: rc if n == "ranking_cache.json" else st)
        self.assertEqual(got["202611240101"], ["news_danger"])           # スコア 50 は A 未満
        self.assertEqual(got["202611240203"], ["news_manshuu"])
        self.assertEqual(got["202611240405"], ["news_mi27"])             # 危険艇だけで 65 → 27.0
        self.assertEqual(got["202611240809"], ["news_mi27"])             # 万舟だけで 85 → 29.6
        self.assertEqual(got["202611240607"], ["news_rank"])             # 両方に載る → 27.0 ではない
        # 日付が違う・読めないときは空
        self.assertEqual(odds_capture.news_races(dt.date(2026, 11, 25), fetch=lambda n: rc if n == "ranking_cache.json" else st), {})
        self.assertEqual(odds_capture.news_races(dt.date(2026, 11, 24), fetch=lambda n: None), {})

    @unittest.skipUnless(HAS_BS4, "bs4 が無い")
    def test_news_added_during_run(self):
        """AI新聞が実行の途中で公開されても、読み直して対象に足す。予測に無いレースは足さない。"""
        with tempfile.TemporaryDirectory() as tmp:
            p = self._pred(tmp, n=30)
            rows = [json.loads(l) for l in p.read_text().splitlines()]
            extra = rows[0]["race_id"]
            clock = {"t": dt.datetime(2026, 11, 24, 8, 0, tzinfo=odds_capture.JST)}
            def now():
                return clock["t"]
            def sleep(s):
                clock["t"] += dt.timedelta(seconds=s)
            def news():   # 09:00 より後に公開される
                if clock["t"] < dt.datetime(2026, 11, 24, 9, 0, tzinfo=odds_capture.JST):
                    return {}
                return {extra: ["news_rank"], "202611249912": ["news_danger"]}
            saved = []
            with mock.patch.object(odds, "fetch_html", return_value=(200, page().encode(), None)), \
                    mock.patch.object(odds_capture, "_save_and_push", side_effect=lambda d, pp, r: (saved.append(r) if isinstance(r, dict) else None, pp.parent.mkdir(parents=True, exist_ok=True), pp.write_text("x"))):
                base = [{"race_id": rows[5]["race_id"], "closed_at": rows[5]["race_closed_at"], "flags": ["danger"]}]
                with mock.patch.object(odds_capture, "targets", return_value=base):
                    st = odds_capture.run(Path(tmp), dt.date(2026, 11, 24), 900, sleep=sleep, now=now, news=news)
            self.assertEqual(st["news_added"], 1)
            got = [r for r in saved if r["race_id"] == extra]
            self.assertEqual({r["snapshot"] for r in got}, {"m10", "m3"})
            self.assertTrue(all(r["flags"] == ["news_rank"] for r in got))
            self.assertFalse(any(r["race_id"] == "202611249912" for r in saved))

    def test_push_retries_then_gives_up_without_raising(self):
        calls = {"n": 0}
        def git(data, *args):
            calls["n"] += 1
            if args[0] == "pull" and calls["n"] < 5:
                raise subprocess.CalledProcessError(1, "git")
        slept = []
        with mock.patch.object(odds_capture, "_git", side_effect=git), mock.patch.object(odds_capture.subprocess, "run"):
            self.assertTrue(odds_capture._push(Path("."), tries=6, sleep=slept.append))
        self.assertEqual(slept, [5, 10, 20, 40][:len(slept)])
        with mock.patch.object(odds_capture, "_git", side_effect=subprocess.CalledProcessError(1, "git")), \
                mock.patch.object(odds_capture.subprocess, "run"):
            self.assertFalse(odds_capture._push(Path("."), tries=3, sleep=lambda s: None))

    def test_stop_for_the_day_when_refused(self):
        """公式サイトに続けて拒否（403）されたら、その日は取りにいかない。続きの実行も起動しない。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._pred(tmp, n=6)
            clock = {"t": dt.datetime(2026, 11, 24, 8, 0, tzinfo=odds_capture.JST)}
            def now():
                return clock["t"]
            def sleep(s):
                clock["t"] += dt.timedelta(seconds=s)
            calls = []
            def fetch(url):
                calls.append(url)
                return 403, None, "HTTP 403"
            with mock.patch.object(odds, "fetch_html", side_effect=fetch), \
                    mock.patch.object(odds_capture, "_save_and_push", side_effect=lambda d, pp, r: (pp.parent.mkdir(parents=True, exist_ok=True), pp.write_text("x"))):
                t0 = clock["t"]
                st = odds_capture.run(Path(tmp), dt.date(2026, 11, 24), 900, sleep=sleep, now=now, news=lambda: {})
                self.assertTrue(st["paused"])      # 1回目の拒否：30分休んで1回だけ再開（本人 12/16）
                self.assertTrue(st["blocked"])     # 再開後にまた拒否 → その日は終わり
                self.assertEqual(st["remaining"], 0)
                self.assertEqual(len(calls), 2 * odds_capture.BLOCK_AFTER)
                self.assertGreaterEqual(clock["t"] - t0, dt.timedelta(minutes=odds_capture.PAUSE_MIN))
                st2 = odds_capture.run(Path(tmp), dt.date(2026, 11, 24), 900, sleep=sleep, now=now, news=lambda: {})
            self.assertEqual(st2["status"], "blocked_today")
            self.assertEqual(len(calls), 2 * odds_capture.BLOCK_AFTER)   # 止めた後は1件も取りにいかない

    def test_next_run_waits_until_resume(self):
        """休み中に始まった続きの実行は、再開の時刻まで待ってから取る（待てない長さなら取らずに終わる）。"""
        with tempfile.TemporaryDirectory() as tmp:
            self._pred(tmp, n=6)
            clock = {"t": dt.datetime(2026, 11, 24, 8, 0, tzinfo=odds_capture.JST)}
            def now():
                return clock["t"]
            def sleep(s):
                clock["t"] += dt.timedelta(seconds=s)
            mark = Path(tmp) / "odds" / "2026" / "2026-11-24" / "_paused.json"
            mark.parent.mkdir(parents=True)
            resume = clock["t"] + dt.timedelta(minutes=20)
            mark.write_text(json.dumps({"resume_at": resume.isoformat()}))
            first = []
            def fetch(url):
                first.append(clock["t"])
                return 403, None, "HTTP 403"
            with mock.patch.object(odds, "fetch_html", side_effect=fetch), \
                    mock.patch.object(odds_capture, "_save_and_push", side_effect=lambda d, pp, r: (pp.parent.mkdir(parents=True, exist_ok=True), pp.write_text("x"))):
                st = odds_capture.run(Path(tmp), dt.date(2026, 11, 24), 10, sleep=sleep, now=now, news=lambda: {})
                self.assertEqual(st["status"], "paused")
                self.assertEqual(first, [])
                odds_capture.run(Path(tmp), dt.date(2026, 11, 24), 900, sleep=sleep, now=now, news=lambda: {})
            self.assertTrue(first and first[0] >= resume)
            self.assertEqual(len(first), odds_capture.BLOCK_AFTER)   # 休みはもう使ったので、次の拒否でその日は終わり

    @unittest.skipUnless(HAS_BS4, "bs4 が無い")
    def test_records_tickets_from_paper_once(self):
        """朝刊の ranking_cache から買い目を1回だけ記録する（Project 27）。読めない版・日付違いでは記録しない。"""
        from tests.asahi_ai.test_tickets import rc
        with tempfile.TemporaryDirectory() as tmp:
            self._pred(tmp, n=6)
            clock = {"t": dt.datetime(2026, 11, 24, 8, 0, tzinfo=odds_capture.JST)}
            calls = {"n": 0}
            def paper():
                calls["n"] += 1
                if calls["n"] == 1:
                    return rc("20261123")            # 最初は前日の版 → 記録しない
                x = rc("20261124")
                x["all_danger"][0]["venue_num"] = 1  # 202611240101（予測にあるレース）
                x["all_danger"][0]["race"] = 1
                return x
            def sleep(s):
                clock["t"] += dt.timedelta(seconds=s)
            saved = {}
            with mock.patch.object(odds, "fetch_html", return_value=(200, page().encode(), None)), \
                    mock.patch.object(odds_capture, "_save_and_push",
                                      side_effect=lambda d, p, r: (saved.__setitem__(p.name, r), p.parent.mkdir(parents=True, exist_ok=True), p.write_text("x"))):
                st = odds_capture.run(Path(tmp), dt.date(2026, 11, 24), 600, sleep=sleep, now=lambda: clock["t"],
                                      news=lambda: {}, paper=paper)
            rec = saved["2026-11-24.json"]
            self.assertEqual(list(rec["races"]), ["202611240101"])
            self.assertEqual(len(rec["races"]["202611240101"]["tickets"]["paper_18"]), 18)
            self.assertEqual(rec["races"]["202611240101"]["race_closed_at"], "2026-11-24 10:00:00")
            self.assertEqual(st["ticket_races"], 1)


if __name__ == "__main__":
    unittest.main()


class TestAgeChecks(unittest.TestCase):
    def test_source_age_min(self):
        from asahi_ai.odds_capture import source_age_min
        self.assertEqual(source_age_min("オッズ更新時間 11:12", "2026-12-02T11:28:00+09:00"), 16)
        self.assertEqual(source_age_min("オッズ更新時間 23:59", "2026-12-03T00:01:00+09:00"), 2)
        self.assertIsNone(source_age_min("締切時オッズ", "2026-12-02T11:28:00+09:00"))

    def test_model_age_days(self):
        import datetime as dt
        import json
        import tempfile
        from pathlib import Path
        from asahi_ai.daily import model_age_days
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(model_age_days(Path(d), dt.date(2026, 12, 3)))
            p = Path(d) / "models" / "lag1"
            p.mkdir(parents=True)
            (p / "meta.json").write_text(json.dumps({"created_at": "2026-11-23T03:40:00+09:00"}))
            self.assertEqual(model_age_days(Path(d), dt.date(2026, 12, 3)), 10)


class TestRescore(unittest.TestCase):
    def test_hold_and_release(self):
        import datetime as dt
        import json
        import tempfile
        from pathlib import Path
        from asahi_ai.daily import _hold_scores, _release_scores
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            for name in ("scores", "scores_pre"):
                f = base / name / "2026" / "2026-12-01.json"
                f.parent.mkdir(parents=True)
                f.write_text(json.dumps({"v": name}))
            held = _hold_scores(base, dt.date(2026, 12, 1))
            self.assertEqual(len(held), 2)
            (base / "scores" / "2026" / "2026-12-01.json").write_text(json.dumps({"v": "new"}))   # 新しい採点ができた
            _release_scores(held)
            new = json.loads((base / "scores" / "2026" / "2026-12-01.json").read_text())
            self.assertEqual((new["v"], new["replaced"]["previous"]["v"]), ("new", "scores"))
            kept = json.loads((base / "scores_pre" / "2026" / "2026-12-01.json").read_text())
            self.assertEqual(kept, {"v": "scores_pre"})   # できなければ元に戻す
            self.assertFalse(list(base.rglob("*.held")))


class TestPaperCompare(unittest.TestCase):
    def test_compare(self):
        from asahi_ai.paper_compare import compare, _same_as_prev
        ds = "20261201"
        paper = {"danger": {"races": [{"venue_num": 1, "race": r} for r in (1, 2, 3)]},
                 "manshuu": {"races": [{"venue_num": 1, "race": r} for r in (2, 3)], "top10": [{"venue_num": 1, "race": 2}]}}
        tri_lo = [0.0] * 120
        tri_lo[0] = 1.0
        tri_hi = [1 / 120] * 120
        preds = {f"{ds}01{r:02d}": {"p_win": [pw, 0, 0, 0, 0, 0], "tri": t}
                 for r, pw, t in ((1, 0.9, tri_lo), (2, 0.2, tri_hi), (3, 0.5, tri_lo), (4, 0.1, tri_hi))}
        lost = {f"{ds}0101": False, f"{ds}0102": True, f"{ds}0103": True, f"{ds}0104": True}
        mans = {f"{ds}0102": True, f"{ds}0103": False, f"{ds}0104": True}
        r = compare(paper, ds, preds, lost, mans)
        self.assertEqual(r["danger"]["paper"], {"done": 3, "hit": 2})
        self.assertEqual(r["danger"]["model_all"], {"done": 4, "hit": 3})
        self.assertEqual(r["manshuu"]["paper"], {"done": 1, "hit": 1})
        self.assertEqual(r["manshuu"]["model_all"]["hit"], 2)
        self.assertTrue(_same_as_prev({"20261201": paper, "20261130": paper}, ds))


class TestAllRaces(unittest.TestCase):
    @unittest.skipUnless(HAS_BS4, "bs4 が無い")
    def test_all_races_m3_only_and_stop_on_first_refusal(self):
        """12/4〜1/3 は全レースの締切3分前の3連単と直前情報を取る（印の無いレースは2連単・10分前は取らない。直前情報は 12/9 から全レース）。拒否が続いたら止める。"""
        from tests.asahi_ai.test_odds import page
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "predictions" / "2026" / "2026-12-05.jsonl"
            p.parent.mkdir(parents=True)
            rows = []
            for i in range(30):
                pw = [0.9 - i * 0.02] + [(0.1 + i * 0.02) / 5] * 5
                rows.append({"race_id": f"202612050{i % 9 + 1}{i // 9 + 1:02d}", "p_win": pw, "tri": [1 / 120] * 120,
                             "race_closed_at": f"2026-12-05 {10 + i // 6:02d}:{(i * 7) % 60:02d}:00"})
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            clock = {"t": dt.datetime(2026, 12, 5, 8, 0, tzinfo=odds_capture.JST)}
            def now():
                return clock["t"]
            def sleep(s):
                clock["t"] += dt.timedelta(seconds=s)
            saved = []
            with mock.patch.object(odds, "fetch_html", return_value=(200, page().encode(), None)), \
                    mock.patch.object(odds_capture, "_save_and_push", side_effect=lambda d, pp, r: (saved.append(r) if isinstance(r, dict) else None, pp.parent.mkdir(parents=True, exist_ok=True), pp.write_text("x"))):
                st = odds_capture.run(Path(tmp), dt.date(2026, 12, 5), 900, sleep=sleep, now=now, news=lambda: {}, paper=None)
            marked = len(odds_capture.targets(p))
            self.assertEqual(st["targets"], 30)
            self.assertEqual(st["planned"], marked * 2 + (30 - marked))
            self.assertEqual(st.get("beforeinfo", 0), 30)             # 直前情報は全レース（12/9 から）
            self.assertEqual(st.get("odds2", 0), marked)               # 2連単・2連複は印のレースだけ
            # 1回目の拒否で止める
            calls = []
            def fetch(url):
                calls.append(url)
                return 403, None, "HTTP 403"
        with tempfile.TemporaryDirectory() as tmp2:
            p2 = Path(tmp2) / "predictions" / "2026" / "2026-12-05.jsonl"
            p2.parent.mkdir(parents=True)
            p2.write_text("".join(json.dumps(r) + "\n" for r in rows))
            clock["t"] = dt.datetime(2026, 12, 5, 8, 0, tzinfo=odds_capture.JST)
            with mock.patch.object(odds, "fetch_html", side_effect=fetch), \
                    mock.patch.object(odds_capture, "_save_and_push", side_effect=lambda d, pp, r: (pp.parent.mkdir(parents=True, exist_ok=True), pp.write_text("x"))):
                st = odds_capture.run(Path(tmp2), dt.date(2026, 12, 5), 900, sleep=sleep, now=now, news=lambda: {}, paper=None)
            self.assertTrue(st["blocked"])
            self.assertEqual(len(calls), 2 * odds_capture.BLOCK_AFTER)

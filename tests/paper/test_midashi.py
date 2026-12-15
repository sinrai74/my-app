"""noteの見出し画像を毎日の朝刊メールに添付する（2026-12-15）。"""
import os

from PIL import Image

import x_midashi


def test_generate(tmp_path):
    out = x_midashi.generate_midashi("20261216", str(tmp_path / "m.jpg"))
    assert out and Image.open(out).size == (1280, 670)


def test_attached(tmp_path, monkeypatch):
    import smtplib
    import x_note_report as xn
    html = tmp_path / "note.html"
    html.write_text("<p>x</p>", encoding="utf-8")
    sent = {}

    class S:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def ehlo(self): pass
        def starttls(self): pass
        def login(self, *a): pass
        def sendmail(self, a, b, msg): sent["msg"] = msg
    monkeypatch.setattr(smtplib, "SMTP", S)
    monkeypatch.setenv("GMAIL_ADDRESS", "a@example.com")
    monkeypatch.setenv("GMAIL_APP_PASS", "x")
    assert xn.send_note_report(str(html), None, [], "20261216", data=None)
    assert "midashi_20261216.jpg" in sent["msg"]
    assert os.path.exists(tmp_path / "midashi_20261216.jpg")

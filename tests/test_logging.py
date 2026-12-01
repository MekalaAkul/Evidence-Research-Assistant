import json
import re

import structlog
from pydantic import SecretStr

from research_assistant.logging_setup import configure_logging, get_logger, new_request_id
from helpers import KEY, make_settings


def setup(tmp_path, **kw):
    path = tmp_path / "t.jsonl"
    configure_logging(make_settings(**kw), path=str(path))
    return path, get_logger("t")


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_every_line_is_json_with_core_fields(tmp_path):
    path, log = setup(tmp_path)
    log.info("hello", a=1)
    log.warning("careful", b=[1, 2])
    lines = read(path)
    assert [x["event"] for x in lines] == ["hello", "careful"]
    assert all({"level", "timestamp", "event"} <= x.keys() for x in lines)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT.*Z", lines[0]["timestamp"])


def test_request_id_is_stamped_on_every_line_and_changes_per_run(tmp_path):
    path, log = setup(tmp_path)
    rid1 = new_request_id()
    log.info("a"); log.info("b")
    rid2 = new_request_id()
    log.info("c")
    ids = [x["request_id"] for x in read(path)]
    assert ids == [rid1, rid1, rid2] and rid1 != rid2 and re.fullmatch(r"[0-9a-f]{8}", rid1)


def test_logs_go_to_stderr_not_stdout(tmp_path, capsys):
    """Regression: stdout must stay clean so `research --json | jq` works."""
    path, log = setup(tmp_path)
    log.info("hello")
    out, err = capsys.readouterr()
    assert out == "" and json.loads(err)["event"] == "hello"


def test_key_is_redacted_everywhere_it_could_appear(tmp_path, capsys):
    path, log = setup(tmp_path)
    log.warning("oops", headers={"Authorization": f"Bearer {KEY}"}, note=f"key is {KEY}", nested=[{"x": [KEY]}],
                wrapped=SecretStr("hunter2"), api_key="anything", authorization="whatever")
    raw = path.read_text() + capsys.readouterr().err
    assert KEY not in raw and "hunter2" not in raw and "anything" not in raw and "whatever" not in raw
    line = read(path)[0]
    assert line["note"] == "key is ***REDACTED***" and line["api_key"] == "***REDACTED***"


def test_any_groq_shaped_key_is_redacted_even_if_it_is_not_ours(tmp_path):
    path, log = setup(tmp_path)
    other = "gsk_" + "Q" * 40
    log.info("x", text=f"saw {other} in a config")
    assert other not in path.read_text() and "gsk_***REDACTED***" in path.read_text()


def test_exception_text_is_redacted_too(tmp_path):
    path, log = setup(tmp_path)
    try:
        raise RuntimeError(f"failed with key {KEY}")
    except RuntimeError:
        log.error("boom", exc_info=True)
    line = read(path)[0]
    assert "RuntimeError" in line["exception"] and KEY not in path.read_text()


def test_long_text_is_truncated_unless_full_text_is_on(tmp_path):
    path, log = setup(tmp_path)
    log.info("big", text="x" * 500, short="ok", nested={"m": [{"content": "y" * 300}]})
    line = read(path)[0]
    assert line["text"] == "x" * 200 + "...[+300 chars]" and line["short"] == "ok"
    assert line["nested"]["m"][0]["content"].endswith("...[+100 chars]")

    path2, log2 = setup(tmp_path / "full" if (tmp_path / "full").mkdir() is None else tmp_path, log_full_text=True)
    log2.info("big", text="x" * 500)
    assert read(path2)[-1]["text"] == "x" * 500


def test_level_filtering(tmp_path):
    path, log = setup(tmp_path, log_level="WARNING")
    log.debug("d"); log.info("i"); log.warning("w"); log.error("e")
    assert [x["event"] for x in read(path)] == ["w", "e"]


def test_log_file_is_appended_not_overwritten(tmp_path):
    path, log = setup(tmp_path)
    log.info("first")
    _, log = setup(tmp_path)
    log.info("second")
    assert [x["event"] for x in read(path)] == ["first", "second"]


def _deep(n, key):
    if n == 0:
        raise RuntimeError(f"the real error, key={key}")
    _deep(n - 1, key)


def test_a_long_traceback_keeps_its_final_error_line_and_is_still_redacted(tmp_path):
    """Regression: the error line is LAST in a traceback, so truncating to 200 chars deleted it. This only showed
    up in a fresh clone, where a longer file path pushed it past the cut. Independent of path length now."""
    path, log = setup(tmp_path)
    try:
        _deep(12, KEY)
    except RuntimeError:
        log.error("boom", exc_info=True)
    exc = read(path)[0]["exception"]
    assert len(exc) > 500                                   # genuinely long, so truncation would have cut it
    assert "RuntimeError: the real error" in exc and "...[+" not in exc
    assert KEY not in exc and KEY not in path.read_text()


def test_the_log_file_is_opened_once_not_per_line(tmp_path, monkeypatch):
    from research_assistant import logging_setup
    opened, real = [], logging_setup.TeeLogger.__init__
    monkeypatch.setattr(logging_setup.TeeLogger, "__init__", lambda self, p: opened.append(p) or real(self, p))
    path, log = setup(tmp_path)
    for _ in range(5):
        log.info("hi")
    assert len(opened) == 1 and len(read(path)) == 5

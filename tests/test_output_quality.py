"""Tests on the FINAL OUTPUT, using real model output saved in tests/fixtures/ (regression anchors)."""
import json

import pytest
from pydantic import ValidationError

from research_assistant.checks import looks_repetitive
from research_assistant.cli import render
from research_assistant.pipeline import RunResult
from research_assistant.schemas import ResearchReport
from helpers import FIXTURES

REAL = (FIXTURES / "real_report.json").read_text()


def test_a_real_generated_report_satisfies_every_output_invariant():
    r = ResearchReport.model_validate_json(REAL)
    assert 1 <= len(r.key_findings) <= 8 and len(r.summary) >= 40
    assert r.confidence in {"low", "medium", "high"}
    assert r.open_questions and r.caveats
    assert all(f.claim.strip() and f.support.strip() and f.claim != f.support for f in r.key_findings)
    assert not looks_repetitive(REAL)


def test_cli_json_output_is_pure_json():
    json.loads(REAL)   # the fixture came from `research --json` with stdout only: no log lines mixed in


def test_report_survives_a_round_trip():
    r = ResearchReport.model_validate_json(REAL)
    assert ResearchReport.model_validate_json(r.model_dump_json()) == r


def test_render_shows_every_claim_and_caveat():
    r = ResearchReport.model_validate_json(REAL)
    text = render(RunResult("rid", r, [], [], {}, 1.0))
    assert all(f.claim in text and f.support in text for f in r.key_findings)
    assert all(c in text for c in r.caveats + r.open_questions)


@pytest.mark.parametrize("name", ["repetition_loop.txt", "normal_citations.txt"])
def test_real_bad_outputs_are_rejected_not_published(name):
    """The real runaway loop and the real prose refusal must never validate as a report."""
    with pytest.raises(ValidationError):
        ResearchReport.model_validate_json((FIXTURES / name).read_text())

import pytest
from pydantic import ValidationError

from research_assistant.config import Settings, get_settings, with_overrides
from helpers import KEY, make_settings


def test_defaults():
    s = make_settings()
    assert s.model == "openai/gpt-oss-20b"
    assert (s.temperature, s.top_p, s.seed) == (0.2, 1.0, None)
    assert (s.max_attempts, s.max_repairs, s.max_completion_tokens) == (4, 2, 2000)


@pytest.mark.parametrize("field,value", [
    ("temperature", 5), ("temperature", -0.1), ("top_p", 0), ("top_p", 1.5), ("max_attempts", 0), ("max_attempts", 11),
    ("timeout_s", 0), ("timeout_s", -3), ("max_repairs", 6), ("max_completion_tokens", 0),
    ("backoff_base_s", 0), ("log_level", "LOUD"),
])
def test_out_of_range_values_rejected(field, value):
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


@pytest.mark.parametrize("key", ["", "   ", "paste-your-key-here"])
def test_empty_or_placeholder_key_rejected(key):
    with pytest.raises(ValidationError):
        make_settings(groq_api_key=key)


def test_key_is_masked_in_repr_and_dump_text():
    s = make_settings()
    assert KEY not in repr(s) and KEY not in str(s)
    assert s.groq_api_key.get_secret_value() == KEY


def test_validation_error_never_contains_the_key():
    with pytest.raises(ValidationError) as e:
        make_settings(groq_api_key=KEY, temperature=5)
    assert KEY not in str(e.value)


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("TEMPERATURE", "0.9")
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    assert Settings(_env_file=None).temperature == 0.9


def test_env_file_is_read(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(f"GROQ_API_KEY={KEY}\nMAX_ATTEMPTS=7\n")
    monkeypatch.chdir(tmp_path)
    assert Settings().max_attempts == 7


def test_empty_seed_line_is_an_error(monkeypatch):
    """Documents the trap noted in .env.example: `SEED=` must be omitted, not left empty."""
    monkeypatch.setenv("SEED", "")
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_get_settings_exits_2_with_readable_message_and_no_secret(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env").write_text(f"GROQ_API_KEY={KEY}\nTEMPERATURE=5\nMAX_ATTEMPTS=0\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        get_settings()
    err = capsys.readouterr().err
    assert e.value.code == 2
    assert "TEMPERATURE" in err and "MAX_ATTEMPTS" in err   # all problems reported at once
    assert KEY not in err


def test_missing_key_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)   # no .env here
    with pytest.raises(SystemExit) as e:
        get_settings()
    assert e.value.code == 2 and "GROQ_API_KEY" in capsys.readouterr().err


def test_with_overrides_applies_and_ignores_none(settings):
    s = with_overrides(settings, temperature=0.7, seed=None, model=None)
    assert s.temperature == 0.7 and s.model == settings.model and s.seed is None
    assert s.groq_api_key.get_secret_value() == KEY


def test_with_overrides_revalidates(settings, capsys):
    with pytest.raises(SystemExit) as e:
        with_overrides(settings, temperature=5)   # model_copy would have accepted this silently
    assert e.value.code == 2 and "TEMPERATURE" in capsys.readouterr().err


# Pydantic abbreviates long inputs in error text to roughly the first 11 and last 12 characters, so a test that
# looks for the WHOLE key proves nothing. These markers sit inside the head and tail that would survive.
MARKED_KEY = "gsk_HEADMARK" + "x" * 30 + "TAILMARKxxxx"


def test_error_on_the_key_field_itself_never_leaks_any_part_of_the_key():
    """If the KEY field fails validation (wrong type here), pydantic prints a shortened copy of the input unless
    hide_input_in_errors is on. Even the shortened head/tail of a key must not appear. (.errors() still carries
    the input by design; the next test covers what we actually print.)"""
    with pytest.raises(ValidationError) as e:
        Settings(_env_file=None, groq_api_key=[MARKED_KEY])
    assert "HEADMARK" not in str(e.value) and "TAILMARK" not in str(e.value)


def test_exit_invalid_prints_only_field_and_message_never_the_input(capsys):
    from research_assistant.config import exit_invalid
    with pytest.raises(ValidationError) as e:
        Settings(_env_file=None, groq_api_key=[MARKED_KEY])
    with pytest.raises(SystemExit) as ex:
        exit_invalid(e.value)
    err = capsys.readouterr().err
    assert ex.value.code == 2 and "GROQ_API_KEY" in err and "HEADMARK" not in err and "TAILMARK" not in err


@pytest.mark.parametrize("value", [0, -1, 3601])
def test_run_limit_is_bounded(value):
    with pytest.raises(ValidationError):
        make_settings(max_run_s=value)

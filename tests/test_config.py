import pytest
from pydantic import ValidationError

from research_assistant.config import Settings, get_settings, with_overrides
from helpers import KEY, make_settings


def test_defaults():
    s = make_settings()
    assert s.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert s.nvidia_base_url == "https://integrate.api.nvidia.com/v1"
    assert (s.temperature, s.top_p, s.seed) == (0.2, 1.0, None)
    assert (s.max_attempts, s.max_repairs, s.max_completion_tokens) == (4, 2, 8192)
    assert (s.timeout_s, s.max_total_retry_s, s.max_run_s) == (120, 120, 1200)
    assert (s.reasoning_effort, s.structured_mode, s.llm_concurrency) == ("high", "auto", 3)


@pytest.mark.parametrize("field,value", [
    ("temperature", 5), ("temperature", -0.1), ("temperature", 1.01), ("top_p", 0), ("top_p", 1.5), ("max_attempts", 0), ("max_attempts", 11),
    ("timeout_s", 0), ("timeout_s", -3), ("max_repairs", 6), ("max_completion_tokens", 0),
    ("max_completion_tokens", 32769), ("llm_concurrency", 0), ("llm_concurrency", 9), ("reasoning_effort", "medium"),
    ("structured_mode", "json"), ("nvidia_base_url", "http://integrate.api.nvidia.com/v1"),
    ("nvidia_base_url", "not a url"), ("backoff_base_s", 0), ("log_level", "LOUD"),
])
def test_out_of_range_values_rejected(field, value):
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


@pytest.mark.parametrize("key", ["", "   ", "paste-your-key-here"])
def test_empty_or_placeholder_key_rejected(key):
    with pytest.raises(ValidationError):
        make_settings(nvidia_api_key=key)


def test_key_is_masked_in_repr_and_dump_text():
    s = make_settings()
    assert KEY not in repr(s) and KEY not in str(s)
    assert s.nvidia_api_key.get_secret_value() == KEY


def test_validation_error_never_contains_the_key():
    with pytest.raises(ValidationError) as e:
        make_settings(nvidia_api_key=KEY, temperature=5)
    assert KEY not in str(e.value)


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("TEMPERATURE", "0.9")
    monkeypatch.setenv("NVIDIA_API_KEY", KEY)
    assert Settings(_env_file=None).temperature == 0.9


def test_env_file_is_read(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(f"NVIDIA_API_KEY={KEY}\nMAX_ATTEMPTS=7\n")
    monkeypatch.chdir(tmp_path)
    assert Settings().max_attempts == 7


def test_empty_seed_line_is_an_error(monkeypatch):
    """Documents the trap noted in .env.example: `SEED=` must be omitted, not left empty."""
    monkeypatch.setenv("SEED", "")
    monkeypatch.setenv("NVIDIA_API_KEY", KEY)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_get_settings_exits_2_with_readable_message_and_no_secret(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env").write_text(f"NVIDIA_API_KEY={KEY}\nTEMPERATURE=5\nMAX_ATTEMPTS=0\n")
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
    assert e.value.code == 2 and "NVIDIA_API_KEY" in capsys.readouterr().err


def test_with_overrides_applies_and_ignores_none(settings):
    s = with_overrides(settings, temperature=0.7, seed=None, model=None)
    assert s.temperature == 0.7 and s.model == settings.model and s.seed is None
    assert s.nvidia_api_key.get_secret_value() == KEY


def test_with_overrides_revalidates(settings, capsys):
    with pytest.raises(SystemExit) as e:
        with_overrides(settings, temperature=5)   # model_copy would have accepted this silently
    assert e.value.code == 2 and "TEMPERATURE" in capsys.readouterr().err


# Pydantic abbreviates long inputs in error text to roughly the first 11 and last 12 characters, so a test that
# looks for the WHOLE key proves nothing. These markers sit inside the head and tail that would survive.
MARKED_KEY = "nvapi-HEADMARK" + "x" * 30 + "TAILMARKxxxx"


def test_error_on_the_key_field_itself_never_leaks_any_part_of_the_key():
    """If the KEY field fails validation (wrong type here), pydantic prints a shortened copy of the input unless
    hide_input_in_errors is on. Even the shortened head/tail of a key must not appear. (.errors() still carries
    the input by design; the next test covers what we actually print.)"""
    with pytest.raises(ValidationError) as e:
        Settings(_env_file=None, nvidia_api_key=[MARKED_KEY])
    assert "HEADMARK" not in str(e.value) and "TAILMARK" not in str(e.value)


def test_exit_invalid_prints_only_field_and_message_never_the_input(capsys):
    from research_assistant.config import exit_invalid
    with pytest.raises(ValidationError) as e:
        Settings(_env_file=None, nvidia_api_key=[MARKED_KEY])
    with pytest.raises(SystemExit) as ex:
        exit_invalid(e.value)
    err = capsys.readouterr().err
    assert ex.value.code == 2 and "NVIDIA_API_KEY" in err and "HEADMARK" not in err and "TAILMARK" not in err


@pytest.mark.parametrize("value", [0, -1, 3601])
def test_run_limit_is_bounded(value):
    with pytest.raises(ValidationError):
        make_settings(max_run_s=value)


def test_temperature_zero_is_allowed():
    """Phase 0: both models accepted temperature 0 although NVIDIA's docs say it must be above 0."""
    assert make_settings(temperature=0).temperature == 0
    assert make_settings(temperature=1).temperature == 1


def test_base_url_trailing_slash_is_normalised_and_http_is_refused():
    assert make_settings(nvidia_base_url="https://nim.example.com/v1/").nvidia_base_url == "https://nim.example.com/v1"
    with pytest.raises(ValidationError):
        make_settings(nvidia_base_url="http://nim.example.com/v1")


def test_a_leftover_groq_key_alone_is_not_enough(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env").write_text("GROQ_API_KEY=gsk_" + "a" * 40 + "\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        get_settings()
    err = capsys.readouterr().err
    assert e.value.code == 2 and "NVIDIA_API_KEY" in err and "gsk_aaaa" not in err


def test_the_example_env_file_lists_every_setting_and_only_real_ones():
    """Docs drift guard: .env.example is what a new user copies."""
    import re
    from pathlib import Path
    text = (Path(__file__).parent.parent / ".env.example").read_text()
    listed = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", text, re.M))
    fields = {name.upper() for name in Settings.model_fields}
    assert listed == fields, (sorted(listed - fields), sorted(fields - listed))


def test_conftest_clears_every_setting_from_env():
    """Isolation guard: no test may leak a developer's env var for any Settings field."""
    from conftest import ENV_VARS
    fields = {name.upper() for name in Settings.model_fields}
    missing = sorted(fields - set(ENV_VARS))
    assert not missing, missing


# ---- Phase B: Tavily and fetch settings ---------------------------------------------------------------------------
def test_web_defaults():
    s = make_settings()
    assert s.tavily_api_key is None and (s.search_depth, s.search_results, s.fetch_timeout_s) == ("basic", 8, 10.0)


@pytest.mark.parametrize("raw", ["", "   ", "paste-your-key-here"])
def test_a_blank_or_placeholder_tavily_key_counts_as_missing(raw):
    assert make_settings(tavily_api_key=raw).tavily_api_key is None


def test_a_real_tavily_key_is_kept_masked_and_stripped():
    s = make_settings(tavily_api_key="  tvly-" + "k" * 30 + "  ")
    assert s.tavily_api_key.get_secret_value() == "tvly-" + "k" * 30
    assert "kkkkkk" not in repr(s) and "kkkkkk" not in str(s)


@pytest.mark.parametrize("field,value", [("search_depth", "deep"), ("search_results", 0), ("search_results", 21),
                                         ("fetch_timeout_s", 0), ("fetch_timeout_s", 61)])
def test_web_settings_out_of_range_are_rejected(field, value):
    with pytest.raises(ValidationError):
        make_settings(**{field: value})


def test_a_tavily_key_in_the_environment_is_read(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-" + "z" * 30)
    monkeypatch.setenv("NVIDIA_API_KEY", KEY)
    assert Settings(_env_file=None).tavily_api_key.get_secret_value().startswith("tvly-")

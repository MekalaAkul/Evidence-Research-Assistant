"""Step 1: configuration, loaded from .env / environment and validated at startup.

Why this exists: without it, a typo like TEMPERATURE=5 or a missing key only blows up
in the middle of a request (or worse, silently sends a bad value to the API).
Here, bad config stops the program immediately with a readable message.

Precedence (highest first): real environment variables > .env file > defaults here.
Run `uv run python -m research_assistant.config` to print the effective settings.
"""
import sys
from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PLACEHOLDER_KEY = "paste-your-key-here"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",           # unknown vars in .env are not an error
        hide_input_in_errors=True,  # CRITICAL: error messages must never echo the API key
    )

    # --- credentials -------------------------------------------------------
    # SecretStr prints as '**********' in repr/logs; you must call .get_secret_value() on purpose.
    nvidia_api_key: SecretStr
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    # Web search (Tavily). Optional here so the plain pipeline still runs without it; the web pipeline treats a missing or
    # blank key as an error (exit 2), never as a reason to quietly fall back to model memory.
    tavily_api_key: SecretStr | None = None

    # --- which model ---------------------------------------------------------
    model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    # Web mode: a DIFFERENT model checks each claim against its cited sentences (Phase 0 bake-off: Ultra verifies). Same family,
    # so some blind spots may be shared.
    verifier_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    # Only "none" and "high" are listed by BOTH chat models we use (Super VL also has "low", Ultra "medium").
    reasoning_effort: Literal["none", "high"] = "high"
    # auto: ask the API to enforce the JSON schema where the model is known to support it; prompt: write the schema into the prompt.
    structured_mode: Literal["auto", "prompt"] = "auto"
    llm_concurrency: int = Field(3, ge=1, le=8)  # parallel LLM calls (used by the web pipeline; v1 runs one at a time)

    # --- network / retry budget (used from steps 3-4) -------------------------
    timeout_s: float = Field(120.0, gt=0, le=300)  # a reasoning model may think for tens of seconds before the first byte
    max_attempts: int = Field(4, ge=1, le=10)           # total tries, including the first
    max_total_retry_s: float = Field(120.0, gt=0, le=600)  # wall-clock cap across all retries
    max_run_s: float = Field(1200.0, gt=0, le=3600)  # wall-clock cap for one whole research run
    backoff_base_s: float = Field(1.0, gt=0, le=30)
    # Separate budget from max_attempts: how many times we may send a 'your output was invalid, fix it'
    # message back to the model (step 6). Transport retries and repair retries are different problems.
    max_repairs: int = Field(2, ge=0, le=5)

    # --- web search and page fetching (Phase B) --------------------------------
    search_depth: Literal["basic", "advanced"] = "basic"   # basic = 1 Tavily credit per search, advanced = 2
    search_results: int = Field(8, ge=1, le=20)             # results asked for per search
    fetch_timeout_s: float = Field(10.0, gt=0, le=60)       # wall-clock limit for fetching ONE page, redirects included

    # --- sampling parameters ---------------------------------------------------
    # 0 to 1: both chat models accepted 0 although NVIDIA's docs say "above 0" (Phase 0). Above 1 was never tried.
    temperature: float = Field(0.2, ge=0, le=1)
    top_p: float = Field(1.0, gt=0, le=1)
    seed: int | None = None
    # Reasoning models spend tokens "thinking" before answering: 93 to 2,835 reasoning tokens per call were seen on
    # small tasks, so a stage cap under about 4,000 truncates real work. The API itself accepted max_tokens=1,000,000,
    # so this ceiling is OURS to enforce.
    max_completion_tokens: int = Field(8192, ge=1, le=32768)

    # --- logging (used from step 2) -------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_full_text: bool = False

    @field_validator("nvidia_api_key")
    @classmethod
    def key_must_be_real(cls, v: SecretStr) -> SecretStr:
        raw = v.get_secret_value().strip()
        if not raw or raw == PLACEHOLDER_KEY:
            raise ValueError("NVIDIA_API_KEY is empty or still the placeholder from .env.example")
        return SecretStr(raw)

    @field_validator("tavily_api_key", mode="before")
    @classmethod
    def blank_tavily_key_is_missing(cls, v):
        raw = v.get_secret_value() if isinstance(v, SecretStr) else v
        if raw is None:
            return None
        if isinstance(raw, str):
            raw = raw.strip()
            return None if raw in ("", PLACEHOLDER_KEY) else raw
        return v  # a wrong type: let pydantic report it (without echoing the value)

    @field_validator("nvidia_base_url")
    @classmethod
    def https_only(cls, v: str) -> str:
        v = v.strip().rstrip("/")
        parsed = urlparse(v)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("must be an https:// URL (the API key travels in every request)")
        return v


def exit_invalid(e: ValidationError) -> None:
    print("Invalid configuration:", file=sys.stderr)
    for err in e.errors():
        name = ".".join(str(p) for p in err["loc"]).upper()
        print(f"  - {name}: {err['msg']}", file=sys.stderr)  # loc + msg only, never the value
    print("Fix .env / command-line flags (see .env.example) and try again.", file=sys.stderr)
    raise SystemExit(2) from None


@lru_cache
def get_settings() -> Settings:
    """Load settings once. On invalid config, print a clean report and exit(2)."""
    try:
        return Settings()
    except ValidationError as e:
        exit_invalid(e)


def with_overrides(base: Settings, **overrides) -> Settings:
    """Apply CLI flags on top of .env settings, re-running ALL validation (model_copy would skip it)."""
    overrides = {k: v for k, v in overrides.items() if v is not None}
    try:
        return Settings(**{**base.model_dump(), **overrides})
    except ValidationError as e:
        exit_invalid(e)


if __name__ == "__main__":
    for name, value in get_settings().model_dump().items():
        print(f"{name:24} {value}")

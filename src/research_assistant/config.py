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
    groq_api_key: SecretStr

    # --- which model ---------------------------------------------------------
    model: str = "openai/gpt-oss-20b"

    # --- network / retry budget (used from steps 3-4) -------------------------
    timeout_s: float = Field(30.0, gt=0, le=300)
    max_attempts: int = Field(4, ge=1, le=10)           # total tries, including the first
    max_total_retry_s: float = Field(60.0, gt=0, le=600)  # wall-clock cap across all retries
    max_run_s: float = Field(300.0, gt=0, le=3600)  # wall-clock cap for one whole research run
    backoff_base_s: float = Field(1.0, gt=0, le=30)
    # Separate budget from max_attempts: how many times we may send a 'your output was invalid, fix it'
    # message back to the model (step 6). Transport retries and repair retries are different problems.
    max_repairs: int = Field(2, ge=0, le=5)

    # --- sampling parameters ---------------------------------------------------
    temperature: float = Field(0.2, ge=0, le=2)
    top_p: float = Field(1.0, gt=0, le=1)
    seed: int | None = None
    # Reasoning models spend tokens "thinking" before answering (we saw 48 of 50 vanish),
    # so the default needs real headroom.
    max_completion_tokens: int = Field(2000, ge=1, le=32000)

    # --- logging (used from step 2) -------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_full_text: bool = False

    @field_validator("groq_api_key")
    @classmethod
    def key_must_be_real(cls, v: SecretStr) -> SecretStr:
        raw = v.get_secret_value().strip()
        if not raw or raw == PLACEHOLDER_KEY:
            raise ValueError("GROQ_API_KEY is empty or still the placeholder from .env.example")
        return SecretStr(raw)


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

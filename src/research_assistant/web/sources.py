"""How much to trust a PUBLISHER (not a page): the tier table, and the per-source facts the ranker needs.

Authority is a prior, shown to the reader as one. It only ever scales relevance (rank.py multiplies), it can never make an
off-topic passage relevant. Matching is on whole labels of the registrable domain, so look-alike hosts get nothing.
"""
import re
import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from research_assistant.web.urls import registrable_domain

_ENTRY = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*")
DEFAULT_TIER = "C"
DENY_TIER = "X"


@dataclass(frozen=True)
class Tier:
    tier: str
    authority: float
    reason: str                 # the rule that matched, in words: what the report shows as `tier_reason`
    note: str | None            # e.g. "preprint, not peer reviewed"

    @property
    def excluded(self) -> bool:
        return self.tier == DENY_TIER


@dataclass(frozen=True)
class SourceInfo:
    """What ranking needs to know about the page a passage came from."""
    id: str
    domain: str                 # registrable domain
    tier: Tier
    extraction_quality: float
    published: str | None = None
    published_origin: str | None = None   # "provider" | "estimated" | None; only "provider" dates are ever scored


class TierTable:
    def __init__(self, authority: dict[str, float], entries: dict[str, str], notes: dict[str, str]):
        self.authority, self._entries, self._notes = authority, entries, notes

    @classmethod
    def from_dict(cls, data: dict) -> "TierTable":
        tiers, rules, notes = data.get("tiers") or {}, data.get("rules") or {}, data.get("notes") or {}
        if DEFAULT_TIER not in tiers:
            raise ValueError(f"the tier table needs a default tier {DEFAULT_TIER!r}")
        for name, a in tiers.items():
            if isinstance(a, bool) or not isinstance(a, (int, float)) or not 0 <= a <= 1:
                raise ValueError(f"authority of tier {name} must be a number from 0 to 1")
        entries: dict[str, str] = {}
        for tier, items in rules.items():
            if tier not in tiers:
                raise ValueError(f"rules name an unknown tier {tier!r}")
            for e in items:
                if not isinstance(e, str) or not _ENTRY.fullmatch(e):
                    raise ValueError(f"bad entry {e!r} in tier {tier}: lower-case labels separated by dots, no wildcards")
                if e in entries:
                    raise ValueError(f"entry {e!r} is listed twice (tiers {entries[e]} and {tier})")
                entries[e] = tier
        return cls({k: float(v) for k, v in tiers.items()}, entries, dict(notes))

    def classify(self, domain: str) -> Tier:
        reg = registrable_domain(domain)
        labels = reg.split(".")
        for i in range(len(labels)):                       # longest suffix first, always on a label boundary
            entry = ".".join(labels[i:])
            if entry in self._entries:
                t = self._entries[entry]
                return Tier(t, self.authority[t], f"matched {entry!r} in tier {t}", self._notes.get(entry))
        return Tier(DEFAULT_TIER, self.authority[DEFAULT_TIER], f"no rule matched {reg!r}: default tier {DEFAULT_TIER}", None)


def load_tiers(path: str | Path | None = None) -> TierTable:
    if path is None:
        raw = (resources.files("research_assistant.web") / "source_tiers.toml").read_bytes()
    else:
        raw = Path(path).read_bytes()
    return TierTable.from_dict(tomllib.loads(raw.decode("utf-8")))


_default: TierTable | None = None


def classify(domain: str) -> Tier:
    """Classify with the shipped table (loaded once)."""
    global _default
    if _default is None:
        _default = load_tiers()
    return _default.classify(domain)

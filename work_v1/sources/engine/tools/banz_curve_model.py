"""Shared types of the gate kit and the rules file loader. Stdlib only."""
from __future__ import annotations

import json
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Iterable

RULES_SCHEMA = "banz.curve_rules/1"
CURVE_SCHEMA = "banz.curve/1"
REQUIRED_RULE_KEYS = (
    "layouts", "mixes", "speed.min_active_window_s", "holes.R1.agg_drop_max", "holes.R2.ratio_max",
    "holes.R3.padded_share_max", "holes.R4.counter_max", "holes.R5.p99_over_median_max",
    "holes.R6.inversion_ratio_max", "holes.R7.kink_ratio_max", "gap.ramp_ratio_min", "gap.first_count",
    "steps.min_group_steps", "steps.min_fill", "steps.max_bucket", "hang.stall_s", "hang.hang_s",
    "hang.first_token_timeout_s", "hang.probe_every_s", "hang.poll_s", "soak.cancel_share",
    "soak.default_counts", "soak.bad_log_patterns", "kv.chats", "kv.context_tokens", "kv.needle_at", "kv.max_tokens",
    "kv.reserve_tokens", "kv.min_fill", "kv.hang_s", "kv.first_token_timeout_s", "kv.read_timeout_s", "metrics.fallback_name", "metrics.accepted_name",
    "metrics.drafted_name", "log_formats", "repeats", "warmup_rounds",
)


class RulesError(ValueError):
    """The rules file is missing, broken or lacks a limit."""


def dig(rules: dict, path: str):
    """rules['a']['b'] for 'a.b'; a missing key is a RulesError that names the key."""
    node = rules
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            raise RulesError(f"curve rules lack '{path}': add it to gates/curve_rules.json")
        node = node[part]
    return node


def load_rules(path: str | pathlib.Path) -> dict:
    try:
        rules = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise RulesError(f"cannot read curve rules {path}: {err}") from err
    if rules.get("schema") != RULES_SCHEMA:
        raise RulesError(f"curve rules {path} must have schema {RULES_SCHEMA!r}, found {rules.get('schema')!r}")
    for key in REQUIRED_RULE_KEYS:
        dig(rules, key)
    return rules


@dataclass
class StepGroup:
    """All logged steps with one bucket and one row count: the cost table entry the shape planner reads."""
    bucket: int | None
    rows: int
    n: int
    ms: float
    chats: int | None = None

    @property
    def padded_share(self) -> float | None:
        return None if not self.bucket else max(0.0, (self.bucket - self.rows) / self.bucket)

    @property
    def key(self) -> tuple[int | None, int]:
        return (self.bucket, self.rows)


def solid(groups: Iterable[StepGroup], min_n: int) -> list[StepGroup]:
    """Groups with enough steps to trust their median."""
    return [g for g in groups if g.n >= min_n]


@dataclass
class CountRow:
    """One chat count of one mix: what the curve table and curve.json show."""
    count: int
    mix: str
    aggregate_tps: float | None = None
    per_chat_tps: float | None = None
    slowest_chat_tps: float | None = None
    p99_gap_ms: float | None = None
    median_gap_ms: float | None = None
    step_ms: float | None = None
    step_source: str = "none"
    rows: int | None = None
    bucket: int | None = None
    padded_share: float | None = None
    fallback: int = 0
    accepted_share: float | None = None
    speed_basis: str = "none"
    errors: int = 0
    beyond_target: bool = False
    holes: list[str] = field(default_factory=list)

    @property
    def p99_ratio(self) -> float | None:
        if not self.p99_gap_ms or not self.median_gap_ms:
            return None
        return self.p99_gap_ms / self.median_gap_ms

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Finding:
    """One thing the gate found, in words a person can read."""
    rule: str
    mix: str
    text: str
    count: int | None = None
    rows: int | None = None
    bucket: int | None = None
    from_bucket: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

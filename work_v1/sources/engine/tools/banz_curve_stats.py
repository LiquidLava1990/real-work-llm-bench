"""Speed numbers from streamed pieces: first token left out, median of repeats, gaps between tokens. Stdlib only."""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from banz_chat_client import ChatResult


def piece_tokens(result: ChatResult) -> list[float]:
    """Tokens in each streamed piece: one each when pieces and usage agree, else usage split by characters."""
    count = len(result.pieces)
    chars = sum(c for _, c in result.pieces)
    if count == 0:
        return []
    if result.usage_tokens in (0, count) or chars == 0:
        return [1.0] * count
    return [result.usage_tokens * c / chars for _, c in result.pieces]


def decode_speed(result: ChatResult) -> float | None:
    """Tokens per second from the first piece to the last, the first token itself not counted."""
    tokens = piece_tokens(result)
    if len(tokens) < 2:
        return None
    span = result.pieces[-1][0] - result.pieces[0][0]
    return sum(tokens[1:]) / span if span > 0 else None


def token_gaps_ms(result: ChatResult) -> list[float]:
    times = [at for at, _ in result.pieces]
    return [(b - a) * 1000.0 for a, b in zip(times, times[1:])]


def _tokens_between(result: ChatResult, start: float, end: float) -> float:
    return sum(t for (at, _), t in zip(result.pieces, piece_tokens(result)) if start < at <= end)


def active_window(results: list[ChatResult], min_window_s: float) -> tuple[float, float] | None:
    """The stretch from the last first token to the first last token (every chat writes), when it is long enough."""
    live = [r for r in results if len(r.pieces) >= 2]
    if not live:
        return None
    start, end = max(r.pieces[0][0] for r in live), min(r.pieces[-1][0] for r in live)
    return (start, end) if end > start and end - start >= min_window_s else None


def aggregate_speed(results: list[ChatResult], min_window_s: float) -> tuple[float | None, str]:
    """All chats together. While every chat writes when that stretch is long enough, else over the wall time."""
    live = [r for r in results if len(r.pieces) >= 2]
    if not live:
        return None, "none"
    window = active_window(results, min_window_s)
    if window:
        return sum(_tokens_between(r, *window) for r in live) / (window[1] - window[0]), "all_active"
    first, last = min(r.pieces[0][0] for r in live), max(r.pieces[-1][0] for r in live)
    if last <= first:
        return None, "none"
    return sum(sum(piece_tokens(r)[1:]) for r in live) / (last - first), "wall"


def percentile(values: list[float], q: float) -> float | None:
    """q between 0 and 1, linear between the two nearest values."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


@dataclass
class CountStats:
    """What 3 rounds of one chat count came to."""
    per_chat_tps: float | None
    slowest_chat_tps: float | None
    aggregate_tps: float | None
    p99_gap_ms: float | None
    median_gap_ms: float | None
    basis: str
    rounds: int


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _window_gaps_ms(result: ChatResult, window: tuple[float, float] | None) -> list[float]:
    times = [at for at, _ in result.pieces]
    if window:
        times = [at for at in times if window[0] <= at <= window[1]]
    return [(b - a) * 1000.0 for a, b in zip(times, times[1:])]


def chat_speeds(results: list[ChatResult], window: tuple[float, float] | None) -> list[float]:
    """One speed a chat: over the stretch where every chat writes, else from its first piece to its last."""
    if window:
        return [_tokens_between(r, *window) / (window[1] - window[0]) for r in results if len(r.pieces) >= 2]
    return [s for s in map(decode_speed, results) if s is not None]


def summarize_rounds(rounds: list[list[ChatResult]], min_window_s: float) -> CountStats:
    """Per chat speed: median over chats, then median over rounds. Gaps are pooled over every round and chat. While
    every chat writes is the only stretch counted when there is one, so chats waiting for another chat's prompt do not
    lower the speed or add gaps."""
    windows = [active_window(results, min_window_s) for results in rounds]
    speeds = [chat_speeds(results, w) for results, w in zip(rounds, windows)]
    totals = [aggregate_speed(results, min_window_s) for results in rounds]
    gaps = [g for results, w in zip(rounds, windows) for r in results for g in _window_gaps_ms(r, w)]
    bases = sorted({basis for _, basis in totals})
    return CountStats(
        per_chat_tps=_median([statistics.median(s) for s in speeds if s]),
        slowest_chat_tps=_median([min(s) for s in speeds if s]),
        aggregate_tps=_median([t for t, _ in totals if t is not None]),
        p99_gap_ms=percentile(gaps, 0.99), median_gap_ms=_median(gaps),
        basis="+".join(bases), rounds=len(rounds))

"""Hole rules of the chat count curve gate. Limits come from gates/curve_rules.json, never from this file.

R1 to R5 are rule text of NEW_MODEL_PLAN 5.2. R6 and R7 are added here because the plan's own known holes need them:
R6 (a step is slower than a step with more rows) and R7 (a bucket sits above the straight line between its two
neighbour buckets). The gap finder joins R6 to the climb of step ms that leads into it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from banz_curve_model import CountRow, Finding, StepGroup, solid


@dataclass
class CurveEval:
    findings: list[Finding] = field(default_factory=list)
    gaps: list[dict] = field(default_factory=list)
    fit: dict | None = None


def _flag(row: CountRow, rule: str, mix: str, text: str) -> Finding:
    if rule not in row.holes:
        row.holes.append(rule)
    return Finding(rule=rule, mix=mix, count=row.count, rows=row.rows, bucket=row.bucket, text=text)


def padded_of(row: CountRow) -> float | None:
    if row.padded_share is not None:
        return row.padded_share
    return None if not row.bucket or row.rows is None else max(0.0, (row.bucket - row.rows) / row.bucket)


def rule_r1(rows: list[CountRow], limit: float, mix: str) -> list[Finding]:
    known = [r for r in rows if r.aggregate_tps is not None]
    found = []
    for prev, cur in zip(known, known[1:]):
        if cur.aggregate_tps < prev.aggregate_tps * (1.0 - limit):
            drop = 1.0 - cur.aggregate_tps / prev.aggregate_tps
            found.append(_flag(cur, "R1", mix, f"aggregate {cur.aggregate_tps:.1f} tok/s at {cur.count} chats is "
                               f"{drop:.1%} below {prev.count} chats ({prev.aggregate_tps:.1f})"))
    return found


def rule_r2(rows: list[CountRow], ratio: float, mix: str) -> list[Finding]:
    known = [r for r in rows if r.step_ms is not None]
    found = []
    for lo, mid, hi in zip(known, known[1:], known[2:]):
        line = lo.step_ms + (mid.count - lo.count) / (hi.count - lo.count) * (hi.step_ms - lo.step_ms)
        if mid.step_ms > ratio * line:
            found.append(_flag(mid, "R2", mix, f"step {mid.step_ms:.1f} ms at {mid.count} chats is {mid.step_ms / line:.2f} "
                               f"times the line between {lo.count} chats ({lo.step_ms:.1f}) and {hi.count} chats "
                               f"({hi.step_ms:.1f})"))
    return found


def rule_r3_rows(rows: list[CountRow], limit: float, mix: str) -> list[Finding]:
    found = []
    for row in rows:
        share = padded_of(row)
        if share is not None and share > limit:
            found.append(_flag(row, "R3", mix, f"{row.rows} rows in the {row.bucket} row bucket is {share:.1%} padding"))
    return found


def rule_r4(rows: list[CountRow], limit: int, mix: str) -> list[Finding]:
    return [_flag(r, "R4", mix, f"fallback or off path counter rose by {r.fallback} at {r.count} chats")
            for r in rows if r.fallback > limit]


def rule_r5(rows: list[CountRow], limit: float, mix: str) -> list[Finding]:
    return [_flag(r, "R5", mix, f"p99 token gap {r.p99_gap_ms:.0f} ms is {r.p99_ratio:.1f} times the median "
                  f"{r.median_gap_ms:.0f} ms at {r.count} chats")
            for r in rows if r.p99_ratio is not None and r.p99_ratio > limit]


def rule_r3_groups(groups: list[StepGroup], rows: list[CountRow], limit: float, mix: str) -> list[Finding]:
    """Padding of logged steps that no count row shows (a 4 row verify in the 5 row bucket)."""
    shown = {(r.bucket, r.rows) for r in rows}
    return [Finding("R3", mix, f"{g.rows} rows in the {g.bucket} row bucket is {g.padded_share:.1%} padding",
                    count=g.chats, rows=g.rows, bucket=g.bucket)
            for g in groups if g.key not in shown and (g.padded_share or 0.0) > limit]


def rule_r6(groups: list[StepGroup], ratio: float, mix: str) -> list[Finding]:
    found = []
    for g in groups:
        cheaper = min((h for h in groups if h.rows > g.rows), key=lambda h: h.ms, default=None)
        if cheaper is not None and g.ms > ratio * cheaper.ms:
            found.append(Finding("R6", mix, f"{g.rows} rows in bucket {g.bucket} take {g.ms:.1f} ms, {cheaper.rows} rows in "
                                 f"bucket {cheaper.bucket} only {cheaper.ms:.1f} ms", count=g.chats, rows=g.rows,
                                 bucket=g.bucket))
    return found


def reference_groups(groups: list[StepGroup], min_fill: float) -> list[StepGroup]:
    """One group a bucket, in bucket order: among the well filled ones the one with most steps."""
    best: dict[int, StepGroup] = {}
    for g in groups:
        if g.bucket and g.rows / g.bucket >= min_fill:
            if g.bucket not in best or (g.n, g.rows) > (best[g.bucket].n, best[g.bucket].rows):
                best[g.bucket] = g
    return [best[b] for b in sorted(best)]


def rule_r7(groups: list[StepGroup], ratio: float, min_fill: float, mix: str) -> list[Finding]:
    found = []
    refs = reference_groups(groups, min_fill)
    for lo, mid, hi in zip(refs, refs[1:], refs[2:]):
        if not lo.rows < mid.rows < hi.rows:
            continue
        line = lo.ms + (mid.rows - lo.rows) / (hi.rows - lo.rows) * (hi.ms - lo.ms)
        if mid.ms > ratio * line:
            found.append(Finding(
                "R7", mix, f"jump {lo.bucket} to {mid.bucket} rows: bucket {mid.bucket} ({mid.rows} rows) takes "
                f"{mid.ms:.1f} ms, {mid.ms - line:.1f} ms above the straight line between bucket {lo.bucket} "
                f"({lo.ms:.1f} ms at {lo.rows} rows) and bucket {hi.bucket} ({hi.ms:.1f} ms at {hi.rows} rows)",
                count=mid.chats, rows=mid.rows, bucket=mid.bucket, from_bucket=lo.bucket))
    return found


def _attach(findings: list[Finding], rows: list[CountRow]) -> None:
    """A group finding marks the count rows that ran in that bucket with those rows."""
    for f in findings:
        for row in rows:
            if (row.bucket, row.rows) == (f.bucket, f.rows) and f.rule not in row.holes:
                row.holes.append(f.rule)


def _climb_start(timed: list[CountRow], pos: int, ramp: float, first_count: int) -> int:
    """Index where the run of counts that each cost `ramp` times the count before begins, ending at `pos`."""
    start = pos
    while start > 0 and timed[start - 1].count >= first_count and timed[start].step_ms >= ramp * timed[start - 1].step_ms:
        start -= 1
    return start


def find_gaps(rows: list[CountRow], ramp: float, first_count: int, mix: str) -> list[dict]:
    """A gap is the climb of step ms over two or more counts into a count that R6 or R7 flagged (the top of the hump)."""
    timed = [r for r in rows if r.step_ms is not None]
    gaps = []
    for pos, top in enumerate(timed):
        start = _climb_start(timed, pos, ramp, first_count) if {"R6", "R7"} & set(top.holes) else pos
        if start == pos:
            continue
        undercut = min(timed[pos + 1:], key=lambda r: r.step_ms, default=None)
        then = "" if undercut is None or undercut.step_ms >= top.step_ms else (
            f", then {undercut.count} chats cost {undercut.step_ms:.1f} ms")
        climb = ", ".join(f"{r.step_ms:.1f}" for r in timed[start:pos + 1])
        gaps.append({"mix": mix, "from_count": timed[start].count, "to_count": top.count,
                     "text": f"gap at {timed[start].count} to {top.count} chats: step ms climbs {climb}{then}"})
    return gaps


def fit_cost(groups: list[StepGroup]) -> dict | None:
    """Least squares step ms = fixed + per row x rows over the groups; None with fewer than 3 row counts."""
    points = [(g.rows, g.ms) for g in groups]
    if len({x for x, _ in points}) < 3:
        return None
    n = len(points)
    mean_x, mean_y = sum(x for x, _ in points) / n, sum(y for _, y in points) / n
    sxx = sum((x - mean_x) ** 2 for x, _ in points)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / sxx
    fixed = mean_y - slope * mean_x
    rms = (sum((y - fixed - slope * x) ** 2 for x, y in points) / n) ** 0.5
    return {"form": "fixed+row", "fixed_ms": round(fixed, 3), "per_row_ms": round(slope, 4), "rms_ms": round(rms, 3),
            "groups": n}


def evaluate_curve(rows: list[CountRow], groups: list[StepGroup], rules: dict, mix: str) -> CurveEval:
    """Apply R1 to R7 to one mix. Rows get their rule names in `holes`; counts beyond the target only have to run."""
    holes, steps = rules["holes"], rules["steps"]
    judged = sorted((r for r in rows if not r.beyond_target), key=lambda r: r.count)
    trusted = sorted(solid(groups, steps["min_group_steps"]), key=lambda g: (g.rows, g.bucket or 0))
    found = rule_r1(judged, holes["R1"]["agg_drop_max"], mix) + rule_r2(judged, holes["R2"]["ratio_max"], mix)
    found += rule_r3_rows(judged, holes["R3"]["padded_share_max"], mix) + rule_r4(judged, holes["R4"]["counter_max"], mix)
    found += rule_r5(judged, holes["R5"]["p99_over_median_max"], mix)
    from_groups = rule_r3_groups(trusted, judged, holes["R3"]["padded_share_max"], mix)
    from_groups += rule_r6(trusted, holes["R6"]["inversion_ratio_max"], mix)
    from_groups += rule_r7(trusted, holes["R7"]["kink_ratio_max"], steps["min_fill"], mix)
    _attach(from_groups, judged)
    gap = rules["gap"]
    return CurveEval(findings=found + from_groups,
                     gaps=find_gaps(judged, gap["ramp_ratio_min"], gap["first_count"], mix), fit=fit_cost(trusted))

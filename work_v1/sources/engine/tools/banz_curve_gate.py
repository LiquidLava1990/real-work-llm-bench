#!/usr/bin/env python3
"""Chat count curve gate and hang watch (WP1 of the core plan). Stdlib only. Run with python3 -I.

  banz_curve_gate.py live   --endpoint URL --layout TP4 [--counts full|plan|1,2,3] [--mix short_greedy,short_sampled,long40k]
                            [--repeats 3] [--metrics-url URL] [--runner-log PATH --format dsv41|qwen4] --out DIR
                            (counts default to full: every count from 1 to the layout max is a point of the curve)
  banz_curve_gate.py replay --runner-log PATH --format dsv41|qwen4 --out DIR [--layout TP4]
  banz_curve_gate.py soak   --endpoint URL --layout TP4 [--counts 2,3,4,8,16] --minutes 60 --probe-every 10
                            --cancel-share 0.1 [--runner-log PATH] --out DIR
  banz_curve_gate.py kv     --endpoint URL --layout TP4 [--chats 8 --context 262144 --needles 200000,250000] --out DIR

Exit code: 0 pass, 1 holes or soak failure, 2 bad input or no data, 3 hang (stopped at once, nothing restarted).
Needs no card and starts or stops nothing: it sends chat requests and GETs to the endpoint you name.
"""
from __future__ import annotations

import argparse
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from banz_chat_client import Abort, ChatError, get_model, health_ok  # noqa: E402
from banz_curve_logs import LogCursor, group_steps, load_format, parse_fallback, parse_steps, read_lines  # noqa: E402
from banz_curve_mixes import Mix, Prompts, select_mixes  # noqa: E402
from banz_curve_model import CountRow, Finding, RulesError, StepGroup, dig, load_rules  # noqa: E402
from banz_curve_report import MixCurve, curve_doc, make_targets, write_curve, write_doc  # noqa: E402
from banz_curve_rules import evaluate_curve  # noqa: E402
from banz_curve_session import Session, measure_count  # noqa: E402
from banz_hang_guard import GuardConfig, HangGuard  # noqa: E402
from banz_kv_gate import kv_lines, kv_spec, run_kv  # noqa: E402
from banz_soak import SoakState, soak_doc, soak_lines, soak_loop  # noqa: E402

DEFAULT_RULES = pathlib.Path(__file__).resolve().parent.parent / "gates" / "curve_rules.json"
EXIT = {"PASS": 0, "HOLES": 1, "INCOMPLETE": 1, "FAIL": 1, "HANG": 3, "DOWN": 3}
__all__ = ["main", "resolve_counts", "select_mixes", "layout_of"]


def layout_of(name: str | None, tp: int | None, rules: dict) -> tuple[str, dict]:
    chosen = name or (f"TP{tp}" if tp else None)
    if chosen is None:
        raise RulesError("give --layout (TP1, TP2, TP4, TP8, EP4 or EP8) or --tp N")
    layouts = dig(rules, "layouts")
    if chosen not in layouts:
        raise RulesError(f"unknown layout {chosen!r}: known layouts are {', '.join(layouts)}")
    return chosen, layouts[chosen]


def resolve_counts(spec: str, layout: str, rules: dict) -> list[int]:
    """full: 1 to the layout's chats (every count), plan: the NEW_MODEL_PLAN 5.2 list, or an explicit list."""
    _, cfg = layout_of(layout, None, rules)
    if spec == "full":
        return list(range(1, cfg["max_chats"] + 1))
    if spec == "plan":
        return list(cfg["plan_counts"])
    try:
        counts = sorted({int(part) for part in spec.split(",")})
    except ValueError:
        counts = []
    if not counts or counts[0] < 1:
        raise RulesError(f"counts must be positive whole numbers like 1,2,3 or the words full or plan, got {spec!r}")
    return counts


def hang_for(mix: Mix, args: argparse.Namespace, rules: dict) -> float:
    """--hang-s wins, then the mix's own limit (a 40K prompt reads for minutes), then the rules default."""
    return args.hang_s if args.hang_s is not None else (mix.hang_s or dig(rules, "hang.hang_s"))


def open_session(args: argparse.Namespace, rules: dict, periodic: bool) -> Session:
    base = args.endpoint.rstrip("/")
    abort = Abort()
    cursor = LogCursor(args.runner_log) if args.runner_log else None
    fmt = load_format(rules, args.format)
    cfg = GuardConfig.from_rules(rules, args.stall_s, args.hang_s)
    if getattr(args, "probe_every", None):
        cfg = GuardConfig(cfg.stall_s, cfg.hang_s, cfg.first_token_timeout_s, args.probe_every, cfg.poll_s)
    health_url = args.health_url or base + "/health"
    guard = HangGuard(cfg, lambda: health_ok(health_url), abort, mark=cursor.size if cursor else None, periodic_probe=periodic)
    model = args.model or get_model(base)
    floor = parse_fallback(read_lines(cursor.path), fmt) if cursor and cursor.path.exists() else 0
    return Session(base=base, model=model, rules=rules, abort=abort, guard=guard, fmt=fmt,
                   prompts=Prompts(base, model, abort), cursor=cursor, metrics_url=args.metrics_url,
                   repeats=args.repeats or rules["repeats"],
                   warmup=rules["warmup_rounds"] if args.warmup is None else args.warmup,
                   min_window_s=rules["speed"]["min_active_window_s"] if args.min_window_s is None else args.min_window_s,
                   rng=random.Random(args.seed), fallback_floor=floor)


def sweep_mix(sess: Session, mix: Mix, counts: list[int], max_chats: int, args: argparse.Namespace) -> tuple[MixCurve, int | None]:
    """Every count of one mix. Returns the curve and the count a hang interrupted (None when none did)."""
    sess.guard.configure(hang_s=hang_for(mix, args, sess.rules))
    rows: list[CountRow] = []
    steps = []
    for count in counts:
        outcome = measure_count(sess, mix, count)
        if sess.guard.verdict:
            return _curve(sess, mix, rows, steps), count
        outcome.row.beyond_target = count > max_chats
        rows.append(outcome.row)
        steps += outcome.steps
        print(f"{mix.name} {count} chats: {_speed(outcome.row)}", flush=True)
    return _curve(sess, mix, rows, steps), None


def _speed(row: CountRow) -> str:
    total = "-" if row.aggregate_tps is None else f"{row.aggregate_tps:.1f}"
    each = "-" if row.per_chat_tps is None else f"{row.per_chat_tps:.1f}"
    return f"{total} tok/s all, {each} tok/s a chat, step {row.step_ms and round(row.step_ms, 1)} ms"


def _curve(sess: Session, mix: Mix, rows: list[CountRow], steps: list) -> MixCurve:
    limits = sess.rules["steps"]
    groups = group_steps(steps, limits["min_group_steps"], limits["max_bucket"], sess.fmt.rows_per_chat)
    return MixCurve(rows, groups, evaluate_curve(rows, groups, sess.rules, mix.name))


def hang_info(sess: Session, during: int | None) -> dict | None:
    verdict = sess.guard.verdict
    if verdict is None:
        return None
    lines = sess.cursor.read_from(verdict.log_offset)[:40] if sess.cursor and verdict.log_offset is not None else []
    return {**verdict.to_dict(), "during_count": during, "log_lines": lines}


def run_live(args: argparse.Namespace, rules: dict) -> int:
    layout, cfg = layout_of(args.layout, args.tp, rules)
    counts = resolve_counts(args.counts or "full", layout, rules)
    mixes = select_mixes(args.mix, rules, args.max_tokens, args.long_tokens, args.hold_s)
    sess, started = open_session(args, rules, periodic=False), time.time()
    curves: dict[str, MixCurve] = {}
    during = None
    sess.guard.start()
    try:
        for mix in mixes:
            curves[mix.name], during = sweep_mix(sess, mix, counts, cfg["max_chats"], args)
            if sess.guard.verdict:
                break
    finally:
        sess.guard.stop()
    meta = {"mode": "live", "layout": layout, "cards": cfg["cards"], "model": sess.model, "endpoint": sess.base,
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)), "seconds": round(time.time() - started),
            "runner_log": args.runner_log, "format": sess.fmt.name, "repeats": sess.repeats, "mixes": [m.name for m in mixes]}
    targets = make_targets(counts, cfg["max_chats"])
    return finish_curve(args.out, curve_doc(meta, targets, rules, curves, hang_info(sess, during)))


def finish_curve(out: str, doc: dict) -> int:
    write_curve(out, doc)
    print(f"{doc['mode']} {doc['layout']}: verdict {doc['verdict']}, {doc['holes']} counts with holes; wrote curve.json and curve.md in {out}")
    for finding in doc["findings"]:
        print(f"{finding['rule']} ({finding['mix']}) {finding['text']}")
    for gap in doc["gaps"]:
        print(f"GAP ({gap['mix']}) {gap['text']}")
    missing = doc["targets"]["missing_counts"]
    if missing:
        print(f"counts NOT measured: {', '.join(str(c) for c in missing)}; every count from 1 up must be a point of the curve")
    if doc["hang"]:
        print(doc["hang"]["message"])
    return EXIT[doc["verdict"]]


def rows_from_groups(groups: list[StepGroup], mix: str) -> list[CountRow]:
    """One row for each chat count the log shows: its busiest group of steps."""
    best: dict[int, StepGroup] = {}
    for g in groups:
        if g.chats and (g.chats not in best or g.n > best[g.chats].n):
            best[g.chats] = g
    return [CountRow(count=c, mix=mix, step_ms=g.ms, step_source="log", rows=g.rows, bucket=g.bucket,
                     padded_share=g.padded_share) for c, g in sorted(best.items())]


def run_replay(args: argparse.Namespace, rules: dict) -> int:
    fmt = load_format(rules, args.format)
    steps = parse_steps(read_lines(args.runner_log), fmt)
    if not steps:
        print(f"no step lines in {args.runner_log} for format {fmt.name}: the step pattern of that format matched nothing")
        return 2
    limits = rules["steps"]
    groups = group_steps(steps, limits["min_group_steps"], limits["max_bucket"], args.rows_per_chat or fmt.rows_per_chat)
    if not groups:
        print(f"no row count in {args.runner_log} has {limits['min_group_steps']} steps: too short a log to judge")
        return 2
    rows = rows_from_groups(groups, "log")
    result = evaluate_curve(rows, groups, rules, "log")
    top = parse_fallback(read_lines(args.runner_log), fmt)
    if top > rules["holes"]["R4"]["counter_max"]:
        result.findings.append(Finding("R4", "log", f"fallback or off path counter reached {top} in the log"))
    layout, cfg = layout_of(args.layout, args.tp, rules) if (args.layout or args.tp) else ("n/a", {"cards": None})
    meta = {"mode": "replay", "layout": layout, "cards": cfg["cards"], "runner_log": args.runner_log, "format": fmt.name,
            "steps_read": len(steps)}
    curves = {"log": MixCurve(rows, groups, result)}
    return finish_curve(args.out, curve_doc(meta, make_targets([r.count for r in rows], None),
                                            rules, curves, None))


def run_soak_mode(args: argparse.Namespace, rules: dict) -> int:
    layout, cfg = layout_of(args.layout, args.tp, rules)
    spec = args.counts or ",".join(str(c) for c in dig(rules, "soak.default_counts") if c <= cfg["max_chats"])
    counts = resolve_counts(spec, layout, rules)
    mix = select_mixes(args.mix, rules, args.max_tokens, args.long_tokens, args.hold_s)[0]
    share = dig(rules, "soak.cancel_share") if args.cancel_share is None else args.cancel_share
    sess, state, started = open_session(args, rules, periodic=True), SoakState(), time.time()
    sess.guard.configure(hang_s=hang_for(mix, args, rules))
    sess.guard.start()
    try:
        soak_loop(sess, mix, counts, args.minutes, share, state)
    finally:
        sess.guard.stop()
    meta = {"layout": layout, "cards": cfg["cards"], "counts": counts, "minutes": args.minutes, "mix": mix.name,
            "seconds": round(time.time() - started), "endpoint": sess.base, "runner_log": args.runner_log}
    doc = soak_doc(state, sess, meta)
    write_doc(args.out, "soak.json", doc)
    print("\n".join(soak_lines(doc)))
    return EXIT[doc["verdict"]]


def run_kv_mode(args: argparse.Namespace, rules: dict) -> int:
    """CORE_RULES rule 10: the chats of a full context at once, with needles. The layout is a label only."""
    layout = layout_of(args.layout, args.tp, rules)[0] if (args.layout or args.tp) else "n/a"
    spec = kv_spec(rules, args.chats, args.context, args.needles, args.max_tokens, args.hold_numbers)
    sess = open_session(args, rules, periodic=False)
    sess.guard.configure(hang_s=args.hang_s or dig(rules, "kv.hang_s"), first_token_timeout_s=dig(rules, "kv.first_token_timeout_s"))
    sess.guard.start()
    try:
        doc = run_kv(sess, spec)
    finally:
        sess.guard.stop()
    doc.update({"layout": layout, "endpoint": sess.base, "stalls": [s.to_dict() for s in sess.guard.stalls],
                "hang": hang_info(sess, None)})
    doc["verdict"] = sess.guard.verdict.kind if sess.guard.verdict else doc["verdict"]
    write_doc(args.out, "kv.json", doc)
    print("\n".join(kv_lines(doc) + ([doc["hang"]["message"]] if doc["hang"] else [])))
    return EXIT[doc["verdict"]]


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rules", default=str(DEFAULT_RULES), help="limits file (gates/curve_rules.json)")
    parser.add_argument("--out", required=True, help="folder for curve.json and curve.md, soak.json or kv.json")
    parser.add_argument("--layout", help="TP1, TP2, TP4, TP8, EP4 or EP8")
    parser.add_argument("--tp", type=int, help="same as --layout TP<n>")
    parser.add_argument("--runner-log", help="runner log file (read only)")
    parser.add_argument("--format", default="dsv41", help="runner log format: dsv41 or qwen4")


def _add_endpoint(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--endpoint", required=True, help="http://host:port of the OpenAI compatible server")
    parser.add_argument("--health-url", help="default <endpoint>/health")
    parser.add_argument("--metrics-url", help="Prometheus text for counters (fallback, drafts accepted)")
    parser.add_argument("--model", help="default: first model of /v1/models")
    parser.add_argument("--max-tokens", type=int, help="override tokens per chat (dry runs)")
    parser.add_argument("--stall-s", type=float, help="a chat silent this long is a stall (rules: 10)")
    parser.add_argument("--hang-s", type=float, help="no token from any chat this long with /health ok is a hang")
    parser.add_argument("--seed", type=int, default=1)


def _add_load(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--counts", help="full (every count from 1 to the layout max, the default), plan, or a list like 1,2,3,5")
    parser.add_argument("--mix", help="comma list of mixes from the rules file")
    parser.add_argument("--long-tokens", type=int, help="override the 40K prompt length (dry runs)")
    parser.add_argument("--hold-s", type=float, help="long mix: seconds all chats write together before they are closed (rules: 10)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    live, replay, soak, kv = (modes.add_parser(name) for name in ("live", "replay", "soak", "kv"))
    for sub in (live, replay, soak, kv):
        _add_common(sub)
    for sub in (live, soak, kv):
        _add_endpoint(sub)
    for sub in (live, soak):
        _add_load(sub)
    live.add_argument("--repeats", type=int, help="rounds a count, median is taken (rules: 3)")
    live.add_argument("--warmup", type=int, help="warm up rounds a count (rules: 1)")
    live.add_argument("--min-window-s", type=float, help="shortest stretch with all chats writing (rules: 2)")
    replay.add_argument("--rows-per-chat", type=int, help="rows one chat takes in a step (dsv41: 6)")
    soak.add_argument("--minutes", type=float, required=True)
    soak.add_argument("--probe-every", type=float, help="seconds between /health probes (rules: 10)")
    soak.add_argument("--cancel-share", type=float, help="share of chats that leave early (rules: 0.1)")
    kv.add_argument("--chats", type=int, help="chats at once (rules: 8)")
    kv.add_argument("--context", type=int, help="tokens a chat holds (rules: 262144)")
    kv.add_argument("--needles", help="token positions of the needles, like 200000,250000 (rules)")
    kv.add_argument("--hold-numbers", type=int, help="numbers each chat writes after its codes so all stay open together")
    return parser


def _server_defaults(args: argparse.Namespace) -> None:
    """Options only live has, as None for soak and kv."""
    for name in ("repeats", "warmup", "min_window_s"):
        setattr(args, name, getattr(args, name, None))
    args.mix = getattr(args, "mix", None) or "short_greedy"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rules = load_rules(args.rules)
        if args.mode in ("soak", "kv"):
            _server_defaults(args)
        return {"live": run_live, "replay": run_replay, "soak": run_soak_mode, "kv": run_kv_mode}[args.mode](args, rules)
    except (ChatError, RulesError) as err:
        print(f"ERROR: {err}")
        return 2


if __name__ == "__main__":
    sys.exit(main())

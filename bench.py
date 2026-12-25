#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real-Work LLM Benchmark CLI (work_v1 + work_v1_long).

Server-neutral OpenAI-compatible benchmark measuring real concurrent coding-agent
throughput (total tok/s, slowest chat tok/s, first/middle/last TTFT, tokens/step)
and sandbox-executed accuracy across 24 unique hard jobs at 0.5K, 4K, 14K, 40K, and 121K.

Zero external dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent
WORK_V1_DIR = REPO_ROOT / "work_v1"
WORK_V1_LONG_DIR = REPO_ROOT / "work_v1_long"

LENGTH_ROOTS: dict[str, pathlib.Path] = {
    "0k5": WORK_V1_DIR,
    "4k": WORK_V1_DIR,
    "14k": WORK_V1_LONG_DIR,
    "40k": WORK_V1_LONG_DIR,
    "121k": WORK_V1_LONG_DIR,
}

if str(WORK_V1_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_V1_DIR))

import work_client2 as wc2  # noqa: E402


def verify_all_packs() -> dict[str, int]:
    """Verify SHA256SUMS and manifest.json across all 5 prompt lengths (120 prompts total)."""
    counts: dict[str, int] = {}
    for pack_name, pack_dir in (("work_v1", WORK_V1_DIR), ("work_v1_long", WORK_V1_LONG_DIR)):
        sums_path = pack_dir / "SHA256SUMS"
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected_sha, rel_path = line.split(None, 1)
            rel_path = rel_path.lstrip("*").strip()
            target = pack_dir / rel_path
            if not target.is_file():
                raise FileNotFoundError(f"missing {pack_name}/{rel_path}")
            actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(f"SHA256 mismatch in {pack_name}/{rel_path}: {actual_sha} != {expected_sha}")
    for length, root in LENGTH_ROOTS.items():
        cases = wc2.load_cases(length, root=root)
        counts[length] = len(cases)
    return counts


def _auth_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    tok = (api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def detect_model(base_url: str, api_key: str | None = None, timeout_s: float = 30.0) -> str:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", headers=_auth_headers(api_key))
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8", "replace"))
    rows = payload.get("data") or []
    if not rows or not rows[0].get("id"):
        raise RuntimeError(f"{base_url}/v1/models returned no model id")
    return str(rows[0]["id"])


def build_request_body(
    case: wc2.Case,
    model: str,
    max_tokens: int,
    effort: str,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": case.messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if effort and effort.lower() != "none":
        body["reasoning_effort"] = effort
    if case.tools:
        body["tools"] = case.tools
    return body


def stream_one_chat(
    base_url: str,
    case: wc2.Case,
    model: str,
    max_tokens: int,
    effort: str,
    t0: float,
    api_key: str | None = None,
    timeout_s: float = 1800.0,
) -> wc2.Chat:
    body = build_request_body(case, model, max_tokens, effort)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        json.dumps(body).encode("utf-8"),
        _auth_headers(api_key),
    )
    usage: dict[str, Any] = {}
    finish = ""
    error = ""
    first_s: float | None = None
    chunks: list[str] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for ev in wc2._events(resp):
                usage = ev.get("usage") or usage
                error = error or wc2.error_text(ev)
                for choice in ev.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    piece += "".join(
                        (tc.get("function") or {}).get("arguments") or ""
                        for tc in (delta.get("tool_calls") or [])
                    )
                    finish = choice.get("finish_reason") or finish
                    if piece:
                        if first_s is None:
                            first_s = time.perf_counter() - t0
                        chunks.append(piece)
    except (wc2.ServerError, urllib.error.HTTPError, OSError) as exc:
        error = error or str(exc)

    tokens = int(usage.get("completion_tokens", 0))
    if tokens == 0 and chunks and not error:
        # Fallback only if server omitted stream usage block (flagged via events count).
        tokens = len(chunks)
    if error:
        print(f"ERROR chat {case.job}: {error}", file=sys.stderr, flush=True)
    return wc2.Chat(
        job=case.job,
        sha256=case.sha256,
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        first_s=first_s,
        end_s=time.perf_counter() - t0,
        tokens=tokens,
        events=len(chunks),
        finish=finish,
        text="".join(chunks),
        error=error,
    )


def run_benchmark(
    *,
    base_url: str,
    length: str,
    label: str,
    counts: tuple[int, ...],
    rounds: int = 1,
    max_tokens: int = 1500,
    places: int = 24,
    context: int = 131072,
    effort: str = "high",
    judge_mode: str = "docker",
    model: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    if length not in LENGTH_ROOTS:
        raise ValueError(f"unknown length {length!r}; choose from {', '.join(LENGTH_ROOTS)}")
    root = LENGTH_ROOTS[length]
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    est_tokens = max(int(r["tokens"]) for r in manifest["lengths"][length])
    cases = wc2.load_cases(length, root=root)
    resolved_model = model or detect_model(base_url, api_key=api_key)

    judge_fn = None
    if judge_mode != "none":
        os.environ["WORK_V1_JUDGE_MODE"] = judge_mode
        judge_fn = wc2.box_judge

    cells: list[dict[str, Any]] = []
    for count in counts:
        why = wc2.missing_reason(count, est_tokens, places, context)
        if why:
            cells.append({"count": count, "missing": why})
            continue
        if count > len(cases):
            raise ValueError(f"count {count} exceeds {len(cases)} unique jobs in work_v1")
        for rnd in range(rounds):
            selected = cases[:count]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(len(selected)) as pool:
                futs = [
                    pool.submit(
                        stream_one_chat, base_url, c, resolved_model,
                        max_tokens, effort, t0, api_key, timeout_s,
                    )
                    for c in selected
                ]
                chats = [f.result() for f in futs]
            summary = wc2.cell_summary(chats)
            faults = [
                {"job": c.job, "why": wc2.chat_fault(c)}
                for c in chats if wc2.chat_fault(c)
            ]
            cell: dict[str, Any] = {
                "count": count,
                "round": rnd,
                **summary,
                "errors": sum(bool(c.error) for c in chats),
                "first_words": [(c.text.split() or [""])[0] for c in chats],
                "chats": [dataclasses.asdict(c) for c in chats],
            }
            if faults:
                cell["total_tps"] = None
                cell["fault"] = True
                cell["faults"] = faults
            if judge_fn is not None:
                judged_rows = []
                for c in chats:
                    ok = False if wc2.chat_fault(c) else bool(judge_fn(c.job, c.text))
                    judged_rows.append({"job": c.job, "ok": ok})
                cell["right"] = {
                    "right": sum(1 for r in judged_rows if r["ok"]),
                    "judged": len(judged_rows),
                    "details": judged_rows,
                }
            cells.append(cell)

    return {
        "schema": "real-work-llm-bench/v1",
        "label": label,
        "base": base_url.rstrip("/"),
        "model": resolved_model,
        "length": length,
        "effort": effort,
        "judge_mode": judge_mode,
        "max_tokens": max_tokens,
        "places": places,
        "context": context,
        "cells": cells,
    }


def format_run_table(report: dict[str, Any]) -> str:
    lines = [
        f"# {report['label']} | model={report['model']} | length={report['length']} | max_tokens={report['max_tokens']} | effort={report.get('effort', 'high')}",
        "",
        "| Chats | Total tok/s | Slowest Chat | TTFT First / Mid / Last (s) | Tok/Step | Graded | Status |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cell in report["cells"]:
        cnt = cell["count"]
        if "missing" in cell:
            lines.append(f"| {cnt} | - | - | - | - | - | missing: {cell['missing']} |")
            continue
        tps = "FAULT" if cell.get("fault") else f"{cell['total_tps']:.1f}"
        slow = f"{cell['slowest']['tps']:.1f}" if cell.get("slowest") else "-"
        fw = cell.get("first_word_s") or {}
        ttft = " / ".join("-" if fw.get(k) is None else f"{fw[k]:.2f}" for k in ("first", "middle", "last"))
        wps = f"{cell['words_per_step']:.2f}" if cell.get("words_per_step") is not None else "-"
        graded = f"{cell['right']['right']}/{cell['right']['judged']}" if "right" in cell else "off"
        status = f"FAULT ({len(cell.get('faults', []))})" if cell.get("fault") else "OK"
        lines.append(f"| {cnt} | {tps} | {slow} | {ttft} | {wps} | {graded} | {status} |")
    return "\n".join(lines)


def format_compare_table(reports: list[dict[str, Any]]) -> str:
    rows = wc2.compare(reports)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    counts = sorted(set(r["count"] for r in rows))
    lookup = {(r["label"], r["count"]): r["value"] for r in rows}
    header = "| Chats | " + " | ".join(labels) + " |"
    sep = "|---:|" + "|".join("---:" for _ in labels) + "|"
    lines = [header, sep]
    for cnt in counts:
        vals = []
        for lbl in labels:
            val = lookup.get((lbl, cnt), "-")
            vals.append(f"{val:.1f}" if isinstance(val, (int, float)) else str(val))
        lines.append(f"| {cnt} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-Work LLM Benchmark (work_v1 + work_v1_long)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify", help="Verify SHA256SUMS and manifest.json across all 120 prompts")

    r = sub.add_parser("run", help="Run real-work concurrent benchmark against an OpenAI-compatible server")
    r.add_argument("base", help="Server base URL (e.g. http://127.0.0.1:8000)")
    r.add_argument("--length", default="4k", choices=tuple(LENGTH_ROOTS), help="Prompt length band (default: 4k)")
    r.add_argument("--counts", default="1,2,4,8,12,16", help="Comma-separated concurrency counts (1..24)")
    r.add_argument("--rounds", type=int, default=1, help="Rounds per concurrency count (default: 1)")
    r.add_argument("--max-tokens", type=int, default=1500, help="Max completion tokens per chat (default: 1500)")
    r.add_argument("--places", type=int, default=24, help="Server max concurrency slots (default: 24)")
    r.add_argument("--context", type=int, default=131072, help="Server context window limit (default: 131072)")
    r.add_argument("--effort", default="high", help="reasoning_effort value, or 'none' to omit (default: high)")
    r.add_argument("--judge", default="docker", choices=("docker", "local", "none"),
                   help="Answer grading mode (default: docker)")
    r.add_argument("--model", default=None, help="Explicit model ID (auto-detected from /v1/models by default)")
    r.add_argument("--api-key", default=None, help="Optional Bearer token (or set OPENAI_API_KEY)")
    r.add_argument("--timeout", type=float, default=1800.0, help="Per-chat stream timeout in seconds")
    r.add_argument("--label", default="engine", help="Engine label for reports and comparisons")
    r.add_argument("--out", default="bench_result.json", help="Output JSON report path")

    c = sub.add_parser("compare", help="Compare two or more JSON benchmark reports (strict SHA256 check)")
    c.add_argument("reports", nargs="+", help="Paths to JSON reports written by bench.py run")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "verify":
        counts = verify_all_packs()
        total = sum(counts.values())
        summary = ", ".join(f"{k}={v}" for k, v in counts.items())
        print(f"OK: verified {total} SHA256-locked prompts ({summary})")
        return 0

    if args.cmd == "compare":
        reports = [json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in args.reports]
        print(format_compare_table(reports))
        return 0

    counts = tuple(int(x.strip()) for x in args.counts.split(",") if x.strip())
    report = run_benchmark(
        base_url=args.base,
        length=args.length,
        label=args.label,
        counts=counts,
        rounds=args.rounds,
        max_tokens=args.max_tokens,
        places=args.places,
        context=args.context,
        effort=args.effort,
        judge_mode=args.judge,
        model=args.model,
        api_key=args.api_key,
        timeout_s=args.timeout,
    )
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(format_run_table(report))
    print(f"\nSaved full report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

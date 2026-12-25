"""work_client2: work_client (the work_v1 client every lane imports, same calls and fields) plus what 12-24 4:12 PM
showed missing (kq1b: a chat whose step failed read as a short answer with 0 tokens). Server neutral: any OpenAI chat
server (ours, GaudiRun, 1Cat, the 12-22 build); same messages, same order, same limits, greedy.

New against work_client (work_client.py itself is unchanged: sessions pin its digest):
  - the server's error frame ({"error": {...}}) is kept per chat (Chat.error, "type: message"), printed as "ERROR chat
    <job>: <text>" and counted (cell["errors"]);
  - a chat with an error, 0 tokens or no finish in stop/length/tool_calls makes the cell a FAULT (cell["fault"] True,
    cell["faults"] = [{job, why}], printed as "FAULT cell ..."); a FAULT cell has total_tps None, never a speed number;
  - repeated_chats(text) / repeat_faults(text): chats the server continued after a runner restart
    (BANZ_RESUME_AFTER_RESTART=1 repeats a failed chat once without a word to the client), counted from the server's log
    line "chat continued after a runner restart"; server_log(container) reads it; every test verdict adds repeat_faults.

  import sys; sys.path.insert(0, "/mnt/data2/Deletable Test/speed4-core/catalog_tokens/work_v1")
  import work_client2 as wc
  cases = wc.load_cases("4k")                      # checks every prompt against manifest.json (sha256)
  rep = wc.run(base, "4k", cases, counts=(1, 2, 4, 8, 12, 16), rounds=1, max_tokens=1500, places=24,
               context=131072, label="ours", judge=wc.box_judge)
  wc.compare([rep_ours, rep_gaudirun, rep_1cat, rep_1222])   # stops (Mismatch) on any prompt difference

CLI: python3 -I work_client.py run <base url> <length> <label> <out.json> [--counts 1,2,4] [--rounds 1]
     [--max-tokens 1500] [--places 24] [--context 131072] [--no-judge]
     python3 -I work_client.py compare <a.json> <b.json> ...
Count n sends the first n jobs of the length together (all different). Per cell: total tok/s (all answer tokens over
the time to the last end), the slowest chat (decode tok/s after its first word), the first word time of the first,
middle and last chat, words a step (answer tokens over stream events: tokens kept per step on servers that send one
event a step), right answers (judged in the box), and every chat's prompt sha256 and the prompt tokens the engine saw.
A count over the places, or a prompt over the context, is written as a missing cell with the reason.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import importlib.util
import json
import pathlib
import re
import subprocess
import sys
import time
import urllib.request
from typing import Callable, Optional

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("work_client_reader", HERE / "work_client.py")
_v1 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _v1  # dataclasses look their module up there
_spec.loader.exec_module(_v1)
ServerError, error_text, _events = _v1.ServerError, _v1.error_text, _v1._events  # one reader for both clients
OWN_WORDS = ("no finish", "HTTP Error")  # error words that are no error frame of the stream
ENDS = ("stop", "length", "tool_calls")  # a chat that ended well
REPEATED = re.compile(r"chat continued after a runner restart \(req_id=(\d+)")
LENGTHS = ("0k5", "4k", "14k", "40k", "121k")
EFFORT = "high"  # sent to every server: without it ours thinks and GaudiRun does not, and their prompts differ
Judge = Optional[Callable[[str, str], bool]]


class Mismatch(RuntimeError):
    """Two engines (or a prompt file and the manifest) do not see the same prompt: the comparison stops."""


@dataclasses.dataclass(frozen=True)
class Case:
    job: str
    length: str
    messages: list
    tools: Optional[list]
    sha256: str
    judge: str


@dataclasses.dataclass
class Chat:
    job: str
    sha256: str
    prompt_tokens: int
    first_s: Optional[float]
    end_s: float
    tokens: int
    events: int
    finish: str
    text: str
    error: str = ""  # the server's error frame text, "" when none came


def chat_fault(c: Chat) -> str:
    """Why this chat is no result ("" when it is one): an error frame, 0 tokens, or no good finish."""
    if c.error:
        return c.error if c.error.startswith(OWN_WORDS) else f"error frame: {c.error}"
    if c.tokens == 0:
        return "0 tokens"
    return "" if c.finish in ENDS else ("no finish" if not c.finish else f"finish {c.finish}")


def repeated_chats(text: str) -> int:
    """Chats the server continued after a runner restart, from its log text."""
    return len(dict.fromkeys(REPEATED.findall(text)))


def repeat_faults(text: str) -> list[str]:
    """A repeated chat is a fault in every test verdict: [] or one line naming the request ids (each once)."""
    ids = list(dict.fromkeys(REPEATED.findall(text)))
    return [f"{len(ids)} chats repeated after a runner restart (req_id {', '.join(ids)}): not a result"] if ids else []


def server_log(container: str) -> str:
    """The container's log (stdout and stderr), "" when docker cannot read it."""
    try:
        done = subprocess.run(["docker", "logs", container], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.decode("utf-8", "replace")


def messages_sha(messages: list, tools: Optional[list]) -> str:
    """sha256 of the canonical JSON of messages and tools: what every engine is sent."""
    blob = json.dumps({"messages": messages, "tools": tools}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_cases(length: str, root: pathlib.Path = HERE) -> list[Case]:
    """The cases of one length in manifest order; Mismatch when a prompt file differs from the manifest."""
    rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["lengths"][length]
    cases = []
    for row in rows:
        data = json.loads((root / "prompts" / length / f"{row['job']}.json").read_text(encoding="utf-8"))
        c = Case(row["job"], length, data["messages"], data.get("tools"),
                 messages_sha(data["messages"], data.get("tools")), data["judge"])
        if c.sha256 != row["sha256"]:
            raise Mismatch(f"{length}/{row['job']}: prompt sha256 {c.sha256[:12]} is not the manifest's")
        cases.append(c)
    return cases


def request_body(case: Case, model: str, max_tokens: int, effort: str = EFFORT) -> dict:
    body = {"model": model, "messages": case.messages, "max_tokens": max_tokens, "temperature": 0,
            "reasoning_effort": effort,
            "stream": True, "stream_options": {"include_usage": True}}
    return body | ({"tools": case.tools} if case.tools else {})


def stream_chat(base: str, case: Case, model: str, max_tokens: int, t0: float) -> Chat:
    """One streamed chat; times are seconds from t0."""
    req = urllib.request.Request(f"{base}/v1/chat/completions", json.dumps(request_body(case, model, max_tokens))
                                 .encode(), {"Content-Type": "application/json"})
    got, error = _v1.read_stream(req, t0)
    return Chat(case.job, case.sha256, **got, error=error)


def together(base: str, model: str, cases: list[Case], max_tokens: int) -> list[Chat]:
    """All cases at once, in order."""
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(len(cases)) as pool:
        futures = [pool.submit(stream_chat, base, c, model, max_tokens, t0) for c in cases]
        return [f.result() for f in futures]


def cell_summary(chats: list[Chat]) -> dict:
    def decode(c: Chat) -> float:
        span = c.end_s - (c.first_s or 0.0)
        return (c.tokens - 1) / span if span > 0 and c.tokens > 1 else 0.0
    slow = min(chats, key=decode)
    mid = len(chats) // 2
    faults = [{"job": c.job, "why": why} for c in chats if (why := chat_fault(c))]
    tps = None if faults else round(sum(c.tokens for c in chats) / max(c.end_s for c in chats), 3)  # a fault is no speed
    return {"total_tps": tps, "fault": bool(faults), "faults": faults, "errors": sum(bool(c.error) for c in chats),
            "slowest": {"job": slow.job, "tps": round(decode(slow), 3)},
            "first_word_s": {"first": chats[0].first_s, "middle": chats[mid].first_s, "last": chats[-1].first_s},
            "words_per_step": round(sum(c.tokens / max(c.events, 1) for c in chats) / len(chats), 4)}


def missing_reason(count: int, prompt_tokens: int, places: int, context: int) -> Optional[str]:
    if count > places:
        return f"places {places}"
    return f"context {context}" if prompt_tokens > context else None


def get_model(base: str) -> str:
    with urllib.request.urlopen(f"{base}/v1/models", timeout=30) as resp:
        return json.loads(resp.read())["data"][0]["id"]


def one_cell(base: str, model: str, cases: list[Case], max_tokens: int, judge: Judge) -> dict:
    chats = together(base, model, cases, max_tokens)
    cell = {"count": len(cases), **cell_summary(chats),
            "first_words": [(c.text.split() or [""])[0] for c in chats],
            "chats": [dataclasses.asdict(c) for c in chats]}
    for c in (c for c in chats if c.error):
        print(f"ERROR chat {c.job}: {c.error}", flush=True)
    if cell["fault"]:
        print(f"FAULT cell of {len(cases)} chats, no speed number: "
              + "; ".join(f"{f['job']} {f['why']}" for f in cell["faults"]), flush=True)
    if judge is not None:
        cell["right"] = {"right": sum(bool(judge(c.job, c.text)) for c in chats), "judged": len(chats)}
    return cell


def run(base: str, length: str, cases: list[Case], counts: tuple, rounds: int, max_tokens: int, places: int,
        context: int, label: str, judge: Judge, est_tokens: int = 0) -> dict:
    """Every count `rounds` times; counts over the places or prompts over the context are missing cells."""
    model, cells = get_model(base), []
    for count in counts:
        why = missing_reason(count, est_tokens, places, context)
        if why:
            cells.append({"count": count, "missing": why})
            continue
        if count > len(cases):
            raise ValueError(f"count {count} needs {count} different jobs, the set has {len(cases)} cases")
        cells += [one_cell(base, model, cases[:count], max_tokens, judge) | {"round": r} for r in range(rounds)]
    return {"label": label, "base": base, "model": model, "length": length, "max_tokens": max_tokens,
            "places": places, "context": context, "cells": cells}


def _prompt_view(rep: dict) -> dict:
    return {(c["count"], ch["job"]): (ch["sha256"], ch["prompt_tokens"])
            for c in rep["cells"] if "chats" in c for ch in c["chats"]}


def compare(reports: list[dict]) -> list[dict]:
    """One row per engine and count; Mismatch when two engines saw a different prompt or prompt token count."""
    seen: dict = {}
    for rep in reports:
        for key, (sha, toks) in _prompt_view(rep).items():
            job = key[1]
            if job in seen and seen[job][0] != sha:
                raise Mismatch(f"{rep['label']} {job}: prompt sha256 differs from {seen[job][2]}: stop")
            if job in seen and seen[job][1] != toks:
                raise Mismatch(f"{rep['label']} {job}: prompt tokens {toks}, {seen[job][2]} saw {seen[job][1]}: stop")
            seen.setdefault(job, (sha, toks, rep["label"]))
    return [{"label": rep["label"], "count": c["count"],
             "value": f"missing: {c['missing']}" if "missing" in c else ("FAULT" if c.get("fault") else c["total_tps"])}
            for rep in reports for c in rep["cells"]]


def box_judge(job: str, text: str) -> bool:
    """Judge one answer with the job's own check (in the box for run jobs)."""
    import wv_jobs  # the jobs and their judge files live next to this client
    return wv_jobs.BY_ID[job].check(text).ok


def _args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    for name in ("base", "length", "label", "out"):
        r.add_argument(name)
    r.add_argument("--counts", default="1,2,4,8,12,16")
    r.add_argument("--rounds", type=int, default=1)
    r.add_argument("--max-tokens", type=int, default=1500)
    r.add_argument("--places", type=int, default=24)
    r.add_argument("--context", type=int, default=131072)
    r.add_argument("--no-judge", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("reports", nargs="+")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    a = _args(argv)
    if a.cmd == "compare":
        rows = compare([json.loads(pathlib.Path(f).read_text(encoding="utf-8")) for f in a.reports])
        print("\n".join(f"{r['label']}\t{r['count']}\t{r['value']}" for r in rows))
        return 0
    sizes = {r["job"]: r["tokens"] for r in json.loads((HERE / "manifest.json").read_text())["lengths"][a.length]}
    cases = load_cases(a.length)
    rep = run(a.base.rstrip("/"), a.length, cases, tuple(int(x) for x in a.counts.split(",")), a.rounds,
              a.max_tokens, a.places, a.context, a.label, None if a.no_judge else box_judge,
              est_tokens=max(sizes.values()))
    pathlib.Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("\n".join(f"{c['count']}\t{c.get('missing') or c['total_tps']}\t{c.get('right', '')}" for c in rep["cells"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

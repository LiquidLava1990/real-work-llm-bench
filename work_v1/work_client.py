"""work_client: the work_v1 client every lane imports. Server neutral: any OpenAI chat server (ours, GaudiRun, 1Cat,
the 12-22 build); same messages, same order, same limits, greedy.

  import sys; sys.path.insert(0, "/mnt/data2/Deletable Test/speed4-core/catalog_tokens/work_v1")
  import work_client as wc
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
import io
import itertools
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request
from typing import Callable, Optional

HERE = pathlib.Path(__file__).resolve().parent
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


@dataclasses.dataclass
class Failed(Chat):
    """A chat that is no result; a good chat stays a Chat, so its report is the same as before."""
    fault: str = ""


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


class ServerError(OSError):
    """The server answered with an error, or its stream broke off; the message holds the server's own words."""


def _words(text: str) -> str:
    return " ".join(text.split())[:500]


def error_text(ev: dict) -> str:
    """The text of an error frame ("type: message"), "" for any other event."""
    err = ev.get("error")
    if isinstance(err, dict):
        msg = str(err.get("message") or err)
        return _words(f"{err['type']}: {msg}" if err.get("type") else msg)
    return _words(str(err)) if err else ""


def _said(body: str) -> str:
    """A body that is no event stream: its error text when it is JSON with one, else the body itself."""
    try:
        data = json.loads(body)
    except ValueError:
        return _words(body)
    return (error_text(data) if isinstance(data, dict) else "") or _words(body)


class _SayBody(urllib.request.HTTPDefaultErrorHandler):
    """An HTTP error names the body the server sent, for every urlopen in a process that imports this client."""

    def http_error_default(self, req, fp, code, msg, hdrs):
        data = fp.read() if fp else b""
        said = _words(data.decode("utf-8", "replace"))
        raise urllib.error.HTTPError(req.full_url, code, f"{msg}: {said}" if said else msg, hdrs, io.BytesIO(data))


urllib.request.install_opener(urllib.request.build_opener(_SayBody))


def _events(resp):
    """Yields each event the moment it arrives; collecting them first stamped every first word with the end time.
    ServerError on a body that is no event stream; and at the end of a stream that held an error frame (which is
    yielded like any event) or that stopped with neither a finish reason nor [DONE]."""
    ended, last, said, lines = False, "", "", iter(resp)
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line or line.startswith((":", "event:", "id:", "retry:")):
            continue
        if not line.startswith("data:"):
            raise ServerError(_said(line + "".join(x.decode("utf-8", "replace") for x in itertools.islice(lines, 40))))
        body = line[5:].strip()
        ended = ended or body == "[DONE]"
        if body in ("", "[DONE]"):
            continue
        ev = json.loads(body)
        said = said or error_text(ev)
        ended = ended or any(c.get("finish_reason") for c in ev.get("choices") or [])
        last = body
        yield ev
    if said:
        raise ServerError(said)
    if not ended:
        raise ServerError(_words(f"no finish: the stream stopped, the server's last line: {last or 'none'}"))


def _fold(got: dict, ev: dict, t0: float) -> None:
    """One stream event into the chat's record."""
    got["usage"] = ev.get("usage") or got["usage"]
    for choice in ev.get("choices") or []:
        delta = choice.get("delta") or {}
        piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
        piece += "".join((tc.get("function") or {}).get("arguments") or "" for tc in delta.get("tool_calls") or [])
        got["finish"] = choice.get("finish_reason") or got["finish"]
        if piece:
            got["first_s"] = got["first_s"] if got["first_s"] is not None else time.perf_counter() - t0
            got["text"].append(piece)


def read_stream(req, t0: float) -> tuple[dict, str]:
    """(the Chat fields from prompt_tokens to text, the server's error words or "") of one streamed request."""
    got, error = {"usage": {}, "finish": "", "first_s": None, "text": []}, ""
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for ev in _events(resp):
                _fold(got, ev, t0)
    except (ServerError, urllib.error.HTTPError) as err:
        error = str(err)
    usage = got["usage"]
    return {"prompt_tokens": int(usage.get("prompt_tokens", 0)), "first_s": got["first_s"],
            "end_s": time.perf_counter() - t0, "tokens": int(usage.get("completion_tokens", 0)),
            "events": len(got["text"]), "finish": got["finish"], "text": "".join(got["text"])}, error


def stream_chat(base: str, case: Case, model: str, max_tokens: int, t0: float) -> Chat:
    """One streamed chat; times are seconds from t0. A Failed chat when the server said an error or gave no finish."""
    req = urllib.request.Request(f"{base}/v1/chat/completions", json.dumps(request_body(case, model, max_tokens))
                                 .encode(), {"Content-Type": "application/json"})
    got, error = read_stream(req, t0)
    why = error or ("" if got["finish"] else "no finish")
    chat = Chat(case.job, case.sha256, **got)
    return Failed(**vars(chat), fault=why) if why else chat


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
    return {"total_tps": round(sum(c.tokens for c in chats) / max(c.end_s for c in chats), 3),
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


def mark_faults(cell: dict, chats: list[Chat]) -> None:
    """A cell with a Failed chat is a FAULT: no speed number, the server's words kept and printed."""
    faults = [{"job": c.job, "why": c.fault} for c in chats if isinstance(c, Failed)]
    if faults:
        cell.update(total_tps=None, fault=True, faults=faults)
        print(f"FAULT cell of {len(chats)} chats, no speed number: "
              + "; ".join(f"{f['job']} {f['why']}" for f in faults), flush=True)


def one_cell(base: str, model: str, cases: list[Case], max_tokens: int, judge: Judge) -> dict:
    chats = together(base, model, cases, max_tokens)
    cell = {"count": len(cases), **cell_summary(chats),
            "first_words": [(c.text.split() or [""])[0] for c in chats],
            "chats": [dataclasses.asdict(c) for c in chats]}
    mark_faults(cell, chats)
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

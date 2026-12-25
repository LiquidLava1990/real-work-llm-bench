"""work_v1 jobs: real coding agent work on our own files, each with a check that runs the answer where it can.

A job gives its prompt at a length (the essential code for 0k5, more of the real tree for the longer lengths), a
reference answer, a planted wrong answer (a plausible fix that misses the cause) and check(answer) -> Verdict.
Kinds: fix_cross (the cause sits in another function than the failing one), test_repair (a changed test to make
pass without breaking the others), tooluse (the same, as a Claude Code tool chat), spec (rules that conflict, settled
by the newer ruling), write_tests (tests judged by the planted faults they catch), sql (one query over several
tables with traps, judged on hidden databases), cpp_fault (a race or memory fault in real C++, judged under a
sanitizer), and the read jobs review, log and design (judged by the points the answer must name).
The job tables are in wv_jobs_fix.py, wv_jobs_more.py; the files they read are copies under sources/ (TAKEN.tsv).
"""
from __future__ import annotations

import dataclasses
import pathlib
import re
from typing import Callable, Optional

import wv_apply as ap
import wv_judge as jd

HERE = pathlib.Path(__file__).resolve().parent
SOURCES = HERE / "sources"
GIVEN = HERE / "given"  # build output: the failing run each fix job shows, as the box printed it
SYSTEM = ("You are a coding agent on our inference engine repository (Python tools, C++ engine, SQLite reports). "
          "Work only from the files, logs and tool results in this chat. Think it through, then answer in 500 to "
          "1,500 tokens: first the cause or reasoning in a few short paragraphs, then the code or the result.")
PY_ASK = ("Reply with the cause, then every function you change, each whole, in one ```python block (unchanged "
          "functions left out).")
CPP_ASK = ("Reply with the cause, then every function or class you change, each whole, in one ```cpp block "
           "(unchanged ones left out).")


def src(rel: str) -> str:
    return (SOURCES / rel).read_text(encoding="utf-8")


def mutate(text: str, edits: tuple) -> str:
    """Apply (old, new) edits, each old text exactly once."""
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"edit must match once, matches {text.count(old)}: {old[:60]!r}")
        text = text.replace(old, new)
    return text


def py_defs(text: str, names: tuple) -> str:
    """The named top level defs or classes of a Python file, whole, in file order."""
    spans = ap._spans(ap._parse(text, "source"))
    lines = text.splitlines()
    picked = sorted(spans[n] for n in names)
    return "\n\n\n".join("\n".join(lines[a - 1:b]) for a, b in picked) + "\n"


def py_chunks(text: str, skip: tuple = (), lines_per: int = 45) -> list[str]:
    """A Python file cut at top level statements into pieces of about `lines_per` lines, `skip` defs left out."""
    tree, lines = ap._parse(text, "source"), text.splitlines()
    starts = [min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])]) for n in tree.body]
    ends = starts[1:] + [len(lines) + 1]
    blocks = [("\n".join(lines[a - 1:b - 1]).strip("\n"), getattr(n, "name", "")) for n, a, b in zip(tree.body, starts, ends)]
    out, cur = [], []
    for block, name in blocks:
        if name in skip:
            continue
        if cur and sum(c.count("\n") + 1 for c in cur) + block.count("\n") > lines_per:
            out.append("\n\n".join(cur))
            cur = []
        cur.append(block)
    return out + (["\n\n".join(cur)] if cur else [])


def cpp_defs(text: str, names: tuple) -> str:
    spans = ap._cpp_defs(text)
    return "\n\n".join(text[spans[n][0]:spans[n][1]] for n in sorted(names, key=lambda n: spans[n][0])) + "\n"


def fence(text: str, lang: str = "") -> str:
    return f"```{lang}\n{text.rstrip()}\n```"


def answer(prose: str, code: str, lang: str) -> str:
    return f"{prose}\n\n{fence(code, lang)}\n"


@dataclasses.dataclass(frozen=True)
class Piece:
    """One part of a prompt: essential parts always go in, the others while the length allows, in this order."""
    title: str
    text: str
    lang: str = ""
    essential: bool = False

    def render(self) -> str:
        return f"{self.title}\n{fence(self.text, self.lang)}"


@dataclasses.dataclass(frozen=True)
class Job:
    id: str
    kind: str
    judge: str  # "run" (judged by running) or "keys" (judged by the points it must name)
    sources: tuple
    pieces: Callable[[str], list]  # length -> pieces, essential first
    ask: str
    reference: str
    wrong: str
    check: Callable[[str], jd.Verdict]
    tool_chat: Optional[Callable[[list], tuple]] = None  # chosen pieces -> (messages, tools), tooluse jobs


def keys_check(must: tuple, never: tuple = ()) -> Callable[[str], jd.Verdict]:
    """Every group in `must` (alternatives joined by |) is named, no pattern in `never` is."""
    def check(text: str) -> jd.Verdict:
        low = text.lower()
        missing = [m for m in must if not re.search(m, low)]
        bad = [n for n in never if re.search(n, low)]
        return jd.Verdict(not missing and not bad, f"missing {missing}; wrong {bad}")
    return check


TABLES = ("wv_jobs_fix", "wv_jobs_tests", "wv_jobs_more", "wv_jobs_b", "wv_jobs_c")


def specs() -> list:
    """Every job spec (cheap: reads no source until .job() is called); each has .id, .sources and .job().
    A table file not written yet is skipped."""
    import importlib
    out = []
    for name in TABLES:
        if (HERE / f"{name}.py").exists():
            out += importlib.import_module(name).SPECS
    return out


JOBS: list[Job] = [s.job() for s in specs()] if all((SOURCES / r).exists() for s in specs() for r in s.sources) else []
BY_ID = {j.id: j for j in JOBS}

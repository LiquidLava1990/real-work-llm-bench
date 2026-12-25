"""Spec and SQL jobs on our own tools: rulings that conflict (the newer one holds), and one query over several tables
with traps (duplicates, nulls, time zones, late rows), judged on hidden SQLite databases.

spec: the answer's functions go into the real module by name and hidden tests run in the box.
sql: the answer's query must give the reference rows, in order, on every hidden database.
"""
from __future__ import annotations

import dataclasses
import datetime
import functools
import random
from typing import Callable

import wv_apply as ap
import wv_jobs as wj
import wv_judge as jd

E = "engine/tools/"
LAW = "orch/law_check.py"
LAW_TEST = "orch/test_law_check.py"
RULES = E + "banz_curve_rules.py"
MODEL = E + "banz_curve_model.py"
STATS = E + "banz_curve_stats.py"
GATE = E + "banz_curve_gate.py"
LEVER = E + "lever_register.py"
HIDDEN_AT = "tests/test_hidden.py"

SPEC_ASK = ("Reply with your reasoning, then every function you write or change, each whole, in one ```python block. "
            "Only top level def and class statements are taken from the block and put into the file by name; a module "
            "level constant you add would be dropped, so keep anything new inside your functions.")
SQL_ASK = ("Reply with your reasoning, then the query in one ```sql block: one SQLite SELECT (WITH allowed), no "
           "semicolon inside it, read only. It runs on hidden databases with this schema and must return exactly the "
           "rows described, in the order described.")


def box_path(rel: str) -> str:
    return rel.split("/", 1)[1]


def chunk_pieces(rel: str, title: str, skip: tuple = ()) -> list:
    """Optional pieces: a real file cut at top level statements, so the 4k prompt takes as much as fits."""
    parts = wj.py_chunks(wj.src(rel), skip)
    return [wj.Piece(f"{box_path(rel)} ({title}, part {i} of {len(parts)}):", p, "python")
            for i, p in enumerate(parts, 1)]


@dataclasses.dataclass(frozen=True)
class Spec:
    """Rulings over a real module: the answer rewrites named functions, hidden tests run on the file with them in."""
    id: str
    module: str
    support: tuple
    rulings: str
    task: str
    short: Callable[[], str]  # the code shown at 0k5
    extra: Callable[[], list]  # optional pieces for the longer lengths, in order
    extra_sources: tuple
    why: str
    ref_code: str
    why_wrong: str
    wrong_code: str
    hidden: str
    kind: str = "spec"

    @property
    def sources(self) -> tuple:
        return (self.module,) + self.support + self.extra_sources

    def check(self, answer_text: str) -> jd.Verdict:
        try:
            module = ap.put_python(wj.src(self.module), ap.code_block(answer_text, "python"))
        except ap.AnswerError as exc:
            return jd.Verdict(False, str(exc))
        files = {box_path(self.module): module, HIDDEN_AT: self.hidden}
        files.update({box_path(r): wj.src(r) for r in self.support})
        return jd.run_python(files, [HIDDEN_AT])

    def pieces(self, length: str) -> list:
        rules = wj.Piece("Rulings (oldest first; where two conflict, the newer one holds):", self.rulings, "", True)
        name = box_path(self.module)
        if length == "0k5":
            return [wj.Piece(f"From {name} (the rest of the file stays as it is):", self.short(), "python", True), rules]
        return [wj.Piece(f"{name}:", wj.src(self.module), "python", True), rules] + self.extra()

    def job(self) -> wj.Job:
        return wj.Job(self.id, self.kind, "run", self.sources, self.pieces, f"{self.task} {SPEC_ASK}",
                      wj.answer(self.why, self.ref_code, "python"), wj.answer(self.why_wrong, self.wrong_code, "python"),
                      self.check)


@dataclasses.dataclass(frozen=True)
class Sql:
    """One query over several tables; judged against the reference query on hidden databases, rows in order."""
    id: str
    brief: str  # schema and the rows wanted (essential)
    task: str
    extra: Callable[[], list]
    extra_sources: tuple
    why: str
    ref_query: str
    why_wrong: str
    wrong_query: str
    databases: Callable[[], list]
    kind: str = "sql"

    @property
    def sources(self) -> tuple:
        return self.extra_sources

    def check(self, answer_text: str) -> jd.Verdict:
        try:
            query = ap.code_block(answer_text, "sql")
        except ap.AnswerError as exc:
            return jd.Verdict(False, str(exc))
        return jd.run_sql(self.databases(), self.ref_query, query, True)

    def pieces(self, length: str) -> list:
        return [wj.Piece("Schema and the rows wanted:", self.brief, "", True)] + self.extra()

    def job(self) -> wj.Job:
        return wj.Job(self.id, self.kind, "run", self.sources, self.pieces, f"{self.task} {SQL_ASK}",
                      wj.answer(self.why, self.ref_query, "sql"), wj.answer(self.why_wrong, self.wrong_query, "sql"),
                      self.check)


# ---------------------------------------------------------------- spec 1: the chat count law of the session scripts

LAW_RULINGS = """1. 12-20 09:10  A script carries `LAW: counts=<list> prompts=<name>` anywhere; counts must include 1, 2, 4, 8.
2. 12-22 14:00  Only the first 60 lines are read; with several LAW lines there, the first one counts.
3. 12-23 18:30  No count above 16 in any session.
4. 12-24 00:05  Counts must include 1, 2, 4, 8, 12, 16; prompts must be work_v1.
5. 12-24 00:15  A four build comparison writes ` compare` right after the prompts name, a whole word (then a space
   or the line end; "compared" is not it). It must also include 24, which is allowed only there.
6. 12-24 00:40  With several LAW lines in the first 60, the last one counts.
7. 12-24 01:10  Counts strictly rising, no repeats; empty items between commas are ignored.
8. 12-24 01:30  law_exempt.tsv row: tail, TAB, reason (all after the first TAB, stripped). A tail matches the work
   folder (trailing "/" dropped) when equal or ending it after a "/" ("s4_16" matches "/runs/s4_16/", not
   "/runs/ab_s4_16"). The last matching row holds; an empty reason there withdraws the exemption ("").
problems() keeps its texts (no LAW line: that one only) and adds f"chat counts not allowed: {bad}" (rising, each
once) after the missing one, f"chat counts out of order: {written}" (as written) before the prompts one."""

LAW_TASK = ("Rewrite exemption() and problems() of law_check.py (our session script check) to follow every ruling. "
            "The LAW line keeps its form; main() and the constants stay.")

LAW_REF = '''def exemption(work: str, table: pathlib.Path) -> str:
    """The written reason for this work folder, or an empty text: the last matching row holds."""
    lines = table.read_text(encoding="utf-8").splitlines() if table.exists() else []
    folder = work.rstrip("/")
    reason = ""
    for line in lines:
        if "\\t" not in line:
            continue
        tail, why = line.split("\\t", 1)
        tail = tail.strip()
        if tail and (folder == tail or folder.endswith("/" + tail)):
            reason = why.strip()
    return reason


def problems(text: str) -> list:
    """What this session script lacks under the law: the last LAW line of the first 60 lines counts."""
    pattern = re.compile(r"LAW: counts=([\\d,]+) prompts=(\\w+)( compare(?!\\S))?")
    found = list(pattern.finditer("\\n".join(text.splitlines()[:60])))
    if not found:
        return ["no line 'LAW: counts=... prompts=...' in its first 60 lines"]
    law = found[-1]
    counts = [int(x) for x in law[1].split(",") if x]
    compare = bool(law[3])
    out = []
    missing = [n for n in (COMPARE if compare else COUNTS) if n not in counts]
    if missing:
        out.append(f"chat counts missing: {missing}")
    bad = sorted({n for n in counts if n > 16 and not (compare and n == 24)})
    if bad:
        out.append(f"chat counts not allowed: {bad}")
    if any(b <= a for a, b in zip(counts, counts[1:])):
        out.append(f"chat counts out of order: {law[1]}")
    if law[2] != PROMPTS:
        out.append(f"prompts are {law[2]}, the law wants {PROMPTS}")
    return out
'''

LAW_WHY = ("Ruling 6 (00:40) overrides ruling 2: the last LAW line within the first 60 lines counts, so every match "
           "has to be found, not only the first. Ruling 5 makes compare a whole word, so the pattern needs a look "
           "ahead: ' compare' followed by white space or the end, else 'compared' turns a normal session into a "
           "comparison. Ruling 3 forbids counts above 16 and ruling 5, newer, lets 24 back in only for a "
           "comparison; 32 stays refused everywhere. Ruling 7 wants strictly rising counts, checked on the list "
           "with empty items dropped, reported with the text as written. Ruling 8: the old exemption took the first "
           "row whose tail is a plain suffix, so 's4_16' exempted 'ab_s4_16' and an appended row could not correct "
           "or withdraw an older one; it also broke on a reason that holds a TAB. The new one splits at the first "
           "TAB, matches whole path ends, and keeps the last matching row, empty reason included. The regex lives "
           "inside problems() because module constants of the answer are not taken.")

LAW_WRONG = '''def problems(text: str) -> list:
    """What this session script lacks under the law."""
    found = LINE.search("\\n".join(text.splitlines()[:60]))
    if not found:
        return ["no line 'LAW: counts=... prompts=...' in its first 60 lines"]
    counts = [int(x) for x in found[1].split(",") if x]
    compare = bool(found[3])
    out = []
    missing = [n for n in (COMPARE if compare else COUNTS) if n not in counts]
    if missing:
        out.append(f"chat counts missing: {missing}")
    bad = sorted({n for n in counts if n > 16 and not (compare and n == 24)})
    if bad:
        out.append(f"chat counts not allowed: {bad}")
    if counts != sorted(set(counts)):
        out.append(f"chat counts out of order: {found[1]}")
    if found[2] != PROMPTS:
        out.append(f"prompts are {found[2]}, the law wants {PROMPTS}")
    return out
'''

LAW_WHY_WRONG = ("The LAW line is found as before (first 60 lines, the first match, which ruling 2 asks for), then "
                 "the newer count rules are added: 12 and 16 required, 24 only in a comparison, nothing above 16, "
                 "rising order. exemption() already matches folder tails and needs no change.")

LAW_HIDDEN = '''import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import law_check as lc

MISS = "no line 'LAW: counts=... prompts=...' in its first 60 lines"
OK = "LAW: counts=1,2,4,8,12,16 prompts=work_v1"


def script(*law, pad=0):
    return "\\n".join(["#!/bin/bash"] + ["# filler"] * pad + list(law) + ["run_counts"]) + "\\n"


def test_plain_law_is_met():
    assert lc.problems(script("# " + OK)) == []


def test_old_list_misses_12_and_16():
    assert lc.problems(script("LAW: counts=1,2,4,8 prompts=work_v1")) == ["chat counts missing: [12, 16]"]


def test_line_61_is_not_read():
    assert lc.problems(script(OK, pad=59)) == [MISS]
    assert lc.problems(script(OK, pad=58)) == []


def test_last_law_line_counts():
    assert lc.problems(script(OK, "LAW: counts=1,2,4,8 prompts=catalog")) == [
        "chat counts missing: [12, 16]", "prompts are catalog, the law wants work_v1"]
    assert lc.problems(script("LAW: counts=1,2,4,8 prompts=catalog", OK)) == []


def test_last_line_inside_the_60_only():
    lines = ["#!/bin/bash", OK] + ["# x"] * 60 + ["LAW: counts=1 prompts=other"]
    assert lc.problems("\\n".join(lines)) == []


def test_compare_needs_24():
    assert lc.problems(script(OK + " compare")) == ["chat counts missing: [24]"]
    assert lc.problems(script("LAW: counts=1,2,4,8,12,16,24 prompts=work_v1 compare")) == []


def test_24_only_in_compare_and_nothing_above_16():
    assert lc.problems(script("LAW: counts=1,2,4,8,12,16,24 prompts=work_v1")) == ["chat counts not allowed: [24]"]
    assert lc.problems(script("LAW: counts=1,2,4,8,12,16,24,32 prompts=work_v1 compare")) == [
        "chat counts not allowed: [32]"]
    assert lc.problems(script("LAW: counts=1,2,3,4,6,8,12,16,20 prompts=work_v1")) == ["chat counts not allowed: [20]"]


def test_compared_is_not_compare():
    text = script("LAW: counts=1,2,4,8,12,16,24 prompts=work_v1 compared with last week")
    assert lc.problems(text) == ["chat counts not allowed: [24]"]


def test_every_problem_in_order():
    assert lc.problems(script("LAW: counts=1,2,8,4,32,32 prompts=catalog")) == [
        "chat counts missing: [12, 16]", "chat counts not allowed: [32]", "chat counts out of order: 1,2,8,4,32,32",
        "prompts are catalog, the law wants work_v1"]
    assert lc.problems(script("LAW: counts=1,2,,4,8,12,16 prompts=work_v1")) == []
    assert lc.problems("no line at all") == [MISS]


def test_exemption(tmp_path):
    table = tmp_path / "law_exempt.tsv"
    table.write_text("s4_16\\tfault hunt\\tlane 3\\nab_s4_16\\t \\nfw8\\tbuild with 8 places\\nfw8\\t\\n"
                     "runs/d8\\tfirst\\nruns/d8\\tsecond\\n", encoding="utf-8")
    assert lc.exemption("/w/runs/s4_16/", table) == "fault hunt\\tlane 3"
    assert lc.exemption("s4_16", table) == "fault hunt\\tlane 3"
    assert lc.exemption("/w/runs/ab_s4_16", table) == ""
    assert lc.exemption("/w/fw8", table) == ""
    assert lc.exemption("/w/runs/d8", table) == "second"
    assert lc.exemption("/w/xruns/d8", table) == ""
    assert lc.exemption("/w/x", tmp_path / "none.tsv") == ""
'''


def law_short() -> str:
    text = wj.src(LAW)
    head = text[text.index("COUNTS = "):text.index("\n\n\ndef ")].splitlines()
    consts = "\n".join(line for line in head if not line.startswith("EXEMPT"))
    return consts + "\n\n\n" + wj.py_defs(text, ("exemption", "problems"))


def law_extra() -> list:
    old = wj.Piece(f"{box_path(LAW_TEST)} (the old checks, written before rulings 5 to 8):", wj.src(LAW_TEST),
                   "python")
    return ([old] + chunk_pieces(GATE, "the curve gate the sessions run", ("main",))[:2]
            + chunk_pieces(STATS, "how a count is measured"))


LAW_SPEC = Spec(
    id="spec_law_counts", module=LAW, support=(), rulings=LAW_RULINGS, task=LAW_TASK, short=law_short,
    extra=law_extra, extra_sources=(LAW_TEST, GATE, STATS), why=LAW_WHY, ref_code=LAW_REF, why_wrong=LAW_WHY_WRONG,
    wrong_code=LAW_WRONG, hidden=LAW_HIDDEN)


# ---------------------------------------------------------------- spec 2: rule R1 of the chat count curve gate

R1_RULINGS = """rule_r1 gets `rows` sorted by count, one row a count; `limit` is holes.R1.agg_drop_max.
1. Plan 5.2 (12-01): the aggregate tok/s at a count must not drop more than `limit` below the count before it.
2. 12-10: compare with the reference instead: the highest aggregate of all smaller counts, not just the one
   before (a slide of 4% a count must not slip through). On a tie the smaller count is the reference.
3. 12-14: a row whose aggregate is None is not judged and is no reference.
4. 12-16: a drop into count 2 is never flagged (1 to 2 chats is noise); count 2 can still be a reference.
5. 12-19: a row with fallback > 0 (CountRow.fallback) is judged like any other but is never a reference (part of its speed came
   off path).
6. 12-22: a drop into count 2 is flagged after all when it is more than twice `limit`.
A row is flagged when its aggregate is strictly below reference * (1 - allowed drop), with
_flag(row, "R1", mix, text) and the text exactly
  f"aggregate {agg:.1f} tok/s at {count} chats is {drop:.1%} below {ref_count} chats ({ref_agg:.1f})"
where drop = 1 - agg / ref_agg."""

R1_TASK = ("Rewrite rule_r1 of banz_curve_rules.py to follow every ruling above. Its signature, its return value "
           "(the findings, in row order) and the other rules stay as they are.")

R1_REF = '''def rule_r1(rows: list[CountRow], limit: float, mix: str) -> list[Finding]:
    """Aggregate drop against the best smaller count that is a reference (rulings 12-10 to 12-22)."""
    found, best = [], None
    for cur in rows:
        if cur.aggregate_tps is None:
            continue
        allowed = 2.0 * limit if cur.count == 2 else limit
        if best is not None and cur.aggregate_tps < best.aggregate_tps * (1.0 - allowed):
            drop = 1.0 - cur.aggregate_tps / best.aggregate_tps
            found.append(_flag(cur, "R1", mix, f"aggregate {cur.aggregate_tps:.1f} tok/s at {cur.count} chats is "
                               f"{drop:.1%} below {best.count} chats ({best.aggregate_tps:.1f})"))
        if cur.fallback == 0 and (best is None or cur.aggregate_tps > best.aggregate_tps):
            best = cur
    return found
'''

R1_WHY = ("The reference is the running best of the smaller counts (12-10), so one pass in count order keeps it. "
          "A None row is skipped entirely (12-14). Ruling 4 (12-16) is overridden by ruling 6 (12-22): count 2 is "
          "judged, only with twice the limit, so the allowed drop depends on the row's count, not its position. "
          "Ruling 5 splits judging from being a reference: a fallback row is compared like any other but never "
          "becomes the best, even when it is the fastest so far. The best only moves on a strictly higher aggregate, "
          "which keeps the smaller count on a tie. The text names the reference count and its aggregate.")

R1_WRONG = '''def rule_r1(rows: list[CountRow], limit: float, mix: str) -> list[Finding]:
    """Aggregate drop against the best smaller count."""
    found, best = [], None
    for cur in rows:
        if cur.aggregate_tps is None:
            continue
        if best is not None and cur.count != 2 and cur.aggregate_tps < best.aggregate_tps * (1.0 - limit):
            drop = 1.0 - cur.aggregate_tps / best.aggregate_tps
            found.append(_flag(cur, "R1", mix, f"aggregate {cur.aggregate_tps:.1f} tok/s at {cur.count} chats is "
                               f"{drop:.1%} below {best.count} chats ({best.aggregate_tps:.1f})"))
        if best is None or cur.aggregate_tps > best.aggregate_tps:
            best = cur
    return found
'''

R1_WHY_WRONG = ("Compare each count with the best smaller count, skip None rows, and leave count 2 out of the "
                "judging since 1 to 2 chats is noise; every judged row can serve as the reference.")

R1_HIDDEN = '''import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import banz_curve_rules as cr
from banz_curve_model import CountRow

TEXT = re.compile(r"aggregate (\\S+) tok/s at (\\d+) chats is (\\S+)% below (\\d+) chats \\((\\S+)\\)")


def rows(*spec):
    return [CountRow(count=c, mix="m", aggregate_tps=a, fallback=(rest[0] if rest else 0)) for c, a, *rest in spec]


def flags(rs, limit=0.05):
    got = []
    for f in cr.rule_r1(rs, limit, "m"):
        m = TEXT.fullmatch(f.text)
        assert m, f.text
        assert f.rule == "R1" and f.mix == "m" and f.count == int(m[2])
        got.append((int(m[2]), int(m[4])))
    return got


def test_slow_slide_is_caught_against_the_best():
    rs = rows((1, 100.0), (4, 97.0), (8, 94.0), (12, 91.5), (16, 89.0))
    assert flags(rs) == [(8, 1), (12, 1), (16, 1)]
    assert [r.holes for r in rs] == [[], [], ["R1"], ["R1"], ["R1"]]


def test_text_names_the_reference():
    found = cr.rule_r1(rows((1, 100.0), (4, 97.0), (8, 94.0)), 0.05, "m")
    assert [f.text for f in found] == ["aggregate 94.0 tok/s at 8 chats is 6.0% below 1 chats (100.0)"]


def test_reference_moves_up():
    assert flags(rows((1, 50.0), (2, 90.0), (4, 100.0), (8, 94.0), (12, 96.0))) == [(8, 4)]


def test_none_rows_are_skipped():
    rs = rows((1, 100.0), (2, None), (4, 96.0), (8, None), (12, 94.0))
    assert flags(rs) == [(12, 1)]
    assert rs[1].holes == [] and rs[3].holes == []


def test_count_two_gets_twice_the_limit():
    assert flags(rows((1, 100.0), (2, 92.0), (4, 99.0))) == []
    assert flags(rows((1, 100.0), (2, 89.0), (4, 99.0))) == [(2, 1)]
    assert flags(rows((1, 10.0), (2, 100.0), (4, 94.0))) == [(4, 2)]
    assert flags(rows((2, 100.0), (4, 91.0)), 0.05) == [(4, 2)]


def test_fallback_rows_are_judged_but_no_reference():
    assert flags(rows((1, 100.0), (2, 200.0, 3), (4, 150.0), (8, 90.0))) == [(8, 4)]
    assert flags(rows((1, 100.0), (4, 80.0, 2))) == [(4, 1)]
    assert flags(rows((1, 100.0, 1), (4, 50.0), (8, 40.0))) == [(8, 4)]


def test_tie_keeps_the_smaller_count():
    assert flags(rows((1, 100.0), (2, 100.0), (4, 90.0))) == [(4, 1)]
'''


def r1_short() -> str:
    return wj.py_defs(wj.src(RULES), ("_flag", "rule_r1")) + "\n\n# banz_curve_model.py\n" + wj.py_defs(
        wj.src(MODEL), ("Finding",))


def r1_extra() -> list:
    return ([wj.Piece(f"{box_path(MODEL)}:", wj.src(MODEL), "python")]
            + chunk_pieces(STATS, "where the aggregate comes from"))


R1_SPEC = Spec(
    id="spec_curve_r1", module=RULES, support=(MODEL,), rulings=R1_RULINGS, task=R1_TASK, short=r1_short,
    extra=r1_extra, extra_sources=(STATS,), why=R1_WHY, ref_code=R1_REF, why_wrong=R1_WHY_WRONG,
    wrong_code=R1_WRONG, hidden=R1_HIDDEN)


# ---------------------------------------------------------------- hidden databases

BASE = datetime.datetime(2026, 12, 23, 12, 0, 0)
ZONES = (0, 0, -300, 60, -480, 330, 120)  # minutes east of UTC; the first is written Z, the others +HH:MM


def stamp(utc_s: int, zone: int, z: bool = False) -> str:
    """The instant BASE + utc_s seconds, written in local time of the zone with its offset."""
    local = BASE + datetime.timedelta(seconds=utc_s + zone * 60)
    if z and zone == 0:
        return local.strftime("%Y-%m-%dT%H:%M:%SZ")
    sign, mins = ("+" if zone >= 0 else "-"), abs(zone)
    return local.strftime("%Y-%m-%dT%H:%M:%S") + f"{sign}{mins // 60:02d}:{mins % 60:02d}"


def rstamp(rng: random.Random, utc_s: int) -> str:
    i = rng.randrange(len(ZONES))
    return stamp(utc_s, ZONES[i], i == 0)


def lit(value) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return repr(value)


def inserts(table: str, rows: list) -> str:
    return "".join(f"INSERT INTO {table} VALUES ({', '.join(map(lit, r))});\n" for r in rows)


class Clock:
    """Unique instants (seconds after BASE) so no two stamps of one database are the same moment."""

    def __init__(self, rng: random.Random) -> None:
        self.rng, self.used = rng, set()

    def at(self, lo: int, hi: int) -> int:
        while True:
            t = self.rng.randrange(lo, hi)
            if t not in self.used:
                self.used.add(t)
                return t


# ---------------------------------------------------------------- sql 1: the law table of the four builds

LAW_SCHEMA = """CREATE TABLE builds(build_id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE sessions(session_id INTEGER PRIMARY KEY, build_id INTEGER NOT NULL, prompts TEXT NOT NULL,
                      started_at TEXT NOT NULL, closed_at TEXT);
CREATE TABLE rounds(session_id INTEGER NOT NULL, chats INTEGER NOT NULL, round_no INTEGER NOT NULL, agg_tps REAL,
                    logged_at TEXT NOT NULL);
"""

LAW_BRIEF = LAW_SCHEMA + """
Every bench session of a build writes one row per round of one chat count into rounds. Stamps are ISO 8601 with a
zone, written by machines in different zones: '2026-12-24T01:00:00-05:00', '2026-12-24T06:00:00Z' and
'2026-12-24T06:00:00+00:00' are the same moment. Wanted: the law table, one row for every build in builds and every
law count 1, 2, 4, 8, 12, 16 (24 and other counts are not part of it), columns (name, chats, tok_s), ordered by name,
then chats.
- The session of a build: among its sessions with prompts exactly 'work_v1' and closed_at not NULL (a session without
  closed_at is still running), the one that started last in real time; on the same moment the higher session_id.
- Its rounds: rows logged after closed_at (real time) are late and do not count; logged exactly at closed_at counts.
- A round (session, chats, round_no) logged more than once: the row logged last holds, even when its agg_tps is
  NULL. A round whose holding row has agg_tps NULL failed and is left out.
- tok_s: the median of the agg_tps of the rounds left (the mean of the middle two for an even number), ROUND(x, 2).
  A count with no round left, or a build with no session, still gets its row, tok_s NULL (shown as missing)."""

LAW_SQL_TASK = ("The comparison of the four inference builds reads this SQLite report. Write the query that makes the "
                "law table described above.")

LAW_SQL_REF = """WITH law(chats) AS (VALUES (1), (2), (4), (8), (12), (16)),
pick AS (
  SELECT build_id, session_id, closed_at FROM (
    SELECT s.*, ROW_NUMBER() OVER (PARTITION BY build_id
                                   ORDER BY julianday(started_at) DESC, session_id DESC) AS rn
    FROM sessions s WHERE prompts = 'work_v1' AND closed_at IS NOT NULL)
  WHERE rn = 1),
held AS (
  SELECT p.build_id, r.chats, r.agg_tps,
         ROW_NUMBER() OVER (PARTITION BY r.session_id, r.chats, r.round_no
                            ORDER BY julianday(r.logged_at) DESC) AS rn
  FROM rounds r JOIN pick p ON p.session_id = r.session_id
  WHERE julianday(r.logged_at) <= julianday(p.closed_at)),
ranked AS (
  SELECT build_id, chats, agg_tps,
         ROW_NUMBER() OVER (PARTITION BY build_id, chats ORDER BY agg_tps) AS k,
         COUNT(*) OVER (PARTITION BY build_id, chats) AS n
  FROM held WHERE rn = 1 AND agg_tps IS NOT NULL),
med AS (
  SELECT build_id, chats, ROUND(AVG(agg_tps), 2) AS tok_s FROM ranked
  WHERE k IN ((n + 1) / 2, (n + 2) / 2) GROUP BY build_id, chats)
SELECT b.name, l.chats, m.tok_s
FROM builds b CROSS JOIN law l
LEFT JOIN med m ON m.build_id = b.build_id AND m.chats = l.chats
ORDER BY b.name, l.chats
"""

LAW_SQL_WHY = ("Three traps sit in the stamps and rows. The stamps carry zones, so every time comparison and every "
               "'last' goes through julianday(), which reads the offset; comparing the texts orders "
               "'2026-12-24T03:00:00Z' after '2026-12-24T01:00:00-05:00' although it is three hours earlier. The "
               "session pick is a ROW_NUMBER over real start time with session_id as the tie break, among closed "
               "work_v1 sessions only. Late rows are cut before the duplicate pick, so a correction logged after "
               "close cannot replace the on-time row; then the last logged row of a round holds, and only after "
               "that are NULL rounds dropped (filtering NULL first would bring back an older value of a round that "
               "failed). SQLite has no median: rank the values per build and count, keep the middle one or two "
               "(k in (n+1)/2 and (n+2)/2 with integer division) and average them. Finally a CROSS JOIN of builds "
               "with the six law counts and a LEFT JOIN keep every missing count as a NULL row.")

LAW_SQL_WRONG = """WITH law(chats) AS (VALUES (1), (2), (4), (8), (12), (16)),
pick AS (
  SELECT build_id, session_id, closed_at FROM (
    SELECT s.*, ROW_NUMBER() OVER (PARTITION BY build_id ORDER BY started_at DESC, session_id DESC) AS rn
    FROM sessions s WHERE prompts = 'work_v1' AND closed_at IS NOT NULL)
  WHERE rn = 1),
held AS (
  SELECT p.build_id, r.chats, r.agg_tps,
         ROW_NUMBER() OVER (PARTITION BY r.session_id, r.chats, r.round_no ORDER BY r.logged_at DESC) AS rn
  FROM rounds r JOIN pick p ON p.session_id = r.session_id
  WHERE r.logged_at <= p.closed_at),
ranked AS (
  SELECT build_id, chats, agg_tps,
         ROW_NUMBER() OVER (PARTITION BY build_id, chats ORDER BY agg_tps) AS k,
         COUNT(*) OVER (PARTITION BY build_id, chats) AS n
  FROM held WHERE rn = 1 AND agg_tps IS NOT NULL),
med AS (
  SELECT build_id, chats, ROUND(AVG(agg_tps), 2) AS tok_s FROM ranked
  WHERE k IN ((n + 1) / 2, (n + 2) / 2) GROUP BY build_id, chats)
SELECT b.name, l.chats, m.tok_s
FROM builds b CROSS JOIN law l
LEFT JOIN med m ON m.build_id = b.build_id AND m.chats = l.chats
ORDER BY b.name, l.chats
"""

LAW_SQL_WHY_WRONG = ("Pick the latest closed work_v1 session per build, drop late rows, keep the last logged row of "
                     "each round, then take the median by ranking. ISO 8601 stamps sort as text, so they are "
                     "compared directly.")


def law_db_hand() -> str:
    builds = [(1, "gaudirun"), (2, "ours_live"), (3, "onecat"), (4, "spare")]
    sessions = [
        (10, 1, "work_v1", "2026-12-24T01:00:00-05:00", "2026-12-24T08:00:00Z"),
        (11, 1, "work_v1", "2026-12-24T03:00:00Z", "2026-12-24T04:00:00Z"),
        (12, 1, "work_v1", "2026-12-24T09:00:00Z", None),
        (13, 1, "work_v1b", "2026-12-24T10:00:00Z", "2026-12-24T11:00:00Z"),
        (20, 2, "work_v1", "2026-12-23T22:00:00-08:00", "2026-12-24T07:30:00+00:00"),
        (21, 2, "catalog", "2026-12-24T09:00:00Z", "2026-12-24T10:00:00Z"),
        (30, 3, "work_v1", "2026-12-24T05:00:00Z", "2026-12-24T06:00:00Z"),
        (31, 3, "work_v1", "2026-12-24T00:00:00-05:00", "2026-12-24T11:00:00+05:00"),
    ]
    rounds = [
        (10, 1, 1, 50.0, "2026-12-24T06:05:00Z"), (10, 1, 2, 52.0, "2026-12-24T06:06:00Z"),
        (10, 1, 3, 51.0, "2026-12-24T06:07:00Z"),
        (10, 2, 1, 90.0, "2026-12-24T07:00:00Z"), (10, 2, 1, 95.0, "2026-12-24T03:30:00-05:00"),
        (10, 2, 2, 92.0, "2026-12-24T07:01:00Z"), (10, 2, 3, 80.0, "2026-12-24T09:00:00+01:00"),
        (10, 4, 1, 150.0, "2026-12-24T06:10:00Z"), (10, 4, 1, None, "2026-12-24T06:20:00Z"),
        (10, 4, 2, 160.0, "2026-12-24T06:11:00Z"), (10, 4, 3, 170.0, "2026-12-24T06:12:00Z"),
        (10, 8, 1, None, "2026-12-24T06:30:00Z"),
        (10, 12, 1, 300.0, "2026-12-24T03:00:00-05:00"),
        (10, 24, 1, 400.0, "2026-12-24T06:40:00Z"),
        (11, 1, 1, 10.0, "2026-12-24T03:10:00Z"), (11, 16, 1, 11.0, "2026-12-24T03:20:00Z"),
        (20, 1, 1, 33.333, "2026-12-24T06:50:00Z"), (20, 1, 1, 31.0, "2026-12-24T07:10:00+01:00"),
        (20, 1, 2, 30.004, "2026-12-24T06:51:00Z"),
        (20, 2, 1, 61.115, "2026-12-24T06:52:00Z"), (20, 2, 2, 60.0, "2026-12-24T06:53:00Z"),
        (20, 2, 3, 62.0, "2026-12-24T06:54:00Z"),
        (20, 16, 1, 401.0, "2026-12-24T07:00:00Z"), (20, 16, 2, 399.0, "2026-12-24T07:20:00Z"),
        (20, 16, 3, 500.0, "2026-12-24T07:40:00Z"),
        (30, 1, 1, 70.0, "2026-12-24T05:10:00Z"),
        (31, 1, 1, 72.0, "2026-12-24T05:10:00Z"), (31, 4, 1, 210.0, "2026-12-24T05:20:00Z"),
        (31, 4, 2, None, "2026-12-24T05:30:00Z"),
    ]
    return LAW_SCHEMA + inserts("builds", builds) + inserts("sessions", sessions) + inserts("rounds", rounds)


def law_db_random(seed: int) -> str:
    rng = random.Random(seed)
    clock = Clock(rng)
    names = ["ours_live", "ours_1222", "gaudirun", "onecat", "spare"]
    rng.shuffle(names)
    builds = [(i + 1, n) for i, n in enumerate(names)]
    sessions, rounds, sid = [], [], 100
    for build_id, name in builds:
        for _ in range(0 if name == "spare" else rng.randint(1, 4)):
            sid += 1
            start = clock.at(0, 20 * 3600)
            close = clock.at(start + 1800, start + 3 * 3600)
            prompts = rng.choice(["work_v1"] * 5 + ["work_v1b", "catalog"])
            sessions.append((sid, build_id, prompts, rstamp(rng, start), None if rng.random() < 0.15
                             else rstamp(rng, close)))
            for chats in (1, 2, 4, 8, 12, 16, 24, 3):
                if rng.random() < 0.15:
                    continue
                for round_no in range(1, rng.randint(1, 4) + 1):
                    for _ in range(1 if rng.random() < 0.7 else rng.randint(2, 3)):
                        value = None if rng.random() < 0.12 else round(rng.uniform(5, 600), rng.choice([1, 2, 3]))
                        logged = clock.at(start + 60, close + 1200)
                        rounds.append((sid, chats, round_no, value, rstamp(rng, logged)))
    rng.shuffle(rounds)
    return LAW_SCHEMA + inserts("builds", builds) + inserts("sessions", sessions) + inserts("rounds", rounds)


@functools.lru_cache(maxsize=None)
def law_dbs() -> tuple:
    return (law_db_hand(),) + tuple(law_db_random(s) for s in (11, 12, 13))


def law_sql_extra() -> list:
    return ([wj.Piece(f"{box_path(LAW)} (the law the table serves):", wj.src(LAW), "python")]
            + chunk_pieces(STATS, "how one round's aggregate is measured") + chunk_pieces(MODEL, "the count row"))


LAW_SQL = Sql(
    id="sql_law_table", brief=LAW_BRIEF, task=LAW_SQL_TASK, extra=law_sql_extra, extra_sources=(LAW, STATS, MODEL),
    why=LAW_SQL_WHY, ref_query=LAW_SQL_REF, why_wrong=LAW_SQL_WHY_WRONG, wrong_query=LAW_SQL_WRONG,
    databases=lambda: list(law_dbs()))


# ---------------------------------------------------------------- sql 2: the switches the releases put in force

LEVER_SCHEMA = """CREATE TABLE releases(name TEXT PRIMARY KEY, model TEXT NOT NULL, state TEXT NOT NULL,
                      listed_at TEXT NOT NULL, frozen_at TEXT);
CREATE TABLE switches(release TEXT NOT NULL, key TEXT NOT NULL, value TEXT, set_at TEXT NOT NULL);
CREATE TABLE register(key TEXT NOT NULL, model TEXT NOT NULL);
"""

LEVER_BRIEF = LEVER_SCHEMA + """
The lever register, kept in SQLite: releases (state 'live', 'candidate' or 'previous'), the BANZ_ switch values each
release snapshots (switches), and the switches the engine reads per model (register). Stamps are ISO 8601 with a zone
from machines in different zones ('2026-12-21T05:00:00-05:00' is '2026-12-21T10:00:00Z'); compare them as moments.
Wanted: one row per distinct (key, model) of register (it may list a pair twice), columns (key, model, state, value,
release), ordered by key, then model.
- What a release sets: its switches rows, except late ones (set_at after the release's frozen_at; frozen_at NULL is
  a release still open, all its rows count). Several rows for one key: the one set last holds. When that row's value
  is NULL the release unsets the key: it does not set it, even if an older row gave a value.
- Only live and candidate releases set anything; a previous release is only the way back.
- Among the releases of the pair's model that set the key: live releases first, then candidates, each group by
  listed_at (earliest first), then by name. The first one wins: state is its state, value its value, release its
  name. When none sets the key: state 'not judged', value NULL, release NULL."""

LEVER_SQL_TASK = ("lever_register.py seed decides which release puts each switch in force (ordered_releases, then "
                  "apply_release: the first release that sets a switch wins). Write the query that gives the same "
                  "decision over the SQLite register described above, with its rules for rows.")

LEVER_SQL_REF = """WITH held AS (
  SELECT s.release, s.key, s.value,
         ROW_NUMBER() OVER (PARTITION BY s.release, s.key ORDER BY julianday(s.set_at) DESC) AS rn
  FROM switches s JOIN releases r ON r.name = s.release
  WHERE r.frozen_at IS NULL OR julianday(s.set_at) <= julianday(r.frozen_at)),
sets AS (
  SELECT r.model, h.key, h.value, r.name, r.state,
         ROW_NUMBER() OVER (PARTITION BY r.model, h.key
                            ORDER BY CASE r.state WHEN 'live' THEN 0 ELSE 1 END, julianday(r.listed_at), r.name) AS pos
  FROM held h JOIN releases r ON r.name = h.release
  WHERE h.rn = 1 AND h.value IS NOT NULL AND r.state IN ('live', 'candidate')),
pairs AS (SELECT DISTINCT key, model FROM register)
SELECT p.key, p.model, COALESCE(s.state, 'not judged') AS state, s.value, s.name AS release
FROM pairs p LEFT JOIN sets s ON s.model = p.model AND s.key = p.key AND s.pos = 1
ORDER BY p.key, p.model
"""

LEVER_SQL_WHY = ("The order of the steps carries the answer. First cut late rows (set_at after frozen_at, moments "
                 "through julianday because of the zones; a NULL frozen_at keeps all rows). Then the last row per "
                 "release and key holds, and only then is a NULL value read as 'unsets': dropping NULL rows before "
                 "the pick would revive an older value the release took back, and the next release would wrongly "
                 "lose. Then rank the releases that still set the key per model: live before candidate, then real "
                 "listed time, then name, previous releases left out, as ordered_releases does. register may repeat "
                 "a pair, so take DISTINCT pairs, and LEFT JOIN the first setter so unset switches come out as "
                 "'not judged' with NULLs.")

LEVER_SQL_WRONG = """WITH held AS (
  SELECT s.release, s.key, s.value,
         ROW_NUMBER() OVER (PARTITION BY s.release, s.key ORDER BY julianday(s.set_at) DESC) AS rn
  FROM switches s JOIN releases r ON r.name = s.release
  WHERE s.value IS NOT NULL AND (r.frozen_at IS NULL OR julianday(s.set_at) <= julianday(r.frozen_at))),
sets AS (
  SELECT r.model, h.key, h.value, r.name, r.state,
         ROW_NUMBER() OVER (PARTITION BY r.model, h.key
                            ORDER BY CASE r.state WHEN 'live' THEN 0 ELSE 1 END, julianday(r.listed_at), r.name) AS pos
  FROM held h JOIN releases r ON r.name = h.release
  WHERE h.rn = 1 AND r.state IN ('live', 'candidate')),
pairs AS (SELECT DISTINCT key, model FROM register)
SELECT p.key, p.model, COALESCE(s.state, 'not judged') AS state, s.value, s.name AS release
FROM pairs p LEFT JOIN sets s ON s.model = p.model AND s.key = p.key AND s.pos = 1
ORDER BY p.key, p.model
"""

LEVER_SQL_WHY_WRONG = ("A NULL value sets nothing, so drop those rows at once; then keep the last on-time row per "
                       "release and key, rank the setters live first, then by real listed time and name, and join "
                       "the first one to the distinct register pairs.")


def lever_db_hand() -> str:
    releases = [
        ("g_live", "glm53", "live", "2026-12-20T10:00:00Z", "2026-12-20T12:00:00Z"),
        ("g_c1", "glm53", "candidate", "2026-12-21T09:00:00+01:00", None),
        ("g_c2", "glm53", "candidate", "2026-12-21T05:00:00-05:00", "2026-12-22T00:00:00Z"),
        ("g_prev", "glm53", "previous", "2026-12-19T10:00:00Z", None),
        ("d_c1", "dsv41", "candidate", "2026-12-21T12:00:00+02:00", None),
        ("d_c2", "dsv41", "candidate", "2026-12-21T10:00:00Z", None),
    ]
    switches = [
        ("g_live", "BANZ_A", "1", "2026-12-20T11:00:00Z"), ("g_live", "BANZ_A", "2", "2026-12-20T13:30:00+01:00"),
        ("g_live", "BANZ_B", None, "2026-12-20T11:00:00Z"),
        ("g_c1", "BANZ_B", "4", "2026-12-21T08:30:00Z"), ("g_c1", "BANZ_B", None, "2026-12-21T09:00:00Z"),
        ("g_c2", "BANZ_B", "8", "2026-12-21T11:00:00Z"),
        ("g_c1", "BANZ_C", "1", "2026-12-21T08:10:00Z"), ("g_c2", "BANZ_C", "0", "2026-12-21T10:10:00Z"),
        ("g_prev", "BANZ_D", "1", "2026-12-19T10:30:00Z"),
        ("d_c1", "BANZ_A", "3", "2026-12-21T10:30:00Z"), ("d_c2", "BANZ_A", "5", "2026-12-21T10:20:00Z"),
        ("g_c2", "BANZ_E", "2", "2026-12-22T01:00:00+02:00"),
        ("g_c1", "BANZ_G", "1", "2026-12-21T09:30:00Z"), ("g_c1", "BANZ_G", None, "2026-12-21T09:40:00Z"),
        ("g_c1", "BANZ_G", "6", "2026-12-21T09:50:00-05:00"),
    ]
    register = [("BANZ_A", "glm53"), ("BANZ_A", "glm53"), ("BANZ_A", "dsv41"), ("BANZ_B", "glm53"),
                ("BANZ_C", "glm53"), ("BANZ_D", "glm53"), ("BANZ_E", "glm53"), ("BANZ_F", "dsv41"),
                ("BANZ_B", "dsv41"), ("BANZ_G", "glm53")]
    return (LEVER_SCHEMA + inserts("releases", releases) + inserts("switches", switches)
            + inserts("register", register))


def lever_db_random(seed: int) -> str:
    rng = random.Random(seed)
    clock = Clock(rng)
    keys = [f"BANZ_{k}" for k in ("ATTN_SPLIT", "MOE_FAST", "KV_PAGE", "DRAFTS", "GRAPH_ROWS", "HOT_EXPERTS",
                                  "SAMPLER_DEV", "AR_RING")]
    releases, switches = [], []
    for model in ("glm53", "dsv41"):
        states = ["previous"] + (["live"] if rng.random() < 0.8 else []) + ["candidate"] * rng.randint(2, 4)
        for i, state in enumerate(states):
            name = f"{model}_{state[:4]}_{i}"
            listed = clock.at(0, 30 * 3600)
            frozen = None if rng.random() < 0.3 else clock.at(listed + 600, listed + 4 * 3600)
            releases.append((name, model, state, rstamp(rng, listed), None if frozen is None else rstamp(rng, frozen)))
            for key in rng.sample(keys, rng.randint(2, 6)):
                for _ in range(rng.randint(1, 3)):
                    value = None if rng.random() < 0.2 else rng.choice(["0", "1", "2", "4", "8"])
                    switches.append((name, key, value, rstamp(rng, clock.at(listed, listed + 5 * 3600))))
    register = [(rng.choice(keys), rng.choice(("glm53", "dsv41"))) for _ in range(18)]
    rng.shuffle(switches)
    return (LEVER_SCHEMA + inserts("releases", releases) + inserts("switches", switches)
            + inserts("register", register))


@functools.lru_cache(maxsize=None)
def lever_dbs() -> tuple:
    return (lever_db_hand(),) + tuple(lever_db_random(s) for s in (21, 22, 23))


def lever_sql_extra() -> list:
    text = wj.src(LEVER)
    first = ("blank_status", "apply_release", "ordered_releases", "seed_entry")
    second = ("parse_env_text", "cmd_release", "seed", "load_releases", "candidates")
    skip = first + second + ("main", "build_parser", "dump_register")
    return [wj.Piece(f"From {box_path(LEVER)} (how seed decides):", wj.py_defs(text, first), "python"),
            wj.Piece(f"From {box_path(LEVER)} (how a release is snapshotted and read):", wj.py_defs(text, second),
                     "python")] + chunk_pieces(LEVER, "more of the register tool, shown parts left out", skip)


LEVER_SQL = Sql(
    id="sql_lever_in_force", brief=LEVER_BRIEF, task=LEVER_SQL_TASK, extra=lever_sql_extra, extra_sources=(LEVER,),
    why=LEVER_SQL_WHY, ref_query=LEVER_SQL_REF, why_wrong=LEVER_SQL_WHY_WRONG, wrong_query=LEVER_SQL_WRONG,
    databases=lambda: list(lever_dbs()))

SPECS = [LAW_SPEC, R1_SPEC, LAW_SQL, LEVER_SQL]

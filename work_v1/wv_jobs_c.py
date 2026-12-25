"""Read jobs on our own material, two of each kind: review (a real diff with planted faults and one harmless oddity),
log (a real runner log, candidate causes, the one the evidence supports) and design (real sizes, times and limits;
one option alone fits by arithmetic). Each answer ends in a fixed RESULT block; the check reads only that block
(keys_check on its lines), so any wording of the reasoning passes and a wrong name or number fails.

  python3 -I wv_jobs_c.py take     copies this file's sources into sources/ (wv_sources) and adds them to TAKEN.tsv
"""
from __future__ import annotations

import dataclasses
import difflib
import hashlib
import pathlib
import re
import sys
from typing import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import wv_jobs as wj  # noqa: E402
import wv_judge as jd  # noqa: E402

R5 = "release5/"
SJ = R5 + "rel5_speedjudge.py"
ESH = R5 + "engram_shared_hold.py"
ER = "engine/tools/dsv41_serve/engram_resident.py"
HANG_LOG = "orch/runner_ds8u_r3bq6.log"
COLD_LOG = "orch/runner_ds8u_r3w.log"
PROOF = R5 + "runs/ds5b/engram_proof/proof.txt"
SCALE = R5 + "runs/ds5b/engram_proof/scale.txt"
POST = R5 + "runs/ds5b/post/post.txt"
RESULT_LINE = re.compile(r"^\W*result\W*$")


# ---- the check: only the lines after the answer's last RESULT line count


def result_block(text: str):
    """The lowercased lines after the last line that says RESULT (markdown marks dropped); None without one."""
    lines = text.lower().splitlines()
    marks = [i for i, line in enumerate(lines) if RESULT_LINE.match(line)]
    if not marks:
        return None
    return "\n".join(line.replace("*", "").replace("`", "") for line in lines[marks[-1] + 1:])


def block_check(must: tuple, never: tuple) -> Callable[[str], jd.Verdict]:
    keys = wj.keys_check(must, never)

    def check(text: str) -> jd.Verdict:
        block = result_block(text)
        if block is None:
            return jd.Verdict(False, "no RESULT line before the result block")
        return keys(block)
    return check


def field(key: str, value: str) -> str:
    """A block line `KEY: value` (value a regex, matched at the start of the value)."""
    return rf"(?m)^\s*[-+]?\s*{key}\s*:\s*\(?{value}"


def fault(*parts: str) -> str:
    """A FAULT line that names every part (regexes), in any order."""
    return r"(?m)^\s*[-+]?\s*(?:\d+[.)]\s*)?fault\b" + "".join(rf"(?=[^\n]*(?:{p}))" for p in parts)


# ---- the job spec


@dataclasses.dataclass(frozen=True)
class Read:
    id: str
    kind: str
    sources: tuple
    make: Callable[[str], list]  # length -> pieces, essential first
    ask: str
    reference: str
    wrong: str  # plausible, fails the check
    other: str  # a second correct answer in other words (test_wv_c)
    must: tuple
    never: tuple

    def check(self, text: str) -> jd.Verdict:
        return block_check(self.must, self.never)(text)

    def job(self) -> wj.Job:
        return wj.Job(self.id, self.kind, "keys", self.sources, self.make, self.ask, self.reference, self.wrong,
                      self.check)


def piece(title: str, text: str, essential: bool = False, lang: str = "") -> wj.Piece:
    return wj.Piece(title, text, lang, essential)


def numbered(rel: str, numbers, skip: tuple = ()) -> str:
    """Log lines by their line number in the file, as `N| text`; lines holding any `skip` text left out."""
    lines = wj.src(rel).splitlines()
    return "\n".join(f"{n}| {lines[n - 1]}" for n in numbers if not any(s in lines[n - 1] for s in skip))


def head(rel: str, upto: str) -> str:
    text = wj.src(rel)
    return text[:text.index(upto)]


def cut(text: str, start: str, end: str) -> str:
    """`text` without the stretch from `start` up to (not including) `end`, each found once."""
    i = text.index(start)
    j = text.index(end, i)
    return text[:i] + text[j:]


def mark(line: str) -> str:
    """A diff body line with a space after its mark (`+ x`, `- x`, `  x`): a `+@decorator` reads as a mail address
    to the scanner, `+ @decorator` does not."""
    return line if line.startswith(("---", "+++", "@@")) else line[:1] + " " + line[1:]


def hunks(before: str, after: str, name: str, context: int = 3) -> list[str]:
    """The unified diff of before and after: [file header, hunk, hunk, ...]."""
    lines = list(difflib.unified_diff(before.splitlines(), after.splitlines(), f"a/{name}", f"b/{name}",
                                      n=context, lineterm=""))
    out, cur = ["\n".join(lines[:2])], []
    for line in lines[2:]:
        if line.startswith("@@") and cur:
            out.append("\n".join(cur))
            cur = []
        cur.append(mark(line))
    return out + (["\n".join(cur)] if cur else [])


def new_file_parts(text: str, name: str, spans: tuple, new_file: bool = True) -> str:
    """Added parts of a file as diff hunks (+ lines with their real line numbers in the new file)."""
    lines = text.splitlines()
    out = [f"--- {'/dev/null' if new_file else 'a/' + name}\n+++ b/{name}"]
    for a, b in spans:
        old = "-0,0 " if new_file else ""
        out.append(f"@@ {old}+{a},{b - a + 1} @@\n" + "\n".join("+ " + lines[n - 1] for n in range(a, b + 1)))
    return "\n".join(out)


DIFF_NOTE = " (+ added, - removed, a space after the mark)"


REVIEW_ASK = ("Review this diff of ours. Name every real fault (wrong result, lost guard, leak, crash); style points "
              "and harmless oddities are not faults. End with a line RESULT, then one line per fault:\n"
              "FAULT: <function or name> | <line in the new file> | <the fault> | <the fix>")


# ---- review 1: the speed judge's curve mode (release5 e4ba36e), three faults planted


SJ_PLANT = (
    ("    return [Ruling(r[0], int(r[1]), r[2], r[3], r[4]) for r in rows]", "    return [Ruling(*r) for r in rows]"),
    ("    named = {r.chats: r for r in rulings if r.release == release}", "    named = {r.chats: r for r in rulings}"),
    ('    if new is None:\n        return f"{n} chats: no number of the release", True\n    if live is None:\n'
     '        return f"{n} chats: live none, new {new} (first baseline)", False\n',
     '    if live is None:\n        return f"{n} chats: live none, new {new} (first baseline)", False\n'
     '    if new is None:\n        return f"{n} chats: no number of the release", True\n'),
)


def sj_texts() -> tuple[str, str]:
    """(the file before the curve commit, the file after it with the planted faults)."""
    real = wj.src(SJ)
    before = cut(real, "\n\nCurve releases (", '\n"""\nfrom __future__')
    before = before.replace("import dataclasses\n", "").replace("import rel5_curve  # noqa: E402\n", "")
    before = cut(before, "CURVE_LIMIT = 0.03\n", "\n\ndef docs(")
    before = cut(before, "def curve_line(", "def main(")
    before = cut(before, '    if argv[:1] == ["curve"]', "    first, rerun = ")
    return before, wj.mutate(real, SJ_PLANT)


def sj_pieces(length: str) -> list:
    before, after = sj_texts()
    rel5 = wj.py_defs(wj.src(R5 + "rel5.py"), ("chat_tps",))
    counts = "COUNTS = (1, 2, 4, 8, 12, 16, 24)  # rel5_curve.py"
    if length == "0k5":
        diff = new_file_parts(after, "rel5_speedjudge.py", ((54, 61), (168, 194)), new_file=False)
        used = ("Ruling: a frozen dataclass (release: str, chats: int, reason: str, who: str, date: str). "
                "CURVE_LIMIT = 0.03. rel5.chat_tps(docs, chats): the median tok/s at that chat count over the rounds, "
                "None when none has one. rel5_curve.COUNTS = (1, 2, 4, 8, 12, 16, 24); live (8 places) has no number "
                "past 8.")
        return [piece("Diff of release5 rel5_speedjudge.py, two of the added parts" + DIFF_NOTE + ":", diff, True,
                      "diff"),
                piece("Used by it:", used, True)]
    parts = hunks(before, after, "rel5_speedjudge.py")
    rest = wj.py_defs(after, ("measures", "slower", "describe", "case_lines", "judge"))
    return [piece("Diff of release5 rel5_speedjudge.py" + DIFF_NOTE + ":", "\n".join(parts), True, "diff"),
            piece("Used by it (rel5.py, rel5_curve.py):", rel5 + counts, True, "python"),
            piece("The rest of rel5_speedjudge.py after the change (the 1 chat judge, unchanged):", rest, False,
                  "python"),
            piece("rel5_curve.py (top):", head(R5 + "rel5_curve.py", "stream = sc.tc.stream"), False, "python")]


SJ_REF = """The diff adds the curve judgment: every count of rel5_curve.COUNTS, median 4K tok/s of the release against \
the live arm, a loss over 3 percent refused unless speed_rulings.tsv names that release and count, live without a \
number gives a first baseline, and a count the release did not measure is refused. Three places break that contract.

1. read_rulings builds `Ruling(*r)` from the split TSV row, so `chats` stays the text "16". curve_judge keys \
`named` by `r.chats` and looks it up with the int count from COUNTS, so `named.get(16)` never finds the ruling: \
every ruled loss is still REFUSED. The dataclass annotation `chats: int` converts nothing. Fix: \
`Ruling(r[0], int(r[1]), r[2], r[3], r[4])`, which also turns a bad count into an error at read time.

2. curve_judge collects rulings without looking at the release: `{r.chats: r for r in rulings}`. A ruling written \
for ds5b at 12 chats now excuses ds6a's loss at 12 chats, and when two releases have a row for the same count the \
last row wins. The docstring and the CLI both say the ruling must name the release. Fix: \
`{r.chats: r for r in rulings if r.release == release}`.

3. curve_line tests `live is None` before `new is None`. At 12, 16 and 24 chats live (8 places) has no number, so \
when the release also failed to measure one of those counts the function returns "live none, new None (first \
baseline)" and False: an unmeasured count passes, the opposite of the stated rule, and it is exactly the counts \
the 24 place release has to prove. This one is subtle because the order only matters when both are None. Fix: \
test `new is None` first (refuse), then `live is None` (first baseline).

Not faults: main's curve branch returns `0 if verdict == "PASS" else 1` while the 1 chat path maps three verdicts \
through a dict; curve_judge only ever returns PASS or FAIL, so the two exit codes are complete. `loss <= \
CURVE_LIMIT` passes a loss of exactly 3 percent, which matches "over 3 percent is refused". The `-loss * 100` in \
the line prints a loss as a minus sign, the same sign convention describe() uses for tok/s.

RESULT
FAULT: read_rulings | 61 | Ruling(*r) keeps chats as a string, so named.get(n) with an int count never finds a ruling and every ruled loss is refused | Ruling(r[0], int(r[1]), r[2], r[3], r[4])
FAULT: curve_judge | 188 | named takes rulings of every release, so another release's ruling excuses this release's loss | keep only rulings with r.release == release
FAULT: curve_line | 170 | live is None is tested before new is None, so a count neither arm measured passes as a first baseline instead of being refused | test new is None first, then live is None
"""

SJ_OTHER = """Three real problems, one of them only visible at the counts live never ran.

The ruling table is read as raw strings: `Ruling(*r)` puts "12" (a str) into chats. The judge then indexes the \
rulings by that string and asks for the integer count, so no ruling ever applies.

Rulings are not filtered by release in curve_judge, so any release's ruling for a count excuses the current one.

In curve_line the baseline branch comes first. If live has no number (12, 16, 24) and the release has none \
either, the result is a pass with "new None"; the unmeasured count must be refused, so the order of the two \
guards has to be swapped.

The exit code line of the curve branch in main looks inconsistent with the dict used below it, but curve mode has \
no RERUN verdict, so it is fine.

**Result**
- **FAULT:** `curve_line` | 170-173 | baseline guard runs before the missing-number guard; an unmeasured count passes when live has none | check `new is None` (refuse) before `live is None`
- **FAULT:** `curve_judge` | 188 | rulings of other releases are used | filter on `r.release == release`
- **FAULT:** `read_rulings` | 61 | the chat count stays a str, lookups by int count miss | convert with int(r[1])
"""

SJ_WRONG = """The curve mode mostly follows the docstring, but two things are wrong.

curve_judge builds `named` from every ruling regardless of release, so a ruling for one release excuses another \
release's loss. It must filter on the release name.

read_rulings uses `Ruling(*r)`, so the chat count is kept as text and the lookup with an int count misses; convert \
it with int().

main's new curve branch returns only 0 or 1, while the existing path returns 0, 1 or 3 through the verdict map. A \
curve session that needs another run cannot say so, and callers that wait for exit 3 to queue a rerun will treat \
it as a plain failure. Use the same verdict map as the 1 chat judge.

curve_line looks right: it refuses a count without a number and treats a missing live number as a baseline.

RESULT
FAULT: curve_judge | 188 | rulings of other releases excuse this release | filter by r.release == release
FAULT: read_rulings | 61 | chats kept as a string | int(r[1])
FAULT: main | 199 | curve branch returns 0 or 1 instead of the verdict map with 3 for RERUN | return {"PASS": 0, "FAIL": 1, "RERUN": 3}[verdict]
"""

REVIEW_SJ = Read(
    id="review_curve_judge", kind="review", sources=(SJ, R5 + "rel5.py", R5 + "rel5_curve.py"), make=sj_pieces,
    ask=REVIEW_ASK, reference=SJ_REF, wrong=SJ_WRONG, other=SJ_OTHER,
    must=(fault("read_rulings", r"\bint\b|\bstr\b|string|text|type|convert|cast"),
          fault("curve_judge", "release"),
          fault("curve_line", r"none|baseline|order|measure|missing|no number|first")),
    never=(fault(r"\bmain\b"), fault(r"exit code|rerun")))


# ---- review 2: ds5b's shared engram holder (release5 6fcd8ca, a new file), three faults planted


ESH_PLANT = (
    ("SHARED_TOP = bytes(1 if b & 0xA1 == 0xA0 else 0 for b in range(256))",
     "SHARED_TOP = bytes(1 if b & 0xA1 == 0xA1 else 0 for b in range(256))"),
    ("            raw = os.pread(fd, n * 8, (first + off) * 8)", "            raw = os.pread(fd, n * 8, first + off * 8)"),
    ("    told = seen is not None and seen <= mlocked", "    told = seen is not None"),
)


def esh_pieces(length: str) -> list:
    after = wj.mutate(wj.src(ESH), ESH_PLANT)
    base = wj.py_defs(wj.src(ER), ("unlocked_need", "check_room", "map_file", "hold"))
    if length == "0k5":
        parts = new_file_parts(after, "engram_shared_hold.py", ((28, 28), (30, 32), (48, 50), (67, 81), (120, 132)))
        return [piece("Diff of release5 engram_shared_hold.py, a new file, the parts under review" + DIFF_NOTE + ":",
                      parts, True, "diff")]
    whole = new_file_parts(after, "engram_shared_hold.py", ((1, len(after.splitlines())),))
    return [piece("Diff of release5 engram_shared_hold.py, a new file" + DIFF_NOTE + ":", whole, True, "diff"),
            piece("The shared tool it loads (engram_resident.py, unchanged):", base, False, "python"),
            piece("Its proof run on the real tool before the change (runs/ds5b/engram_proof/proof.txt):",
                  wj.src(PROOF), False)]


ESH_REF = """The new holder decides how much of the 189 GiB table to count against the floor by asking the kernel \
which pages of the table are present and mapped by another process too, and trusting that only when host Mlocked \
covers them. Three spots get that wrong.

1. SHARED_TOP (line 31). The comment above it gives the top byte of a pagemap entry: bit 63 present (0x80), bit 61 \
file page (0x20), bit 56 "mapped by this process alone" (0x01). A page another holder maps too is present, a \
file page and NOT exclusive: `b & 0xA1 == 0xA0`. The diff tests `== 0xA1`, which selects the pages only this \
process maps, the opposite set. On the second holder, with every page mapped by live too, it finds almost \
nothing shared and the check falls back to counting the whole table, the refusal the tool was written to remove; \
with a stray exclusive mapping it counts the wrong pages as held. Fix: `== 0xA0`.

2. pagemap_shared (line 74). /proc/self/pagemap holds one 8 byte entry per virtual page, so the entry of page \
`first + off` sits at byte `(first + off) * 8`. `first + off * 8` reads from a byte offset near `first` (not \
aligned to the entry of the mapping at all), so the bits read belong to other pages and the shared count is \
noise. The length `n * 8` is right; the offset needs the parentheses.

3. check (line 127). `told = seen is not None` trusts any page that another process maps. The docstring and the \
module comment say those pages count as already locked only when host Mlocked covers them: a reader that merely \
maps the file (page cache, not locked) would make the holder count those pages as free of cost, and pinning them \
then takes real MemAvailable below the floor. Fix: `told = seen is not None and seen <= mlocked`.

Not a fault: locked_elsewhere returns `min(pages * PAGE, size)`. The last page of the table is counted whole by \
the page walk while the file ends inside it, so clamping to the file size is exactly right, not a hidden error. \
`raw[7::8]` is also fine: the entries are little endian, byte 7 of each is the top byte.

RESULT
FAULT: SHARED_TOP | 31 | mask tests == 0xA1, the pages mapped by this process alone, instead of present file pages another process maps too | b & 0xA1 == 0xA0
FAULT: pagemap_shared | 74 | pread offset first + off * 8 instead of (first + off) * 8, reads the wrong pagemap entries | os.pread(fd, n * 8, (first + off) * 8)
FAULT: check | 127 | told no longer requires seen <= mlocked, so pages merely mapped elsewhere count as locked | told = seen is not None and seen <= mlocked
"""

ESH_OTHER = """Summary of the review:

The exclusive bit is inverted. Pagemap bit 56 (0x01 in the top byte) means "mapped only by this process". The \
shared pages are present (0x80) file pages (0x20) without that bit, i.e. masked value 0xA0, but the constant \
compares with 0xA1.

The pagemap read position is wrong: entries are 8 bytes each and indexed by page number, so the byte position is \
(first + off) * 8; the code multiplies only `off` by 8 because of operator precedence.

The Mlocked cover test was dropped from check(): seen bytes are accepted even if they exceed host Mlocked, so \
mapped but unlocked pages are treated as already pinned.

The clamp min(pages * PAGE, size) in locked_elsewhere is deliberate (last partial page), no change needed.

RESULT:
1. FAULT: shared_pages / SHARED_TOP | 31 | exclusive bit inverted (0xA1 instead of 0xA0) | compare with 0xA0
2. FAULT: pagemap_shared | 74 | precedence in the pread offset | (first + off) * 8
3. FAULT: check | 127 | missing the seen <= mlocked condition | restore it
"""

ESH_WRONG = """The holder's idea is sound, but it has a leak and two counting problems.

pagemap_shared reads the pagemap at `first + off * 8`; with 8 byte entries the offset must be `(first + off) * 8`.

check() trusts any page another process maps (`told = seen is not None`); it must also require the bytes to be \
covered by host Mlocked.

locked_elsewhere clamps the result with `min(pages * PAGE, size)`. If the page walk ever counts more shared pages \
than the file has, that is a bug upstream, and the clamp hides it; worse, it under-reports by up to a page and \
lets the check pass with less room than needed. Return pages * PAGE and refuse when it exceeds the size.

The pagemap masks match the comment (present, file, exclusive bits), so shared_pages is correct.

RESULT
FAULT: pagemap_shared | 74 | wrong pread offset | (first + off) * 8
FAULT: check | 127 | no Mlocked cover test | told = seen is not None and seen <= mlocked
FAULT: locked_elsewhere | 109 | min(pages * PAGE, size) hides an over count | refuse when pages * PAGE > size
"""

REVIEW_ESH = Read(
    id="review_engram_holder", kind="review", sources=(ESH, ER, PROOF), make=esh_pieces,
    ask=REVIEW_ASK, reference=ESH_REF, wrong=ESH_WRONG, other=ESH_OTHER,
    must=(fault(r"shared_top|shared_pages|0xa1"),
          fault("pagemap_shared", r"offset|\(first \+ off\)|precedence|paren|pread|\* ?8"),
          fault(r"\bcheck\b", "mlocked")),
    never=(fault("locked_elsewhere"), fault(r"\bmin\("), fault(r"7::8")))  # the oddities: 4k clamp, 0k5 byte slice


# ---- log 1: the bq6 arm's lost runner (step hang), speed4-orch runner_ds8u_r3bq6.log


LOG_ASK_HANG = ("Which candidate does the evidence in the log support? Explain why the others do not fit. End the "
                "answer with a line RESULT, then exactly these lines:\nCAUSE: <letter>\nSTUCK_RANK: <the rank that "
                "held the step>\nLINES: <the log line numbers that prove it, comma separated>")

HANG_FACTS = """Ranks 0 to 3 (one a card) run every step together; an all-reduce waits for all four. The plan line
"[INFO] dsv41 compact_moe_mme: enabled" comes from rank 0 alone, in the step prepare, before the first
all-reduce. A rank whose step fails prints its own "[ERROR] rank N batched step" line; a KSOB wait leaves on
any rank's abort. The step that died (a 73-token prompt) passed in the first pass.
Candidates:
A) Rank 2's NIC or link failed: it timed out and is the origin of the abort.
B) The ranks were out of step: one had issued one collective more than the others.
C) Rank 0 never reached the all-reduce: a silent host-side wait after its step prepare.
D) The 73 rows did not fit the 96-row bucket and the launch was cut short.
E) Host memory ran short (the engram table lock) and stalled every rank."""


def hang_pieces(length: str) -> list:
    if length == "0k5":
        return [piece("What we know:", HANG_FACTS, True),
                piece("runner_ds8u_r3bq6.log, the end (line numbers of the file):",
                      numbered(HANG_LOG, (1878, 1879, 1881, 1882)), True)]
    return [piece("What we know:", HANG_FACTS, True),
            piece("runner_ds8u_r3bq6.log, the end (line numbers of the file):",
                  numbered(HANG_LOG, range(1857, 1883)), True),
            piece("The same log, the first pass of the same 73 row step:", numbered(HANG_LOG, range(262, 283),
                                                                                    ("[PROF_DD]",))),
            piece("The same log, the start:", numbered(HANG_LOG, range(1, 37)))]


HANG_REF = """Read the four error lines by rank. Line 1879 is rank 2's own KSOB timeout: it waited 30 s in the RS+AG \
dst_va exchange at bank 4, seq 27281. Line 1880 is rank 2's step failure. Lines 1881 and 1882 are ranks 1 and 3: \
both were in the same exchange (same bank 4, seq 27281) and left on rank 2's abort ("peer rank aborted \
(origin_rank=2)"). Rank 0 printed nothing at all, although every rank that fails logs its own step line and every \
KSOB wait leaves on the abort flag. So rank 0 was not inside any KSOB wait when the others gave up.

Its last line is 1878, the rank 0 only plan line for the 96-row bucket, printed in the step prepare before the \
step's first all-reduce. Rank 0 therefore got through the prepare and then sat silent for more than 30 s before it \
ever entered the all-reduce the other three were waiting in. That is candidate C, and the stuck rank is 0.

Why not the others:
A) "origin_rank=2" only says rank 2 arrived first and its 30 s ran out first; a dead link on rank 2 would not keep \
rank 0 out of the collective and silent, and ranks 1 and 3 reached the same exchange fine.
B) A rank one collective ahead or behind would sit in the same exchange or in the bank barrier and print "peer \
rank aborted"; ranks 1, 2 and 3 all report bank 4 seq 27281, and rank 0 printed nothing.
D) Line 1880 says 73 rows in the 96-row bucket, 1 launch of 1: it fits, and the same step passed in the first pass.
E) The engram lock ended at start (188.83 GiB resident), long before; a memory stall would not single out rank 0, \
and nothing in the end of the log reports memory.

So the fix work is on rank 0's path between the prepare and the first all-reduce (a silent host wait without a \
time limit), and its backtrace on the next stall names it.

RESULT
CAUSE: C
STUCK_RANK: 0
LINES: 1878, 1879, 1880, 1881, 1882
"""

HANG_OTHER = """Reasoning in short: the timeouts come from ranks 1, 2 and 3 only, all at bank 4 / seq 27281, so they were \
in step with each other. Rank 2 simply hit its 30000 ms limit first; the other two followed its abort. The missing \
rank is 0: no error line from it, and its last output was the plan line that only rank 0 prints in the step \
prepare, right before the first all-reduce. Rank 0 never joined; it hung on the host side before the collective. \
Not A (link) since 1 and 3 completed the exchange setup and the silent rank is 0; not B (same seq on all \
reporting ranks); not D (73 of 96 rows, one launch); not E (nothing about memory, the lock finished at start).

### Result
- **CAUSE:** C
- **STUCK_RANK:** 0
- **LINES:** 1878 to 1882
"""

HANG_WRONG = """The first error is at line 1879: rank 2's KSOB all-reduce timed out after 30000 ms in the RS+AG dst_va \
exchange. Ranks 1 and 3 then fail with "peer rank aborted (origin_rank=2)", so they are only victims of rank 2. \
The origin of the abort is rank 2, and an RS+AG exchange that times out on one rank while its peers were ready \
points at that rank's NIC path: its dst_va exchange never completed. The plan line at 1878 is ordinary output \
before the step. Rank 0 does not appear in the errors because it was not involved in the failing exchange.

Check the NIC ports of rank 2's card and rerun.

RESULT
CAUSE: A
STUCK_RANK: 2
LINES: 1879, 1880
"""

LOG_HANG = Read(
    id="log_allreduce_hang", kind="log", sources=(HANG_LOG,), make=hang_pieces, ask=LOG_ASK_HANG,
    reference=HANG_REF, wrong=HANG_WRONG, other=HANG_OTHER,
    must=(field("cause", r"c\b"), field("stuck_rank", r"(?:rank\s*)?0\b"), field("lines", r"[^\n]*\b1878\b"),
          field("lines", r"[^\n]*\b18(?:79|8[0-2])\b")),
    never=(field("cause", r"[abde]\b"), field("stuck_rank", r"(?:rank\s*)?[1-3]\b")))


# ---- log 2: the slow first long prompt (slow step), speed4-orch runner_ds8u_r3w.log


LOG_ASK_COLD = ("Which candidate does the log support? End the answer with a line RESULT, then exactly these lines:\n"
                "CAUSE: <letter>\nLINES: <log line numbers that prove it>\nFIRST_PROMPT_MS: <the first long prompt's "
                "chunks, tot summed>\nWITHOUT_ONE_TIME_MS: <that sum less the first chunk's tbl>\nTBL_SHARE_PERCENT: "
                "<tbl as a share of the first chunk's tot>")

COLD_FACTS = """The server started with the decode buckets 8 to 96 prewarmed. The first long prompt, 8,048 tokens in four
prefill chunks (2048, 2048, 2048, 1904 rows), waited about 8.6 s for its first word; a later one of 7,621 tokens
about 2.0 s. PROF_SL is one step's time split in ms (tot the whole step, exec the device run).
Candidates:
A) The device run of a 2048-row prefill chunk is slow.
B) A one-time setup the first time the 2048-row bucket runs, counted in tbl.
C) The FP8 MoE scale table built for the prefill (line 924).
D) Attention waits for shared tiles (PROF_MA sh_wait: 49.6 and 50.4 ms on two lines of the first chunk).
E) CompactMoE template fallbacks (PROF_CM_WAVE fallbacks=80, on every step)."""

COLD_PICK = (924, 935, 942, 949, 956, 1015, 1022, 1029, 1036)


def cold_pieces(length: str) -> list:
    if length == "0k5":
        return [piece("What we know:", COLD_FACTS, True),
                piece("runner_ds8u_r3w.log, picked lines (line numbers of the file):", numbered(COLD_LOG, COLD_PICK),
                      True)]
    return [piece("What we know:", COLD_FACTS, True),
            piece("runner_ds8u_r3w.log, the first long prompt (PROF_DD lines left out):",
                  numbered(COLD_LOG, range(922, 957), ("[PROF_DD]",)), True),
            piece("The same log, the later long prompt (PROF_DD lines left out):",
                  numbered(COLD_LOG, range(1007, 1037), ("[PROF_DD]", "[PROF_MA]")), True),
            piece("The same log, the decode buckets at start (PROF_DD, PROF_MA, PROF_CM lines left out):",
                  numbered(COLD_LOG, range(177, 240), ("[PROF_DD]", "[PROF_MA]", "[PROF_CM]"))),
            piece("The same log, the first 512-row prefill later on:",
                  numbered(COLD_LOG, range(1383, 1393), ("[PROF_DD]",)))]


COLD_REF = """Add up the first prompt's four PROF_SL lines: 935 (tot 6931.8), 942 (478.2), 949 (561.6) and 956 \
(605.8) give 8577.4 ms, the 8.6 s the user saw. The later prompt's chunks, lines 1015, 1022, 1029 and 1036, give \
453.1 + 476.9 + 548.4 + 532.2 = 2010.6 ms.

The difference sits in one field of one line. Line 935, the first 2048-row step after start, has tbl=6080.6 ms; \
every later 2048-row step (942, 949, 956, and 1015 to 1036) has tbl=0.0. That is 6080.6 / 6931.8 = 87.7 percent \
of the first chunk. Take it out and the first prompt costs 8577.4 - 6080.6 = 2496.8 ms, in line with the second \
prompt (its exec is a little higher because it is the first prefill and has one more chunk of rows). The decode \
buckets were prewarmed at start, the 2048-row bucket was not, so its one-time setup lands on the first user. \
Candidate B.

Why not the others:
A) exec of the first chunk is 850.5 ms against 477.5 to 603.1 for the next ones: at most about 0.4 s of extra \
device time, nowhere near 6 s, and later chunks run at normal speed.
C) The FP8 scale table on line 924 reports init=220.7 ms, a small part.
D) sh_wait is 49.6 and 50.4 ms on two attention lines (928, 931): about 0.1 s.
E) fallbacks=80 appears on every MoE line of every prompt (933 and later); a constant cost cannot explain a \
one-time 6 s.

Fix direction: prewarm the 2048-row prefill bucket at start, as the decode buckets are, so tbl is paid before \
/ready.

RESULT
CAUSE: B
LINES: 935, 942, 949, 956
FIRST_PROMPT_MS: 8577.4
WITHOUT_ONE_TIME_MS: 2496.8
TBL_SHARE_PERCENT: 87.7
"""

COLD_OTHER = """The 8.6 s is almost all one number: tbl=6080.6 on line 935, the first 2048-row prefill step. The next \
chunks (lines 942, 949, 956) and the second prompt's chunks show tbl=0.0, so it is a one-time setup of the bucket, \
not device speed (exec only 850.5 vs about 480 to 600), not the scale table (220.7 ms at line 924), not shared tile \
waits (about 50 ms twice), not template fallbacks (80 on every step, always).

Sum of tot: 6,931.8 + 478.2 + 561.6 + 605.8 = 8,577.4 ms. Minus 6,080.6 gives 2,496.8 ms. Share: about 88 percent.

Result:
**CAUSE:** B
**LINES:** 935 (tbl 6080.6), 942/949/956 (tbl 0.0)
**FIRST_PROMPT_MS:** 8,577.4
**WITHOUT_ONE_TIME_MS:** 2,496.8
**TBL_SHARE_PERCENT:** 88
"""

COLD_WRONG = """The first prompt reads 8,048 tokens in four chunks. The first chunk's exec is 850.5 ms (line 935), \
almost twice the 477.5 ms of the second chunk (942), and the chunks keep growing (561.6, 605.8 tot) as the \
attention span grows. The device run of a 2048-row prefill is the bottleneck: more MME tiles per chunk (692 to 2322 \
tiles in the PROF_MA lines) and growing waits. The big tbl number on line 935 is the host preparing tables for the \
step, which overlaps with the device run.

Sum of the four chunks: 8577.4 ms. Without the first chunk's extra device time it would be about 8.2 s.

RESULT
CAUSE: A
LINES: 935, 942, 928
FIRST_PROMPT_MS: 8577.4
WITHOUT_ONE_TIME_MS: 8204.4
TBL_SHARE_PERCENT: 12.3
"""

LOG_COLD = Read(
    id="log_cold_prefill", kind="log", sources=(COLD_LOG,), make=cold_pieces, ask=LOG_ASK_COLD,
    reference=COLD_REF, wrong=COLD_WRONG, other=COLD_OTHER,
    must=(field("cause", r"b\b"), field("lines", r"[^\n]*\b935\b"), field("first_prompt_ms", r"8,?57[78](?:\.\d+)?\b"),
          field("without_one_time_ms", r"2,?49[67](?:\.\d+)?\b"),
          field("tbl_share_percent", r"8[78](?:\.\d+)?(?![\d])")),
    never=(field("cause", r"[acde]\b"),))


# ---- design 1: where the gate part's engram holder gets its room (ds5b engram numbers)


DESIGN_ASK = ("Pick the option that fits every limit, by arithmetic. Show the numbers for each option. End the answer "
              "with a line RESULT, then exactly these lines:\n")

ROOM_FACTS = """A gate part boots a second DeepSeek copy on the other four cards while live keeps serving. Both map the
same engram table, engram_host_table.bin, 202,758,037,504 B (188.83 GiB); live holds all of it locked (host Mlocked
198,023,528 kB, of it 198,005,896 kB the table). The part's start was refused: "the copy would leave 45.3 GiB of
host MemAvailable, under the floor of 50.0 GiB", its holder counting the whole table as new need.
Limits: (1) the engram floor is 50 GiB of MemAvailable left after the lock (ENGRAM_FLOOR_GIB=50), never lowered;
(2) live stays up during a gate part; (3) the gate boots a part only when MemAvailable is at least the table bytes
nobody has pinned yet plus 60 GiB (rel5_gate HOST_FLOOR).
Options:
A) Keep that holder (whole table counted) and retry the start until the room is there.
B) The same holder with the part's floor set to 45 GiB.
C) Give the part its own copy of the table on tmpfs (engram_resident stage: needs the table's size plus a
   150 GiB floor of MemAvailable, then holds the copy).
D) The shared holder: count only the table pages not yet locked by another holder (Mlocked covers them).
E) Stop live, start the part with the strict holder, then start live again with the shared one."""

ROOM_LINES = ("OPTION: <letter>\nMEM_AVAILABLE_GIB: <MemAvailable now>\nCOUNTED_GIB: <what the chosen option counts "
              "against the floor>\nLEAVES_GIB: <MemAvailable left after the chosen option's lock>\nOWN_COPY_NEEDS_GIB: "
              "<MemAvailable option C needs>")


def room_pieces(length: str) -> list:
    pieces = [piece("The decision:", ROOM_FACTS, True)]
    if length == "0k5":
        return pieces
    return pieces + [
        piece("engram_resident.py (the shared tool, parts):",
              wj.py_defs(wj.src(ER), ("mem_available", "unlocked_need", "check_room", "stage")), False, "python"),
        piece("rel5_gate.py (the gate's room rule):", wj.py_defs(wj.src(R5 + "rel5_gate.py"), ("room_faults",)),
              False, "python"),
        piece("runs/ds5b/engram_proof/scale.txt (probe of the full table):", wj.src(SCALE), False),
        piece("runs/ds5b/engram_proof/proof.txt:", wj.src(PROOF), False),
        piece("room_ds.sh (the go and back room wait):", wj.src(R5 + "room_ds.sh"), False, "bash")]


ROOM_REF = """MemAvailable now follows from the refusal: the holder counted the whole table, 188.83 GiB, and would have \
left 45.3 GiB, so MemAvailable = 45.3 + 188.83 = 234.1 GiB. Live's locked pages are not in that figure: they left \
MemAvailable when live locked them (Mlocked 198,023,528 kB = 188.85 GiB, of it the table 188.83 GiB).

A) Counting the whole table again leaves 234.1 - 188.83 = 45.3 GiB < 50. Retrying changes nothing while live runs, \
because MemAvailable only grows if live lets go: refused every time.
B) 45.3 >= 45 would pass, but limit 1 forbids lowering the floor.
C) A private tmpfs copy is real new memory: stage needs 188.83 + 150 = 338.8 GiB of MemAvailable, there are 234.1. \
Even the gate rule alone would want 188.83 + 60 = 248.8 GiB. Refused.
D) The part maps the same file; every page is already locked by live and Mlocked covers them, so the new need is \
188.83 - 188.83 = 0 GiB. It leaves 234.1 GiB, far above the floor of 50. The gate rule wants unpinned bytes (0) \
plus 60 = 60 GiB, and 234.1 >= 60. The probe of the full table took 28.5 s (scale.txt), a one-time cost at start. \
Fits every limit.
E) Breaks limit 2 (live down during the part).

So the shared holder, option D, is the only one that fits.

RESULT
OPTION: D
MEM_AVAILABLE_GIB: 234.1
COUNTED_GIB: 0
LEAVES_GIB: 234.1
OWN_COPY_NEEDS_GIB: 338.8
"""

ROOM_OTHER = """Free memory today: the refusal said 45.3 left after taking 188.83, so there are about 234.13 GiB \
available. The locked table is already outside MemAvailable.

- A: 234.13 - 188.83 = 45.3, below 50, and it will not improve while live holds the table. No.
- B: changes the floor (forbidden). No.
- C: a second copy needs 188.83 + 150 = 338.83 GiB. No.
- D: the pages are pinned by live already; new need 0, room left 234.13 (gate wants 0 + 60). Yes.
- E: takes live down. No.

**Result**
- OPTION: **D**
- MEM_AVAILABLE_GIB: 234.13
- COUNTED_GIB: 0.0
- LEAVES_GIB: 234.13
- OWN_COPY_NEEDS_GIB: 338.83
"""

ROOM_WRONG = """The refusal says 45.3 GiB would be left against a floor of 50, so we are 4.7 GiB short. MemAvailable \
is 45.3 + 188.83 = 234.1 GiB.

D, the shared holder, depends on the pagemap and on Mlocked covering the pages, which is fragile; when it cannot \
tell, it falls back to the strict check anyway. C needs 338.8 GiB. E takes live down.

The smallest safe change is B: the part runs only for the gate, and 45.3 GiB left is still plenty for the OS and \
the server; with a 45 GiB floor for the part the strict check passes (45.3 >= 45) and nothing else changes.

RESULT
OPTION: B
MEM_AVAILABLE_GIB: 234.1
COUNTED_GIB: 188.83
LEAVES_GIB: 45.3
OWN_COPY_NEEDS_GIB: 338.8
"""

DESIGN_ROOM = Read(
    id="design_engram_room", kind="design",
    sources=(ER, R5 + "rel5_gate.py", SCALE, PROOF, R5 + "room_ds.sh"), make=room_pieces,
    ask=DESIGN_ASK + ROOM_LINES, reference=ROOM_REF, wrong=ROOM_WRONG, other=ROOM_OTHER,
    must=(field("option", r"d\b"), field("mem_available_gib", r"234(?:\.[0-2]\d*)?\b"),
          field("counted_gib", r"0(?:\.0+)?(?![.\d])"), field("leaves_gib", r"234(?:\.[0-2]\d*)?\b"),
          field("own_copy_needs_gib", r"338\.[7-9]\d*|339(?:\.0+)?(?![.\d])")),
    never=(field("option", r"[abce]\b"),))


# ---- design 2: the host overflow check of the 24 place release (rel5_curve spill)


SPILL_FACTS = """The release gate's spill check (rel5_curve spill) reads N distinct long prefixes of C tokens one after
another, then asks the first chat again: its chat memory must come back from host memory, so it must have left
the core pool by then. Numbers of the 24 place release and of the live run:
- core pool 1,638,400 tokens shared by all chats; one chat holds at most KV_TOKENS = 262,144 tokens
  (places24.parts: MAX_SEQS=24 KV_TOKENS=262144 BANZ_DSV41_KV_POOL_TOKENS=1638400);
- each read writes up to 400 tokens (max_tokens 400);
- cold read speed 34,562 tokens in 10.666 s; 1 chat writing speed 102.1 tok/s (runs/ds5b/post/post.txt);
- the spill run has 3,600 s (rel5_gate CURVE_TIMEOUT_S["spill"]).
Limits: (1) C + 400 <= 262,144; (2) the N - 1 later chats alone must hold more than the pool:
(N - 1) x C > 1,638,400; (3) the N reads, each its C tokens at the cold read speed plus 400 written tokens at
the 1 chat speed, finish inside 3,600 s.
Options (N x C): A) 8 x 230,000  B) 8 x 262,000  C) 12 x 145,000  D) 900 x 1,900  E) 24 x 72,000"""

SPILL_LINES = ("OPTION: <letter>\nLATER_TOKENS: <(N - 1) x C of the chosen option>\nREAD_S: <the chosen option's reading "
               "time in s>\nTOTAL_S: <its reading plus writing time in s>")


def spill_pieces(length: str) -> list:
    pieces = [piece("The decision:", SPILL_FACTS, True)]
    if length == "0k5":
        return pieces
    curve = wj.src(R5 + "rel5_curve.py")
    return pieces + [
        piece("places24.parts:", wj.src(R5 + "places24.parts"), False),
        piece("runs/ds5b/post/post.txt:", wj.src(POST), False),
        piece("rel5_curve.py (top):", head(R5 + "rel5_curve.py", "def prompt("), False, "python"),
        piece("rel5_curve.py (the spill run and its judgment):", wj.py_defs(curve, ("spill", "spill_faults",
                                                                                     "places_faults")), False,
              "python"),
        piece("rel5_curve.py (the other runs of the curve):",
              wj.py_defs(curve, ("run_chats", "summary", "curve", "queue", "health_offload", "curve_faults",
                                 "queue_faults")), False, "python")]


SPILL_REF = """Rates: cold read 34,562 / 10.666 = 3,240.4 tok/s; writing 400 tokens at 102.1 tok/s takes 3.918 s a read.

A) 8 x 230,000: limit 1: 230,400 <= 262,144, fine. Limit 2: 7 x 230,000 = 1,610,000, not more than 1,638,400: the \
first chat can still sit in the pool when it is asked again. Fails.
B) 8 x 262,000: limit 1: 262,000 + 400 = 262,400 > 262,144 by 256 tokens. Fails (limit 2 would pass with 1,834,000).
C) 12 x 145,000: N x C = 1,740,000 is above the pool, which is the trap, but the later chats hold only \
11 x 145,000 = 1,595,000 <= 1,638,400. Fails limit 2.
D) 900 x 1,900: limit 2: 899 x 1,900 = 1,708,100, fine. Time: 1,710,000 / 3,240.4 = 527.7 s reading plus \
900 x 3.918 = 3,526.0 s writing = 4,053.7 s > 3,600. Fails limit 3.
E) 24 x 72,000: limit 1: 72,400 <= 262,144. Limit 2: 23 x 72,000 = 1,656,000 > 1,638,400 (17,600 over). \
Time: 24 x 72,000 = 1,728,000 tokens / 3,240.4 = 533.3 s, plus 24 x 3.918 = 94.0 s, total 627.3 s, well inside \
3,600 s. Fits all three.

E is the only option that fits; it is also the release's own choice (SPILL_CHATS, SPILL_CONTEXT = 24, 72_000).

RESULT
OPTION: E
LATER_TOKENS: 1656000
READ_S: 533.3
TOTAL_S: 627.3
"""

SPILL_OTHER = """Per option, with 3240.39 tok/s reading and 3.9177 s per 400 written tokens:

| option | C + 400 | (N-1) x C | time |
| A | ok | 1,610,000 (too small) | n/a |
| B | 262,400 (over) | n/a | n/a |
| C | ok | 1,595,000 (too small) | n/a |
| D | ok | 1,708,100 | 4,053.7 s (over) |
| E | ok | 1,656,000 | 533.27 + 94.03 = 627.30 s |

**RESULT**
OPTION: (E) 24 x 72,000
LATER_TOKENS: 1,656,000
READ_S: 533.27
TOTAL_S: 627.30
"""

SPILL_WRONG = """The spill test only needs more tokens than the pool in total, and fewer, longer reads are cheaper.

A) 8 x 230,000 = 1,840,000 total, but 7 x 230,000 = 1,610,000 is just under the pool. Close.
C) 12 x 145,000 = 1,740,000 tokens, 101,600 more than the pool of 1,638,400, so the oldest chat must go to host \
memory. Each chat is 145,400 with its output, under 262,144. Reading: 1,740,000 / 3,240.4 = 537.0 s; writing \
12 x 3.918 = 47.0 s; total 584.0 s, the fastest option that spills.
E) 24 x 72,000 also spills but takes 627.3 s and twice as many requests.

RESULT
OPTION: C
LATER_TOKENS: 1740000
READ_S: 537.0
TOTAL_S: 584.0
"""

DESIGN_SPILL = Read(
    id="design_spill_check", kind="design", sources=(R5 + "places24.parts", POST, R5 + "rel5_curve.py"),
    make=spill_pieces, ask=DESIGN_ASK + SPILL_LINES, reference=SPILL_REF, wrong=SPILL_WRONG, other=SPILL_OTHER,
    must=(field("option", r"e\b"), field("later_tokens", r"1,?656,?000\b"),
          field("read_s", r"533(?:\.[0-4]\d*)?(?![\d])"), field("total_s", r"62[67](?:\.\d+)?(?![\d])")),
    never=(field("option", r"[abcd]\b"),))


SPECS = [REVIEW_SJ, REVIEW_ESH, LOG_HANG, LOG_COLD, DESIGN_ROOM, DESIGN_SPILL]


# ---- sources: copied the wv_sources way and listed in TAKEN.tsv


def take() -> int:
    """Copy and scan every source of these jobs; add the ones TAKEN.tsv lacks (a finding stops it)."""
    import wv_scan
    import wv_sources
    taken = wj.HERE / "TAKEN.tsv"
    rows = taken.read_text(encoding="utf-8").splitlines() if taken.exists() else ["source\tsha256\tscan\torigin"]
    have = {r.split("\t", 1)[0] for r in rows[1:]}
    bad, added = [], []
    for rel in sorted({r for s in SPECS for r in s.sources}):
        data = wv_sources.read(rel)
        found = wv_scan.scan_text(data.decode("utf-8"))
        bad += [f"{rel}:{f.line} {f.kind} {f.text!r}" for f in found]
        if found:
            continue
        (wj.SOURCES / rel).parent.mkdir(parents=True, exist_ok=True)
        (wj.SOURCES / rel).write_bytes(data)
        if rel not in have:
            added.append(f"{rel}\t{hashlib.sha256(data).hexdigest()}\tclean\t{wv_sources.origin(rel)}")
    if bad:
        print("sources with findings (take other files):\n" + "\n".join(bad))
        return 1
    taken.write_bytes(("\n".join(rows + added) + "\n").encode("utf-8"))
    print("\n".join(["added:"] + added) if added else "all listed already")
    return 0


if __name__ == "__main__":
    sys.exit(take() if sys.argv[1:] == ["take"] else 2)

"""law_check.py <session script> <work folder>: owner law of 12-24 for every card session on four cards.

A session script names in its first 60 lines:  LAW: counts=1,2,4,8,12,16 prompts=work_v1
A comparison of the four builds adds 24 and the word compare: LAW: counts=1,2,4,8,12,16,24 prompts=work_v1 compare
A session that cannot (fault hunt, a build with 8 places) needs a line in law_exempt.tsv: work folder tail, TAB, reason.
Exit 0 when the law is met or the exemption is written, else 1 with what is missing.
"""
import pathlib
import re
import sys

COUNTS = (1, 2, 4, 8, 12, 16)
COMPARE = (*COUNTS, 24)
PROMPTS = "work_v1"
EXEMPT = pathlib.Path(__file__).with_name("law_exempt.tsv")
LINE = re.compile(r"LAW: counts=([\d,]+) prompts=(\w+)( compare)?")


def exemption(work: str, table: pathlib.Path) -> str:
    """The written reason for this work folder, or an empty text."""
    lines = table.read_text(encoding="utf-8").splitlines() if table.exists() else []
    rows = [line.split("\t") for line in lines if "\t" in line]
    return next((reason.strip() for tail, reason in rows if tail and work.rstrip("/").endswith(tail)), "")


def problems(text: str) -> list:
    """What this session script lacks under the law."""
    found = LINE.search("\n".join(text.splitlines()[:60]))
    if not found:
        return ["no line 'LAW: counts=... prompts=...' in its first 60 lines"]
    missing = [n for n in (COMPARE if found[3] else COUNTS) if n not in {int(x) for x in found[1].split(",") if x}]
    out = [f"chat counts missing: {missing}"] if missing else []
    return out + ([] if found[2] == PROMPTS else [f"prompts are {found[2]}, the law wants {PROMPTS}"])


def main(script: str, work: str) -> int:
    reason = exemption(work, EXEMPT)
    if reason:
        print(f"LAW exempt: {reason}")
        return 0
    bad = problems(pathlib.Path(script).read_text(encoding="utf-8"))
    print("LAW ok" if not bad else f"LAW refuses {script}: {'; '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))

#!/usr/bin/env python3
"""ds5b speed judgment (coordinator 12-23): the k_speed session ran ds5a (before) and ds5b (after) on the same prompts.

  PASS   no 1 chat case more than 2 percent slower than ds5a (tok/s at 4K, 28K, 55K; first token at 28K, 55K); a case
         outside is rerun once (a second speed session) and judged on the rerun, both numbers written; 1 chat greedy
         texts equal, or different only where the case's own stretch of the runner log holds a latched warning (each
         latched step reruns off the chain; stretches recorded per case by rel5_gate record_span), or where both
         texts end on the known answer (two controls can differ at 1 chat too, web GW_DSV41_REPEAT_1CHAT_CONTROLS;
         coordinator 12-23); the latched step range named
  RERUN  a case is outside and no rerun session was given: queue one (same line, fresh folder)
  FAIL   anything else; the coordinator is told

  rel5_speedjudge.py <k_speed folder> [<rerun folder>]   writes <k_speed folder>/JUDGED.txt (verdict first); exit
                                                          0 PASS, 1 FAIL, 3 RERUN

Curve releases (every DeepSeek release after ds5b; owner 12-23, PLAN.md 3a; coordinator 12-24):
  rel5_speedjudge.py curve <speed folder> <live arm tag> <release>   all seven counts (rel5_curve.COUNTS), the median
         tok/s of the 4K rounds against the live release's arm in the same session: a loss over 3 percent at any
         count is REFUSED unless speed_rulings.tsv names that release and count; where live has no number (8 places:
         12, 16, 24) the new number is the first baseline; a count the release did not measure is refused
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rel5  # noqa: E402
import rel5_curve  # noqa: E402

BEFORE, AFTER = "speed_ds5a", "speed_release"
CONTEXTS = (28000, 55000)
LIMIT = 0.02
# speed_client's 1 chat question is the tank (840 L, drain 35, pump 14 a minute): empty after 40 minutes
KNOWN = (re.compile(r"\b40\s*(?:\\text\{\s*)?min"), "40 minutes")
TAIL = 300  # the answer is the text's last sentence
CURVE_LIMIT = 0.03
RULINGS = pathlib.Path(__file__).resolve().parent / "speed_rulings.tsv"


@dataclasses.dataclass(frozen=True)
class Ruling:
    """A written ruling that accepts one release's loss at one chat count."""
    release: str
    chats: int
    reason: str
    who: str
    date: str


def read_rulings(path: pathlib.Path = RULINGS) -> list[Ruling]:
    if not path.is_file():
        return []
    rows = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    bad = [r for r in rows if len(r) != 5]
    if bad:
        raise SystemExit(f"{path}: want release, chats, reason, who, date a row; got {bad[0]}")
    return [Ruling(r[0], int(r[1]), r[2], r[3], r[4]) for r in rows]


def docs(folder: pathlib.Path, tag: str) -> list[dict]:
    paths = sorted(folder.glob(f"{tag}_4000_r*.json")) + [folder / f"{tag}_{c}_first.json" for c in CONTEXTS]
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths if p.is_file()]


def measures(folder: pathlib.Path, tag: str) -> dict[str, float | None]:
    """The 1 chat cases of one arm: tok/s (median of the 4K rounds; the 1 chat phase of each cold read) and first token."""
    all_docs = docs(folder, tag)
    out: dict[str, float | None] = {"tps_4000": rel5.chat_tps([d for d in all_docs if d["context"] == 4000], 1)}
    for c in CONTEXTS:
        doc = next((d for d in all_docs if d["context"] == c), None)
        out[f"tps_{c}"] = rel5.chat_tps([doc], 1) if doc else None
        out[f"first_{c}"] = doc["cold"]["read_s"] if doc else None
    return out


def slower(case: str, before: float, after: float) -> float:
    """How much slower ds5b is, as a share of ds5a (negative: faster)."""
    return (before - after) / before if case.startswith("tps") else (after - before) / before


def describe(case: str, before: float, after: float) -> str:
    share = slower(case, before, after) * 100
    if case.startswith("tps"):
        return f"ds5a {before}, ds5b {after} ({-share:+.1f} percent)"
    return f"ds5a {before}, ds5b {after} ({abs(share):.1f} percent {'slower' if share >= 0 else 'faster'})"


def case_lines(first: pathlib.Path, rerun: pathlib.Path | None) -> tuple[list[str], list[str], list[str]]:
    """(lines, cases still outside, cases outside with no rerun given)."""
    b, a = measures(first, BEFORE), measures(first, AFTER)
    rb, ra = (measures(rerun, BEFORE), measures(rerun, AFTER)) if rerun else ({}, {})
    lines, failed, pending = [], [], []
    for case in b:
        if b[case] is None or a[case] is None:
            lines.append(f"{case}: missing")
            failed.append(case)
            continue
        line, out = f"{case}: {describe(case, b[case], a[case])}", slower(case, b[case], a[case]) > LIMIT
        if out and rerun and rb.get(case) is not None and ra.get(case) is not None:
            line += f"; rerun {describe(case, rb[case], ra[case])}"
            out = slower(case, rb[case], ra[case]) > LIMIT
            failed += [case] if out else []
        elif out:
            (failed if rerun else pending).append(case)
        lines.append(line)
    return lines, failed, pending


def case_latches(folder: pathlib.Path) -> dict[int, int] | None:
    """Warn lines inside each case's own stretch of the release arm's runner log (<tag>_spans.json, written by the
    bench around each case), by context of the case whose text is compared (the first 4K round, each cold read)."""
    spans_file, log = folder / f"{AFTER}_spans.json", folder / f"runner_{AFTER}.log"
    if not spans_file.is_file() or not log.is_file():
        return None
    spans, data = json.loads(spans_file.read_text(encoding="utf-8")), log.read_bytes()
    names = {4000: f"{AFTER}_4000_r1.json", **{c: f"{AFTER}_{c}_first.json" for c in CONTEXTS}}
    return {c: data[spans[n][0]:spans[n][1]].count(rel5.LATCH_LINE.encode()) for c, n in names.items() if n in spans}


def answer_right(folder: pathlib.Path, context: int) -> bool:
    """Both arms' 1 chat texts of the case end on the known answer (False when a text is not kept)."""
    texts = []
    for tag in (BEFORE, AFTER):
        doc = next((d for d in docs(folder, tag) if d["context"] == context), {})
        texts += [p.get("text") or "" for p in doc.get("phases", []) if p.get("chats") == 1][:1]
    return len(texts) == 2 and all(KNOWN[0].search(text[-TAIL:]) for text in texts)


def text_lines(folder: pathlib.Path) -> tuple[list[str], bool]:
    """A text difference is excused by a latched warning inside its own case's stretch, or by the known answer in both
    texts (coordinator 12-23)."""
    mine, theirs = rel5.one_chat_texts(docs(folder, AFTER)), rel5.one_chat_texts(docs(folder, BEFORE))
    latches, lines, bad = case_latches(folder), [], False
    for context in sorted(set(mine) | set(theirs)):
        if mine.get(context) == theirs.get(context):
            continue
        text = f"1 chat text at {context} differs ({theirs.get(context)} to {mine.get(context)})"
        own = None if latches is None else latches.get(context, 0)
        if own:
            lines.append(f"{text}, excused: {own} latched warn lines in its case")
            continue
        why = "no per case log record" if latches is None else "no latched step in its case"
        if answer_right(folder, context):
            lines.append(f"{text}, {why}; known answer right in both ({KNOWN[1]})")
            continue
        lines.append(f"{text}, {why}; known answer missing")
        bad = True
    return lines, bad


def judge(first: pathlib.Path, rerun: pathlib.Path | None = None) -> tuple[str, list[str]]:
    log = "".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(first.glob("runner_speed_release*.log")))
    n = rel5.latched_steps(log)
    lines, failed, pending = case_lines(first, rerun)
    texts, bad_text = text_lines(first)
    lines += texts + [f"latched steps (rerun off the chain): {n['lines']} warn lines, {n['at_least']} to {n['at_most']} steps"]
    if failed or bad_text:
        return "FAIL", lines + [f"FAIL: cases {', '.join(failed) or 'none'} outside; texts {'differ' if bad_text else 'ok'}"]
    if pending:
        return "RERUN", lines + [f"RERUN {', '.join(pending)}: queue one more speed session, then judge with it"]
    return "PASS", lines + ["PASS"]


def curve_line(n: int, live: float | None, new: float | None, ruling: Ruling | None) -> tuple[str, bool]:
    """One count's line and whether it refuses the release."""
    if new is None:
        return f"{n} chats: no number of the release", True
    if live is None:
        return f"{n} chats: live none, new {new} (first baseline)", False
    loss = (live - new) / live
    line = f"{n} chats: live {live}, new {new} ({-loss * 100:+.1f} percent)"
    if loss <= CURVE_LIMIT:
        return line, False
    if ruling:
        return f"{line} ruled: {ruling.reason} ({ruling.who}, {ruling.date})", False
    return f"{line} REFUSED (over 3 percent, no ruling)", True


def curve_judge(folder: pathlib.Path, live_tag: str, release: str, rulings: list[Ruling]) -> tuple[str, list[str]]:
    """All seven counts of a curve release against the live arm of the same speed session."""
    def rounds(tag: str) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob(f"{tag}_4000_r*.json"))]
    live, new = rounds(live_tag), rounds(AFTER)
    named = {r.chats: r for r in rulings if r.release == release}
    lines, refused = [], False
    for n in rel5_curve.COUNTS:
        line, bad = curve_line(n, rel5.chat_tps(live, n), rel5.chat_tps(new, n), named.get(n))
        lines.append(line)
        refused |= bad
    return ("FAIL" if refused else "PASS"), lines


def main(argv: list[str]) -> int:
    if argv[:1] == ["curve"] and len(argv) == 4:
        folder = pathlib.Path(argv[1])
        verdict, lines = curve_judge(folder, argv[2], argv[3], read_rulings())
        (folder / "JUDGED.txt").write_text("\n".join([verdict, *lines]) + "\n", encoding="utf-8")
        print("\n".join([verdict, *lines]))
        return 0 if verdict == "PASS" else 1
    first, rerun = pathlib.Path(argv[0]), pathlib.Path(argv[1]) if len(argv) > 1 else None
    verdict, lines = judge(first, rerun)
    (first / "JUDGED.txt").write_text("\n".join([verdict, *lines]) + "\n", encoding="utf-8")
    print("\n".join([verdict, *lines]))
    return {"PASS": 0, "FAIL": 1, "RERUN": 3}[verdict]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

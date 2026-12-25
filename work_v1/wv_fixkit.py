"""Fix job kit: a real module with a planted fault (or a changed test), its real tests, hidden tests, the failing run.

The given module is the real one with `plant` edits; the reference answer is the real functions back, the wrong
answer the functions a plausible but wrong fix (`wrong` edits on the given module) changes. The check puts the
answer's functions into the given module and runs the real tests plus the hidden ones in the box.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib

import wv_apply as ap
import wv_jobs as wj
import wv_judge as jd


TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file of the repository.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run pytest on the given node ids and return its output.",
        "parameters": {"type": "object", "properties": {"select": {"type": "array", "items": {"type": "string"}}},
                       "required": ["select"]}}}]


def box_path(rel: str) -> str:
    """Where a source sits in the box: the path inside its tree."""
    return rel.split("/", 1)[1]


@dataclasses.dataclass(frozen=True)
class Fix:
    id: str
    kind: str
    module: str  # source rel of the module the answer changes
    tests: tuple  # source rels of real test files copied into the box
    select: tuple  # pytest node ids (box paths) that must pass
    plant: tuple  # (old, new) edits that make the given module
    wrong: tuple  # (old, new) edits on the given module: the planted wrong fix
    focus: tuple  # function names shown at 0k5
    why: str  # reference prose: the cause
    why_wrong: str
    task: str  # what the user asks, before the answer format
    hidden: str = ""  # extra test file (pytest) the model never sees
    hidden_at: str = "tests/test_hidden.py"
    report: str = ""  # the failing test the user brings (pytest), shown with its run
    report_at: str = "tests/test_report.py"
    test_edits: tuple = ()  # (test rel, old, new): a changed test (test_repair)
    ref_code: str = ""  # the reference functions when the answer is new code (test_repair), else the real ones
    related: tuple = ()  # more real files for the longer lengths, in order
    part: tuple = ()  # when the module is too long for 4k: the defs shown there (focus first)
    support: tuple = ()  # other real sources the module needs in the box
    env: tuple = ("BANZ_TEST_SCRATCH=/tmp/s", "BANZ_TEST_TMP=/tmp")  # K=V for the test run
    tooluse: bool = False  # sent as a Claude Code tool chat: the reads and the test run are tool calls and results

    def original(self) -> str:
        return wj.src(self.module)

    def given(self) -> str:
        return wj.mutate(self.original(), self.plant)

    def test_text(self, rel: str) -> str:
        text = wj.src(rel)
        for t_rel, old, new in self.test_edits:
            text = wj.mutate(text, ((old, new),)) if t_rel == rel else text
        return text

    def changed_tests(self, rel: str) -> str:
        """The test functions or classes the edit changed or added, whole."""
        edited = self.test_text(rel)
        return wj.py_defs(edited, self.changed(wj.src(rel), edited))

    def files(self, module_text: str) -> dict:
        out = {box_path(self.module): module_text}
        out.update({box_path(r): self.test_text(r) for r in self.tests})
        out.update({box_path(r): wj.src(r) for r in self.support})
        out |= {self.report_at: self.report} if self.report else {}
        return out | ({self.hidden_at: self.hidden} if self.hidden else {})

    def shown(self) -> list:
        return list(self.select) + ([self.report_at] if self.report else [])

    def selectors(self) -> list:
        return self.shown() + ([self.hidden_at] if self.hidden else [])

    def check(self, answer_text: str) -> jd.Verdict:
        try:
            module = ap.put_python(self.given(), ap.code_block(answer_text, "python"))
        except ap.AnswerError as exc:
            return jd.Verdict(False, str(exc))
        return jd.run_python(self.files(module), self.selectors(), env=self.env)

    def changed(self, a: str, b: str) -> tuple:
        sa, sb = ap._spans(ap._parse(a, "a")), ap._spans(ap._parse(b, "b"))
        la, lb = a.splitlines(), b.splitlines()
        return tuple(n for n in sb if n not in sa or la[sa[n][0] - 1:sa[n][1]] != lb[sb[n][0] - 1:sb[n][1]])

    def reference(self) -> str:
        if self.ref_code:
            return wj.answer(self.why, self.ref_code, "python")
        names = self.changed(self.given(), self.original()) or self.focus
        return wj.answer(self.why, wj.py_defs(self.original(), names), "python")

    def wrong_answer(self) -> str:
        bad = wj.mutate(self.given(), self.wrong)
        return wj.answer(self.why_wrong, wj.py_defs(bad, self.changed(self.given(), bad)), "python")

    def failure(self, short: bool) -> str:
        path = wj.GIVEN / f"{self.id}.txt"
        text = path.read_text(encoding="utf-8") if path.exists() else "(not built yet)"
        lines = text.rstrip().splitlines()
        if short:
            keep = [ln for ln in lines if ln.startswith(("E ", "FAILED", "ERROR")) or " in test_" in ln]
            return "\n".join(keep[-9:])
        return "\n".join(lines[-60:])

    def pieces(self, length: str) -> list:
        name = box_path(self.module)
        run = wj.Piece("Test run (it fails):", self.failure(length == "0k5"), "", True)
        changed = [wj.Piece(f"From {box_path(r)} (the changed test):", self.changed_tests(r), "python", True)
                   for r in sorted({e[0] for e in self.test_edits})]
        changed += [wj.Piece(f"{self.report_at} (the failing test):", self.report, "python", True)] if self.report else []
        if length == "0k5":
            code = wj.Piece(f"From {name} (the functions involved; the rest of the file is unchanged):",
                            wj.py_defs(self.given(), self.focus), "python", True)
            return [code] + changed + [run]
        shown = self.part if self.part and length == "4k" else ()
        head = wj.py_defs(self.given(), shown) if shown else self.given()
        title = f"From {name} (the parts that matter here):" if shown else f"{name}:"
        more = [wj.Piece(f"More of {name}:", c, "python") for c in wj.py_chunks(self.given(), skip=shown)] if shown else []
        rest = [wj.Piece(f"From {box_path(r)}:", c, "python") for r in self.tests + self.related
                if r not in {e[0] for e in self.test_edits} and r.endswith(".py") for c in wj.py_chunks(wj.src(r))]
        return [wj.Piece(title, head, "python", True), run] + changed + more + rest

    @property
    def sources(self) -> tuple:
        return (self.module,) + self.tests + self.related + self.support

    def tool_chat(self, chosen: list) -> tuple:
        """(messages, tools): the task, then one tool call and its result for each chosen piece, test run first."""
        msgs = [{"role": "system", "content": wj.SYSTEM + " Use the tools to read files and run tests."},
                {"role": "user", "content": f"{self.task} {wj.PY_ASK}"}]
        ordered = sorted(chosen, key=lambda pc: not pc.title.startswith("Test run"))
        for n, piece in enumerate(ordered, 1):
            if piece.title.startswith("Test run"):
                name, args, say = "run_tests", {"select": self.shown()}, "Running the failing tests first."
            else:
                path = next(w.rstrip(":") for w in piece.title.split() if "/" in w or w.rstrip(":").endswith(".py"))
                name, args, say = "read_file", {"path": path}, f"Reading {path}."
            call = {"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            msgs += [{"role": "assistant", "content": say, "tool_calls": [call]},
                     {"role": "tool", "tool_call_id": f"call_{n}", "content": piece.text}]
        return msgs, TOOLS

    def job(self) -> wj.Job:
        return wj.Job(self.id, self.kind, "run", self.sources, self.pieces, f"{self.task} {wj.PY_ASK}",
                      self.reference(), self.wrong_answer(), self.check,
                      self.tool_chat if self.tooluse else None)


def given_run(fix: Fix) -> jd.Verdict:
    """The failing run of the given module, as the prompt shows it (build time)."""
    return jd.run_python(fix.files(fix.given()), fix.shown(), env=fix.env)


def write_given(fix: Fix, folder: pathlib.Path) -> None:
    verdict = given_run(fix)
    if verdict.ok:
        raise ValueError(f"{fix.id}: the given module passes its tests; the plant shows nothing")
    folder.mkdir(exist_ok=True)
    (folder / f"{fix.id}.txt").write_bytes(verdict.log.encode("utf-8"))

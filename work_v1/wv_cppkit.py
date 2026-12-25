"""C++ fault jobs: a real engine source with a planted race or memory fault, judged by its real test under a sanitizer.

The given file is the real one with `plant` edits; the check puts the answer's functions or classes into it, builds
it with the real test and the named sanitizer in the box and runs the test.
"""
from __future__ import annotations

import dataclasses
import pathlib

import wv_apply as ap
import wv_jobs as wj
import wv_judge as jd


@dataclasses.dataclass(frozen=True)
class CppFix:
    id: str
    target: str  # source rel of the .cpp the answer changes
    files: tuple  # ((source rel, box path), ...) everything the build needs, the target included
    build: tuple  # box paths of the translation units
    run: tuple  # the test command
    sanitizer: str  # "thread" or "address"
    plant: tuple
    wrong: tuple
    focus: tuple  # definitions shown at 0k5
    why: str
    why_wrong: str
    task: str
    kind: str = "cpp_fault"

    @property
    def sources(self) -> tuple:
        return tuple(rel for rel, _ in self.files)

    def at(self, rel: str) -> str:
        return dict(self.files)[rel]

    def given(self) -> str:
        return wj.mutate(wj.src(self.target), self.plant)

    def box_files(self, target_text: str) -> dict:
        out = {box: wj.src(rel) for rel, box in self.files}
        return out | {self.at(self.target): target_text}

    def check(self, answer_text: str) -> jd.Verdict:
        try:
            text = ap.put_cpp(self.given(), ap.code_block(answer_text, "cpp"))
        except ap.AnswerError as exc:
            return jd.Verdict(False, str(exc))
        return jd.run_cpp(self.box_files(text), list(self.build), self.sanitizer, list(self.run))

    def changed(self, a: str, b: str) -> tuple:
        da, db = ap._cpp_defs(a), ap._cpp_defs(b)
        return tuple(n for n in db if n not in da or a[da[n][0]:da[n][1]] != b[db[n][0]:db[n][1]])

    def reference(self) -> str:
        names = self.changed(self.given(), wj.src(self.target))
        return wj.answer(self.why, wj.cpp_defs(wj.src(self.target), names), "cpp")

    def wrong_answer(self) -> str:
        bad = wj.mutate(self.given(), self.wrong)
        return wj.answer(self.why_wrong, wj.cpp_defs(bad, self.changed(self.given(), bad)), "cpp")

    def failure(self, short: bool) -> str:
        path = wj.GIVEN / f"{self.id}.txt"
        lines = (path.read_text(encoding="utf-8") if path.exists() else "(not built yet)").splitlines()
        lines = [ln for ln in lines if ln.strip()]
        return "\n".join(lines[:9] if short else lines[:70])

    def pieces(self, length: str) -> list:
        name = self.at(self.target)
        run = wj.Piece(f"Test run under -fsanitize={self.sanitizer} (it fails):", self.failure(length == "0k5"), "",
                       True)
        if length == "0k5":
            return [wj.Piece(f"From {name} (the parts involved; the rest is unchanged):",
                             wj.cpp_defs(self.given(), self.focus), "cpp", True), run]
        others = [wj.Piece(f"{box}:", wj.src(rel), "cpp") for rel, box in self.files if rel != self.target]
        return [wj.Piece(f"{name}:", self.given(), "cpp", True), run] + others

    def job(self) -> wj.Job:
        return wj.Job(self.id, self.kind, "run", self.sources, self.pieces, f"{self.task} {wj.CPP_ASK}",
                      self.reference(), self.wrong_answer(), self.check)


def write_given(fix: CppFix, folder: pathlib.Path) -> None:
    verdict = jd.run_cpp(fix.box_files(fix.given()), list(fix.build), fix.sanitizer, list(fix.run))
    if verdict.ok:
        raise ValueError(f"{fix.id}: the planted fault does not show under the sanitizer")
    start = verdict.log.find("WARNING: ThreadSanitizer")
    start = verdict.log.find("ERROR: AddressSanitizer") if start < 0 else start
    folder.mkdir(exist_ok=True)
    (folder / f"{fix.id}.txt").write_bytes(verdict.log[max(start - 2, 0):].encode("utf-8"))

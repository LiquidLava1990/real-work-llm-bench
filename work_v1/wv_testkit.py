"""Write-tests jobs: the answer is a pytest file for a real module, judged by the planted faults it catches.

In one box the answer's tests run against the real module (all must pass) and against each mutant (each must make
at least one test fail). The module is importable by its name next to the test file.
"""
from __future__ import annotations

import dataclasses
import json

import wv_apply as ap
import wv_jobs as wj
import wv_judge as jd

RUNNER = '''import json, pathlib, subprocess, sys
out = {}
for v in sorted(p.name for p in pathlib.Path("/w").iterdir() if p.is_dir() and p.name.startswith("v_")):
    run = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path[:0] = ['/pylib', '.']; import pytest; "
                          "sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', 'test_answer.py']))"],
                         cwd=f"/w/{v}", capture_output=True, text=True, timeout=100)
    out[v] = [run.returncode, (run.stdout + run.stderr)[-1500:]]
print("RESULT " + json.dumps(out))
'''


@dataclasses.dataclass(frozen=True)
class Tests:
    id: str
    module: str  # source rel
    mutants: tuple  # ((name, ((old, new), ...)), ...)
    focus: tuple  # defs shown at 0k5
    task: str
    ref_tests: str
    weak_tests: str
    related: tuple = ()
    kind: str = "write_tests"

    @property
    def sources(self) -> tuple:
        return (self.module,) + self.related

    def name(self) -> str:
        return self.module.rsplit("/", 1)[1]

    def check(self, answer_text: str) -> jd.Verdict:
        try:
            tests = ap.code_block(answer_text, "python")
            ap._parse(tests, "test file")
        except ap.AnswerError as exc:
            return jd.Verdict(False, str(exc))
        real = wj.src(self.module)
        files = {"run.py": RUNNER.encode(), "v_0real/test_answer.py": tests.encode(),
                 f"v_0real/{self.name()}": real.encode()}
        for name, edits in self.mutants:
            files[f"v_{name}/{self.name()}"] = wj.mutate(real, edits).encode()
            files[f"v_{name}/test_answer.py"] = tests.encode()
        rc, log = jd.box(files, ["python3", "-I", "run.py"], 300)
        return verdict(log)

    def pieces(self, length: str) -> list:
        real = wj.src(self.module)
        if length == "0k5":
            return [wj.Piece(f"From {self.name()} (the functions to test):", wj.py_defs(real, self.focus), "python",
                             True)]
        rest = [wj.Piece(f"From {r.rsplit('/', 1)[1]} (related):", c, "python") for r in self.related
                for c in wj.py_chunks(wj.src(r))]
        if length == "4k" and len(real) > 12000:
            return [wj.Piece(f"From {self.name()}:", wj.py_defs(real, self.focus), "python", True)] + \
                   [wj.Piece(f"More of {self.name()}:", c, "python") for c in wj.py_chunks(real, self.focus)] + rest
        return [wj.Piece(f"{self.name()}:", real, "python", True)] + rest

    def job(self) -> wj.Job:
        mod = self.name()[:-3]
        ask = (f"{self.task} The test file sits next to {self.name()}; import it as `import {mod}`. Use only the "
               "standard library and pytest; no network, no files outside a tmp_path. Reply with a short plan of "
               "what each test pins down, then the whole test file in one ```python block.")
        return wj.Job(self.id, self.kind, "run", self.sources, self.pieces, ask,
                      wj.answer("Tests for the behaviour the module promises:", self.ref_tests, "python"),
                      wj.answer("Smoke tests:", self.weak_tests, "python"), self.check)


def verdict(log: str) -> jd.Verdict:
    line = next((ln for ln in log.splitlines() if ln.startswith("RESULT ")), "")
    if not line:
        return jd.Verdict(False, log[-2000:])
    res = json.loads(line[7:])
    real_ok = res.get("v_0real", [1])[0] == 0
    missed = [v for v, (rc, _) in res.items() if v != "v_0real" and rc == 0]
    why = "" if real_ok else "tests fail on the real module: " + res.get("v_0real", [1, ""])[1]
    return jd.Verdict(real_ok and not missed, f"{why} planted faults not caught: {missed}")

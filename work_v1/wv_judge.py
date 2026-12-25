"""The judge box: runs an answer in a docker container without network, as our user, with a time and memory limit.

box() copies the given files into a fresh folder under scratch/ and runs one command there; the folder is deleted
after. Python runs pytest from box/pylib (a copy of the host's pytest, the image has none). C++ builds with g++ 13 and
a sanitizer; ThreadSanitizer needs a fixed memory layout (setarch -R), which needs the default seccomp profile off,
so only C++ boxes get that, still without network. The image's tcmalloc preload is switched off.
"""
from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil
import sqlite3
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
IMAGE = os.environ.get("WORK_V1_DOCKER_IMAGE", "real-work-judge:latest")
PYLIB = HERE / "box" / "pylib"
SCRATCH = HERE / "scratch"
TSAN = "TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1"
ASAN = "ASAN_OPTIONS=detect_stack_use_after_return=1:detect_leaks=1"


@dataclasses.dataclass(frozen=True)
class Verdict:
    ok: bool
    log: str


def _judge_mode() -> str:
    return os.environ.get("WORK_V1_JUDGE_MODE", "docker").strip().lower()


def _docker(folder: pathlib.Path, open_seccomp: bool) -> list[str]:
    cmd = ["docker", "run", "--rm", "--network", "none", "--cpus", "2", "-m", "2g", "--pids-limit", "512"]
    if open_seccomp:
        cmd += ["--security-opt", "seccomp=unconfined"]
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        cmd += ["--user", f"{os.getuid()}:{os.getgid()}"]
    cmd += ["-e", "LD_PRELOAD=", "-e", "PYTHONDONTWRITEBYTECODE=1", "-v", f"{folder}:/w"]
    if PYLIB.is_dir():
        cmd += ["-e", "PYTHONPATH=/pylib", "-v", f"{PYLIB}:/pylib:ro"]
    cmd += ["-w", "/w", "--entrypoint", "/usr/bin/timeout", IMAGE]
    return cmd


def box(files: dict[str, bytes], cmd: list[str], seconds: int = 120, open_seccomp: bool = False) -> tuple[int, str]:
    """(exit code, output) of `cmd` run in the box over `files`; exit 124 is a time limit."""
    SCRATCH.mkdir(exist_ok=True)
    folder = pathlib.Path(tempfile.mkdtemp(prefix="box_", dir=SCRATCH))
    try:
        for rel, data in files.items():
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            (folder / rel).write_bytes(data)
        run = subprocess.run(_docker(folder, open_seccomp) + ["-k", "5", str(seconds)] + cmd, capture_output=True,
                             text=True, errors="replace", timeout=seconds + 60)
        log = run.stdout + run.stderr
        return run.returncode, log + (f"\n[box] time limit {seconds} s" if run.returncode in (124, 137) else "")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _run_python_local(files: dict[str, str], tests: list[str], seconds: int, env: tuple) -> Verdict:
    """Optional local Python fallback (WORK_V1_JUDGE_MODE=local) when Docker is not available."""
    import sys as _sys
    SCRATCH.mkdir(exist_ok=True)
    folder = pathlib.Path(tempfile.mkdtemp(prefix="local_", dir=SCRATCH))
    try:
        for rel, data in files.items():
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            (folder / rel).write_text(data, encoding="utf-8")
        run_env = dict(os.environ)
        run_env["PYTHONDONTWRITEBYTECODE"] = "1"
        for pair in env:
            k, _, v = str(pair).partition("=")
            if k:
                run_env[k] = v
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import pytest; "
                "sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', '-x', '--tb=short'] + sys.argv[2:]))")
        try:
            proc = subprocess.run(
                [_sys.executable, "-I", "-c", code, str(folder), *tests],
                cwd=folder, env=run_env, capture_output=True, text=True, errors="replace", timeout=seconds,
            )
            return Verdict(proc.returncode == 0, proc.stdout + proc.stderr)
        except subprocess.TimeoutExpired as exc:
            return Verdict(False, f"{exc.stdout or ''}{exc.stderr or ''}\n[local] time limit {seconds} s")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def run_python(files: dict[str, str], tests: list[str], seconds: int = 120, env: tuple = ()) -> Verdict:
    """pytest over `tests` (files or node ids) in the box, `env` (K=V texts) set; ok when every selected test passes."""
    if _judge_mode() == "local":
        return _run_python_local(files, tests, seconds, env)
    py_path_prefix = "['/pylib', '/w']" if PYLIB.is_dir() else "['/w']"
    cmd = ["env", *env, "python3", "-I", "-c", f"import sys; sys.path[:0] = {py_path_prefix}; import pytest; "
           "sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', '-x', '--tb=short'] + sys.argv[1:]))"] + tests
    rc, log = box({k: v.encode() for k, v in files.items()}, cmd, seconds)
    return Verdict(rc == 0, log)


def _rows(script: str, query: str) -> list[tuple]:
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(script)
        return db.execute(query).fetchall()
    finally:
        db.close()


def run_sql(databases: list[str], reference: str, answer: str, ordered: bool) -> Verdict:
    """The answer query must give the reference rows on every database (order too when `ordered`), read only."""
    query = answer.strip().rstrip(";").strip()
    if ";" in query or not query.lower().startswith(("select", "with")):
        return Verdict(False, "the answer must be one SELECT (or WITH) statement")
    for i, script in enumerate(databases, 1):
        want = _rows(script, reference)
        try:
            got = _rows(script, query)
        except sqlite3.Error as exc:
            return Verdict(False, f"database {i}: {exc}")
        same = got == want if ordered else sorted(map(repr, got)) == sorted(map(repr, want))
        if not same:
            return Verdict(False, f"database {i}: got {got[:8]} want {want[:8]}")
    return Verdict(True, f"same rows on {len(databases)} databases")


def run_cpp(files: dict[str, str], sources: list[str], sanitizer: str, run: list[str], seconds: int = 240) -> Verdict:
    """g++ -fsanitize=<sanitizer> over `sources`, then `run`; ok when both exit 0 and the sanitizer said nothing."""
    env = TSAN if sanitizer == "thread" else ASAN
    build = f"g++ -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize={sanitizer} -I. {' '.join(sources)} -pthread"
    go = f"setarch x86_64 -R env {env} {' '.join(run)}" if sanitizer == "thread" else f"env {env} {' '.join(run)}"
    rc, log = box({k: v.encode() for k, v in files.items()}, ["bash", "-c", f"{build} && {go}"], seconds, True)
    return Verdict(rc == 0 and "Sanitizer" not in log, log)

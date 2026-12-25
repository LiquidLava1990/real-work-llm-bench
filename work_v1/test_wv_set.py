"""Tests for the built work_v1 set: real work, distinct jobs, real lengths, sums, clean sources, judges that bite."""
import hashlib
import json
import pathlib

import pytest

import work_client as wc
import wv_jobs
import wv_scan

HERE = pathlib.Path(__file__).resolve().parent
FIRST_CUT = ("0k5", "4k")
BANDS = {"0k5": (300, 1300), "4k": (3000, 5600), "14k": (11000, 17000), "40k": (34000, 46000),
         "121k": (110000, 130000)}
KINDS = {"fix_cross", "test_repair", "write_tests", "sql", "cpp_fault", "spec", "review", "log", "design",
         "tooluse"}
TOYS = ("merge interval", "lru cache", "train leaves", "fizzbuzz", "two sum")


def manifest() -> dict:
    return json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("length", FIRST_CUT)
def test_at_least_24_distinct_jobs_and_16_run_judged(length: str) -> None:
    rows = manifest()["lengths"][length]
    jobs = [r["job"] for r in rows]
    assert len(jobs) >= 24 and len(set(jobs)) == len(jobs)
    assert sum(r["judge"] == "run" for r in rows) >= 16
    assert len({r["sha256"] for r in rows}) == len(rows)


@pytest.mark.parametrize("length", FIRST_CUT)
def test_lengths_come_from_real_tokens(length: str) -> None:
    lo, hi = BANDS[length]
    for r in manifest()["lengths"][length]:
        assert lo <= r["tokens"] <= hi, (r["job"], r["tokens"])


def test_every_kind_is_there() -> None:
    assert KINDS <= {j.kind for j in wv_jobs.JOBS}


def test_sums_match_every_prompt_file() -> None:
    lines = (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    listed = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in lines}
    files = {p.relative_to(HERE).as_posix() for p in (HERE / "prompts").rglob("*.json")}
    assert files and files == set(listed)
    for rel, digest in listed.items():
        assert hashlib.sha256((HERE / rel).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("length", FIRST_CUT)
def test_prompts_are_chat_messages_and_load(length: str) -> None:
    cases = wc.load_cases(length, HERE)
    for c in cases:
        roles = [m["role"] for m in c.messages]
        assert set(roles) <= {"system", "user", "assistant", "tool"} and roles[-1] in ("user", "tool")
        text = json.dumps(c.messages).lower()
        assert not any(t in text for t in TOYS), c.job


def test_sources_are_listed_and_clean() -> None:
    taken = [line.split("\t") for line in (HERE / "TAKEN.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    listed = {row[0]: row for row in taken}
    used = {src for job in wv_jobs.JOBS for src in job.sources}
    assert used <= set(listed)
    for rel in used:
        path = HERE / "sources" / rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == listed[rel][1]
        assert listed[rel][2] == "clean" and wv_scan.scan_text(path.read_text(encoding="utf-8")) == []


def test_prompt_texts_are_clean() -> None:
    for p in (HERE / "prompts").rglob("*.json"):
        assert wv_scan.scan_text(p.read_text(encoding="utf-8")) == [], p.name


@pytest.mark.parametrize("job", wv_jobs.JOBS, ids=lambda j: j.id)
def test_reference_passes_and_planted_wrong_answer_fails(job: wv_jobs.Job) -> None:
    good = job.check(job.reference)
    assert good.ok, good.log[-1500:]
    bad = job.check(job.wrong)
    assert not bad.ok, f"planted wrong answer passed: {job.id}"

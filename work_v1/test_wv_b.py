"""Proof of the wv_jobs_b jobs: the reference passes, the planted wrong answer fails, prompt lengths sit in their bands
(real tokens), sources are taken and listed, every text is scan clean.

  <python with tokenizers> -I -c "import sys; sys.path[:0] = ['box/pylib', '.']; import pytest; sys.exit(pytest.main(['-q', 'test_wv_b.py']))"
"""
import hashlib
import json
import pathlib
import sqlite3

import pytest

import wv_jobs
import wv_jobs_b
import wv_scan

HERE = pathlib.Path(__file__).resolve().parent
BANDS = {"0k5": (300, 950), "4k": (3000, 5600)}
TOYS = ("merge interval", "lru cache", "train leaves", "fizzbuzz", "two sum")
JOBS = [s.job() for s in wv_jobs_b.SPECS]


@pytest.fixture(scope="module")
def counter():
    wv_build = pytest.importorskip("wv_build")
    pytest.importorskip("tokenizers")
    return wv_build.Counter()


def test_two_spec_and_two_sql_jobs_with_distinct_ids():
    assert sorted(j.kind for j in JOBS) == ["spec", "spec", "sql", "sql"]
    assert len({j.id for j in JOBS}) == 4
    assert not {j.id for j in JOBS} & {s.id for s in wv_jobs.specs() if s not in wv_jobs_b.SPECS}


@pytest.mark.parametrize("job", JOBS, ids=lambda j: j.id)
def test_reference_passes_and_planted_wrong_fails(job):
    good = job.check(job.reference)
    assert good.ok, good.log[-2000:]
    bad = job.check(job.wrong)
    assert not bad.ok, f"planted wrong answer passed: {job.id}"


@pytest.mark.parametrize("length", sorted(BANDS))
@pytest.mark.parametrize("job", JOBS, ids=lambda j: j.id)
def test_prompt_length_in_band(job, length, counter):
    import wv_build
    messages, _, tokens = wv_build.chat_of(job, length, counter)
    lo, hi = BANDS[length]
    assert lo <= tokens <= hi, (job.id, length, tokens)
    text = json.dumps(messages).lower()
    assert wv_scan.scan_text(json.dumps(messages, indent=1)) == []
    assert not any(t in text for t in TOYS)


def test_sources_taken_listed_and_clean():
    rows = [line.split("\t") for line in (HERE / "TAKEN.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    listed = {r[0]: r for r in rows}
    for rel in {r for j in JOBS for r in j.sources}:
        data = (HERE / "sources" / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == listed[rel][1], rel
        assert listed[rel][2] == "clean" and wv_scan.scan_text(data.decode("utf-8")) == []


def test_answers_and_hidden_parts_are_clean():
    texts = [j.reference + j.wrong for j in JOBS] + [s.hidden for s in wv_jobs_b.SPECS if hasattr(s, "hidden")]
    texts += [db for s in wv_jobs_b.SPECS if hasattr(s, "databases") for db in s.databases()]
    assert all(wv_scan.scan_text(t) == [] for t in texts)


@pytest.mark.parametrize("spec", [s for s in wv_jobs_b.SPECS if s.kind == "sql"], ids=lambda s: s.id)
def test_every_hidden_database_has_values_and_missing_rows(spec):
    for script in spec.databases():
        db = sqlite3.connect(":memory:")
        db.executescript(script)
        rows = db.execute(spec.ref_query).fetchall()
        db.close()
        assert rows and any(r[-1] is None or r[2] == "not judged" for r in rows)
        assert any(r[-1] is not None for r in rows)

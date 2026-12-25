"""Tests for wv_jobs_c (the read jobs: review, log, design): the reference passes, the planted wrong answer fails, a
second correct answer in other words passes, real token lengths inside the bands, sources listed and clean, prompts
clean. Needs a python with tokenizers (wv_build.Counter)."""
import collections
import hashlib
import pathlib

import pytest

import wv_build
import wv_jobs
import wv_jobs_c
import wv_scan

HERE = pathlib.Path(__file__).resolve().parent
BANDS = {"0k5": (300, 950), "4k": (3000, 5600)}
SPECS = wv_jobs_c.SPECS
IDS = [s.id for s in SPECS]


@pytest.fixture(scope="module")
def count():
    return wv_build.Counter()


def test_two_jobs_of_each_read_kind():
    assert collections.Counter(s.kind for s in SPECS) == {"review": 2, "log": 2, "design": 2}
    assert len(set(IDS)) == len(IDS)


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_reference_passes_wrong_fails_other_wording_passes(spec):
    job = spec.job()
    assert job.judge == "keys"
    good = job.check(job.reference)
    assert good.ok, good.log
    assert not job.check(job.wrong).ok, "planted wrong answer passed"
    other = job.check(spec.other)
    assert other.ok, other.log
    assert spec.other.strip() != job.reference.strip()


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_without_the_result_block_nothing_passes(spec):
    prose = spec.reference.split("RESULT")[0]
    assert not spec.check(prose).ok


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_answers_are_real_length(spec, count):
    for text in (spec.reference, spec.wrong):
        tokens = count.messages([{"role": "assistant", "content": text}], None)
        assert 150 <= tokens <= 1500, (spec.id, tokens)
    assert count.messages([{"role": "assistant", "content": spec.reference}], None) >= 400


@pytest.mark.parametrize("length", BANDS)
@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_prompt_lengths_inside_the_bands_and_clean(spec, length, count):
    messages, tools, tokens = wv_build.chat_of(spec.job(), length, count)
    lo, hi = BANDS[length]
    assert lo <= tokens <= hi, (spec.id, length, tokens)
    for m in messages:
        assert wv_scan.scan_text(m["content"]) == [], (spec.id, length)
    assert "RESULT" in messages[-1]["content"]


def test_sources_listed_in_taken_and_clean():
    taken = [line.split("\t") for line in (HERE / "TAKEN.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    listed = {row[0]: row for row in taken}
    for rel in {r for s in SPECS for r in s.sources}:
        path = HERE / "sources" / rel
        assert rel in listed, rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == listed[rel][1], rel
        assert listed[rel][2] == "clean" and wv_scan.scan_text(path.read_text(encoding="utf-8")) == [], rel


def test_planted_faults_are_in_the_review_diffs():
    before, after = wv_jobs_c.sj_texts()
    assert "Ruling(*r)" in after and "def curve_line" not in before and "import rel5_curve" not in before
    assert len(wv_jobs_c.hunks(before, after, "rel5_speedjudge.py")) == 5  # the header and the commit's 4 hunks
    for length, oddity in (("0k5", "raw[7::8]"), ("4k", "min(pages * PAGE, size)")):
        text = "\n".join(p.text for p in wv_jobs_c.esh_pieces(length))
        assert "b & 0xA1 == 0xA1" in text and "first + off * 8" in text and "told = seen is not None\n" in text
        assert oddity in text
        sj = "\n".join(p.text for p in wv_jobs_c.sj_pieces(length))
        assert "Ruling(*r)" in sj and "named = {r.chats: r for r in rulings}" in sj and "-loss * 100" in sj


@pytest.mark.parametrize("spec", [wv_jobs_c.REVIEW_SJ, wv_jobs_c.REVIEW_ESH], ids=["sj", "esh"])
def test_calling_the_oddity_a_fault_fails(spec):
    extra = {"review_curve_judge": "FAULT: main | 203 | curve exit code lacks 3 | use the verdict map",
             "review_engram_holder": "FAULT: locked_elsewhere | 109 | min(pages * PAGE, size) hides an over count | drop it"}
    assert not spec.check(spec.reference.rstrip() + "\n" + extra[spec.id] + "\n").ok

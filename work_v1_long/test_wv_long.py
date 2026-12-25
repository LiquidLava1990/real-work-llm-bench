"""Tests for work_v1_long: the 24 work_v1 jobs at 14k, 40k and 121k, grown only by whole real files around each job."""
import hashlib
import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parent / "work_v1"
sys.path.insert(0, str(WORK))
import work_client as wc  # noqa: E402
import wv_scan  # noqa: E402

BANDS = {"14k": (13000, 15000), "40k": (38000, 42000), "121k": (118000, 124000)}
LIMIT = 131072
ANSWER = 1500


def manifest() -> dict:
    return json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))


def base() -> dict:
    return json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))


def built() -> list:
    return [length for length in BANDS if length in manifest()["lengths"]]


def test_the_short_set_is_named_and_unchanged() -> None:
    m = manifest()
    assert m["base_set"] == "work_v1"
    assert hashlib.sha256((WORK / "SHA256SUMS").read_bytes()).hexdigest() == m["base_sha256"]


@pytest.mark.parametrize("length", list(BANDS))
def test_same_24_jobs_in_the_band_and_under_the_limit(length: str) -> None:
    if length not in built():
        pytest.skip(f"{length} not built yet")
    rows = manifest()["lengths"][length]
    assert [r["job"] for r in rows] == [r["job"] for r in base()["lengths"]["4k"]]
    lo, hi = BANDS[length]
    for r in rows:
        assert lo <= r["tokens"] <= hi and r["tokens"] + ANSWER < LIMIT, (r["job"], r["tokens"])
    assert {r["depth"] for r in rows} == {"start", "middle", "end"}


@pytest.mark.parametrize("length", list(BANDS))
def test_prompts_load_hold_the_job_and_share_no_beginning(length: str) -> None:
    if length not in built():
        pytest.skip(f"{length} not built yet")
    cases, short = wc.load_cases(length, HERE), {c.job: c for c in wc.load_cases("4k", WORK)}
    heads = set()
    for c in cases:
        flat = json.dumps(c.messages[1:])
        heads.add(flat[:3000])
        ask = short[c.job].messages[-1]["content"].rsplit("\n\n", 1)[-1] if short[c.job].tools is None else ""
        assert json.dumps(ask)[1:-1] in flat, c.job
        texts = [m.get("content") or "" for m in c.messages]
        assert all(wv_scan.scan_text(t) == [] for t in texts), c.job
    assert len(heads) == len(cases)


def test_context_files_are_listed_clean_and_not_shared_within_a_length() -> None:
    taken = {ln.split("\t")[0]: ln.split("\t") for ln in (HERE / "TAKEN.tsv").read_text().splitlines()[1:]}
    for length in built():
        seen = set()
        for r in manifest()["lengths"][length]:
            assert not seen & set(r["files"]), r["job"]
            seen |= set(r["files"])
            assert all(taken[f][2] == "clean" for f in r["files"])


def test_sums_match() -> None:
    lines = (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    listed = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in lines}
    assert set(listed) == {p.relative_to(HERE).as_posix() for p in (HERE / "prompts").rglob("*.json")}
    assert all(hashlib.sha256((HERE / rel).read_bytes()).hexdigest() == d for rel, d in listed.items())

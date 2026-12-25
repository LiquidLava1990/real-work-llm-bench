import pathlib
import sys
import tempfile
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import law_check as law

FULL = "LAW: counts=1,2,4,8,12,16,24 prompts=work_v1"
assert law.problems(f'"""x\n{FULL}\n"""') == []
assert law.problems("LAW: counts=1,2,4,8,12,16 prompts=work_v1") == []
assert "missing: [24]" in law.problems("LAW: counts=1,2,4,8,12,16 prompts=work_v1 compare")[0]
assert "missing: [12, 16]" in law.problems("LAW: counts=1,2,4,8 prompts=work_v1")[0]
assert "prompts are race" in law.problems("LAW: counts=1,2,4,8,12,16,24 prompts=race")[0]
assert law.problems("no line at all") and law.problems("\n" * 80 + FULL)
with tempfile.TemporaryDirectory() as d:
    t = pathlib.Path(d, "e.tsv"); t.write_text("dswide12/runs/d8\tfault hunt\n", encoding="utf-8")
    assert law.exemption("/a/dswide12/runs/d8", t) == "fault hunt" and law.exemption("/a/dswide12/runs/d9", t) == ""
print("law check tests OK")

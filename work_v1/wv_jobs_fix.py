"""Fix jobs on our engine tools: the cause sits in another function than the failing check."""
from __future__ import annotations

from wv_fixkit import Fix

E = "engine/tools/"
ASK_CROSS = ("This test fails on our tree. The test is right. Find the real cause (it is not necessarily in the "
             "function that raises or returns the wrong value) and fix it there, without breaking the other tests "
             "of the module.")

SSE_REPORT = '''import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sse_check import check_anthropic


def ev(name, obj):
    return ["event: %s" % name, "data: %s" % json.dumps(obj), ""]


def test_tool_input_in_pieces():
    lines = ev("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 31}}})
    lines += ev("content_block_start", {"index": 0, "content_block": {"type": "tool_use", "name": "read_file"}})
    for part in ('{"path": "engine/src/', 'core/worker_pool.cpp", ', '"lines": [160, 190]}'):
        lines += ev("content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": part}})
    lines += ev("content_block_stop", {"index": 0})
    lines += ev("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 24}})
    lines += ev("message_stop", {"type": "message_stop"})
    res = check_anthropic(lines)
    want = {"path": "engine/src/core/worker_pool.cpp", "lines": [160, 190]}
    assert res.tool_calls == [{"name": "read_file", "input": want}]
'''

SSE_HIDDEN = '''import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "dsv41_serve"))
from sse_check import StreamError, check_anthropic


def ev(name, obj):
    return ["event: %s" % name, "data: %s" % json.dumps(obj), ""]


def stream(blocks):
    lines = ev("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 3}}})
    for index, name, parts in blocks:
        lines += ev("content_block_start", {"index": index, "content_block": {"type": "tool_use", "name": name}})
    for index, name, parts in blocks:
        for part in parts:
            lines += ev("content_block_delta", {"index": index,
                                                "delta": {"type": "input_json_delta", "partial_json": part}})
    for index, name, parts in blocks:
        lines += ev("content_block_stop", {"index": index})
    lines += ev("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}})
    return lines + ev("message_stop", {"type": "message_stop"})


def test_two_blocks_interleaved_keep_their_own_pieces():
    res = check_anthropic(stream([(0, "a", ['{"x": ', '1}']), (1, "b", ['{"y"', ': [2]}'])]))
    assert res.tool_calls == [{"name": "a", "input": {"x": 1}}, {"name": "b", "input": {"y": [2]}}]


def test_bad_tool_json_is_still_an_error():
    with pytest.raises(StreamError, match="tool input"):
        check_anthropic(stream([(0, "a", ['{"x": ', '1'])]))
'''

SSE = Fix(
    id="sse_tool_input", kind="fix_cross", module=E + "dsv41_serve/sse_check.py",
    tests=(E + "dsv41_serve/test_sse_check.py",), select=("tools/dsv41_serve/test_sse_check.py",),
    plant=(('blocks[obj.get("index")]["input"] += delta.get("partial_json", "")',
            'blocks[obj.get("index")]["input"] = delta.get("partial_json", "")'),),
    wrong=(('            res.tool_calls.append({"name": block.get("name"), "input": _json(block["input"] or "{}", '
            '"tool input")})',
            '            raw = block["input"] or "{}"\n            try:\n                parsed = json.loads(raw)\n'
            '            except ValueError:\n                parsed = {"partial_json": raw}\n'
            '            res.tool_calls.append({"name": block.get("name"), "input": parsed})'),),
    focus=("_anthropic_delta", "check_anthropic"),
    why=("The input of a tool_use block arrives as several input_json_delta events. _anthropic_delta stores each "
         "piece over the one before (=) instead of adding it (+=), so at content_block_stop only the last piece is "
         "left and _json rightly refuses it. The parse in _anthropic_event is correct; the fix is to accumulate."),
    why_wrong=("The stop handler is too strict: tool input may be partial, so parse it leniently and keep the raw "
               "text when it is not JSON."),
    task=ASK_CROSS, report=SSE_REPORT, report_at="tools/dsv41_serve/test_report.py", hidden=SSE_HIDDEN)

LEVER_HIDDEN = '''import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import lever_register as reg


def entry():
    return {"name": "BANZ_X", "status": {}, "judged": "no"}


def test_live_comes_first_whatever_the_names():
    rels = [{"name": "b1", "model": "m", "state": "candidate", "switches": {"BANZ_X": "2"}},
            {"name": "b9", "model": "m", "state": "live", "switches": {"BANZ_X": "1"}},
            {"name": "a0", "model": "m", "state": "previous", "switches": {"BANZ_X": "0"}}]
    assert [r["name"] for r in reg.ordered_releases(rels)] == ["b9", "b1"]


def test_candidates_keep_their_listed_order():
    rels = [{"name": "c2", "model": "m", "state": "candidate", "switches": {}},
            {"name": "c1", "model": "m", "state": "candidate", "switches": {}}]
    assert [r["name"] for r in reg.ordered_releases(rels)] == ["c2", "c1"]
'''

LEVER = Fix(
    id="lever_release_order", kind="fix_cross", module=E + "lever_register.py",
    tests=(E + "test_lever_register.py",),
    select=tuple(f"tools/test_lever_register.py::{c}" for c in ("SeedTests", "CheckTests", "CandidateTests",
                                                                 "EnvFileTests")),
    plant=(('return sorted(current, key=lambda r: 0 if r["state"] == "live" else 1)',
            'return sorted(current, key=lambda r: 0 if r["state"] == "candidate" else 1)'),),
    wrong=(('return sorted(current, key=lambda r: 0 if r["state"] == "candidate" else 1)',
            'return sorted(current, key=lambda r: r["name"])'),),
    focus=("apply_release", "ordered_releases"),
    part=("apply_release", "ordered_releases", "seed_entry", "seed", "new_entry", "blank_status", "apply_judgement",
          "web_index", "guess_models"),
    why=("apply_release keeps the first release that sets a switch and relies on live releases coming first. "
         "ordered_releases sorts candidates first, so candidate a2 claims BANZ_ALPHA_FAST (its value equals live, so "
         "it is even marked live) and the live release a1 is ignored: the reason names a2. Sort live first."),
    why_wrong="The releases should be applied in name order, so a1 comes before a2.",
    task=ASK_CROSS, hidden=LEVER_HIDDEN)

TICK_HIDDEN = '''import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import ds_tick_breakdown as bd

MASK = 2**32 - 1


def test_rows_out_of_time_order_across_the_wrap():
    clock = 2**32 - 300
    ops = [("TPC_b", 0, 400, 500), ("TPC_a", 0, 0, 100), ("MME_1", 0, 150, 350)]  # file order is not time order
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "device_b1_m0_s1.ticks"
        rows = ["1,0,1,%d,%s,%d,%d,%d" % (i, n, lane, (s + clock) & MASK, (e + clock) & MASK)
                for i, (n, lane, s, e) in enumerate(ops)]
        path.write_text("\\n".join(rows) + "\\n")
        got = bd.load_rank(path, {})
    assert [o.raw for o in got] == ["TPC_a", "MME_1", "TPC_b"]
    assert [o.end - o.start for o in got] == [100, 200, 100]
    assert got[2].start - got[0].start == 400


def test_unwrap_both_ways():
    assert bd.unwrap(5, 2**32 - 5) == 2**32 + 5
    assert bd.unwrap(2**32 - 5, 5) == -5
'''

TICK = Fix(
    id="tick_wrap_order", kind="fix_cross", module=E + "ds_tick_breakdown.py",
    tests=("engine/tests/test_ds_tick_breakdown.py",), select=("tests/test_ds_tick_breakdown.py",),
    plant=(("return ref + (((tick - ref + 2**31) & MASK) - 2**31)", "return ref + ((tick - ref) & MASK)"),),
    wrong=(('    ref = min(int(r[6]) for r in rows if r[6] != "0")', '    ref = int(rows[0][6])'),),
    focus=("unwrap", "load_rank"),
    part=("unwrap", "load_rank", "load_symbols", "ar_ops", "base_rank", "ar_offsets", "align", "coverage", "gaps"),
    why=("Card 3's counter wraps during the step. load_rank unwraps against the smallest stamp, which after a wrap is "
         "a post-wrap tick, so ops from before the wrap lie behind the reference. unwrap must map into a window "
         "of 2^31 on both sides of ref; the masked difference only looks forward, so pre-wrap ops land 86 s late."),
    why_wrong="Unwrap against the first row of the file instead of the smallest stamp, so every later tick is ahead.",
    task=ASK_CROSS, hidden=TICK_HIDDEN)

CHAIN_GATE = '''import subprocess
import sys


def test_real_suite():
    run = subprocess.run([sys.executable, "-I", "tests/test_chain_hazard_check.py", "/tmp/cht"], capture_output=True,
                         text=True, cwd="/w")
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-2000:]
'''

CHAIN_HEAD = '''import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import chain_hazard_check as ch

TABLE = {"0x1000": {"name": "unpack", "writes": [1]}}


def explicit(eng, slot, mask, ranges):
    op = {"eng": eng, "explicit": True, "slot": slot, "mask": mask, "signal": True, "ranges": ranges}
    return op | ({"kernel": "0x1000"} if eng == "tpc" else {})


def tpc_rw(src, dst):
    return [{"lo": src[0], "hi": src[1], "arg": 0, "use": "?", "exact": True},
            {"lo": dst[0], "hi": dst[1], "arg": 1, "use": "?", "exact": True}]


def mme_w(dst):
    return [{"lo": 0, "hi": 100, "use": "r", "exact": True}, {"lo": dst[0], "hi": dst[1], "use": "w", "exact": True}]


def verdict(*ops):
    return ch.check_chain({"chain": 7, "sob_reset": True, "ops": list(ops)}, TABLE).verdict
'''

SIGNAL_REPORT = CHAIN_HEAD + '''

def test_explicit_mme_slot_orders_its_reader():
    """MME op on explicit SOB slot 2 writes [300, 400); the TPC reader waits on exactly that MME slot."""
    assert verdict(explicit("mme", 2, 0, mme_w((300, 400))), explicit("tpc", 0, 1 << 18, tpc_rw((300, 400), (500, 600)))) == "PASS"
'''

SIGNAL_HIDDEN = CHAIN_HEAD + '''

def test_tpc_slot_does_not_satisfy_an_mme_wait():
    w = explicit("tpc", 2, 0, tpc_rw((0, 100), (300, 400)))
    assert verdict(w, explicit("tpc", 0, 1 << 18, tpc_rw((300, 400), (500, 600)))) == "FAIL"
    assert verdict(w, explicit("tpc", 0, 1 << 2, tpc_rw((300, 400), (500, 600)))) == "PASS"


def test_mme_slot_does_not_satisfy_a_tpc_wait():
    assert verdict(explicit("mme", 2, 0, mme_w((300, 400))), explicit("tpc", 0, 1 << 2, tpc_rw((300, 400), (500, 600)))) == "FAIL"
''' + CHAIN_GATE.split("\n", 3)[3]

CHAIN_ASK = ("Our offline hazard check of recorded chains gives a wrong verdict on this chain. The test is right. "
             "Find the real cause and fix it there, without breaking the module's own suite "
             "(tests/test_chain_hazard_check.py).")

SIGNAL = Fix(
    id="chain_explicit_slot", kind="fix_cross", module=E + "chain_hazard_check.py",
    tests=("engine/tests/test_chain_hazard_check.py",), select=(), support=(E + "kernel_writes.json",),
    plant=(('return 1 << (int(op.get("slot", 0)) + (0 if tpc_engine(op) else 16))',
            'return 1 << int(op.get("slot", 0))'),),
    wrong=(('return int(op.get("mask", 0)) if op.get("explicit") else WAIT_MASK[op.get("wait", "all")]',
            'mask = int(op.get("mask", 0))\n    return (mask | (mask >> 16)) if op.get("explicit") else '
            'WAIT_MASK[op.get("wait", "all")]'),),
    focus=("signal_bit", "wait_mask"),
    part=("tpc_engine", "signal_bit", "signals", "wait_mask", "orders", "uses", "clash", "check_chain"),
    why=("SOB slots 0..15 are TPC and 16..23 MME. An explicit op names its slot within its engine group, so an MME op "
         "on slot 2 signals bit 18. signal_bit drops the +16 for MME, the MME write signals bit 2, and the reader's "
         "explicit wait on bit 18 matches nothing: orders() finds no edge and check_chain reports a RAW."),
    why_wrong="Explicit masks are written per engine, so fold the MME half of the wait mask onto the TPC half.",
    task=CHAIN_ASK, report=SIGNAL_REPORT, hidden=SIGNAL_HIDDEN)

ROWS_REPORT = '''import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import chain_hazard_check as ch


def test_read_in_the_last_row_of_gate_is_a_raw():
    """Gate writes 8 half rows (pitch 8192, row 4096); a read inside its last row comes after it unordered."""
    gate = (0, 7 * 8192 + 4096, "w", True, 8192, 4096)
    last_row_reader = (7 * 8192 + 100, 7 * 8192 + 200, "r", True, 0, 0)
    assert ch.clash(gate, last_row_reader) == ("RAW", True)
'''

ROWS = Fix(
    id="chain_strided_rows", kind="fix_cross", module=E + "chain_hazard_check.py",
    tests=("engine/tests/test_chain_hazard_check.py",), select=(), support=(E + "kernel_writes.json",),
    plant=(("return pitch, row, (s[1] - s[0] - row) // pitch + 1", "return pitch, row, (s[1] - s[0]) // pitch"),),
    wrong=(("    if not pa and not pb:\n        return True", "    if not pa or not pb:\n        return True"),),
    focus=("rows_of", "strided_meet"),
    part=("rows_of", "strided_meet", "same_pitch", "clash", "uses", "check_chain"),
    why=("A strided range lo..hi holds rows at lo + k * pitch of `row` bytes, the last ending at hi, so it has "
         "(hi - lo - row) // pitch + 1 rows. rows_of computes (hi - lo) // pitch, one row short whenever row < pitch, "
         "so strided_meet never looks at the last row and the read inside it is missed."),
    why_wrong="When one side is dense there is no row structure to compare: treat any hull overlap as a meet.",
    task=CHAIN_ASK, report=ROWS_REPORT, hidden=CHAIN_HEAD.split("TABLE")[0] + CHAIN_GATE.split("\n", 3)[3])

SPECS = [SSE, LEVER, TICK, SIGNAL, ROWS]

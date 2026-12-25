"""Write-tests jobs already written by release5 before the split (kept): judged by the planted faults they catch."""
from __future__ import annotations

from wv_testkit import Tests

E = "engine/tools/"

CMN_REF = '''import check_model_names as cmn


def test_count_names_counts_tokens_and_path():
    text = "int dsv4_attn = 0; // DeepSeek path\\nint qwen3 = glm;\\n"
    assert cmn.count_names("engine/src/x.cpp", text) == 4
    assert cmn.count_names("engine/src/core/dsv4_moe.cpp", "int a;") == 1
    assert cmn.count_names("engine/src/x.cpp", "int glmx_free;") == 1


def test_check_rise_fall_unlisted_and_gone():
    probs = cmn.check({"a.cpp": 3, "b.cpp": 1, "new.cpp": 2}, {"a.cpp": 3, "b.cpp": 2, "gone.cpp": 1})
    assert any(p.startswith("new.cpp") for p in probs)
    assert any(p.startswith("b.cpp") and "lower the list to 1" in p for p in probs)
    assert any(p.startswith("gone.cpp") for p in probs)
    assert not any(p.startswith("a.cpp") for p in probs)
    assert cmn.check({"a.cpp": 4}, {"a.cpp": 3})


def test_check_tools():
    found = {("engine/src/core/a.cpp", "tools/x.hpp")}
    listed = {("engine/src/core/a.cpp", "tools/x.hpp"): "moves to core/x.hpp", ("engine/src/core/b.cpp", "tools/y.hpp"): "y"}
    probs = cmn.check_tools(found, listed)
    assert len(probs) == 1 and "b.cpp" in probs[0] and "remove the line" in probs[0]
    assert "not on" in cmn.check_tools(found, {})[0]


def test_load_list(tmp_path):
    (tmp_path / "guards").mkdir()
    (tmp_path / "guards" / "model_name_exceptions.txt").write_text("# head\\n\\nengine/src/a.cpp 3\\n", encoding="utf-8")
    assert cmn.load_list(tmp_path) == {"engine/src/a.cpp": 3}


def test_split_totals():
    listed = {"engine/src/core/a.cpp": 2, "engine/include/banz/core/b.hpp": 1, "engine/src/x.cpp": 5}
    assert cmn.split_totals(listed) == (3, 5)
'''

CMN_WEAK = '''import check_model_names as cmn


def test_empty_lists_agree():
    assert cmn.check({}, {}) == []


def test_plain_code_names_nothing():
    assert cmn.count_names("engine/src/a.cpp", "int x = 0;") == 0
'''

CMN = Tests(
    id="tests_model_names", module=E + "check_model_names.py",
    mutants=(("path_match", (("(1 if MODEL.search(rel) else 0)", "(1 if MODEL.match(rel) else 0)"),)),
             ("lower_off_by_one", (("elif n < allowed[rel]:", "elif n < allowed[rel] - 1:"),)),
             ("tools_gone_kept", (('    problems += [f"{rel}: {inc}: on the list but not included any more: remove '
                                   'the line"\n                 for rel, inc in sorted(listed) if (rel, inc) not in '
                                   'found]\n', ""),)),
             ("whole_token", (("for t in TOKEN.findall(text) if MODEL.search(t)", "for t in TOKEN.findall(text) if "
                               "MODEL.fullmatch(t)"),))),
    focus=("count_names", "load_list", "check", "split_totals", "check_tools"),
    task=("Write the unit tests for the model name guard below: counting, the list file, the check messages (a new "
          "file, a count that rose, one that fell, a listed file that names nothing any more), the core and outside "
          "totals and the tools include list. They must pass on the module as it is and catch a regression in any "
          "of these rules."),
    ref_tests=CMN_REF, weak_tests=CMN_WEAK, related=(E + "lever_register.py",))

SSE_REF = '''import pytest

import sse_check as sc


def test_events_join_data_lines_and_flush_the_last_event():
    lines = ["event: a", "data: one", "data: two", "", "data: tail"]
    assert list(sc.sse_events(lines)) == [("a", "one\\ntwo"), (None, "tail")]


def test_usage_must_be_real_integers():
    good = ["data: {\\"choices\\": [{\\"delta\\": {\\"content\\": \\"x\\"}, \\"finish_reason\\": \\"stop\\"}]}", "",
            "data: {\\"choices\\": [], \\"usage\\": {\\"prompt_tokens\\": 3, \\"completion_tokens\\": 1}}", "",
            "data: [DONE]", ""]
    res = sc.check_openai(good)
    assert (res.text, res.stop_reason, res.input_tokens, res.output_tokens) == ("x", "stop", 3, 1)
    bad = [ln.replace("\\"completion_tokens\\": 1", "\\"completion_tokens\\": true") for ln in good]
    with pytest.raises(sc.StreamError):
        sc.check_openai(bad)
    with pytest.raises(sc.StreamError, match="usage"):
        sc.check_openai(good[:2] + good[4:])


def ev(name, data):
    return ["event: " + name, "data: " + data, ""]


def test_anthropic_blocks_must_close():
    lines = ev("message_start", "{\\"message\\": {\\"usage\\": {\\"input_tokens\\": 2}}}")
    lines += ev("content_block_start", "{\\"index\\": 0, \\"content_block\\": {\\"type\\": \\"text\\"}}")
    lines += ev("content_block_delta", "{\\"index\\": 0, \\"delta\\": {\\"type\\": \\"text_delta\\", \\"text\\": \\"hi\\"}}")
    tail = ev("message_delta", "{\\"delta\\": {\\"stop_reason\\": \\"end_turn\\"}, \\"usage\\": {\\"output_tokens\\": 1}}")
    tail += ev("message_stop", "{}")
    with pytest.raises(sc.StreamError, match="never stopped"):
        sc.check_anthropic(lines + tail)
    res = sc.check_anthropic(lines + ev("content_block_stop", "{\\"index\\": 0}") + tail)
    assert (res.text, res.stop_reason, res.output_tokens, res.input_tokens) == ("hi", "end_turn", 1, 2)
'''

SSE_WEAK = '''import sse_check as sc


def test_done_only_stream_is_refused():
    try:
        sc.check_openai(["data: [DONE]", ""])
    except sc.StreamError:
        return
    raise AssertionError("accepted")
'''

SSE_T = Tests(
    id="tests_sse_check", module=E + "dsv41_serve/sse_check.py",
    mutants=(("no_flush", (('            data.append(line[5:].lstrip())\n    if data:\n        yield event, "\\n".join(data)\n',
                             '            data.append(line[5:].lstrip())\n'),)),
             ("bool_int", (("return isinstance(v, int) and not isinstance(v, bool) and v >= 0",
                            "return isinstance(v, int) and v >= 0"),)),
             ("usage_optional", (('saw_usage = saw_usage or bool(obj.get("usage"))', "saw_usage = True"),)),
             ("join_flat", (('                yield event, "\\n".join(data)', '                yield event, "".join(data)'),)),
             ("blocks_open", (('    if blocks:\n        raise StreamError("content blocks never stopped: %r" % sorted(blocks))\n',
                               ""),))),
    focus=("sse_events", "_is_int", "check_anthropic", "check_openai"),
    task=("Write the unit tests for our strict SSE stream checker below (Anthropic and OpenAI streams): event "
          "framing, the usage rules, block balance and the end of stream rules. They must pass on the module as it "
          "is and catch a regression in any of these rules."),
    ref_tests=SSE_REF, weak_tests=SSE_WEAK, related=(E + "dsv41_serve/health_dsv41.py", E + "dsv41_serve/engram_resident.py"))

TICK_REF = '''import ds_tick_breakdown as bd


def op(start, end, raw="TPC_x", name=None, seg=0, index=0, lane=0, rank=0):
    return bd.Op(rank, seg, index, raw, name or raw, lane, start, end, 1)


def test_unwrap_is_a_window_on_both_sides():
    assert bd.unwrap(5, 2**32 - 5) == 2**32 + 5
    assert bd.unwrap(2**32 - 5, 5) == -5
    assert bd.unwrap(100, 50) == 100


def test_gaps_are_strict_idle_stretches():
    ops = [op(0, 10, index=0), op(10, 20, index=1), op(30, 40, index=2)]
    got = bd.gaps(ops, 5)
    assert [g[0] for g in got] == [10]
    assert got[0][1].index == 1 and got[0][2].index == 2


def test_coverage_splits_both_engines():
    ops = [op(0, 10, raw="TPC_a"), op(5, 15, raw="MME_b"), op(20, 30, raw="ROCE_AR_0")]
    c = bd.coverage(ops)
    assert (c["tpc"], c["both"], c["mme"], c["idle"], c["ar"], c["span"]) == (5, 5, 5, 5, 10, 30)


def test_closer_marks_use_the_end_of_the_matching_ops():
    ops = [op(0, 10, name="a"), op(12, 20, name="b"), op(21, 30, name="a")]
    assert bd.closer_marks(ops, ["a", "a"]) == [10, 30]


def test_base_rank_prefers_most_allreduce_then_lowest_number():
    ar = [op(0, 1, raw="ROCE_AR_0")]
    assert bd.base_rank({2: ar, 1: ar, 3: []}) == 1
    assert bd.base_rank({0: [], 1: []}) is None
'''

TICK_WEAK = '''import ds_tick_breakdown as bd


def test_constants():
    assert bd.TICKS_PER_US == 50.0


def test_ms():
    assert bd.ms(50_000) == 1.0
'''

TICK_T = Tests(
    id="tests_tick_breakdown", module=E + "ds_tick_breakdown.py",
    mutants=(("unwrap_forward", (("return ref + (((tick - ref + 2**31) & MASK) - 2**31)",
                                  "return ref + ((tick - ref) & MASK)"),)),
             ("gap_zero", (("if busy_until is not None and o.start > busy_until:",
                            "if busy_until is not None and o.start >= busy_until:"),)),
             ("both_as_tpc", (('            totals["both"] += tick - prev', '            totals["tpc"] += tick - prev'),)),
             ("marks_start", (("            marks.append(o.end)", "            marks.append(o.start)"),)),
             ("tie_high", (("best = max(sorted(counts), key=lambda r: counts[r], default=None)",
                            "best = max(sorted(counts, reverse=True), key=lambda r: counts[r], default=None)"),))),
    focus=("unwrap", "base_rank", "closer_marks", "coverage", "gaps"),
    task=("Write the unit tests for these helpers of our 4 card step breakdown (device tick snapshots): the 32 bit "
          "counter unwrap, the base card choice, round closer marks, engine coverage and idle gaps. They must pass "
          "on the module as it is and catch a regression in any of these rules."),
    ref_tests=TICK_REF, weak_tests=TICK_WEAK)

SPECS = [CMN, SSE_T, TICK_T]

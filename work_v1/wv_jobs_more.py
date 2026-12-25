"""release5 jobs after the split: test_repair (a changed test to make pass), tooluse (a fix as a Claude Code tool chat)
and cpp_fault (a race or memory fault in our C++ worker pool, judged under a sanitizer)."""
from __future__ import annotations

from wv_cppkit import CppFix
from wv_fixkit import Fix

E = "engine/tools/"
SSE_TEST = E + "dsv41_serve/test_sse_check.py"
ASK_TOOL = ("Tests of {name} fail after the last merge. Find the real cause (not necessarily where the error shows) "
            "and fix it there without breaking the other tests.")

N2_TEST = '''

def test_two_choices_finish_once_each():
    """n=2: each choice ends with its own finish_reason; stop_reason is choice 0's."""
    lines = o_chunk({"choices": [{"index": 0, "delta": {"content": "a"}}, {"index": 1, "delta": {"content": "b"}}]})
    lines += o_chunk({"choices": [{"index": 1, "delta": {}, "finish_reason": "length"}]})
    lines += o_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    lines += o_chunk({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}})
    res = check_openai(lines + ["data: [DONE]", ""])
    assert res.stop_reason == "stop"
'''

N2_REF = '''@dataclass
class StreamResult:
    text: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)
    stop_reason: str = ""
    output_tokens: int = 0
    input_tokens: int = 0
    finished: dict = field(default_factory=dict)  # choice index -> its finish_reason


def _openai_chunk(res, calls, obj):
    if "error" in obj:
        raise StreamError("in-stream error: %s" % json.dumps(obj)[:300])
    for choice in obj.get("choices") or []:
        delta = choice.get("delta") or {}
        res.text += delta.get("content") or ""
        res.reasoning += delta.get("reasoning_content") or delta.get("reasoning") or ""
        for tc in delta.get("tool_calls") or []:
            slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
            fn = tc.get("function") or {}
            slot["name"] += fn.get("name") or ""
            slot["arguments"] += fn.get("arguments") or ""
        if choice.get("finish_reason"):
            index = choice.get("index", 0)
            if index in res.finished:
                raise StreamError("finish_reason sent twice for choice %r" % index)
            res.finished[index] = choice["finish_reason"]
            res.stop_reason = res.finished.get(0) or next(iter(res.finished.values()))
    usage = obj.get("usage")
    if usage:
        if not (_is_int(usage.get("prompt_tokens")) and _is_int(usage.get("completion_tokens"))):
            raise StreamError("usage tokens are not non-negative integers: %r" % usage)
        res.input_tokens, res.output_tokens = usage["prompt_tokens"], usage["completion_tokens"]
'''

N2_HIDDEN = '''import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "dsv41_serve"))
from sse_check import StreamError, check_openai


def chunk(obj):
    return ["data: %s" % json.dumps(obj), ""]


def tail():
    return chunk({"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}) + ["data: [DONE]", ""]


def test_one_choice_finishing_twice_is_still_an_error():
    lines = chunk({"choices": [{"index": 1, "delta": {}, "finish_reason": "stop"}]})
    lines += chunk({"choices": [{"index": 1, "delta": {}, "finish_reason": "length"}]})
    with pytest.raises(StreamError, match="twice"):
        check_openai(lines + tail())


def test_choice_zero_wins_whatever_the_order():
    lines = chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})
    lines += chunk({"choices": [{"index": 1, "delta": {}, "finish_reason": "stop"}]})
    assert check_openai(lines + tail()).stop_reason == "length"
'''

N2 = Fix(
    id="sse_two_choices", kind="test_repair", module=E + "dsv41_serve/sse_check.py", tests=(SSE_TEST,),
    select=("tools/dsv41_serve/test_sse_check.py",), plant=(),
    related=(E + "dsv41_serve/health_dsv41.py", E + "dsv41_serve/engram_resident.py"),
    test_edits=((SSE_TEST, '\n\nif __name__ == "__main__":', N2_TEST + '\n\nif __name__ == "__main__":'),),
    wrong=(('        if choice.get("finish_reason"):\n            if res.stop_reason:\n                raise StreamError('
            '"finish_reason sent twice")\n            res.stop_reason = choice["finish_reason"]',
            '        if choice.get("finish_reason"):\n            if not res.stop_reason or choice.get("index", 0) == 0:\n'
            '                res.stop_reason = choice["finish_reason"]'),),
    focus=("_openai_chunk", "check_openai"), ref_code=N2_REF, hidden=N2_HIDDEN,
    why=("With n=2 every choice sends its own finish_reason, so the one-finish rule must hold per choice index, "
         "not per stream. Keep the finishes by index in the result, refuse a second finish of the same index, and "
         "report choice 0's reason as stop_reason (the first seen when choice 0 has none)."),
    why_wrong="The double finish check is wrong for several choices: drop it and keep choice 0's reason.",
    task=("We now serve n=2 (several choices per request) and test_sse_check.py got a new test for it, "
          "test_two_choices_finish_once_each, which fails. Change the module so the whole test file passes, "
          "without weakening any check the module makes on a stream."))

LEVER_TEST = E + "test_lever_register.py"
ENV_OLD = ('''        text = ('# c\\nexport BANZ_A=1\\nBANZ_B="${BANZ_B:-2}"\\nBANZ_A=3\\nOTHER=4\\n  export BANZ_C="x y"\\n'
                'BANZ_D=${BANZ_D:-on}  # tail\\n')
        self.assertEqual(reg.parse_env_text(text), {"BANZ_A": "3", "BANZ_B": "2", "BANZ_C": "x y", "BANZ_D": "on"})''')
ENV_NEW = ('''        text = ('# c\\nexport BANZ_A=1\\nBANZ_B="${BANZ_B:-2}"\\nBANZ_A=3\\nOTHER=4\\n  export BANZ_C="x y"\\n'
                'BANZ_D=${BANZ_D:-on}  # tail\\n: "${BANZ_E:=7}"\\nBANZ_F="keep #this"  # note\\nunset BANZ_A\\n'
                "export BANZ_G='a b' # q\\n")
        self.assertEqual(reg.parse_env_text(text), {"BANZ_B": "2", "BANZ_C": "x y", "BANZ_D": "on", "BANZ_E": "7",
                                                    "BANZ_F": "keep #this", "BANZ_G": "a b"})''')

ENV_REF = '''def _env_value(raw: str) -> str:
    """A quoted value is the text between its quotes (a # inside stays); else the text before a " #" comment."""
    raw = raw.strip()
    if raw[:1] in ("\\"", "'"):
        end = raw.find(raw[0], 1)
        if end > 0:
            return raw[1:end]
    return raw.split(" #", 1)[0].strip()


def parse_env_text(text: str) -> dict[str, str]:
    """BANZ_ settings of an env file or wrapper: export X=v, X=v, X="${X:-v}", : "${X:=v}", unset X; the last line
    wins."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        unset = re.match(r"^\\s*unset\\s+(BANZ_[A-Z0-9_]+)\\s*(#.*)?$", line)
        if unset:
            out.pop(unset.group(1), None)
            continue
        assign = re.match(r'^\\s*:\\s+"?\\$\\{(BANZ_[A-Z0-9_]+):=([^}]*)\\}"?\\s*(#.*)?$', line)
        if assign:
            out[assign.group(1)] = assign.group(2)
            continue
        match = ENV_LINE.match(line)
        if not match:
            continue
        value = _env_value(match.group(2))
        default = ENV_DEFAULT.match(value)
        out[match.group(1)] = default.group(2) if default else value
    return out
'''

ENV_HIDDEN = '''import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import lever_register as reg


def test_quote_char_in_the_comment_and_plain_values():
    text = 'BANZ_I="v" # it\\'s fine\\nBANZ_J=plain # c\\nexport BANZ_K="${BANZ_K:-a #b}"\\nunset BANZ_NONE\\n'
    assert reg.parse_env_text(text) == {"BANZ_I": "v", "BANZ_J": "plain", "BANZ_K": "a #b"}
'''

ENV = Fix(
    id="lever_env_forms", kind="test_repair", module=E + "lever_register.py", tests=(LEVER_TEST,),
    select=tuple(f"tools/test_lever_register.py::{c}" for c in ("EnvFileTests", "SeedTests", "CandidateTests")),
    plant=(), test_edits=((LEVER_TEST, ENV_OLD, ENV_NEW),),
    wrong=(('    for line in text.splitlines():\n        match = ENV_LINE.match(line)\n',
            '    for line in text.splitlines():\n        if line.strip().startswith("unset BANZ_"):\n'
            '            out.pop(line.split()[1], None)\n            continue\n'
            '        line = re.sub(r\'^\\s*:\\s+"?\\$\\{(BANZ_[A-Z0-9_]+):=([^}]*)\\}"?\', r"\\1=\\2", line)\n'
            '        match = ENV_LINE.match(line)\n'),),
    focus=("parse_env_text",), ref_code=ENV_REF, hidden=ENV_HIDDEN,
    part=("parse_env_text", "apply_release", "ordered_releases", "seed_entry", "new_entry", "blank_status"),
    why=("Three forms are new: `: \"${X:=v}\"` sets X, `unset X` removes it, and a quoted value may hold \" #\". The "
         "old code cut the comment before it unquoted, so \"keep #this\" became '\"keep'. Unquote first (the value is "
         "what stands between the quotes), only strip a comment from an unquoted value, and handle the two new "
         "line forms before ENV_LINE."),
    why_wrong="Add the unset and := forms in front of the existing parsing.",
    task=("Our release env files now use two more shell forms and quoted values with a # inside; test_env_lines in "
          "test_lever_register.py was extended for them and fails. Make the module pass it without breaking "
          "the other tests."))

CMN_HIDDEN = '''import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import check_model_names as guard


def test_a_model_folder_counts_once():
    assert guard.count_names("engine/src/dsv4/a.cpp", "int a;") == 1
    assert guard.count_names("engine/src/a_qwen.cpp", "int glm;") == 2
'''

CMN_TU = Fix(
    id="tool_model_name_path", kind="tooluse", module=E + "check_model_names.py",
    tests=(E + "test_check_model_names.py",),
    select=tuple(f"tools/test_check_model_names.py::{c}" for c in ("CountTests", "CheckTests", "SplitTests",
                                                                    "ToolsIncludeTests")),
    plant=(("(1 if MODEL.search(rel) else 0)", "(1 if MODEL.match(rel) else 0)"),),
    wrong=(("            n = count_names(rel, path.read_text(encoding=\"utf-8\", errors=\"replace\"))",
            "            n = count_names(rel, path.read_text(encoding=\"utf-8\", errors=\"replace\"))\n"
            "            n += 1 if MODEL.search(path.name) else 0"),),
    focus=("count_names", "scan"), hidden=CMN_HIDDEN, tooluse=True,
    why=("A file's count is its model word tokens plus 1 when its path names a model anywhere. count_names tests "
         "the path with MODEL.match, which only looks at the start of the path, and core paths start with engine/, "
         "so the path never counts and engine/src/dsv4_part.cpp drops out of the scan. Use MODEL.search."),
    why_wrong="scan should add the path count itself from the file name.",
    task=ASK_TOOL.format(name="tools/check_model_names.py"))

TC_REPORT = '''import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sse_check import check_openai


def chunk(obj):
    return ["data: %s" % json.dumps(obj), ""]


def call(index, arguments, ident=None, name=None):
    tc = {"index": index, "function": {"arguments": arguments}}
    tc |= {"id": ident, "type": "function"} if ident else {}
    tc["function"] |= {"name": name} if name else {}
    return tc


def test_two_parallel_tool_calls_in_pieces():
    lines = chunk({"choices": [{"index": 0, "delta": {"tool_calls": [call(0, "", "call_a", "read_file"),
                                                                      call(1, "", "call_b", "run_tests")]}}]})
    for tc in (call(0, '{"path": '), call(1, '{"select": ["tests/a.py"]}'), call(0, '"engine/src/core/x.cpp"}')):
        lines += chunk({"choices": [{"index": 0, "delta": {"tool_calls": [tc]}}]})
    lines += chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
    lines += chunk({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 20}})
    res = check_openai(lines + ["data: [DONE]", ""])
    assert res.tool_calls == [{"name": "read_file", "input": {"path": "engine/src/core/x.cpp"}},
                              {"name": "run_tests", "input": {"select": ["tests/a.py"]}}]
'''

TC_TU = Fix(
    id="tool_openai_calls", kind="tooluse", module=E + "dsv41_serve/sse_check.py", tests=(SSE_TEST,),
    select=("tools/dsv41_serve/test_sse_check.py",),
    plant=(('slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})',
            'slot = calls.setdefault(tc.get("id", len(calls)), {"name": "", "arguments": ""})'),),
    wrong=(('    res.tool_calls = [{"name": c["name"], "input": _json(c["arguments"] or "{}", "tool arguments")}\n'
            '                      for _, c in sorted(calls.items())]',
            '    merged = []\n    for c in calls.values():\n        if c["name"] or not merged:\n'
            '            merged.append(dict(c))\n        else:\n            merged[-1]["arguments"] += c["arguments"]\n'
            '    res.tool_calls = [{"name": c["name"], "input": _json(c["arguments"] or "{}", "tool arguments")}\n'
            '                      for c in merged]'),),
    focus=("_openai_chunk",), report=TC_REPORT, report_at="tools/dsv41_serve/test_report.py",
    tooluse=True,
    why=("OpenAI streams a tool call in pieces; only the first piece carries the id and name, every piece carries the "
         "index. _openai_chunk keys the slots by id, so each later piece opens a new slot under a number, and "
         "check_openai then sorts string and int keys together and fails. Key the slots by index again."),
    why_wrong="Pieces without a name continue the call before them: merge them in check_openai.",
    task=ASK_TOOL.format(name="tools/dsv41_serve/sse_check.py"))

POOL_FILES = (("engine/engine/src/core/worker_pool.cpp", "worker_pool.cpp"),
              ("engine/engine/include/banz/core/worker_pool.hpp", "banz/core/worker_pool.hpp"),
              ("engine/engine/include/banz/core/watchdog.hpp", "banz/core/watchdog.hpp"),
              ("engine/engine/src/core/watchdog.cpp", "watchdog.cpp"),
              ("engine/engine/tests/test_core_worker_pool.cpp", "test.cpp"))
POOL = dict(target="engine/engine/src/core/worker_pool.cpp", files=POOL_FILES,
            build=("worker_pool.cpp", "watchdog.cpp", "test.cpp"), run=("./a.out", "20"))

RACE = CppFix(
    id="pool_job_race", sanitizer="thread", **POOL,
    plant=(("    Job job;\n    {\n        const std::lock_guard<std::mutex> lock(mu_);\n        job_ = Job{fn, "
            "std::min<uint32_t>(threads, workers() + 1u), chunks, ++gen_};\n        job  = job_;\n",
            "    Job job{fn, std::min<uint32_t>(threads, workers() + 1u), chunks, gen_ + 1u};\n    job_ = job;  // "
            "published early: a worker uses job_ only after claims_ carries the new generation\n    {\n"
            "        const std::lock_guard<std::mutex> lock(mu_);\n        gen_ = job.gen;\n"),),
    wrong=(("    job_ = job;  // published early: a worker uses job_ only after claims_ carries the new generation\n",
            "    job_ = job;  // published early: a worker uses job_ only after claims_ carries the new generation\n"
            "    std::atomic_thread_fence(std::memory_order_release);\n"),),
    focus=("WorkerPool::run_shares", "WorkerPool::unclaimed"),
    why=("run_shares writes job_ before it takes mu_, but workers read job_ under mu_ (the wait predicate calls "
         "unclaimed(), which reads job_.gen and job_.shares, and worker_loop copies job_). A worker that finishes the "
         "last job re-checks its predicate while the caller is already writing the next job: a data race on job_, "
         "and a worker can copy a half written Job. The claims_ generation does not help, the predicate reads job_ "
         "first. Build and publish the job, gen_ included, under mu_ as before."),
    why_wrong="Order the plain write before the claims_ store with a release fence.",
    task=("ThreadSanitizer stops our worker pool test after a change to run_shares. Find the race and fix it."))

STACK = CppFix(
    id="pool_inside_frame", sanitizer="address", **POOL,
    plant=(("    ~Enter() { t_inside = frame_.up; }", "    ~Enter() {}"),),
    wrong=(("    for (const InsideFrame* f = t_inside; f != nullptr; f = f->up) {\n        if (f->pool == pool) return "
            "true;\n    }\n    return false;", "    return t_inside != nullptr && t_inside->pool == pool;"),),
    focus=("inside", "Enter", "WorkerPool::run_share"),
    why=("Enter pushes a frame that lives on the caller's stack onto the thread's t_inside list. Its destructor no "
         "longer pops it, so after run_shares or run_share returns, t_inside points into a dead stack frame, and the "
         "next inside() walks it: stack use after return. It also leaves the thread marked as inside the pool, so a "
         "later top level run would run as one share. Restore t_inside = frame_.up in ~Enter."),
    why_wrong="inside() walks too far: only the innermost frame matters.",
    task="AddressSanitizer stops our worker pool test. Find the cause and fix it.")

SPECS = [N2, ENV, CMN_TU, TC_TU, RACE, STACK]

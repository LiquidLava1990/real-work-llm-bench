"""Tests for work_client2 (work_client plus the error frame, fault cells, repeated chats): the set's client every lane imports (server neutral, OpenAI chat stream)."""
import http.server
import json
import pathlib
import threading

import pytest

import work_client2 as wc


def case(job: str, n: int = 0) -> wc.Case:
    msgs = [{"role": "user", "content": f"job {job} {n}"}]
    return wc.Case(job=job, length="4k", messages=msgs, tools=None, sha256=wc.messages_sha(msgs, None),
                   judge="run")


def chat(job: str, first: float, end: float, tokens: int, events: int, prompt: int = 100) -> wc.Chat:
    return wc.Chat(job=job, sha256="s" + job, prompt_tokens=prompt, first_s=first, end_s=end, tokens=tokens,
                   events=events, finish="stop", text="x")


def test_sha_covers_messages_and_tools() -> None:
    m = [{"role": "user", "content": "a"}]
    assert wc.messages_sha(m, None) != wc.messages_sha(m, [{"type": "function"}])
    assert wc.messages_sha(m, None) == wc.messages_sha([{"content": "a", "role": "user"}], None)


def test_greedy_body_is_the_same_for_every_server() -> None:
    body = wc.request_body(case("a"), "m", 1500)
    assert body["temperature"] == 0 and body["max_tokens"] == 1500 and body["stream"] is True
    assert body["stream_options"] == {"include_usage": True} and "tools" not in body
    assert body["reasoning_effort"] == "high"


def test_cell_summary_numbers() -> None:
    chats = [chat("a", 1.0, 11.0, 501, 250), chat("b", 2.0, 12.0, 1001, 500), chat("c", 3.0, 23.0, 501, 501)]
    s = wc.cell_summary(chats)
    assert s["total_tps"] == pytest.approx(2003 / 23.0, abs=0.01)
    assert s["slowest"] == {"job": "c", "tps": pytest.approx(25.0)}
    assert s["first_word_s"] == {"first": 1.0, "middle": 2.0, "last": 3.0}
    assert s["words_per_step"] == pytest.approx((501 / 250 + 1001 / 500 + 501 / 501) / 3, abs=0.001)


def test_missing_cell_says_why() -> None:
    assert wc.missing_reason(16, 3000, places=8, context=32768) == "places 8"
    assert wc.missing_reason(4, 40000, places=8, context=32768) == "context 32768"
    assert wc.missing_reason(8, 30000, places=8, context=32768) is None


def report(label: str, sha: str = "s1", prompt: int = 100) -> dict:
    cell = {"count": 1, "chats": [{"job": "a", "sha256": sha, "prompt_tokens": prompt}], "total_tps": 50.0}
    return {"label": label, "length": "4k", "cells": [cell, {"count": 16, "missing": "places 8"}]}


def test_compare_passes_same_prompts_and_writes_missing_cells() -> None:
    rows = wc.compare([report("ours"), report("1222")])
    assert ("1222", 16, "missing: places 8") in [(r["label"], r["count"], r["value"]) for r in rows]


def test_compare_stops_on_a_prompt_difference() -> None:
    with pytest.raises(wc.Mismatch, match="sha256"):
        wc.compare([report("ours"), report("gr", sha="s2")])
    with pytest.raises(wc.Mismatch, match="prompt tokens"):
        wc.compare([report("ours"), report("gr", prompt=101)])


class Fake(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a) -> None:
        pass

    def do_GET(self) -> None:
        self._send(json.dumps({"data": [{"id": "fake-model"}]}).encode(), "application/json")

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append(body)
        words = ["Fix", " the", " bug", " now"]
        chunks = [{"choices": [{"delta": {"content": w}, "finish_reason": None}]} for w in words]
        chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        chunks.append({"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 8}})
        data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        self._send(data.encode(), "text/event-stream")

    def _send(self, data: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_run_against_a_fake_server(server: str) -> None:
    Fake.seen = []
    cases = [case("a"), case("b"), case("c")]
    rep = wc.run(server, "4k", cases, counts=(1, 3, 16), rounds=1, max_tokens=900, places=8, context=32768,
                 label="fake", judge=None)
    assert rep["model"] == "fake-model" and rep["label"] == "fake"
    three = [c for c in rep["cells"] if c["count"] == 3][0]
    assert [c["job"] for c in three["chats"]] == ["a", "b", "c"]
    assert three["chats"][0]["prompt_tokens"] == 42 and three["chats"][0]["tokens"] == 8
    assert three["chats"][1]["sha256"] == cases[1].sha256 and three["first_words"][0] == "Fix"
    assert [c for c in rep["cells"] if c["count"] == 16][0]["missing"] == "places 8"
    assert len(Fake.seen) == 4 and all(b["max_tokens"] == 900 for b in Fake.seen)


def test_count_above_the_set_is_refused(server: str) -> None:
    with pytest.raises(ValueError, match="2 cases"):
        wc.run(server, "4k", [case("a"), case("b")], counts=(4,), rounds=1, max_tokens=10, places=24,
               context=200000, label="x", judge=None)


def test_judge_counts_right_answers(server: str) -> None:
    rep = wc.run(server, "4k", [case("a"), case("b")], counts=(2,), rounds=1, max_tokens=10, places=24,
                 context=200000, label="x", judge=lambda job, text: job == "a")
    assert rep["cells"][0]["right"] == {"right": 1, "judged": 2}


def test_load_cases_checks_sha(tmp_path: pathlib.Path) -> None:
    msgs = [{"role": "user", "content": "hi"}]
    d = tmp_path / "prompts" / "4k"
    d.mkdir(parents=True)
    (d / "j1.json").write_text(json.dumps({"job": "j1", "judge": "run", "messages": msgs}), encoding="utf-8")
    sha = wc.messages_sha(msgs, None)
    (tmp_path / "manifest.json").write_text(json.dumps({"lengths": {"4k": [{"job": "j1", "sha256": sha}]}}),
                                            encoding="utf-8")
    assert [c.job for c in wc.load_cases("4k", tmp_path)] == ["j1"]
    (tmp_path / "manifest.json").write_text(json.dumps({"lengths": {"4k": [{"job": "j1", "sha256": "bad"}]}}),
                                            encoding="utf-8")
    with pytest.raises(wc.Mismatch):
        wc.load_cases("4k", tmp_path)


# ---- reltools 12-24: the error frame, fault cells, repeated chats (kq1b 4:12 PM: a failed step looked like a short answer) ----
ERROR_FRAME = {"error": {"message": "the 1214 runner's step failed: rank 3: CG timeout waiting for target=7", "type": "server_error"}}


class Modes(Fake):
    mode = "ok"

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        words = [{"choices": [{"delta": {"content": w}, "finish_reason": None}]} for w in ("Fix", " it")]
        end = [{"choices": [{"delta": {}, "finish_reason": "stop"}]},
               {"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 8}}]
        zero = [{"choices": [{"delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 0}}]
        chunks = {"ok": words + end, "error_mid": words + [ERROR_FRAME], "error_start": [ERROR_FRAME], "zero": zero,
                  "no_finish": words + end[1:], "error_after_tokens": words + end[:1] + [ERROR_FRAME, end[1]]}[Modes.mode]
        data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        self._send(data.encode(), "text/event-stream")


@pytest.fixture()
def modes():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Modes)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def cell_of(base: str, mode: str, n: int = 2) -> dict:
    Modes.mode = mode
    cases = [case("a"), case("b"), case("c")][:n]
    return wc.run(base, "4k", cases, counts=(n,), rounds=1, max_tokens=50, places=24, context=200000, label="x",
                  judge=None)["cells"][0]


def test_the_error_frame_is_kept_per_chat_printed_and_counted(modes: str, capsys) -> None:
    cell = cell_of(modes, "error_mid")
    assert all("CG timeout waiting for target=7" in c["error"] and c["error"].startswith("server_error: ") for c in cell["chats"])
    assert cell["errors"] == 2 and cell["fault"] is True and cell["total_tps"] is None
    out = capsys.readouterr().out
    assert out.count("ERROR chat") == 2 and "CG timeout waiting for target=7" in out and "FAULT cell of 2 chats" in out


def test_an_error_frame_with_tokens_and_a_finish_is_still_a_fault(modes: str) -> None:
    cell = cell_of(modes, "error_after_tokens")
    assert cell["chats"][0]["tokens"] == 8 and cell["chats"][0]["finish"] == "stop"
    assert cell["errors"] == 2 and cell["fault"] is True


def test_zero_tokens_and_a_missing_finish_are_faults_without_any_error_frame(modes: str) -> None:
    zero, no_finish = cell_of(modes, "zero"), cell_of(modes, "no_finish")
    assert zero["fault"] and zero["errors"] == 0 and all(f["why"] == "0 tokens" for f in zero["faults"])
    assert zero["total_tps"] is None
    assert no_finish["fault"] and all(f["why"] == "no finish" for f in no_finish["faults"])
    assert no_finish["total_tps"] is None


def test_a_clean_cell_keeps_its_speed_number_and_has_no_fault(modes: str) -> None:
    cell = cell_of(modes, "ok")
    assert cell["fault"] is False and cell["faults"] == [] and cell["errors"] == 0 and cell["total_tps"] > 0
    assert cell["chats"][0]["error"] == ""


def test_error_text_of_the_frame_shapes() -> None:
    assert wc.error_text({"error": {"message": "m", "type": "server_error"}}) == "server_error: m"
    assert wc.error_text({"error": {"message": "m"}}) == "m"
    assert wc.error_text({"error": "plain"}) == "plain"
    assert wc.error_text({"choices": [{"delta": {"content": "x"}}]}) == "" and wc.error_text({"error": None}) == ""


def test_repeated_chats_are_counted_from_the_log_and_are_a_fault() -> None:
    text = ("[info] chat continued after a runner restart (req_id=7 now 9, tokens kept=120)\n[info] other\n"
            "[info] chat continued after a runner restart (req_id=8 now 10, tokens kept=5)\n")
    assert wc.repeated_chats(text) == 2 and wc.repeated_chats("") == 0
    assert wc.repeat_faults(text) == ["2 chats repeated after a runner restart (req_id 7, 8): not a result"]
    assert wc.repeat_faults("[info] fine\n") == []

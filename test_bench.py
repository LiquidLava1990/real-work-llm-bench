"""Offline tests for real-work-llm-bench (SHA256 integrity, SSE runner, fault handling, compare, judges)."""
from __future__ import annotations

import http.server
import json
import pathlib
import sys
import threading

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "work_v1"))

import bench  # noqa: E402
import work_client2 as wc2  # noqa: E402
import wv_judge as jd  # noqa: E402


def test_verify_all_120_prompts_sha256_locked() -> None:
    counts = bench.verify_all_packs()
    assert counts == {"0k5": 24, "4k": 24, "14k": 24, "40k": 24, "121k": 24}


def test_run_and_compare_against_local_mock_openai_server(tmp_path: pathlib.Path) -> None:
    seen_models: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "mock-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_models.append(req["model"])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            frames = [
                {"choices": [{"delta": {"reasoning_content": "step1 "}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 512, "completion_tokens": 24}},
            ]
            for frame in frames:
                self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        rep_a = bench.run_benchmark(
            base_url=url, length="0k5", label="engine-a", counts=(1, 2),
            max_tokens=64, judge_mode="none",
        )
        rep_b = bench.run_benchmark(
            base_url=url, length="0k5", label="engine-b", counts=(1, 2),
            max_tokens=64, judge_mode="none",
        )
    finally:
        server.shutdown()
        server.server_close()

    assert seen_models == ["mock-model"] * 6
    assert rep_a["cells"][0]["total_tps"] > 0
    assert rep_a["cells"][1]["count"] == 2
    assert rep_a["cells"][1]["chats"][0]["sha256"] != rep_a["cells"][1]["chats"][1]["sha256"]

    table = bench.format_compare_table([rep_a, rep_b])
    assert "engine-a" in table and "engine-b" in table

    # Strict anti-cheat check: tampering with prompt sha256 must refuse comparison.
    bad = json.loads(json.dumps(rep_b))
    bad["cells"][0]["chats"][0]["sha256"] = "0" * 64
    with pytest.raises(wc2.Mismatch):
        bench.format_compare_table([rep_a, bad])


def test_local_python_and_sql_judges(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WORK_V1_JUDGE_MODE", "local")
    mod = "def add(a, b):\n    return a + b\n"
    test = "import m\n\ndef test_add():\n    assert m.add(2, 3) == 5\n"
    assert jd.run_python({"m.py": mod, "test_m.py": test}, ["test_m.py"]).ok
    assert not jd.run_python({"m.py": mod.replace("+", "-"), "test_m.py": test}, ["test_m.py"]).ok

    dbs = ["CREATE TABLE t(a INT, b TEXT); INSERT INTO t VALUES (1,'x'),(2,NULL),(2,'y');"]
    ref = "SELECT a, COUNT(b) FROM t GROUP BY a ORDER BY a"
    assert jd.run_sql(dbs, ref, "SELECT a, count(b) FROM t GROUP BY a ORDER BY a;", ordered=True).ok
    assert not jd.run_sql(dbs, ref, "SELECT a, COUNT(*) FROM t GROUP BY a ORDER BY a", ordered=True).ok

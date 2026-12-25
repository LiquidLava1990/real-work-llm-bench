# Real-Work LLM Benchmark (`work_v1` + `work_v1_long`)

An un-gameable, server-neutral OpenAI-compatible benchmark that measures **real concurrent coding-agent tokens/sec, tail latency, TTFT, and sandbox-executed correctness** across **24 unique hard software-engineering jobs** at **0.5K, 4K, 14K, 40K, and 121K** context lengths.

## Why This Benchmark Exists

Most local LLM benchmarks produce inflated numbers because they:
- Repeat the same short prompt across concurrent users (letting prefix caching fake the prefill speed).
- Use trivial synthetic prompts ("count to 500" or one-line math) that let speculative drafters hit artificially high acceptance rates.
- Skip grading answers (so broken quantization, truncated reasoning, or silent stream drops still print a high `tok/s`).

**`real-work-llm-bench` stops all three:**
1. **24 distinct real engineering jobs per length band (120 SHA256-locked prompts total):** Every concurrent user in a `1, 2, 4, 8, 12, 16, 24` concurrency cell runs a completely different real task — zero shared-prefix cheating.
2. **Real repository context at 0.5K, 4K, 14K, 40K, and 121K tokens:** Long-context bands embed real multi-file source trees (`work_v1/sources/`) with the target task placed at varying depths (start, middle, end).
3. **Executable sandbox grading (`18/24` jobs executed):** Python cross-function bug fixes, test writing against planted faults, C++ race/memory bugs compiled and executed under **ThreadSanitizer / AddressSanitizer**, SQL queries verified on hidden SQLite databases, multi-turn tool use, log root-cause analysis, spec conflict resolution, and code review. Every job is verified in `work_v1/PROOF.tsv` (reference answer passes, plausible wrong answer fails).
4. **Zero-tolerance fault accounting:** If ANY chat in a concurrency cell returns an HTTP/SSE error, emits `0` tokens, or drops without a clean finish reason (`stop`/`length`/`tool_calls`), the entire cell is marked **`FAULT`** with **no speed number**.
5. **Strict cross-engine comparison (`compare`):** Refuses to compare two engines (`Mismatch`) if they did not run the exact same prompt SHA256s and prompt token counts.

## Quickstart

Requires **Python 3.10+** (zero third-party dependencies for running benchmarks; optional Docker for sandboxed C++/Python answer grading).

### 1. Verify Prompt Integrity (All 120 Prompts)

```bash
python3 bench.py verify
```

### 2. Run Against Any OpenAI-Compatible Server

Works out of the box with **vLLM, SGLang, llama.cpp, TensorRT-LLM, GaudiRun, Banz F1, Ollama**, or any `/v1/chat/completions` endpoint:

```bash
# Fast 4K real-work sweep at 1, 2, 4, 8, 12, 16 concurrent chats (no judge)
python3 bench.py run http://127.0.0.1:8000 \
  --length 4k \
  --counts 1,2,4,8,12,16 \
  --max-tokens 1500 \
  --effort high \
  --judge none \
  --label my-engine \
  --out results_4k.json

# Hard 14K or 40K long-context concurrency sweep
python3 bench.py run http://127.0.0.1:8000 \
  --length 14k \
  --counts 1,2,4,8,12,16 \
  --judge none \
  --label my-engine-14k \
  --out results_14k.json
```

For non-reasoning endpoints that reject `reasoning_effort`, pass `--effort none`. For authenticated endpoints, pass `--api-key <key>` or export `OPENAI_API_KEY`.

### 3. Enable Real Executable Grading (Recommended)

Build the zero-network judge image once (~10 seconds):

```bash
docker build -f Dockerfile.judge -t real-work-judge:latest .
```

Then run with `--judge docker` (default):

```bash
python3 bench.py run http://127.0.0.1:8000 \
  --length 4k \
  --counts 1,2,4,8,12,16 \
  --max-tokens 4500 \
  --judge docker \
  --label my-engine-graded \
  --out results_graded.json
```

> **Note:** Reasoning models often spend 800–2,000 tokens thinking before writing final code. Use `--max-tokens 4500` when grading reasoning models so answers are not truncated mid-thought.

### 4. Compare Two Engines Fairly

```bash
python3 bench.py compare engine_a.json engine_b.json
```

`compare` enforces identical prompt SHA256s and reported prompt token counts across every job before printing the side-by-side table.

## Reported Metrics

| Metric | Definition |
|---|---|
| **Total tok/s** | Sum of completion tokens across all concurrent chats divided by wall-clock time to the last chat finishing (includes prefill + decode). Set to `FAULT` if any chat errors or drops. |
| **Slowest Chat** | Decode tok/s (`(tokens - 1) / (end_s - first_s)`) of the slowest individual chat in the concurrent batch — exposes scheduler starvation and batching unfairness. |
| **TTFT First / Mid / Last** | Time to first streamed token (seconds) for the first, middle, and last chat in the concurrent batch. |
| **Tok/Step** | Mean completion tokens per streamed SSE chunk (reflects speculative decode acceptance on step-streamed servers). |
| **Graded** | `right / judged` executable sandbox verdicts across the batch. |

## Repository Layout

- `bench.py` — Unified zero-dependency CLI (`verify`, `run`, `compare`) covering all 5 context lengths.
- `work_v1/` — SHA256-locked `0k5` and `4k` prompt packs (`48` prompts), `manifest.json`, `SHA256SUMS`, `PROOF.tsv`, `TAKEN.tsv`, `sources/`, `given/`, sandbox grader (`wv_judge.py`), and core clients (`work_client.py`, `work_client2.py`).
- `work_v1_long/` — SHA256-locked `14k`, `40k`, and `121k` long-context prompt packs (`72` prompts), `manifest.json`, `SHA256SUMS`, and `TAKEN.tsv`.
- `Dockerfile.judge` — Network-isolated Python + `g++` (TSan/ASan) judge container.
- `test_bench.py` — Offline self-tests for SHA256 integrity, SSE runner, fault detection, comparison mismatch guards, and judges.

## Integrity Rule

**Never edit files inside `work_v1/prompts/` or `work_v1_long/prompts/` in place.** Any prompt change belongs in a new version (`work_v2`) so published numbers remain permanently comparable by SHA256.

## License

Apache-2.0 (see [LICENSE](LICENSE)).

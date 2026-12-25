"""Build work_v1: sources, the failing runs, prompts at each length, manifest.json, SHA256SUMS, TAKEN.tsv, PROOF.tsv.

  <python with tokenizers> -I wv_build.py [lengths ...]     default: 0k5 4k
Sources are copied from our trees (wv_sources) and scanned (wv_scan); a finding stops the build. Prompt lengths are
real tokens of the DeepSeek V4.1 tokenizer over every message text (and the tool definitions); optional pieces go in,
in order, while the prompt stays under the length's target. PROOF.tsv: each job's reference passes its check and the
planted wrong answer fails it.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import wv_scan  # noqa: E402
import wv_sources  # noqa: E402

TOKENIZER = pathlib.Path("/mnt/data2/models/DeepSeek-V4.1-Flash-1214/tokenizer.json")
TARGET = {"0k5": 700, "4k": 4300, "14k": 14000, "40k": 40000, "121k": 121000}
WORKERS = 6


def take_sources(rels: list[str]) -> list[str]:
    """Copy and scan every source; TAKEN.tsv rows. A finding stops the build."""
    rows, bad = ["source\tsha256\tscan\torigin"], []
    for rel in sorted(set(rels)):
        data = wv_sources.read(rel)
        found = wv_scan.scan_text(data.decode("utf-8"))
        bad += [f"{rel}:{f.line} {f.kind} {f.text!r}" for f in found]
        (HERE / "sources" / rel).parent.mkdir(parents=True, exist_ok=True)
        (HERE / "sources" / rel).write_bytes(data)
        rows.append(f"{rel}\t{hashlib.sha256(data).hexdigest()}\t{'clean' if not found else 'FOUND'}\t"
                    f"{wv_sources.origin(rel)}")
    if bad:
        raise SystemExit("sources with findings (take other files):\n" + "\n".join(bad))
    return rows


def write_givens(specs: list) -> None:
    import wv_cppkit
    import wv_fixkit
    kits = {wv_fixkit.Fix: wv_fixkit.write_given, wv_cppkit.CppFix: wv_cppkit.write_given}
    todo = [(kits[type(s)], s) for s in specs if type(s) in kits]
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda kv: kv[0](kv[1], HERE / "given"), todo))


class Counter:
    def __init__(self) -> None:
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(TOKENIZER))

    def messages(self, messages: list, tools) -> int:
        texts = [m.get("content") or "" for m in messages] + [json.dumps(m["tool_calls"]) for m in messages
                                                              if m.get("tool_calls")]
        texts += [json.dumps(tools)] if tools else []
        return sum(len(self.tok.encode(t, add_special_tokens=False).ids) for t in texts) + 4 * len(messages)


def render(job, chosen: list) -> tuple:
    import wv_jobs
    if job.tool_chat is not None:
        return job.tool_chat(chosen)
    return [{"role": "system", "content": wv_jobs.SYSTEM},
            {"role": "user", "content": "\n\n".join(p.render() for p in chosen) + "\n\n" + job.ask}], None


def chat_of(job, length: str, count: Counter) -> tuple:
    """(messages, tools, tokens): essential pieces always, optional ones while under the target."""
    chosen = []
    for piece in job.pieces(length):
        if piece.essential or count.messages(*render(job, chosen + [piece])) <= TARGET[length]:
            chosen = chosen + [piece]
    messages, tools = render(job, chosen)
    return messages, tools, count.messages(messages, tools)


def write_prompts(jobs: list, lengths: list[str]) -> dict:
    import work_client
    count, out = Counter(), {}
    for length in lengths:
        rows = []
        (HERE / "prompts" / length).mkdir(parents=True, exist_ok=True)
        for job in jobs:
            messages, tools, tokens = chat_of(job, length, count)
            data = {"job": job.id, "kind": job.kind, "judge": job.judge, "length": length, "messages": messages}
            data |= {"tools": tools} if tools else {}
            (HERE / "prompts" / length / f"{job.id}.json").write_bytes(json.dumps(data, indent=1).encode("utf-8"))
            rows.append({"job": job.id, "kind": job.kind, "judge": job.judge, "tokens": tokens,
                         "sha256": work_client.messages_sha(messages, tools)})
        out[length] = rows
    return out


def write_sums() -> None:
    files = sorted(p for p in (HERE / "prompts").rglob("*.json"))
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE).as_posix()}" for p in files]
    (HERE / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def proof(job) -> str:
    good, bad = job.check(job.reference), job.check(job.wrong)
    return f"{job.id}\t{job.kind}\t{job.judge}\t{'pass' if good.ok else 'FAIL'}\t{'fails' if not bad.ok else 'PASSED'}"


def main(lengths: list[str]) -> int:
    import wv_jobs
    specs = wv_jobs.specs()
    taken = take_sources([rel for s in specs for rel in s.sources])
    (HERE / "TAKEN.tsv").write_bytes(("\n".join(taken) + "\n").encode("utf-8"))
    write_givens(specs)
    jobs = [s.job() for s in specs]
    old = json.loads((HERE / "manifest.json").read_text()) if (HERE / "manifest.json").exists() else {}
    lens = old.get("lengths", {}) | write_prompts(jobs, lengths)
    manifest = {"set": "work_v1", "tokenizer": str(TOKENIZER), "lengths": lens}
    (HERE / "manifest.json").write_bytes(json.dumps(manifest, indent=1).encode("utf-8"))
    write_sums()
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(proof, jobs))
    (HERE / "PROOF.tsv").write_bytes(("job\tkind\tjudge\treference\tplanted wrong\n" + "\n".join(rows) + "\n").encode())
    print("\n".join(rows))
    return 0 if all(r.endswith("pass\tfails") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["0k5", "4k"]))

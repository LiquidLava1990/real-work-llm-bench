"""Build work_v1_long: the 24 work_v1 jobs at 14k, 40k and 121k tokens, grown only by whole real files around each job.

  <python with tokenizers> -I wv_long.py 14k 40k [121k]
Each job keeps its 4k prompt (same pieces, same question, same judge and reference) and gets its own whole files of
our engine tree (pinned commit, scanned clean, never shared by two jobs of a length), the nearest folders first. The
job's own part sits at the start, the middle or the end of the files (by job order), so no two chats share a
beginning. work_v1 is read only.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parent / "work_v1"
sys.path.insert(0, str(WORK))
sys.dont_write_bytecode = True

import work_client  # noqa: E402
import wv_build  # noqa: E402
import wv_jobs  # noqa: E402
import wv_scan  # noqa: E402
import wv_sources  # noqa: E402

BANDS = {"14k": (13000, 15000), "40k": (38000, 42000), "121k": (118000, 124000)}
AIM = {"14k": 14000, "40k": 40000, "121k": 121000}
DEPTHS = ("start", "middle", "end")
SUFFIX = {".py": "python", ".cpp": "cpp", ".hpp": "cpp", ".h": "cpp", ".c": "c", ".cc": "cpp", ".inc": "cpp",
          ".md": "", ".sh": "bash", ".cmake": "cmake", ".rs": "rust"}
SIZES = (1500, 120000)
TREE = "engine"
SPECIAL = ("<think>", "</think>", "<\uff5c", "<|", "|>", "\u2581of\u2581sentence", "<tool_call>", "</tool_call>")


def pool(used: set) -> list[tuple[str, int]]:
    """(source rel, bytes) of the engine tree files that can grow a prompt, in a stable mixed order."""
    kind, folder, commit = wv_sources.TREES[TREE]
    out = subprocess.run(["git", "-C", str(folder), "ls-tree", "-r", "-l", commit], check=True, capture_output=True,
                         text=True).stdout
    rows = [line.split(None, 4) for line in out.splitlines()]
    files = [(f"{TREE}/{r[4]}", int(r[3])) for r in rows if r[1] == "blob" and r[3] != "-"
             and pathlib.PurePosixPath(r[4]).suffix in SUFFIX and SIZES[0] <= int(r[3]) <= SIZES[1]]
    return sorted((f for f in files if f[0] not in used), key=lambda f: hashlib.sha256(f[0].encode()).hexdigest())


def near(job, rel: str) -> int:
    """0 when the file shares the job's folder, 1 its top folder, 2 else."""
    home = pathlib.PurePosixPath(job.sources[0]).parts
    parts = pathlib.PurePosixPath(rel).parts
    return 0 if parts[:-1] == home[:-1] else 1 if parts[:2] == home[:2] else 2


class Files:
    """Text, tokens and scan of each pool file, read once."""

    def __init__(self, count: wv_build.Counter) -> None:
        self.count, self.cache, self.rejected = count, {}, {}

    def get(self, rel: str):
        if rel not in self.cache and rel not in self.rejected:
            try:
                text = wv_sources.read(rel).decode("utf-8")
            except UnicodeDecodeError:
                self.rejected[rel] = "not utf-8"
                return None
            special = next((s for s in SPECIAL if s in text), None)
            if special:  # chat frame tokens inside a file: two engines render them differently
                self.rejected[rel] = f"special token text {special!r}"
                return None
            found = wv_scan.scan_text(text)
            if found:
                self.rejected[rel] = f"{found[0].kind} line {found[0].line}"
                return None
            self.cache[rel] = (text, len(self.count.tok.encode(text, add_special_tokens=False).ids) + 12)
        return self.cache.get(rel)


def assign(jobs: list, files: Files, rels: list, need: int) -> dict:
    """job id -> its own files (nearest first), about `need` tokens each; no file goes to two jobs."""
    taken, out = set(), {}
    for job in jobs:
        mine, total = [], 0
        for rel, _ in sorted(rels, key=lambda f: near(job, f[0])):
            if total >= need:
                break
            got = None if rel in taken else files.get(rel)
            if got and total + got[1] <= need + 6000:
                mine.append(rel)
                taken.add(rel)
                total += got[1]
        out[job.id] = mine
    return out


def piece(rel: str, text: str) -> wv_jobs.Piece:
    path = rel.split("/", 1)[1]
    return wv_jobs.Piece(f"Repository file ./{path}:", text, SUFFIX[pathlib.PurePosixPath(path).suffix])


def place(own: list, extra: list, depth: str) -> list:
    if depth == "start":
        return own + extra
    if depth == "end":
        return extra + own
    return extra[:len(extra) // 2] + own + extra[len(extra) // 2:]


def chosen_4k(job, count: wv_build.Counter) -> list:
    """The pieces work_v1 put in the job's 4k prompt (same rule as wv_build.chat_of)."""
    chosen = []
    for p in job.pieces("4k"):
        if p.essential or count.messages(*wv_build.render(job, chosen + [p])) <= wv_build.TARGET["4k"]:
            chosen = chosen + [p]
    return chosen


def fit(job, own: list, mine: list, spare: list, files: Files, length: str, depth: str,
        count: wv_build.Counter) -> tuple:
    """(messages, tools, tokens, files used) inside the length's band: whole files in the job's order, then trimmed
    or grown one file at a time on the exact count."""
    lo, hi = BANDS[length]
    base = count.messages(*wv_build.render(job, own))
    use, total = [], base
    for rel in mine:
        if total + files.get(rel)[1] <= AIM[length]:
            use.append(rel)
            total += files.get(rel)[1]
    for _ in range(12):
        msgs, tools = wv_build.render(job, place(own, [piece(r, files.get(r)[0]) for r in use], depth))
        tokens = count.messages(msgs, tools)
        if lo <= tokens <= hi:
            return msgs, tools, tokens, use
        if tokens > hi:
            use = use[:-1]
            continue
        room = [r for r in mine + spare if r not in use and files.get(r) and files.get(r)[1] <= hi - tokens]
        if not room:
            break
        best = max(room, key=lambda r: files.get(r)[1])
        use.append(best)
        if best in spare:
            spare.remove(best)  # a spare file serves one job of a length only
    raise SystemExit(f"{job.id} {length}: cannot fit the band with whole files (last {tokens})")


def write_length(jobs: list, length: str, plan: dict, files: Files, count: wv_build.Counter, spare: list) -> list:
    rows, spare = [], list(spare)
    (HERE / "prompts" / length).mkdir(parents=True, exist_ok=True)
    for i, job in enumerate(jobs):
        depth = DEPTHS[i % 3]
        msgs, tools, tokens, use = fit(job, chosen_4k(job, count), plan[job.id], spare, files, length, depth, count)
        data = {"job": job.id, "kind": job.kind, "judge": job.judge, "length": length, "depth": depth,
                "files": use, "messages": msgs} | ({"tools": tools} if tools else {})
        (HERE / "prompts" / length / f"{job.id}.json").write_bytes(json.dumps(data, indent=1).encode("utf-8"))
        rows.append({"job": job.id, "kind": job.kind, "judge": job.judge, "tokens": tokens, "depth": depth,
                     "files": use, "sha256": work_client.messages_sha(msgs, tools)})
    return rows


def write_meta(lengths: dict, files: Files) -> None:
    sums = sorted(p for p in (HERE / "prompts").rglob("*.json"))
    (HERE / "SHA256SUMS").write_bytes("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  "
                                              f"{p.relative_to(HERE).as_posix()}\n" for p in sums).encode())
    base_sha = hashlib.sha256((WORK / "SHA256SUMS").read_bytes()).hexdigest()
    manifest = {"set": "work_v1_long", "base_set": "work_v1", "base_sha256": base_sha,
                "tokenizer": str(wv_build.TOKENIZER), "lengths": lengths}
    (HERE / "manifest.json").write_bytes(json.dumps(manifest, indent=1).encode("utf-8"))
    used = sorted({f for rows in lengths.values() for r in rows for f in r["files"]})
    lines = ["source\tsha256\tscan\torigin"] + [
        f"{rel}\t{hashlib.sha256(files.get(rel)[0].encode()).hexdigest()}\tclean\t{wv_sources.origin(rel)}"
        for rel in used] + [f"{rel}\t-\trejected: {why}\t{wv_sources.origin(rel)}" for rel, why in
                            sorted(files.rejected.items())]
    (HERE / "TAKEN.tsv").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def main(lengths: list[str]) -> int:
    count, jobs = wv_build.Counter(), list(wv_jobs.JOBS)
    order = [r["job"] for r in json.loads((WORK / "manifest.json").read_text())["lengths"]["4k"]]
    jobs = sorted(jobs, key=lambda j: order.index(j.id))
    files = Files(count)
    rels = pool({s for j in jobs for s in j.sources})
    plan = assign(jobs, files, rels,
                  int(max(AIM[x] for x in lengths) * 1.5) + 8000)
    old = json.loads((HERE / "manifest.json").read_text())["lengths"] if (HERE / "manifest.json").exists() else {}
    for length in lengths:
        planned = {r for mine in plan.values() for r in mine}
        spare = [rel for rel, size in rels if rel not in planned and size <= 12000]
        old[length] = write_length(jobs, length, plan, files, count, spare)
        write_meta(old, files)
        print(length, min(r["tokens"] for r in old[length]), max(r["tokens"] for r in old[length]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["14k", "40k"]))

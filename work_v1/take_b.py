"""Take the sources of wv_jobs_b into sources/ the way wv_build does (wv_sources.read, wv_scan) and list them in
TAKEN.tsv (rows added once, same columns). A scan finding stops it.

  python3 -I take_b.py
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import wv_jobs  # noqa: E402,F401  (first: wv_jobs imports the job tables itself)
import wv_jobs_b  # noqa: E402
import wv_scan  # noqa: E402
import wv_sources  # noqa: E402


def main() -> int:
    taken = HERE / "TAKEN.tsv"
    lines = taken.read_text(encoding="utf-8").splitlines() if taken.exists() else ["source\tsha256\tscan\torigin"]
    listed = {line.split("\t", 1)[0] for line in lines[1:]}
    rels = sorted({r for s in wv_jobs_b.SPECS for r in s.sources})
    for rel in rels:
        data = wv_sources.read(rel)
        found = wv_scan.scan_text(data.decode("utf-8"))
        if found:
            print(f"{rel}: findings {[(f.kind, f.line, f.text) for f in found]}")
            return 1
        (HERE / "sources" / rel).parent.mkdir(parents=True, exist_ok=True)
        (HERE / "sources" / rel).write_bytes(data)
        if rel not in listed:
            lines.append(f"{rel}\t{hashlib.sha256(data).hexdigest()}\tclean\t{wv_sources.origin(rel)}")
        print(f"taken {rel}")
    taken.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

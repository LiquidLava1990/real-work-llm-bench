"""Where every file of work_v1 comes from: our own server trees, read only, copied once into sources/ by wv_build.

A source rel is <tree>/<path in the tree>; git trees are read at a pinned commit (git show), so a rebuild gives the same
bytes. TREES: tree -> (kind, folder, commit).
"""
from __future__ import annotations

import pathlib
import subprocess

DT = pathlib.Path("/mnt/data2/Deletable Test")
TREES = {
    "engine": ("git", DT / "speed4-core/base/src", "3c0aecd9db90ac454da19cbef302b081e9904705"),
    "release5": ("git", DT / "speed4-core/release5", "678b6a40905397c1818bcc0abbb7bf046b3995f9"),
    "orch": ("dir", DT / "speed4-orch", ""),
    "core": ("dir", DT / "speed4-core", ""),
}


def read(rel: str) -> bytes:
    """The bytes of a source rel from its tree."""
    tree, path = rel.split("/", 1)
    kind, folder, commit = TREES[tree]
    if kind == "git":
        return subprocess.run(["git", "-C", str(folder), "show", f"{commit}:{path}"], check=True,
                              capture_output=True).stdout
    return (folder / path).read_bytes()


def origin(rel: str) -> str:
    tree, path = rel.split("/", 1)
    kind, folder, commit = TREES[tree]
    return f"{folder}/{path}" + (f" @ {commit[:12]}" if commit else "")

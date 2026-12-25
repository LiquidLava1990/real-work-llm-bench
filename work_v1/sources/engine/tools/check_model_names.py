#!/usr/bin/env python3
"""Model name guard (NEW_MODEL_PLAN I.10): no model names in the core folders outside the add-on folders.

  check_model_names.py [--root TREE]           exit 1 when a core file names a model and is not on the list, or its
                                               count differs from the list (higher: a new name; lower: lower the list)
  check_model_names.py [--root TREE] --write   write guards/model_name_exceptions.txt from the tree as it is

Scanned: engine/src, engine/include, engine/parts/common, kernels/src, kernels/common and server/src (.c .cc .cpp .h
.hpp .inc .rs). Exempt: engine/addons/<model>/, kernels/addons/<model>/, server/src/addons/<model>/. A file's count
is the word tokens (code and comments) that match (?i)(deepseek|dsv4|qwen|glm), plus 1 when its path does. The list
holds `path count` lines; test_check_model_names.py holds the highest totals inside the core folders (engine/include/
banz/core, engine/src/core: the debt of moved files) and outside them, so both can only shrink. A core folder file may
include from tools/ only when guards/core_tools_includes.txt lists the include (`core file<TAB>include<TAB>what moves or
replaces it`); a new one fails, and a listed one that is gone must leave the list.
Stdlib only; run with python3 -I.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOTS = ("engine/src", "engine/include", "engine/parts/common", "kernels/src", "kernels/common", "server/src")
EXEMPT = ("engine/addons/", "kernels/addons/", "server/src/addons/")
SUFFIXES = (".c", ".cc", ".cpp", ".h", ".hpp", ".inc", ".rs")
MODEL = re.compile(r"(?i)(deepseek|dsv4|qwen|glm)")
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
LIST = pathlib.Path("guards") / "model_name_exceptions.txt"
CORE_DIRS = ("engine/include/banz/core/", "engine/src/core/")
TOOLS_LIST = pathlib.Path("guards") / "core_tools_includes.txt"
TOOLS_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]*\btools/[^"]*)"', re.MULTILINE)


def count_names(rel: str, text: str) -> int:
    return sum(1 for t in TOKEN.findall(text) if MODEL.search(t)) + (1 if MODEL.search(rel) else 0)


def scan(root: pathlib.Path) -> dict[str, int]:
    """Core files that name a model, with their counts."""
    found: dict[str, int] = {}
    for top in ROOTS:
        for path in sorted((root / top).rglob("*")) if (root / top).is_dir() else []:
            rel = path.relative_to(root).as_posix()
            if path.suffix not in SUFFIXES or not path.is_file() or rel.startswith(EXEMPT):
                continue
            n = count_names(rel, path.read_text(encoding="utf-8", errors="replace"))
            if n:
                found[rel] = n
    return found


def load_list(root: pathlib.Path) -> dict[str, int]:
    path = root / LIST
    if not path.is_file():
        return {}
    out: dict[str, int] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        rel, _, count = line.rpartition(" ")
        if not rel or not count.isdigit():
            raise ValueError(f"{path}:{number}: want `path count`, got {line!r}")
        out[rel] = int(count)
    return out


def check(found: dict[str, int], allowed: dict[str, int]) -> list[str]:
    problems = []
    for rel, n in sorted(found.items()):
        if rel not in allowed:
            problems.append(f"{rel}: names a model {n} times and is not on {LIST} (move it into an add-on folder)")
        elif n > allowed[rel]:
            problems.append(f"{rel}: {n} model names, the list allows {allowed[rel]} (the list can only shrink)")
        elif n < allowed[rel]:
            problems.append(f"{rel}: {n} model names, the list says {allowed[rel]}: lower the list to {n}")
    problems += [f"{rel}: on the list but names no model any more: remove the line" for rel in sorted(allowed)
                 if rel not in found]
    return problems


def split_totals(listed: dict[str, int]) -> tuple[int, int]:
    """(names inside the core folders, names outside them) of a list."""
    core = sum(n for rel, n in listed.items() if rel.startswith(CORE_DIRS))
    return core, sum(listed.values()) - core


def scan_tools_includes(root: pathlib.Path) -> set[tuple[str, str]]:
    """(core file, include text) of every include from tools/ in the core folders."""
    found: set[tuple[str, str]] = set()
    for top in CORE_DIRS:
        base = root / top
        for path in sorted(base.rglob("*")) if base.is_dir() else []:
            if path.suffix in SUFFIXES and path.is_file():
                rel = path.relative_to(root).as_posix()
                text = path.read_text(encoding="utf-8", errors="replace")
                found.update((rel, inc) for inc in TOOLS_INCLUDE.findall(text))
    return found


def load_tools_list(root: pathlib.Path) -> dict[tuple[str, str], str]:
    """(core file, include text) -> what moves or replaces it, from guards/core_tools_includes.txt."""
    path = root / TOOLS_LIST
    if not path.is_file():
        return {}
    out: dict[tuple[str, str], str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(f"{path}:{number}: want `core file<TAB>include<TAB>what replaces it`, got {line!r}")
        out[(parts[0], parts[1])] = parts[2].strip()
    return out


def check_tools(found: set[tuple[str, str]], listed: dict[tuple[str, str], str]) -> list[str]:
    problems = [f"{rel}: includes {inc} from tools/ and is not on {TOOLS_LIST} (move it or add a small core interface)"
                for rel, inc in sorted(found) if (rel, inc) not in listed]
    problems += [f"{rel}: {inc} is listed but names no replacement" for (rel, inc), why in sorted(listed.items())
                 if (rel, inc) in found and not why]
    problems += [f"{rel}: {inc}: on the list but not included any more: remove the line"
                 for rel, inc in sorted(listed) if (rel, inc) not in found]
    return problems


def write_list(root: pathlib.Path, found: dict[str, int]) -> pathlib.Path:
    path = root / LIST
    path.parent.mkdir(parents=True, exist_ok=True)
    head = "# Core files that still name a model: `path count` (tools/check_model_names.py). Only shrinks.\n"
    path.write_bytes((head + "".join(f"{rel} {n}\n" for rel, n in sorted(found.items()))).encode("utf-8"))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    try:
        found = scan(args.root)
        if args.write:
            print(f"written {write_list(args.root, found)}: {len(found)} files, total {sum(found.values())}")
            return 0
        problems = check(found, load_list(args.root))
        problems += check_tools(scan_tools_includes(args.root), load_tools_list(args.root))
    except (OSError, ValueError) as err:
        print(f"check_model_names: {type(err).__name__}: {err}")
        return 2
    for line in problems:
        print(line)
    core, outside = split_totals(found)
    print(f"{len(found)} core files name a model, total {sum(found.values())} (inside the core folders {core}, "
          f"outside {outside}); {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

"""Put an answer into a source file: the last code block of a language, then its functions in place by name.

Python: every top level def or class of the answer replaces the one of the same name (or is added at the end); its
imports are added after the file's last top level import when missing. C++: a definition `... Name::f(...) {` or
`class X {` of the answer replaces the one of the same name, braces matched; an unknown name is an error.
"""
from __future__ import annotations

import ast
import re

FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.DOTALL)
ALIASES = {"python": ("python", "py", "python3"), "sql": ("sql", "sqlite"), "cpp": ("cpp", "c++", "cc", "cxx")}
CPP_HEAD = re.compile(r"^(?:[\w:<>,*&~ \t]+?[ \t*&]+)?((?:\w+::)*~?\w+)\s*\([^;{]*?\)[^;{]*\{", re.MULTILINE)
CPP_CLASS = re.compile(r"^(?:class|struct)\s+(\w+)[^;{]*\{", re.MULTILINE)


class AnswerError(ValueError):
    """The answer has no usable code for this job."""


def code_block(text: str, language: str) -> str:
    """The last fenced block in `language` (or without a language) of the answer."""
    names = ALIASES.get(language, (language,))
    blocks = [body for tag, body in FENCE.findall(text) if tag.lower() in names or not tag]
    if not blocks:
        raise AnswerError(f"no ```{language} block in the answer")
    return blocks[-1]


def _parse(src: str, what: str) -> ast.Module:
    try:
        return ast.parse(src)
    except SyntaxError as exc:
        raise AnswerError(f"{what} does not parse: {exc}") from exc


def _spans(tree: ast.Module) -> dict[str, tuple[int, int]]:
    """name -> (first line, last line), 1 based, decorators included, of top level defs and classes."""
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out[node.name] = (first, node.end_lineno)
    return out


def _imports(tree: ast.Module, lines: list[str]) -> list[str]:
    return ["\n".join(lines[n.lineno - 1:n.end_lineno]) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]


def put_python(src: str, answer: str) -> str:
    """`src` with the answer's top level defs and classes in place and its missing imports added."""
    tree, new = _parse(src, "source"), _parse(answer, "answer")
    lines, alines = src.splitlines(), answer.splitlines()
    have, spans = set(_imports(tree, lines)), _spans(tree)
    added = []
    for name, (first, last) in sorted(_spans(new).items(), key=lambda kv: -spans.get(kv[0], (0, 0))[0]):
        body = alines[first - 1:last]
        if name in spans:
            a, b = spans[name]
            lines[a - 1:b] = body
        else:
            added.append("\n\n" + "\n".join(body))
    imports = [imp for imp in _imports(new, alines) if imp not in have]
    last_import = max([n.end_lineno for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))], default=0)
    lines[last_import:last_import] = imports
    out = "\n".join(lines) + "".join(added) + "\n"
    _parse(out, "the file with the answer in it")
    return out


def _brace_end(text: str, open_at: int) -> int:
    """Index after the brace that closes the one at `open_at` (strings and comments are not special here)."""
    depth = 0
    for i in range(open_at, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return i + 1
    raise AnswerError("unbalanced braces")


def _cpp_defs(text: str) -> dict[str, tuple[int, int]]:
    """name -> (start, end) of each function definition and class in the text."""
    out = {}
    for pattern in (CPP_CLASS, CPP_HEAD):
        for m in pattern.finditer(text):
            if m.group(1) in ("if", "for", "while", "switch", "return") or m.group(1) in out:
                continue
            end = _brace_end(text, m.end() - 1)
            if pattern is CPP_CLASS and text[end:end + 1] == ";":
                end += 1
            out[m.group(1)] = (m.start(), end)
    return {n: s for n, s in out.items() if not any(o != s and o[0] <= s[0] and s[1] <= o[1] for o in out.values())}


def put_cpp(src: str, answer: str) -> str:
    """`src` with each function or class the answer defines replaced by the answer's text."""
    defs, new = _cpp_defs(src), _cpp_defs(answer)
    if not new:
        raise AnswerError("no C++ function or class definition in the answer")
    unknown = sorted(set(new) - set(defs))
    if unknown:
        raise AnswerError(f"the answer defines {unknown}, which the file does not have")
    out = src
    for name in sorted(new, key=lambda n: -defs[n][0]):
        a, b = defs[name]
        out = out[:a] + answer[new[name][0]:new[name][1]] + out[b:]
    return out

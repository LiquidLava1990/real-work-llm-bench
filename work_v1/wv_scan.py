"""Scan a text taken into work_v1 for keys, passwords and tokens, person names, mail addresses and host addresses.

Any finding keeps the file out of the set (build refuses it); nothing is redacted, so every prompt is the real file.
NAMES holds the person and account names known on our machines; home folders count as names too.
"""
from __future__ import annotations

import dataclasses
import re

NAMES = ("beau", "liquidlava")
PATTERNS = (
    ("mail", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}")),
    ("key", re.compile(r"AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}"
                       r"|xox[abpors]-[A-Za-z0-9-]{8,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("secret", re.compile(r"(?i)\b(?:password|passwd|secret|api[_-]?key|access[_-]?key|auth[_-]?token)\b\s*[=:]\s*"
                          r"['\"]?[^\s'\"]{6,}|Bearer\s+[A-Za-z0-9._-]{16,}")),
    ("name", re.compile(r"(?i)\b(?:" + "|".join(NAMES) + r")\b|/home/\w+|C:\\Users\\\w+")),
    ("host", re.compile(r"\b(?!127\.0\.0\.1\b)(?!0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}\b")),
)


@dataclasses.dataclass(frozen=True)
class Finding:
    kind: str
    line: int
    text: str


def scan_text(text: str) -> list[Finding]:
    """Every finding in the text, by kind and line."""
    out = []
    for number, line in enumerate(text.splitlines(), 1):
        out += [Finding(kind, number, m.group(0)[:40]) for kind, pat in PATTERNS for m in pat.finditer(line)]
    return out

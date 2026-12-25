"""The release list of the release5 lane: a release is the live release's rc.env plus parts, each part one line of a
parts file (name, state, settings, proof, note), each written into rc.env as one block that can be deleted.

States: on (in the release), wait (named in rc.env as a comment, not set: its card result is open), off (left out).
A part that changes a key of the live release sets it once; the old value stays as a comment above it, so deleting the
part's block and un-commenting that line gives the release without the part.
"""
from __future__ import annotations

import dataclasses
import hashlib
import pathlib
import re

STATES = ("on", "wait", "off")
FOLDER_KEYS = ("RUNNER_BIN", "RUNNER_LIB_DIR", "TPC_DIR")
FOLDER_MARK = "@REL@"
KEY = re.compile(r"^[A-Z][A-Z0-9_]*$")
PART_HEAD = "# part "
BASE_NOTE = "# base value, back when part {name} is deleted: "


@dataclasses.dataclass(frozen=True)
class Part:
    name: str
    state: str
    env: dict[str, str]
    proof: str
    note: str


def read_env(text: str) -> dict[str, str]:
    """KEY=VALUE lines of an env file; comments and blank lines skipped."""
    pairs = (line.split("=", 1) for line in text.splitlines() if line and not line.startswith("#") and "=" in line)
    return {key: value for key, value in pairs}


def _settings(field: str, where: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in field.split():
        key, sep, value = item.partition("=")
        if not sep or not KEY.match(key) or not value:
            raise ValueError(f"{where}: setting {item!r} is not KEY=value")
        env[key] = value
    if not env:
        raise ValueError(f"{where}: no setting")
    return env


def parse_parts(text: str) -> list[Part]:
    """One part a line: name, state, settings (KEY=value, space separated), proof, note; tab separated."""
    parts: list[Part] = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        where = f"line {number}"
        if len(fields) != 5:
            raise ValueError(f"{where}: {len(fields)} fields, want name, state, settings, proof, note")
        name, state, field, proof, note = (f.strip() for f in fields)
        if state not in STATES:
            raise ValueError(f"{where}: state {state!r} is not one of {', '.join(STATES)}")
        if any(p.name == name for p in parts):
            raise ValueError(f"{where}: part {name} named twice")
        parts.append(Part(name, state, _settings(field, where), proof, note))
    return parts


def _check_clashes(parts: list[Part]) -> None:
    owner: dict[str, str] = {}
    for part in parts:
        for key in part.env:
            if key in FOLDER_KEYS:
                raise ValueError(f"part {part.name} sets {key}: folders come from the release, not from a part")
            if key in owner:
                raise ValueError(f"{key} is set by parts {owner[key]} and {part.name}")
            owner[key] = part.name


def _line(key: str, value: str, folder: str) -> str:
    return f"{key}={value.replace(FOLDER_MARK, folder)}"


def _base_lines(base_text: str, changed: dict[str, str], old_folder: str, folder: str) -> list[str]:
    """The live release's lines from its first setting on, folder moved; a key a part changes kept as a comment."""
    lines = base_text.splitlines()
    first = next(i for i, line in enumerate(lines) if line and not line.startswith("#"))
    out = []
    for line in lines[first:]:
        key = line.split("=", 1)[0]
        if not line.startswith("#") and key in changed:
            out.append(BASE_NOTE.format(name=changed[key]) + line)
        else:
            out.append(line.replace(old_folder, folder))
    return out


def compose(base_text: str, parts: list[Part], name: str, old_folder: str, folder: str) -> str:
    """rc.env of release `name`: the live release's settings with its folder moved, then one block a part that is on."""
    base = read_env(base_text)
    if not any(old_folder in value for value in base.values()):
        raise ValueError(f"the live release does not name its folder {old_folder}")
    on = [p for p in parts if p.state == "on"]
    _check_clashes(on)
    changed = {key: p.name for p in on for key in p.env if key in base}
    lines = [f"# {name}: the live release's lines (its own head left out), then one block a part; deleting a block "
             "takes the part out (for a changed key, un-comment its base value line too)."]
    lines += _base_lines(base_text, changed, old_folder, folder)
    for part in on:
        lines.append(f"{PART_HEAD}{part.name}: {part.note} (proof: {part.proof})")
        lines += [_line(k, v, folder) for k, v in part.env.items()]
    for part in (p for p in parts if p.state == "wait"):
        settings = " ".join(_line(k, v, folder) for k, v in part.env.items())
        lines.append(f"# Not set (wait, {part.proof}): {settings}")
    return "\n".join(lines) + "\n"


def drop_part(text: str, name: str) -> str:
    """rc.env without part `name`: its block deleted and its base values un-commented."""
    out, inside = [], False
    note = BASE_NOTE.format(name=name)
    for line in text.splitlines():
        if line.startswith("#"):
            inside = line.startswith(f"{PART_HEAD}{name}:")
        if not inside:
            out.append(line.removeprefix(note))
    return "\n".join(out) + "\n"


def _masked(value: str | None, marks: dict[str, str]) -> str | None:
    if value is None:
        return None
    for old in sorted(marks, key=len, reverse=True):
        value = value.replace(old, marks[old])
    return value


def env_faults(release: dict[str, str], gate: dict[str, str], marks: dict[str, str]) -> list[str]:
    """Every release setting the gate ran with another value, folders made equal by `marks`."""
    return [f"{key}: release {value}, gate {gate.get(key)}" for key, value in release.items()
            if _masked(value, marks) != _masked(gate.get(key), marks)]


def sums(folder: pathlib.Path) -> str:
    """SHA256SUMS text of every file below `folder`, sorted."""
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(folder)}\n" for p in files)


def count_faults(docs: dict[int, dict], want: dict[int, int]) -> list[str]:
    """Chat counts of the long gate that are no full pass (all cases, no mixed chats, no hang)."""
    faults = []
    for chats, cases in want.items():
        doc = docs.get(chats)
        if doc is None:
            faults.append(f"{chats} chats: no result")
        elif (doc.get("passed"), doc.get("leak_count"), doc.get("hang")) != (cases, 0, None):
            faults.append(f"{chats} chats: {doc.get('passed')} of {cases}, leaks {doc.get('leak_count')}, "
                          f"hang {doc.get('hang')}")
    return faults


CRASH_MARKS = ("error:", "cancelled:", "aborted:")  # banz_chat_client statuses other than ok (conc_report.graded_record)


def id_faults(names: list[str], plan: list[str], chats: int) -> list[str]:
    """The case ids of a count against its plan: each once, none missing, none extra."""
    faults = [f"{chats} chats: case {n} ran {names.count(n)} times" for n in sorted(set(names)) if names.count(n) > 1]
    missing, extra = sorted(set(plan) - set(names)), sorted(set(names) - set(plan))
    if missing or extra:
        faults.append(f"{chats} chats: case ids differ from the plan: missing {', '.join(missing) or 'none'}, "
                      f"extra {', '.join(extra) or 'none'}")
    return faults


def run_faults(doc: dict | None, chats: int, plan: list[str]) -> list[str]:
    """A count that did not run exactly its planned cases, mixed chats, hung, did not prove its overlap (CORE_RULES
    12), has a case that is not valid or a verdict other than graded (wrong answers: answer_faults)."""
    if doc is None:
        return [f"{chats} chats: no result"]
    faults = id_faults([c["case"] for c in doc["cases"]], plan, chats)
    if (doc.get("leak_count"), doc.get("hang")) != (0, None):
        faults.append(f"{chats} chats: leaks {doc.get('leak_count')}, hang {doc.get('hang')}")
    elif not doc.get("overlap", {}).get("valid"):
        faults.append(f"{chats} chats: overlap not proven ({doc.get('overlap', {}).get('text')})")
    elif doc.get("verdict") not in ("PASS", "FAIL"):
        faults.append(f"{chats} chats: verdict {doc.get('verdict')}")
    return faults + [f"{chats} chats: case {c['case']} not valid" for c in doc["cases"] if not c.get("valid")]


def answered(record: dict) -> bool:
    """A reply came and was graded: tokens out, no transport or server error in its detail."""
    detail = str(record.get("detail", "")).lower()
    return record.get("completion_tokens", 0) > 0 and not detail.startswith(CRASH_MARKS)


def answer_faults(doc: dict, ref: dict | None, chats: int) -> list[str]:
    """Cases answered wrong here that the reference (ds4a's gate or its control arm, same case ids) got right or did
    not run; a case the reference got wrong too is no fault of the release, but a crash or missing answer always is."""
    if ref is None:
        return [f"{chats} chats: no reference"]
    seen = {c["case"]: c["pass"] for c in ref["cases"]}
    faults = []
    for c in doc["cases"]:
        if not answered(c):
            faults.append(f"{chats} chats: {c['case']} gave no answer (crash or cut)")
        elif not c["pass"] and seen.get(c["case"], True):
            faults.append(f"{chats} chats: {c['case']} wrong, "
                          f"{'right in' if c['case'] in seen else 'not run by'} the reference")
    return faults


def folder_digest(folder: pathlib.Path) -> str:
    """The digest of a staged folder: the hash of its SHA256SUMS (every file's hash)."""
    return hashlib.sha256((folder / "SHA256SUMS").read_bytes()).hexdigest()


def digest_faults(recorded: dict[str, str | None], now: str) -> list[str]:
    """Gate parts that did not run on the staged folder as it is now."""
    return [f"{part}: no staged digest recorded" if got is None else f"{part}: ran on another staged folder ({got}, now {now})"
            for part, got in recorded.items() if got != now]


def in_flight(cases: list[dict]) -> int:
    """Most chats in flight at once, from the client's own submit and end times."""
    edges = sorted([(c["t_submit"], 1) for c in cases] + [(c["t_end"], -1) for c in cases], key=lambda e: (e[0], e[1]))
    most = now = 0
    for _, step in edges:
        now += step
        most = max(most, now)
    return most


def q4_count_faults(summary: dict | None, chats: int, plan: list[str]) -> list[str]:
    """A Qwen4 count (eight_client summary.json): its planned cases each once, no chat error, every answer right,
    the chats proven in flight together."""
    if summary is None:
        return [f"{chats} chats: no result on this staged folder"]
    cases = summary["cases"]
    faults = id_faults([c["case"] for c in cases], plan, chats)
    if summary["errors"]:
        faults.append(f"{chats} chats: {len(summary['errors'])} chat errors")
    if cases and in_flight(cases) < chats:
        faults.append(f"{chats} chats: at most {in_flight(cases)} chats in flight")
    return faults + [f"{chats} chats: {c['case']} wrong" for c in cases if not c["pass"]]


FAST_SEARCH_FROM = 16384  # the fast index search runs only on prompts past 16K


def one_chat_texts(docs: list[dict]) -> dict[int, str]:
    """Context -> 1 chat text hash of the first speed_client run at that context (same order in every arm)."""
    texts: dict[int, str] = {}
    for doc in docs:
        sha = next((p.get("text_sha") for p in doc["phases"] if p["chats"] == 1), None)
        texts.setdefault(doc["context"], sha)
    return texts


def cand_text_split(full: list[dict], other: list[dict], part: str = "cand") -> tuple[list[str], list[str]]:
    """1 chat texts of the release against the release without `part` at the same length: below 16K a split is a fault
    (fast search does not run there); above, the coordinator decides (the part or run to run wording; 12-23 ruling)."""
    mine, theirs = one_chat_texts(full), one_chat_texts(other)
    faults, decide = [], []
    for context, sha in sorted(mine.items()):
        if context not in theirs:
            faults.append(f"no 1 chat text without {part} at {context} tokens")
        elif theirs[context] != sha:
            text = f"1 chat text at {context} tokens differs without {part} ({sha} to {theirs[context]})"
            if context < FAST_SEARCH_FROM:
                faults.append(f"{text}: fast search does not run below 16K")
            else:
                decide.append(f"{text}: the coordinator decides")
    return faults, decide


LATCH_LINE = "[WARN] ep4_pingpong overflow on rank="


def latched_steps(log: str) -> dict[str, int]:
    """Steps the pack kernel latched (each reruns off the chain; the runner prints the warn line on each latching rank
    once a step): at least the most lines of one rank, at most all lines."""
    ranks = [line.split(LATCH_LINE, 1)[1].split(" ", 1)[0] for line in log.splitlines() if LATCH_LINE in line]
    return {"lines": len(ranks), "at_least": max((ranks.count(r) for r in set(ranks)), default=0), "at_most": len(ranks)}


def mark_faults(log: str, marks: dict[str, str]) -> list[str]:
    """Parts whose proof line (the runner says the part ran) is not in the log."""
    return [f"part {part}: no \"{mark}\" in the runner log" for part, mark in marks.items() if mark not in log]


def render_swap(template: str, new: str, old: str, old_dir: str) -> str:
    """The DeepSeek swap tool of a release: its own name, the release it replaces and that release's folder."""
    return template.replace("@NEW@", new).replace("@OLD_DIR@", old_dir).replace("@OLD@", old)


def first_text_faults(doc: dict, ref: dict) -> list[str]:
    """1 chat texts depend on what ran before in the same boot: only the first case after a fresh boot is compared."""
    mine, theirs = doc["cases"][0], ref["cases"][0]
    if mine["case"] != theirs["case"]:
        return [f"1 chat first case {mine['case']}, reference {theirs['case']}"]
    if mine["sha"] != theirs["sha"]:
        return [f"1 chat text of {mine['case']} (first after boot): {theirs['sha']} to {mine['sha']}"]
    return []


def eight_tps(docs: list[dict]) -> float | None:
    """Median 8 chat tok/s over speed_client rounds."""
    return chat_tps(docs, 8)


def chat_tps(docs: list[dict], chats: int) -> float | None:
    """Median tok/s at `chats` chats over the rounds (a round without a number at that count is left out)."""
    values = sorted(p["tps"] for d in docs for p in d["phases"] if p["chats"] == chats and p.get("tps") is not None)
    return values[len(values) // 2] if values else None

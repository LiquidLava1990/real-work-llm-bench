#!/usr/bin/env python3
"""Lever register: one entry for every BANZ_ switch the engine reads (levers/register.json).

  lever_register.py check [--root TREE]            exit 1 when a read switch has no entry, an entry names a switch
                                                   nobody reads any more, or an entry is malformed
  lever_register.py seed --web FILE [--root TREE]  rebuild register.json from the source scan, the web of record,
                                                   levers/releases.json and the hand judgements (levers/judgements.json)
  lever_register.py release --name N --model M --state live|candidate|previous FILE... [--root TREE]
                                                   snapshot the switches of a release (env files) into releases.json
  lever_register.py show NAME [--root TREE]        print one entry
  lever_register.py doc [--root TREE]              write levers/SPEED_LEVERS.md from the register (seed writes it
                                                   too; check fails when it is stale)

A switch is read when its name stands alone as a string literal ("BANZ_X") in a source file under the scan roots of
levers/families.json; test files and test folders do not count. Names made at run time from parts are not seen.
Beside the switches the register holds the lever keys of the code (lever_keys.py: canonical catalog, runner keys,
autotune knobs; check fails on a key missing or gone) and notes from levers/notes.json (text and source) on switches,
keys and the register. levers/core.json puts every switch in one feature with one core decision (IN, MOVE, MODEL,
DROP; core/CORE_INVENTORY.md); seed copies it into the entry's "core" field and check fails on a switch in no feature.
judged: "hand" (levers/judgements.json or an entry edited by hand), "release" (state taken from a release file),
"no" (generated only). Stdlib only; run with python3 -I.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # python3 -I leaves the script folder off the path; speed_levers_doc lives beside this
    sys.path.insert(0, str(HERE))

SCHEMA = "banz.levers/1"
STATES = ("live", "candidate", "off", "wrong", "not judged")
TEXTS = ("same", "changes", "unknown")
KINDS = ("speed", "serving", "operational", "debug", "path", "unclassified")
JUDGED = ("hand", "release", "no")
TUNABLE_KINDS = ("speed", "serving", "unclassified")
ENTRY_KEYS = ("name", "kind", "values", "default", "layouts", "needs", "conflicts", "text", "status", "web",
              "read_at", "reads", "judged")
NEEDS_KEYS = ("kernels", "spec", "firmware", "switches")
CORE_DECISIONS = ("IN", "MOVE", "MODEL", "DROP")  # in core, move to core, model only, drop
PLAN_ITEMS = (None, 1, 2, 3, 4, 5, 6)  # lanes/speed4-20261222/PLAN.md section 2; a feature moves only with its item
SITES_KEPT = 3
WEB_ROWS_KEPT = 6
LITERAL = re.compile(r'(?<!\\)"(BANZ_[A-Z0-9_]*[A-Z0-9])"')
WEB_ROW = re.compile(r"^\|\s*`(GW_[A-Za-z0-9_]+)`\s*\|")
WEB_NAME = re.compile(r"(?<![A-Z0-9_])BANZ_[A-Z0-9_]*[A-Z0-9](?![A-Z0-9_])")
ENV_LINE = re.compile(r'^\s*(?:export\s+)?(BANZ_[A-Z0-9_]+)=(.*)$')
ENV_DEFAULT = re.compile(r'^\$\{(BANZ_[A-Z0-9_]+):-(.*)\}$')


def levers_dir(root: pathlib.Path) -> pathlib.Path:
    return root / "levers"


def read_json(path: pathlib.Path, empty: object) -> object:
    if not path.exists():
        return empty
    return json.loads(path.read_text(encoding="utf-8"))


def load_families(root: pathlib.Path) -> dict:
    path = levers_dir(root) / "families.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: it names the models, layouts, kinds and scan roots")
    return json.loads(path.read_text(encoding="utf-8"))


def load_register(root: pathlib.Path) -> dict:
    return read_json(levers_dir(root) / "register.json", {"schema": SCHEMA, "levers": []})


def load_releases(root: pathlib.Path) -> list[dict]:
    return read_json(levers_dir(root) / "releases.json", {"releases": []})["releases"]


def load_judgements(root: pathlib.Path) -> dict:
    data = read_json(levers_dir(root) / "judgements.json", {"switches": {}})
    return data["switches"]


def is_test_path(rel: str) -> bool:
    parts = rel.split("/")
    name = parts[-1]
    stem = name.rsplit(".", 1)[0]
    return (any(p in ("test", "tests") for p in parts[:-1]) or name.startswith("test_")
            or stem.endswith(("_test", "_tests")))


def source_files(root: pathlib.Path, families: dict) -> list[tuple[str, pathlib.Path]]:
    scan_cfg = families["scan"]
    suffixes = tuple(scan_cfg["suffixes"])
    out = []
    for top in scan_cfg["roots"]:
        base = root / top
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(root).as_posix()
            if path.is_file() and path.suffix in suffixes and not is_test_path(rel):
                out.append((rel, path))
    return out


def scan(root: pathlib.Path, families: dict) -> dict[str, list[str]]:
    """Switch name -> every read site (file:line), names sorted."""
    found: dict[str, list[str]] = {}
    for rel, path in source_files(root, families):
        text = path.read_bytes().decode("utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for name in LITERAL.findall(line):
                found.setdefault(name, []).append(f"{rel}:{lineno}")
    return dict(sorted(found.items()))


def web_index(text: str) -> dict[str, list[str]]:
    """Switch name -> ids of the web rows naming it, in file order (older rows first)."""
    index: dict[str, list[str]] = {}
    for line in text.splitlines():
        row = WEB_ROW.match(line)
        if not row:
            continue
        for name in set(WEB_NAME.findall(line)):
            rows = index.setdefault(name, [])
            if row.group(1) not in rows:
                rows.append(row.group(1))
    return index


def guess_models(name: str, sites: list[str], families: dict) -> list[str]:
    models = families["models"]
    for model, cfg in models.items():
        if name.startswith(tuple(cfg["name_prefixes"])):
            return [model]
    union: set[str] = set()
    for site in sites:
        path = site.rsplit(":", 1)[0].lower()
        hits = {m for m, cfg in models.items() if any(w in path for w in cfg["path_words"])}
        if not hits:
            return sorted(models)
        union |= hits
    return sorted(union or models)


def guess_kind(name: str, families: dict) -> str:
    for rule in families["kinds"]:
        if re.search(rule["pattern"], name):
            return rule["kind"]
    return "unclassified"


def blank_status() -> dict:
    return {"state": "not judged", "value": "", "reason": "", "web": []}


def new_entry(name: str, sites: list[str], families: dict, web_rows: list[str]) -> dict:
    models = guess_models(name, sites, families)
    layouts = [l for l in families["layouts"] if any(l in families["models"][m]["layouts"] for m in models)]
    return {"name": name, "kind": guess_kind(name, families), "values": [], "default": None, "layouts": layouts,
            "needs": {"kernels": [], "spec": [], "firmware": "", "switches": {}}, "conflicts": [], "text": "unknown",
            "status": {m: blank_status() for m in models}, "web": web_rows[-WEB_ROWS_KEPT:], "read_at": [],
            "reads": 0, "judged": "no"}


def apply_release(entry: dict, rel: dict, live_value: str | None) -> None:
    """A live release makes the switch live at its value; a candidate release only where it differs from live.
    Live releases come first and the first release that sets a switch wins."""
    value = rel["switches"][entry["name"]]
    state = "live" if rel["state"] == "live" or live_value == value else "candidate"
    status = entry["status"].setdefault(rel["model"], blank_status())
    if status["state"] in ("live", "candidate"):
        return
    entry["status"][rel["model"]] = {"state": state, "value": value, "reason": f"set by release {rel['name']}",
                                     "web": status.get("web", [])}
    entry["judged"] = "release"


def apply_judgement(entry: dict, judgement: dict) -> None:
    for key, value in judgement.items():
        if key == "status":
            for model, status in value.items():
                entry["status"][model] = {**blank_status(), **status}
        elif key in ENTRY_KEYS and key not in ("name", "read_at", "reads", "judged"):
            entry[key] = value
    entry["judged"] = "hand"


def ordered_releases(releases: list[dict]) -> list[dict]:
    """Live first, then candidates; a previous release (kept as the way back) sets nothing."""
    current = [r for r in releases if r["state"] in ("live", "candidate")]
    return sorted(current, key=lambda r: 0 if r["state"] == "live" else 1)


def seed_entry(name: str, sites: list[str], old: dict | None, ctx: dict) -> dict:
    if old is not None and old.get("judged") == "hand" and name not in ctx["judgements"]:
        entry = dict(old)
    else:
        entry = new_entry(name, sites, ctx["families"], ctx["web"].get(name, []))
        for rel in ordered_releases(ctx["releases"]):
            if name in rel["switches"]:
                apply_release(entry, rel, ctx["live"].get(rel["model"], {}).get(name))
        if name in ctx["judgements"]:
            apply_judgement(entry, ctx["judgements"][name])
    entry["read_at"] = sites[:SITES_KEPT]
    entry["reads"] = len(sites)
    return entry


def seed(register: dict, found: dict[str, list[str]], families: dict, web_text: str, releases: list[dict],
         judgements: dict | None = None) -> dict:
    """New register: every read switch once; hand entries kept, stale generated entries dropped."""
    ctx = {"families": families, "web": web_index(web_text), "releases": releases, "judgements": judgements or {},
           "live": {r["model"]: r["switches"] for r in releases if r["state"] == "live"}}
    old = {e["name"]: e for e in register.get("levers", [])}
    levers = [seed_entry(name, sites, old.get(name), ctx) for name, sites in found.items()]
    levers += [e for name, e in old.items() if name not in found and e.get("judged") == "hand"]
    orphans = sorted(n for n in ctx["judgements"] if n not in found)
    out = {"schema": SCHEMA, "levers": sorted(levers, key=lambda e: e["name"])}
    if orphans:
        out["orphan_judgements"] = orphans
    return out


def load_notes(root: pathlib.Path) -> dict:
    """levers/notes.json: {"switches": {BANZ_X: [note]}, "keys": {key: [note]}, "general": [note]}, a note being
    {"text", "source"}: facts kept from older documents, with the file and line they came from."""
    return read_json(levers_dir(root) / "notes.json", {})


def found_keys(root: pathlib.Path) -> dict[str, list[str]]:
    """Lever keys of the code (lever_keys.py); none for a tree without the engine catalog (fixture trees)."""
    if not (root / "engine" / "src" / "speed_levers.cpp").is_file():
        return {}
    import lever_keys
    return lever_keys.scan_keys(root)


def apply_notes(register: dict, notes: dict, keys: dict[str, list[str]]) -> None:
    """Notes onto the switch entries, the lever keys (rebuilt from the code) and the register; orphan_notes names
    notes whose switch or key the code no longer has."""
    switch_notes, key_notes = notes.get("switches", {}), notes.get("keys", {})
    for entry in register["levers"]:
        entry.pop("notes", None)
        if entry["name"] in switch_notes:
            entry["notes"] = switch_notes[entry["name"]]
    register["keys"] = [{"name": k, "where": w, "notes": key_notes.get(k, [])} for k, w in sorted(keys.items())]
    register["notes"] = list(notes.get("general", []))
    names = {e["name"] for e in register["levers"]}
    orphans = sorted([n for n in switch_notes if n not in names] + [k for k in key_notes if k not in keys])
    register.pop("orphan_notes", None)
    if orphans:
        register["orphan_notes"] = orphans


def load_core(root: pathlib.Path) -> dict | None:
    """levers/core.json: {"features": [{"id", "area", "title", "decision", "target", "switches", ...}]}, the core
    decision of every switch (core/CORE_INVENTORY.md); None for a tree without it (fixture trees)."""
    path = levers_dir(root) / "core.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def core_index(core: dict) -> tuple[dict[str, dict], list[str]]:
    """Switch name -> its feature, and the problems of the file itself (bad decision or plan item, a switch twice)."""
    index: dict[str, dict] = {}
    problems = []
    for feature in core.get("features", []):
        if feature.get("decision") not in CORE_DECISIONS:
            problems.append(f"core feature {feature.get('id')} has decision {feature.get('decision')}, "
                            f"allowed {', '.join(CORE_DECISIONS)}")
        problems += plan_problems(feature)
        for name in feature.get("switches", []):
            if name in index:
                problems.append(f"{name} is in two core features: {index[name]['id']} and {feature.get('id')}")
            index.setdefault(name, feature)
    return index, problems


def plan_problems(feature: dict) -> list[str]:
    """The plan item (PLAN.md section 2, 1 to 6, or null for none) whose builder moves the feature into the core."""
    if "plan" not in feature:
        return [f"core feature {feature.get('id')} has no plan item (1 to 6 from PLAN.md, or null for none)"]
    if feature["plan"] not in PLAN_ITEMS:
        return [f"core feature {feature.get('id')} has plan item {feature['plan']}, allowed 1 to 6 or null"]
    return []


def check_core(register: dict, found: dict[str, list[str]], core: dict | None) -> list[str]:
    """Every read switch in one feature with a decision; the entries' core field as levers/core.json says."""
    if core is None:
        return []
    index, problems = core_index(core)
    problems += [f"no core decision: {n} (put it in a feature of levers/core.json, then seed)" for n in found
                 if n not in index]
    problems += [f"core feature {f['id']} names a switch nobody reads: {n}" for n, f in index.items() if n not in found]
    for entry in register.get("levers", []):
        feature = index.get(entry["name"])
        if feature is not None and entry.get("core") != core_field(feature):
            problems.append(f"{entry['name']}: core field differs from levers/core.json (run seed)")
    return problems


def core_field(feature: dict) -> dict:
    return {"feature": feature["id"], "decision": feature["decision"]}


def apply_core(register: dict, core: dict | None) -> None:
    """The core decision onto every entry whose switch sits in a feature."""
    if core is None:
        return
    index, _ = core_index(core)
    for entry in register["levers"]:
        entry.pop("core", None)
        if entry["name"] in index:
            entry["core"] = core_field(index[entry["name"]])


def check_keys(register: dict, found: dict[str, list[str]]) -> list[str]:
    known = {k["name"] for k in register.get("keys", [])}
    problems = [f"lever key missing in the register: {k} ({', '.join(w)})" for k, w in found.items() if k not in known]
    problems += [f"lever key registered but no longer in the code: {k}" for k in sorted(known) if k not in found]
    return problems + [f"note for a name nobody reads: {n}" for n in register.get("orphan_notes", [])]


def validate_status(name: str, status: dict, families: dict) -> list[str]:
    errors = []
    for model, st in status.items():
        if model not in families["models"]:
            errors.append(f"{name}: unknown model {model}")
        if st.get("state") not in STATES:
            errors.append(f"{name}: {model} has state {st.get('state')}, allowed {', '.join(STATES)}")
        if st.get("state") in ("live", "candidate") and st.get("value") in (None, ""):
            errors.append(f"{name}: {model} is {st['state']} without a value")
    return errors


def validate_entry(entry: dict, families: dict) -> list[str]:
    name = entry.get("name", "?")
    errors = [f"{name}: field {k} missing" for k in ENTRY_KEYS if k not in entry]
    if errors:
        return errors
    if entry["kind"] not in KINDS:
        errors.append(f"{name}: kind {entry['kind']}, allowed {', '.join(KINDS)}")
    if entry["text"] not in TEXTS:
        errors.append(f"{name}: text {entry['text']}, allowed {', '.join(TEXTS)}")
    if entry["judged"] not in JUDGED:
        errors.append(f"{name}: judged {entry['judged']}, allowed {', '.join(JUDGED)}")
    errors += [f"{name}: unknown layout {l}" for l in entry["layouts"] if l not in families["layouts"]]
    errors += [f"{name}: needs.{k} missing" for k in NEEDS_KEYS if k not in entry["needs"]]
    return errors + validate_status(name, entry["status"], families)


def check(register: dict, found: dict[str, list[str]], families: dict) -> list[str]:
    problems = [] if register.get("schema") == SCHEMA else [f"schema is {register.get('schema')}, wanted {SCHEMA}"]
    seen: set[str] = set()
    for entry in register.get("levers", []):
        name = entry.get("name", "?")
        if name in seen:
            problems.append(f"{name} registered twice")
        seen.add(name)
        problems += validate_entry(entry, families)
    problems += [f"missing in the register: {n} (read at {found[n][0]})" for n in found if n not in seen]
    problems += [f"registered but no longer read: {n}" for n in sorted(seen) if n not in found]
    problems += [f"judgement for a switch nobody reads: {n}" for n in register.get("orphan_judgements", [])]
    return problems


def candidates(register: dict, model: str, layout: str) -> list[dict]:
    """Entries a tuner may try for one model and layout: state candidate, a tunable kind, the layout listed."""
    out = []
    for entry in register["levers"]:
        status = entry["status"].get(model)
        if status and status["state"] == "candidate" and entry["kind"] in TUNABLE_KINDS and layout in entry["layouts"]:
            out.append(entry)
    return out


def dump_register(register: dict) -> str:
    """One entry, key or note a line, so a diff shows the one that changed."""
    lists = [k for k in ("levers", "keys", "notes") if k in register]
    head = {k: v for k, v in register.items() if k not in lists}
    parts = [json.dumps(head, sort_keys=True, ensure_ascii=True)[1:-1]]
    for name in lists:
        lines = [json.dumps(e, sort_keys=True, ensure_ascii=True) for e in register[name]]
        parts.append(f'"{name}": [\n' + ",\n".join(lines) + "\n]")
    return "{" + ", ".join(parts) + "}\n"


def parse_env_text(text: str) -> dict[str, str]:
    """BANZ_ settings of an env file or wrapper: export X=v, X=v, X="${X:-v}"; the last line wins."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        match = ENV_LINE.match(line)
        if not match:
            continue
        value = match.group(2).split(" #", 1)[0].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        default = ENV_DEFAULT.match(value)
        out[match.group(1)] = default.group(2) if default else value
    return out


def write_text(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def doc_path(root: pathlib.Path) -> pathlib.Path:
    return levers_dir(root) / "SPEED_LEVERS.md"


def write_doc(root: pathlib.Path, register: dict, families: dict) -> pathlib.Path:
    import speed_levers_doc  # imports this module: loaded on use, not at import
    path = doc_path(root)
    write_text(path, speed_levers_doc.render(register, families))
    return path


def doc_problems(root: pathlib.Path, register: dict, families: dict) -> list[str]:
    import speed_levers_doc
    path = doc_path(root)
    if not path.is_file():
        return [f"{path} missing: run lever_register.py doc"]
    if path.read_bytes() != speed_levers_doc.render(register, families).encode("utf-8"):
        return [f"{path} is stale or edited by hand: run lever_register.py doc"]
    return []


def cmd_doc(args: argparse.Namespace) -> int:
    path = write_doc(args.root, load_register(args.root), load_families(args.root))
    print(f"written {path}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    families = load_families(args.root)
    found = scan(args.root, families)
    register = load_register(args.root)
    keys = found_keys(args.root)
    problems = (check(register, found, families) + check_keys(register, keys)
                + check_core(register, found, load_core(args.root)) + doc_problems(args.root, register, families))
    for line in problems:
        print(line)
    print(f"{len(found)} switches read, {len(register['levers'])} registered, {len(keys)} lever keys, "
          f"{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_seed(args: argparse.Namespace) -> int:
    families = load_families(args.root)
    found = scan(args.root, families)
    web_text = args.web.read_text(encoding="utf-8", errors="replace")
    register = seed(load_register(args.root), found, families, web_text, load_releases(args.root),
                    load_judgements(args.root))
    apply_notes(register, load_notes(args.root), found_keys(args.root))
    apply_core(register, load_core(args.root))
    write_text(levers_dir(args.root) / "register.json", dump_register(register))
    write_doc(args.root, register, families)
    counts = {j: sum(1 for e in register["levers"] if e["judged"] == j) for j in JUDGED}
    print(f"register: {len(register['levers'])} entries, judged {counts}")
    for name in register.get("orphan_judgements", []):
        print(f"judgement for a switch nobody reads: {name}")
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    switches: dict[str, str] = {}
    for path in args.files:
        switches.update(parse_env_text(path.read_text(encoding="utf-8", errors="replace")))
    path = levers_dir(args.root) / "releases.json"
    data = read_json(path, {"releases": []})
    data["releases"] = [r for r in data["releases"] if r["name"] != args.name]
    data["releases"].append({"name": args.name, "model": args.model, "state": args.state,
                             "sources": [str(p) for p in args.files], "switches": dict(sorted(switches.items()))})
    write_text(path, json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(f"release {args.name}: {len(switches)} switches")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    entry = next((e for e in load_register(args.root)["levers"] if e["name"] == args.name), None)
    if entry is None:
        print(f"{args.name} is not in the register")
        return 1
    print(json.dumps(entry, indent=1, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    tree = pathlib.Path(__file__).resolve().parent.parent
    for name in ("check", "seed", "release", "show", "doc"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=pathlib.Path, default=tree)
    sub.choices["seed"].add_argument("--web", type=pathlib.Path, required=True)
    rel = sub.choices["release"]
    rel.add_argument("--name", required=True)
    rel.add_argument("--model", required=True)
    rel.add_argument("--state", choices=("live", "candidate", "previous"), required=True)
    rel.add_argument("files", type=pathlib.Path, nargs="+")
    sub.choices["show"].add_argument("name")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"check": cmd_check, "seed": cmd_seed, "release": cmd_release, "show": cmd_show, "doc": cmd_doc}
    try:
        return handlers[args.cmd](args)
    except (OSError, ValueError, KeyError) as err:
        print(f"lever_register: {type(err).__name__}: {err}")
        return 2


if __name__ == "__main__":
    sys.exit(main())

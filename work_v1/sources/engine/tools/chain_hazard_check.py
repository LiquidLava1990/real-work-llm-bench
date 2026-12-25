#!/usr/bin/env python3
"""Offline hazard check of recorded chains (BANZ_CHAIN_RECORD_DIR, engine/include/banz/chain_record.hpp).

  chain_hazard_check.py <record dir or chains_*.jsonl ...> [--kernels kernel_writes.json] [--log runner.log]
                        [--needed] [--max-list 40]

Model (engine/src/hw_direct_scal.cpp compile_chain_stage1, prepare loop at 5271): an op that signals adds one to its SOB
slot (explicit: its own slot, TPC 0..15 or MME 16..23; otherwise slot 0 for TPC and RoCE ops, 16 for MME ops); with
in-chain SOB reset the last TPC op signals even when it is built silent. An op's wait covers every earlier signalling
op on a slot of its mask (kWaitTpc: the TPC slots, kWaitMme: the MME slots, kWaitAll: both; explicit: wait_sob_mask),
counted before the op, or before its group's first op when it is a same group sibling. Order is the closure of those
waits. Engine order alone orders nothing (an op spreads over 24 TPC or 2 MME engines). Chains run one after the other
(each chain's tail drains before the next starts), so a hazard is looked for inside a chain.
Hazards: a read of a range after its writer, a write after an earlier reader or writer, not ordered.
FAIL: a hazard on exact ranges with known directions. UNKNOWN: a hazard that needs an inexact range or a TPC tensor
whose direction the kernel table does not give, or an op whose ranges the host does not know. Never PASS for those.
Exit 0 every chain PASS, 1 a FAIL, 3 no FAIL but UNKNOWN, 2 bad input.
"""
import argparse
import copy
import json
import pathlib
import re
import sys
from dataclasses import dataclass, field

TPC_SLOTS, MME_SLOTS = (1 << 16) - 1, ((1 << 8) - 1) << 16
WAIT_MASK = {"none": 0, "tpc": TPC_SLOTS, "mme": MME_SLOTS, "all": TPC_SLOTS | MME_SLOTS}
SYMBOL_M = re.compile(r"DEVICE_SYMBOL,(\d+),TPC_([0-9a-f]+),(\S+)")


@dataclass
class Report:
    verdict: str = "PASS"
    fails: list = field(default_factory=list)
    unknown: list = field(default_factory=list)


@dataclass
class Total:
    counts: dict = field(default_factory=dict)
    lines: list = field(default_factory=list)
    ops: dict = field(default_factory=dict)
    path: dict = field(default_factory=dict)
    unknown_by_name: dict = field(default_factory=dict)
    samples: dict = field(default_factory=dict)


def dumps(chain: dict) -> str:
    return json.dumps(chain, separators=(",", ":"))


def tpc_engine(op: dict) -> bool:
    return op.get("eng") in ("tpc", "roce")


def signal_bit(op: dict) -> int:
    if op.get("explicit"):
        return 1 << (int(op.get("slot", 0)) + (0 if tpc_engine(op) else 16))
    return 1 if tpc_engine(op) else 1 << 16


def signals(ops: list, sob_reset: bool) -> list:
    last_tpc = max((i for i, op in enumerate(ops) if tpc_engine(op)), default=-1)
    return [bool(op.get("signal", True)) or (sob_reset and i == last_tpc) for i, op in enumerate(ops)]


def wait_mask(op: dict) -> int:
    return int(op.get("mask", 0)) if op.get("explicit") else WAIT_MASK[op.get("wait", "all")]


def orders(chain: dict) -> list:
    """after[i]: the ops ordered before op i by the chain's waits (closure)."""
    ops, sig = chain["ops"], signals(chain["ops"], bool(chain.get("sob_reset")))
    after, group_start = [], 0
    for i, op in enumerate(ops):
        if not op.get("same_group"):
            group_start = i
        horizon, mask = (group_start if op.get("same_group") else i), wait_mask(op)
        direct = [j for j in range(horizon) if sig[j] and signal_bit(ops[j]) & mask]
        seen = set(direct)
        for j in direct:
            seen |= after[j]
        after.append(seen)
    return after


def rule_holds(when: dict, srfs: list) -> bool:
    """`when` keys: "s<i>" (scalar arg i equals) or "s<i>&<mask>" (masked equals); a missing arg never holds."""
    for key, want in when.items():
        idx, _, mask = key[1:].partition("&")
        if int(idx) >= len(srfs):
            return False
        have = int(srfs[int(idx)]) & (int(mask, 0) if mask else 0xFFFFFFFF)
        if have != int(want):
            return False
    return True


def writes_of(entry, op: dict):
    """The tensor args the kernel writes for this op's scalar args, None when the table does not say."""
    if entry is None:
        return None
    if "writes" in entry:
        return entry["writes"]
    for rule in entry.get("rules", []):
        if rule_holds(rule["when"], op.get("srfs", [])):
            return rule["writes"]
    return None


def tag_module(chain: dict) -> dict:
    """Each op learns its chain's card: one text address names different kernels on different cards."""
    for op in chain["ops"]:
        op["_m"] = chain.get("module", -1)
    return chain


def entry_of(op: dict, table: dict):
    if op.get("eng") != "tpc":
        return None
    return table.get(f"{op.get('_m', -1)}:{op.get('kernel', '')}") or table.get(op.get("kernel", ""))


def uses(op: dict, table: dict) -> list:
    """(lo, hi, use, exact) of each range: use r, w or ? (a TPC tensor the table does not direct)."""
    writes = writes_of(entry_of(op, table), op)
    out = []
    for r in op.get("ranges", []):
        use = r.get("use", "?")
        if use == "?" and writes is not None:
            use = "w" if r.get("arg") in writes else "r"
        out.append((int(r["lo"]), int(r["hi"]), use, bool(r.get("exact", True)), int(r.get("pitch", 0)),
                    int(r.get("row", 0))))
    return out


def rows_of(s: tuple) -> tuple:
    """(pitch, row bytes, rows) of a range: strided when it carries pitch and row and spans at least one row, else one
    row of its whole length (never 0 rows: a range shorter than its row is read as dense, so it can still clash)."""
    pitch, row = (s[4], s[5]) if len(s) > 5 else (0, 0)
    if pitch <= 0 or row <= 0 or row >= pitch or s[1] - s[0] < row:
        return 0, s[1] - s[0], 1
    return pitch, row, (s[1] - s[0] - row) // pitch + 1


def strided_meet(a: tuple, b: tuple) -> bool:
    """True when two ranges share a byte. Rows of a strided range: lo + k * pitch + [0, row). Two strided ranges with
    different pitches meet whenever their hulls do (the check calls that not sure)."""
    (pa, ra, na), (pb, rb, nb) = rows_of(a), rows_of(b)
    if pa and pb and pa != pb:
        return True
    if not pa and not pb:
        return True
    if not pa:
        a, b, (pa, ra, na), (pb, rb, nb) = b, a, (pb, rb, nb), (pa, ra, na)
    d = b[0] - a[0]  # row k of a meets row j of b when -rb < d - (k - j) * pa < ra
    lo_t, hi_t = -(nb - 1) if pb else 0, na - 1
    first = max(lo_t, (d - ra) // pa + 1)
    return first <= hi_t and d - first * pa > -rb


def same_pitch(a: tuple, b: tuple) -> bool:
    pa, pb = rows_of(a)[0], rows_of(b)[0]
    return not (pa and pb and pa != pb)


def clash(a: tuple, b: tuple) -> tuple:
    """(kind, sure) when ranges a (earlier) and b (later) conflict, else ("", False)."""
    if a[0] >= b[1] or b[0] >= a[1] or (a[2] == "r" and b[2] == "r") or not strided_meet(a, b):
        return "", False
    sure = a[2] != "?" and b[2] != "?" and a[3] and b[3] and same_pitch(a, b)
    kind = "WAW" if a[2] == "w" and b[2] == "w" else "RAW" if a[2] == "w" else "WAR" if b[2] == "w" else "R?W"
    return kind, sure


def name(op: dict, table: dict) -> str:
    entry = entry_of(op, table)
    return f"{op.get('eng')}:{entry['name'] if entry else op.get('kernel', '-')}"


def open_tail(chain: dict, table: dict) -> list:
    """Why the next chain may start before this one ends: the tail (in-chain SOB reset, hw_direct_scal.cpp, "Re-entrant
    in-chain tail reset") waits only for the SOBs the chain touched, so a silent op or a chain without the reset is open."""
    ops, sig = chain["ops"], signals(chain["ops"], bool(chain.get("sob_reset")))
    if not chain.get("sob_reset"):
        return [f"chain {chain.get('chain')} open tail: no in-chain SOB reset, nothing holds the next chain back"]
    return [f"chain {chain.get('chain')} open tail: op {i} {name(op, table)} does not signal, the tail does not wait for "
            f"it" for i, op in enumerate(ops) if not sig[i]]


def census(chain: dict, table: dict) -> dict:
    """Ops by how well the host knows their ranges: what a PASS rests on."""
    tag_module(chain)
    n = {"tpc directed": 0, "tpc undirected": 0, "mme exact": 0, "mme inexact": 0, "no ranges": 0}
    for op in chain["ops"]:
        spans = uses(op, table)
        if op.get("unknown") and not spans:
            n["no ranges"] += 1
        elif op.get("eng") == "tpc":
            n["tpc directed" if spans and all(s[2] != "?" for s in spans) else "tpc undirected"] += 1
        elif op.get("eng") == "mme":
            n["mme exact" if all(s[3] for s in spans) else "mme inexact"] += 1
        else:
            n["no ranges"] += 1
    return n


def check_chain(chain: dict, table: dict) -> Report:
    ops, rep = tag_module(chain)["ops"], Report()
    after, spans = orders(chain), [uses(op, table) for op in ops]
    rep.unknown.extend(open_tail(chain, table))
    for i, op in enumerate(ops):
        if op.get("unknown"):
            rep.unknown.append(f"chain {chain.get('chain')} op {i} {name(op, table)}: {op['unknown']}")
        for j in range(i):
            if j in after[i]:
                continue
            for a in spans[j]:
                for b in spans[i]:
                    kind, sure = clash(a, b)
                    if not kind:
                        continue
                    line = (f"chain {chain.get('chain')} {kind} op {j} {name(ops[j], table)} [{a[0]:#x},{a[1]:#x}) "
                            f"-> op {i} {name(op, table)} [{b[0]:#x},{b[1]:#x}) not ordered")
                    (rep.fails if sure else rep.unknown).append(line)
    rep.verdict = "FAIL" if rep.fails else "UNKNOWN" if rep.unknown else "PASS"
    return rep


def drop_wait(chain: dict, i: int) -> dict:
    out = copy.deepcopy(chain)
    op = out["ops"][i]
    op["wait"], op["mask"] = "none", 0
    return out


def needed_waits(chain: dict, table: dict) -> dict:
    """For each op with a wait: True when removing that one wait makes the chain FAIL."""
    return {i: check_chain(drop_wait(chain, i), table).verdict == "FAIL"
            for i, op in enumerate(chain["ops"]) if wait_mask(op)}


def load_table(path, log, record_dirs=()) -> dict:
    """"<module>:<text address>" -> {name, writes or rules}: names from the recorder's kernels_*.tsv (every upload) and
    the runner's DEVICE_SYMBOL lines, directions from kernel_writes.json by name."""
    by_name = json.loads(pathlib.Path(path).read_text(encoding="utf-8")) if path else {}
    named = [(m, int(a, 16), k) for m, a, k in SYMBOL_M.findall(
        pathlib.Path(log).read_text(encoding="utf-8", errors="replace") if log else "")]
    for d in record_dirs:
        for tsv in sorted(pathlib.Path(d).glob("kernels_*.tsv")):
            for row in tsv.read_text(encoding="utf-8").splitlines():
                m, a, k = (row.split("\t") + ["", "", ""])[:3]
                if k:
                    named.append((m, int(a, 16), k))
    table = {}
    for module, addr, kname in named:
        entry = by_name.get(kname, {})
        table[f"{int(module)}:{hex(addr)}"] = {"name": kname, **{k: entry[k] for k in ("writes", "rules") if k in entry}}
    return table


def path_edges(chain: dict, table: dict) -> dict:
    """{"unpack->mme" | "mme->sink": [(writer, reader)]}: an unpack kernel's write read exactly by a later MME, and an
    MME's exact write read by a later directed TPC kernel, where the reader is ordered behind the writer."""
    ops, after = tag_module(chain)["ops"], orders(chain)
    spans = [uses(op, table) for op in ops]
    edges = {"unpack->mme": [], "mme->sink": []}
    for i, op in enumerate(ops):
        for j in after[i]:
            w_ops = [s for s in spans[j] if s[2] == "w" and s[3]]
            r_ops = [s for s in spans[i] if s[2] == "r" and s[3]]
            if not any(a[0] < b[1] and b[0] < a[1] and strided_meet(a, b) and same_pitch(a, b)
                       for a in w_ops for b in r_ops):
                continue
            src = entry_of(ops[j], table)
            if src and "unpack" in src["name"] and op.get("eng") == "mme":
                edges["unpack->mme"].append((j, i))
            if ops[j].get("eng") == "mme" and op.get("eng") == "tpc" and entry_of(op, table):
                edges["mme->sink"].append((j, i))
    return edges


def edge_fails(chain: dict, j: int, i: int) -> bool:
    """True when removing reader i's wait leaves writer j unordered before it. path_edges only takes a directed, exact
    write read exactly by i, so that pair is a sure RAW: check_chain FAILs on it (prove_sample runs it in full)."""
    return j not in orders(drop_wait(chain, i))[i]


def prove_edges(chain: dict, table: dict) -> dict:
    """[edges, edges whose chain FAILs once the reader's wait is removed] for each path kind."""
    return {kind: [len(pairs), sum(1 for j, i in pairs if edge_fails(chain, j, i))]
            for kind, pairs in path_edges(chain, table).items()}


def prove_sample(chain: dict, table: dict) -> dict:
    """kind -> the full check_chain FAIL line of the first edge whose reader's wait is removed ("" when none)."""
    out = {}
    for kind, pairs in path_edges(chain, table).items():
        for j, i in pairs:
            rep = check_chain(drop_wait(chain, i), table)
            hit = [f for f in rep.fails if f"op {j} " in f and f"-> op {i} " in f]
            if hit:
                out[kind] = f"drop op {i}'s wait: {rep.verdict} {hit[0]}"
                break
    return out


def path_unknown(chain: dict, table: dict) -> dict:
    """Ops whose ranges or directions the check cannot use, counted by name (MME inexact, TPC tensors whose span is
    unknown, undirected kernels)."""
    by = {}
    for op in tag_module(chain)["ops"]:
        spans = uses(op, table)
        key = ""
        if op.get("eng") == "mme" and (not spans or not all(s[3] for s in spans)):
            key = "mme inexact"
        elif op.get("eng") == "tpc" and op.get("unknown"):
            key = f"tpc span unknown {name(op, table).split(':', 1)[1]}"
        elif op.get("eng") == "tpc" and any(s[2] == "?" for s in spans):
            key = f"tpc undirected {name(op, table).split(':', 1)[1]}"
        elif op.get("eng") not in ("tpc", "mme"):
            key = f"{op.get('eng')} no ranges"
        if key:
            by[key] = by.get(key, 0) + 1
    return {"unknown": sum(by.values()), "by name": by}


def add_path(total: Total, chain: dict, table: dict, where: str) -> None:
    for kind, (n, fail) in prove_edges(chain, table).items():
        have = total.path.setdefault(kind, [0, 0])
        have[0], have[1] = have[0] + n, have[1] + fail
        if fail and kind not in total.samples:
            line = prove_sample(chain, table).get(kind, "")
            total.samples[kind] = f"{where} {line}" if line else f"{where} no full FAIL line (check this chain)"
    for key, k in path_unknown(chain, table)["by name"].items():
        total.unknown_by_name[key] = total.unknown_by_name.get(key, 0) + k


def check_files(paths: list, table: dict, needed: bool = False, max_list: int = 40, prove: bool = False) -> Total:
    total = Total()
    for path in paths:
        for n, raw in enumerate(pathlib.Path(path).read_text(encoding="utf-8").splitlines()):
            if not raw.strip():
                continue
            chain = json.loads(raw)
            rep = check_chain(chain, table)
            total.counts[rep.verdict] = total.counts.get(rep.verdict, 0) + 1
            for kind, k in census(chain, table).items():
                total.ops[kind] = total.ops.get(kind, 0) + k
            for line in (rep.fails + rep.unknown)[:max_list]:
                total.lines.append(f"{pathlib.Path(path).name}:{n + 1} {rep.verdict} {line}")
            if prove:
                add_path(total, chain, table, f"{pathlib.Path(path).name}:{n + 1}")
            if needed and rep.verdict == "PASS":
                kept = [i for i, need in needed_waits(chain, table).items() if need]
                total.lines.append(f"{pathlib.Path(path).name}:{n + 1} waits that order a hazard: {kept}")
    return total


def exit_code(total: Total) -> int:
    return 1 if total.counts.get("FAIL") else 3 if total.counts.get("UNKNOWN") else 0


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", nargs="+", type=pathlib.Path)
    parser.add_argument("--kernels")
    parser.add_argument("--log")
    parser.add_argument("--needed", action="store_true")
    parser.add_argument("--max-list", type=int, default=40)
    parser.add_argument("--prove", action="store_true",
                        help="per path kind: edges, and edges whose chain FAILs without the reader's wait")
    args = parser.parse_args(argv)
    try:
        files = [f for p in args.records for f in (sorted(p.glob("chains_*.jsonl")) if p.is_dir() else [p])]
        if not files:
            raise ValueError("no chains_*.jsonl given")
        dirs = [p if p.is_dir() else p.parent for p in args.records]
        total = check_files(files, load_table(args.kernels, args.log, dirs), args.needed, args.max_list, args.prove)
    except (OSError, ValueError, KeyError) as err:
        print(f"BAD INPUT {type(err).__name__}: {err}")
        return 2
    print("\n".join(total.lines[: args.max_list * 4]))
    print("chains: " + ", ".join(f"{k} {v}" for k, v in sorted(total.counts.items())))
    print("ops: " + ", ".join(f"{k} {v}" for k, v in total.ops.items()) + " (a PASS covers directed and exact ranges only)")
    for kind, (n, fail) in total.path.items():
        print(f"proof {kind}: {n} edges, {fail} FAIL without the reader's wait")
        print(f"proof {kind} sample: {total.samples.get(kind, 'none')}")
    if args.prove:
        print("unknown by name: " + (", ".join(f"{k} {v}" for k, v in sorted(total.unknown_by_name.items())) or "none"))
    return exit_code(total)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

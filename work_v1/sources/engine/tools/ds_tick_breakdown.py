"""Per-kernel device time, idle gaps and cross-card skew of one DeepSeek step, from 4-card DEVICE_TICK snapshots.

Usage: python3 ds_tick_breakdown.py <trace_dir> <runner_log> [--batch B] [--sample S] [--top N] [--csv DIR]

<trace_dir> holds device_b{B}_m{M}_s{S}.ticks (+ .meta) from a trace build (BANZ_DEVICE_TIMELINE). Rows are
end_ns,module,segment,index,name,lane,start_tick,end_tick in raw 50 MHz ticks, one row per op that ran inside the
sampled step. <runner_log> is the runner stderr; its "DEVICE_SYMBOL,<module>,TPC_<address>,<kernel>" lines name the
TPC_<address> ops per card. Each card has its own clock: ranks are aligned on the end of the in-chain all-reduce ops
(ROCE_AR_*), which finish together on all cards. A card without in-chain all-reduce (per-layer chains, its
all-reduce posted by the host) is aligned on its round-closing ops instead: the ops that end right before each
ROCE_AR on the other cards. Its clock offset is the earliest all-reduce end minus its closing-op end, less one
balanced all-reduce (a round cannot end sooner than that after its partial is ready); exact when it is last to
arrive in at least one round. Diagnostic only: the probes serialize engines around every op. The 9th field, the
queue mask, names every TPC core or MME engine an op runs on (a row without it covers its lane alone).
"""
import argparse
import bisect
import collections
import csv
import re
import statistics
import sys
from dataclasses import dataclass, replace
from pathlib import Path

TICKS_PER_US = 50.0
MASK = 2**32 - 1
TICKS_RE = re.compile(r"device_b(\d+)_m(\d+)_s(\d+)\.ticks$")
SYMBOL_RE = re.compile(r"DEVICE_SYMBOL,(\d+),(TPC_[0-9a-f]+),(\S+)")


@dataclass(frozen=True)
class Op:
    rank: int
    segment: int
    index: int
    raw: str
    name: str
    lane: int
    start: int
    end: int
    mask: int  # every queue of its engine group it ran on: bit e = MME engine e, bit t = TPC core t

    @property
    def engine(self) -> str:
        if self.raw.startswith("ROCE_AR"):
            return "AR"
        return "MME" if self.raw.startswith("MME") else "TPC"


def load_symbols(log_path: Path) -> dict:
    """(module, TPC_<address>) -> kernel name. Addresses differ per card, so the module is part of the key."""
    names = {}
    with log_path.open("r", errors="replace") as f:
        for line in f:
            m = SYMBOL_RE.search(line)
            if m:
                names.setdefault((int(m.group(1)), m.group(2)), m.group(3))
    return names


def unwrap(tick: int, ref: int) -> int:
    """32-bit tick counter wraps every 86 s; place `tick` within 2^31 ticks of `ref`."""
    return ref + (((tick - ref + 2**31) & MASK) - 2**31)


def load_rank(path: Path, symbols: dict) -> list:
    """Ops that ran (non-zero stamps) on one card, sorted by start, ticks unwrapped against the first op."""
    rows = []
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if len(row) not in (8, 9):
                raise ValueError(f"{path}: expected 8 or 9 fields, got {len(row)}")
            if row[6] != "0" or row[7] != "0":
                rows.append(row)
    if not rows:
        return []
    ref = min(int(r[6]) for r in rows if r[6] != "0")
    ops = []
    for _, module, seg, index, raw, lane, start, stop, *mask in rows:
        rank = int(module)
        begin = unwrap(int(start), ref)
        name = symbols.get((rank, raw), raw) if raw.startswith("TPC_") else raw
        bits = int(mask[0], 16) if mask else 1 << int(lane)
        ops.append(Op(rank, int(seg), int(index), raw, name, int(lane), begin, unwrap(int(stop), begin), bits))
    return sorted(ops, key=lambda o: (o.start, o.segment, o.index))


def read_meta(path: Path) -> dict:
    if not path.exists():
        return {}
    pairs = (line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    return {k.strip(): v.strip() for k, v in pairs}


def ar_ops(ops: list) -> list:
    return [o for o in ops if o.engine == "AR"]


def base_rank(ranks: dict):
    """The card with the most in-chain all-reduce ops (lowest number on a tie); None when no card stamps any."""
    counts = {r: len(ar_ops(ops)) for r, ops in ranks.items()}
    best = max(sorted(counts), key=lambda r: counts[r], default=None)
    return best if best is not None and counts[best] > 0 else None


def round_closers(ops: list) -> list:
    """Name of the op that ends last before each all-reduce starts, on a card with in-chain all-reduce."""
    work = sorted((o for o in ops if o.engine != "AR"), key=lambda o: o.end)
    ends = [o.end for o in work]
    found = (bisect.bisect_right(ends, ar.start) - 1 for ar in ar_ops(ops))
    return [work[i].name if i >= 0 else "" for i in found]


def closer_marks(ops: list, closers: list) -> list:
    """End tick of each round-closing op on a card without in-chain all-reduce, matched to `closers` in order."""
    marks = []
    for o in ops:
        if len(marks) < len(closers) and o.name == closers[len(marks)]:
            marks.append(o.end)
    return marks


def balanced_ar_ticks(ranks: dict) -> int:
    """All-reduce length seen by the last card to arrive in a balanced round: the median of the quickest quarter of
    the per-round shortest stamped all-reduce (a card arriving later stretches every stamped one)."""
    stamped = [v for v in (ar_ops(ops) for ops in ranks.values()) if v]
    if not stamped:
        return 0
    n = min(len(v) for v in stamped)
    shortest = sorted(min(v[k].end - v[k].start for v in stamped) for k in range(n))
    return int(statistics.median(shortest[:max(1, n // 4)]))


def ar_less_offset(ops: list, closers: list, ends: list, t_ar: int) -> int:
    """Offset of a card without in-chain all-reduce: no round ends sooner than t_ar after its partial is ready."""
    marks = closer_marks(ops, closers)
    n = min(len(marks), len(ends))
    return int(min(ends[k] - marks[k] for k in range(n)) - t_ar) if n else 0


def ar_offsets(ranks: dict) -> dict:
    """Tick offset that maps each rank's clock onto the base card's: median difference of matching AR end stamps,
    or the round-closer bound (`ar_less_offset`) for a card that stamps no all-reduce."""
    base = base_rank(ranks)
    if base is None:
        return {r: 0 for r in ranks}
    ref = ar_ops(ranks[base])
    offsets = {}
    for r, ops in ranks.items():
        mine = ar_ops(ops)
        n = min(len(ref), len(mine))
        if n:
            offsets[r] = int(statistics.median(ref[i].end - mine[i].end for i in range(n)))
    stamped = {r: ar_ops(ranks[r]) for r in offsets}
    rounds = min(len(v) for v in stamped.values())
    ends = [statistics.median(v[k].end + offsets[r] for r, v in stamped.items()) for k in range(rounds)]
    closers, t_ar = round_closers(ranks[base]), balanced_ar_ticks(ranks)
    for r in ranks:
        if r not in offsets:
            offsets[r] = ar_less_offset(ranks[r], closers, ends, t_ar)
    return offsets


def align(ranks: dict, offsets: dict) -> dict:
    """Shifts every rank onto rank 0's clock with t = 0 at the first op of the step on any card."""
    t0 = min(o.start + offsets[r] for r, ops in ranks.items() for o in ops)
    return {r: [replace(o, start=o.start + offsets[r] - t0, end=o.end + offsets[r] - t0) for o in ops]
            for r, ops in ranks.items()}


def kernel_table(ops: list) -> dict:
    """name -> [count, busy ticks]. Busy is the sum of op lengths; overlapping engines both count."""
    table = collections.defaultdict(lambda: [0, 0])
    for o in ops:
        table[o.name][0] += 1
        table[o.name][1] += max(0, o.end - o.start)
    return table


def exclusive_ticks(ops: list) -> dict:
    """(segment, index) -> ticks during which that op was the only one running on its card. Shortening an op can
    return at most its exclusive time; time it shares with another engine is hidden behind that engine."""
    events = sorted([(o.start, 1, o) for o in ops] + [(o.end, -1, o) for o in ops],
                    key=lambda e: (e[0], e[1]))
    live, out = {}, collections.Counter()
    prev = events[0][0] if events else 0
    for tick, delta, op in events:
        if len(live) == 1 and tick > prev:
            out[next(iter(live))] += tick - prev
        key = (op.segment, op.index)
        if delta > 0:
            live[key] = op
        else:
            live.pop(key, None)
        prev = tick
    return out


def coverage(ops: list) -> dict:
    """Disjoint ticks of the step span on one card: TPC only, MME only, both, all-reduce, idle."""
    events = collections.defaultdict(collections.Counter)
    for o in ops:
        events[o.start][o.engine] += 1
        events[o.end][o.engine] -= 1
    live, totals = collections.Counter(), collections.Counter()
    ticks = sorted(events)
    for prev, tick in zip(ticks, ticks[1:]):
        live.update(events[prev])
        if live["TPC"] > 0 and live["MME"] > 0:
            totals["both"] += tick - prev
        elif live["TPC"] > 0 or live["MME"] > 0:
            totals["tpc" if live["TPC"] > 0 else "mme"] += tick - prev
        else:
            totals["ar" if live["AR"] > 0 else "idle"] += tick - prev
    totals["span"] = ticks[-1] - ticks[0] if ticks else 0
    return totals


def gaps(ops: list, top: int) -> list:
    """Largest idle stretches on one card (no engine busy), each with the op before and after it."""
    found, busy_until, last = [], None, None
    for o in sorted(ops, key=lambda x: x.start):
        if busy_until is not None and o.start > busy_until:
            found.append((o.start - busy_until, last, o))
        if busy_until is None or o.end >= busy_until:
            busy_until, last = o.end, o
    return sorted(found, key=lambda g: -g[0])[:top]


def arrivals(aligned: dict) -> dict:
    """Per rank, the tick its partial is ready at each all-reduce: the ROCE_AR start, or the round-closing op end on
    a card without in-chain all-reduce."""
    base = base_rank(aligned)
    if base is None:
        return {}
    closers = round_closers(aligned[base])
    return {r: [o.start for o in ar_ops(ops)] or closer_marks(ops, closers) for r, ops in aligned.items()}


def ar_rounds(aligned: dict) -> list:
    """One row per all-reduce: arrival per rank, the latest arrival, the end, and the critical rank."""
    arrive_at = arrivals(aligned)
    stamped = [v for v in (ar_ops(ops) for ops in aligned.values()) if v]
    n = min([len(v) for v in arrive_at.values()] + [len(v) for v in stamped]) if stamped else 0
    rounds = []
    for i in range(n):
        arrive = {r: v[i] for r, v in arrive_at.items()}
        last = max(arrive, key=arrive.get)
        rounds.append({"i": i, "arrive": arrive, "critical": last, "end": max(v[i].end for v in stamped),
                       "skew": arrive[last] - statistics.mean(arrive.values())})
    return rounds


def critical_ops(aligned: dict, rounds: list) -> list:
    """Ops of the card that arrived last at each all-reduce, between the previous all-reduce end and this one."""
    picked, prev_end = [], None
    for rd in rounds:
        r = rd["critical"]
        lo = prev_end if prev_end is not None else -1
        picked.extend(o for o in aligned[r] if o.engine != "AR" and lo <= o.start < rd["arrive"][r])
        prev_end = rd["end"]
    return picked


def ms(ticks: float) -> float:
    return ticks / TICKS_PER_US / 1000.0


def print_coverage(aligned: dict, metas: dict) -> None:
    print("card  ops   span_ms  tpc_only  mme_only  both   allreduce  idle   mme_busy_ms_by_engine  meta")
    for r in sorted(aligned):
        c = coverage(aligned[r])
        m = metas.get(r, {})
        note = "cleared=%s skipped_in_capture=%s" % (m.get("cleared", "?"), m.get("skipped_chains_in_capture", "?"))
        busy = " ".join("e%d %.3f" % (e, ms(t)) for e, t in mme_engine_busy(aligned[r]).items()) or "-"
        print("%4d %5d %9.3f %9.3f %9.3f %6.3f %9.3f %6.3f   %s   %s" % (
            r, len(aligned[r]), ms(c["span"]), ms(c["tpc"]), ms(c["mme"]), ms(c["both"]), ms(c["ar"]),
            ms(c["idle"]), busy, note))


def print_kernels(aligned: dict, crit: list, top: int) -> None:
    """Kernels on the critical path (the last-arriving card of each all-reduce round), ranked by exclusive time."""
    crit_table = kernel_table(crit)
    excl = {(r,) + key: ticks for r, ops in aligned.items() for key, ticks in exclusive_ticks(ops).items()}
    crit_excl = collections.Counter()
    for o in crit:
        crit_excl[o.name] += excl.get((o.rank, o.segment, o.index), 0)
    per_rank = {r: kernel_table(ops) for r, ops in aligned.items()}
    names = set(crit_table) | {n for t in per_rank.values() for n in t}
    ranked = sorted(names, key=lambda n: (-crit_excl.get(n, 0), -crit_table.get(n, [0, 0])[1], n))
    head = "".join("  r%d_ms" % r for r in sorted(aligned))
    print("kernel                                   excl_ms crit_ms  crit_n  avg_us" + head)
    for name in ranked[:top]:
        n, busy = crit_table.get(name, [0, 0])
        cells = "".join("%7.3f" % ms(per_rank[r].get(name, [0, 0])[1]) for r in sorted(aligned))
        print("%-40s %7.3f %7.3f %7d %7.1f%s" % (name[:40], ms(crit_excl.get(name, 0)), ms(busy), n,
                                                busy / n / TICKS_PER_US if n else 0.0, cells))


def busy_ticks(ops: list, lo: int, hi: int) -> int:
    """Ticks in [lo, hi) during which at least one op of `ops` ran."""
    total, cursor = 0, lo
    for o in sorted(ops, key=lambda x: x.start):
        start, end = max(o.start, cursor), min(o.end, hi)
        if end > start:
            total += end - start
            cursor = end
    return total


def mme_engine_busy(ops: list) -> dict:
    """Busy ticks of each matrix engine: an op counts on every engine in its mask, not only on its stamped lane."""
    mme = [o for o in ops if o.engine == "MME"]
    if not mme:
        return {}
    lo, hi = min(o.start for o in mme), max(o.end for o in mme)
    engines = sorted({e for o in mme for e in range(32) if o.mask >> e & 1})
    return {e: busy_ticks([o for o in mme if o.mask >> e & 1], lo, hi) for e in engines}


def critical_split(rounds: list, aligned: dict) -> tuple:
    """(busy, idle) ticks of the last-arriving card between the previous all-reduce end and its own arrival."""
    busy, idle, prev = 0, 0, 0
    for rd in rounds:
        r = rd["critical"]
        last = rd["arrive"][r]
        work = busy_ticks([o for o in aligned[r] if o.engine != "AR"], prev, last)
        busy, idle, prev = busy + work, idle + max(0, last - prev) - work, rd["end"]
    return busy, idle


def last_counts(rounds: list) -> str:
    return ", ".join("card %d x%d" % kv for kv in sorted(collections.Counter(rd["critical"] for rd in rounds).items()))


def print_ar_less(aligned: dict) -> None:
    base = base_rank(aligned)
    if base is None:
        return
    closers = round_closers(aligned[base])
    names = "/".join(dict.fromkeys(closers))
    for r, ops in sorted(aligned.items()):
        if not ar_ops(ops):
            print("card %d: no in-chain all-reduce, aligned on %d round-closing ops (%s); balanced all-reduce %.1f us"
                  % (r, len(closer_marks(ops, closers)), names, balanced_ar_ticks(aligned) / TICKS_PER_US))


def print_rounds(rounds: list, aligned: dict, top: int) -> None:
    if not rounds:
        print("no all-reduce rounds found: no cross-card view")
        return
    print_ar_less(aligned)
    latency = sum(rd["end"] - rd["arrive"][rd["critical"]] for rd in rounds)
    busy, idle = critical_split(rounds, aligned)
    tail = max(o.end for ops in aligned.values() for o in ops) - rounds[-1]["end"]
    print("all-reduce rounds=%d  critical compute %.3f ms (busy %.3f + idle %.3f) + AR after last arrival %.3f ms"
          " + tail %.3f ms" % (len(rounds), ms(busy + idle), ms(busy), ms(idle), ms(latency), ms(tail)))
    print("skew (latest minus mean arrival) total %.3f ms; even rounds %.3f, odd rounds %.3f" % (
        ms(sum(rd["skew"] for rd in rounds)), ms(sum(rd["skew"] for rd in rounds[0::2])),
        ms(sum(rd["skew"] for rd in rounds[1::2]))))
    print("last to arrive: " + last_counts(rounds))
    print("even rounds: %s; odd rounds: %s" % (last_counts(rounds[0::2]), last_counts(rounds[1::2])))
    for rd in sorted(rounds, key=lambda x: -x["skew"])[:top]:
        arr = " ".join("r%d=%.1f" % (r, t / TICKS_PER_US) for r, t in sorted(rd["arrive"].items()))
        print("  AR#%-3d skew %7.1f us  critical r%d  arrive_us %s" % (rd["i"], rd["skew"] / TICKS_PER_US,
                                                                     rd["critical"], arr))


def print_gaps(aligned: dict, top: int) -> None:
    for r in sorted(aligned):
        found = gaps(aligned[r], top)
        total = sum(g[0] for g in gaps(aligned[r], 10**9))
        print("card %d idle gaps: %d us total; largest:" % (r, round(total / TICKS_PER_US)))
        for length, before, after in found:
            print("  %7.1f us at %9.1f us  after %s  before %s" % (
                length / TICKS_PER_US, after.start / TICKS_PER_US, before.name[:34], after.name[:34]))


def print_unnamed(aligned: dict) -> None:
    table = kernel_table([o for ops in aligned.values() for o in ops if o.name.startswith("TPC_")])
    if not table:
        print("every TPC op is named")
        return
    print("unnamed TPC ops (no DEVICE_SYMBOL line for this card and address):")
    for name, (n, busy) in sorted(table.items(), key=lambda kv: -kv[1][1])[:20]:
        print("  %-24s n=%5d busy=%.3f ms" % (name, n, ms(busy)))


def write_csv(aligned: dict, path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "segment", "index", "engine", "lane", "name", "start_us", "end_us", "dur_us", "mask"])
        for r in sorted(aligned):
            for o in aligned[r]:
                w.writerow([r, o.segment, o.index, o.engine, o.lane, o.name, "%.2f" % (o.start / TICKS_PER_US),
                            "%.2f" % (o.end / TICKS_PER_US), "%.2f" % ((o.end - o.start) / TICKS_PER_US),
                            "0x%x" % o.mask])


def find_samples(trace_dir: Path) -> dict:
    """(batch, sample) -> {module: .ticks path}."""
    found = collections.defaultdict(dict)
    for path in trace_dir.glob("device_b*_m*_s*.ticks"):
        m = TICKS_RE.search(path.name)
        if m:
            found[(int(m.group(1)), int(m.group(3)))][int(m.group(2))] = path
    return found


def report_sample(key: tuple, paths: dict, symbols: dict, args: argparse.Namespace) -> None:
    ranks = {r: ops for r, ops in ((r, load_rank(p, symbols)) for r, p in paths.items()) if ops}
    print("\n=== batch %d sample %d: cards %s" % (key[0], key[1], ",".join(str(r) for r in sorted(ranks))))
    if not ranks:
        print("no ops ran inside the capture")
        return
    metas = {r: read_meta(p.with_suffix(".meta")) for r, p in paths.items()}
    aligned = align(ranks, ar_offsets(ranks))
    rounds = ar_rounds(aligned)
    print_coverage(aligned, metas)
    print_rounds(rounds, aligned, min(args.top, 8))
    print_kernels(aligned, critical_ops(aligned, rounds) if rounds else aligned[min(aligned)], args.top)
    print_gaps(aligned, min(args.top, 6))
    print_unnamed(aligned)
    if args.csv:
        write_csv(aligned, Path(args.csv) / ("ops_b%d_s%d.csv" % key))


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace_dir", type=Path)
    ap.add_argument("runner_log", type=Path)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--sample", type=int)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--csv", help="write the aligned ops of every sample to DIR/ops_b{B}_s{S}.csv")
    args = ap.parse_args(argv)
    symbols = load_symbols(args.runner_log)
    samples = find_samples(args.trace_dir)
    keys = [k for k in sorted(samples) if (args.batch is None or k[0] == args.batch)
            and (args.sample is None or k[1] == args.sample)]
    if not keys:
        print("no device_b*_m*_s*.ticks in %s match" % args.trace_dir, file=sys.stderr)
        return 1
    print("symbols: %d (card, address) names from %s" % (len(symbols), args.runner_log))
    for key in keys:
        report_sample(key, samples[key], symbols, args)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""chain_hazard_check.py: every read of a range ordered behind its last writer, every write behind the earlier readers
and writers, through the chain's SOB waits only. Each wait kind gets a chain that passes as built and fails once that
one wait is removed (the checker's own drop_wait). Unknown ranges and kernels without a direction entry are UNKNOWN,
never fine.  Run: python3 -I tests/test_chain_hazard_check.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import chain_hazard_check as ch  # noqa: E402

FAILS = []
CHECKS = [0]


def check(ok: bool, what: str) -> None:
    CHECKS[0] += 1
    if not ok:
        FAILS.append(what)
        print(f"FAIL {what}")


UNPACK = "0x1000"   # writes tensor 1, reads tensor 0
READER = "0x2000"   # reads tensor 0, writes tensor 1
TABLE = {UNPACK: {"name": "unpack", "writes": [1]}, READER: {"name": "reader", "writes": [1]}}


def tpc(kernel: str, src: tuple, dst: tuple, wait: str = "none", **kw) -> dict:
    op = {"eng": "tpc", "wait": wait, "signal": True, "kernel": kernel,
          "ranges": [{"lo": src[0], "hi": src[1], "arg": 0, "use": "?", "exact": True},
                     {"lo": dst[0], "hi": dst[1], "arg": 1, "use": "?", "exact": True}]}
    op.update(kw)
    return op


def mme(a: tuple, b: tuple, c: tuple, wait: str = "none", **kw) -> dict:
    op = {"eng": "mme", "wait": wait, "signal": True,
          "ranges": [{"lo": a[0], "hi": a[1], "use": "r", "exact": True},
                     {"lo": b[0], "hi": b[1], "use": "r", "exact": True},
                     {"lo": c[0], "hi": c[1], "use": "w", "exact": True}]}
    op.update(kw)
    return op


def chain(*ops, sob_reset: bool = True) -> dict:  # in_chain_sob_reset defaults to true in ChainBuildOptions
    return {"chain": 0, "sob_reset": sob_reset, "ops": [dict(o, i=i) for i, o in enumerate(ops)]}


W, X, A, C, D = (0, 100), (100, 200), (200, 300), (300, 400), (400, 500)


def verdict(c: dict) -> str:
    return ch.check_chain(c, TABLE).verdict


def must_need(c: dict, op_index: int, what: str) -> None:
    check(verdict(c) == "PASS", f"{what}: passes as built (got {verdict(c)})")
    dropped = ch.drop_wait(c, op_index)
    check(verdict(dropped) == "FAIL", f"{what}: fails with the wait of op {op_index} removed (got {verdict(dropped)})")


def test_wait_kinds() -> None:
    # Unpack (TPC) writes slot X, the MME reads X: read after write across engines.
    must_need(chain(tpc(UNPACK, W, X), mme(X, A, C, wait="tpc")), 1, "kWaitTpc, TPC write then MME read")
    must_need(chain(tpc(UNPACK, W, X), mme(X, A, C, wait="all")), 1, "kWaitAll, TPC write then MME read")
    # MME writes C, a TPC kernel reads C: read after write the other way.
    must_need(chain(mme(W, A, C), tpc(READER, C, D, wait="mme")), 1, "kWaitMme, MME write then TPC read")
    # The MME reads slot X, the next unpack overwrites X: write after read.
    must_need(chain(tpc(UNPACK, W, X), mme(X, A, C, wait="tpc"), tpc(UNPACK, D, X, wait="mme")), 2,
              "write after read: the refill of a slot waits for its reader")
    # Two writers of C: write after write.
    must_need(chain(mme(W, A, C), mme(X, A, C, wait="mme")), 1, "write after write, MME to MME")
    # Explicit SOB slots: the reader waits on the writer's own slot.
    must_need(chain(tpc(UNPACK, W, X, explicit=True, slot=3),
                    mme(X, A, C, explicit=True, slot=0, mask=1 << 3)), 1, "explicit SOB mask names the writer's slot")
    # Transitive: the MME waits for op 1, which waited for op 0.
    must_need(chain(tpc(UNPACK, W, X), tpc(READER, D, (600, 700), wait="tpc"), mme(X, A, C, wait="tpc")), 2,
              "a wait covers every earlier signalling op of its slots")


def test_rules_that_order_nothing() -> None:
    wrong_slot = chain(tpc(UNPACK, W, X, explicit=True, slot=3), mme(X, A, C, explicit=True, slot=0, mask=1 << 4))
    check(verdict(wrong_slot) == "FAIL", "an explicit mask on another slot does not order the read")
    silent = chain(tpc(UNPACK, W, X, signal=False), mme(X, A, C, wait="tpc"), sob_reset=False)
    check(verdict(silent) == "FAIL", "a writer that does not signal is invisible to a later wait")
    promoted = chain(tpc(UNPACK, W, X, signal=False), mme(X, A, C, wait="tpc"), sob_reset=True)
    check(verdict(promoted) == "PASS", "with in-chain SOB reset the last TPC op signals anyway")
    sibling = chain(tpc(UNPACK, W, X), tpc(READER, D, (600, 700), wait="tpc"),
                    tpc(READER, X, (700, 800), wait="tpc", same_group=True))
    check(verdict(sibling) == "PASS", "a same group sibling waits on the group entry snapshot (op 0 is before it)")
    sib_bad = chain(tpc(READER, D, (600, 700)), tpc(UNPACK, W, X, wait="tpc", same_group=False),
                    tpc(READER, X, (700, 800), wait="tpc", same_group=True))
    check(verdict(sib_bad) == "FAIL", "a same group sibling does not wait for its group mate")
    same_engine = chain(tpc(UNPACK, W, X), tpc(READER, X, D))
    check(verdict(same_engine) == "FAIL", "same engine order alone orders nothing (24 TPC engines, no SOB)")


def test_unknown_is_never_fine() -> None:
    nameless = chain(tpc("0x9999", W, X), mme(X, A, C))
    check(verdict(nameless) == "UNKNOWN", "a kernel without a direction entry makes the hazard UNKNOWN, not PASS")
    blind = chain(tpc(UNPACK, W, X), {"eng": "roce", "wait": "none", "signal": True, "ranges": [],
                                       "unknown": "in-chain all-reduce: NIC buffers not in the op"})
    rep = ch.check_chain(blind, TABLE)
    check(rep.verdict == "UNKNOWN" and any("NIC buffers" in u for u in rep.unknown),
          "an op whose ranges the host does not know is listed as unknown")
    loose = chain(tpc(UNPACK, W, X), mme(X, A, C))
    loose["ops"][1]["ranges"][0]["exact"] = False
    check(verdict(loose) in ("FAIL", "UNKNOWN") and verdict(loose) != "PASS", "an inexact range never passes a hazard")
    clean = chain(tpc(UNPACK, W, X), mme(X, A, C, wait="tpc"))
    check(verdict(clean) == "PASS", "ordered and known: PASS")


def test_mode_rules() -> None:
    modes = {"0x3000": {"name": "moe_ops", "rules": [{"when": {"s0": 0, "s4&2": 0}, "writes": [3]},
                                                     {"when": {"s0": 1}, "writes": [1]}]}}
    gather = tpc("0x3000", W, X, srfs=[0, 64, 8, 1, 0])
    gather["ranges"].append({"lo": 700, "hi": 800, "arg": 3, "use": "?", "exact": True})
    c = chain(gather, mme(X, A, C))
    check(ch.check_chain(c, modes).verdict == "PASS", "mode 0 writes tensor 3 only: tensor 1 is read, X unordered is no RAW")
    deq = tpc("0x3000", W, X, srfs=[1, 64, 8, 1, 0])
    check(ch.check_chain(chain(deq, mme(X, A, C)), modes).verdict == "FAIL", "mode 1 writes tensor 1: the MME read is a RAW")
    odd = tpc("0x3000", W, X, srfs=[5])
    check(ch.check_chain(chain(odd, mme(X, A, C)), modes).verdict == "UNKNOWN", "a mode without a rule stays unknown")


def test_open_tail() -> None:
    # The chain tail (in-chain SOB reset) waits only for SOBs the chain touched: a silent op, or a chain without the
    # reset, may still run when the next chain starts, so the next chain is not ordered behind it.
    silent = chain(tpc(UNPACK, W, X), tpc(READER, D, (600, 700), wait="tpc", signal=False),
                   mme(X, A, C, wait="tpc"), tpc(READER, (800, 900), (900, 1000), wait="mme"), sob_reset=True)
    rep = ch.check_chain(silent, TABLE)
    check(rep.verdict == "UNKNOWN" and any("open tail" in u and "op 1" in u for u in rep.unknown),
          "a silent op that is not the last TPC op leaves the tail open: the next chain is not ordered behind it")
    no_reset = chain(tpc(UNPACK, W, X), mme(X, A, C, wait="tpc"), sob_reset=False)
    check(any("open tail" in u for u in ch.check_chain(no_reset, TABLE).unknown), "no in-chain reset: open tail")
    closed = chain(tpc(UNPACK, W, X), mme(X, A, C, wait="tpc"), sob_reset=True)
    check(ch.check_chain(closed, TABLE).verdict == "PASS", "every op signals and the reset is on: the tail closes the chain")


def test_census() -> None:
    roce = {"eng": "roce", "wait": "none", "signal": True, "ranges": [], "unknown": "NIC buffers"}
    c = chain(tpc(UNPACK, W, X), tpc("0x9999", D, (600, 700)), mme(X, A, C, wait="tpc"), roce, sob_reset=True)
    c["ops"][2]["ranges"][0]["exact"] = False
    n = ch.census(c, TABLE)
    check(n == {"tpc directed": 1, "tpc undirected": 1, "mme exact": 0, "mme inexact": 1, "no ranges": 1},
          f"census counts ops by how well their ranges are known {n}")


def test_names_by_module(tmp: pathlib.Path) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "kernels_p9.tsv").write_text("3\t0x1000\tbanz_dsv4_mxfp4_unpack_sram_f8_slut\n1\t0x1000\tbanz_other\n",
                                        encoding="utf-8")
    kw = tmp / "kw.json"
    kw.write_text('{"banz_dsv4_mxfp4_unpack_sram_f8_slut": {"writes": [1]}}', encoding="utf-8")
    table = ch.load_table(str(kw), None, [tmp])
    on3, on1 = chain(tpc("0x1000", W, X), mme(X, A, C)), chain(tpc("0x1000", W, X), mme(X, A, C))
    on3["module"], on1["module"] = 3, 1
    check(ch.check_chain(on3, table).verdict == "FAIL", "module 3's 0x1000 is the unpack: the unordered read FAILs")
    check(ch.check_chain(on1, table).verdict == "UNKNOWN", "module 1's 0x1000 is another kernel without a direction")


HOT_SET = ["banz_dsv4_mxfp4_unpack_sram_f8_" + v for v in ("slut", "slut_ccv", "slut_lu", "a2", "fast", "fast_swz", "pc")] + [
    "banz_dsv4_swiglu_q32_bf16", "banz_moe_mme_ops_bf16", "banz_moe_mme_ops_kperm_bf16", "banz_dsv41_cm_mid_ahead_bf16",
    "banz_dsv41_cm_mid_ahead_kperm_bf16", "banz_dsv41_cm_mid_inline_bf16", "banz_dsv41_cm_mid_inline_kperm_bf16",
    "banz_dsv4_bf16_to_f8_row", "banz_dsv4_bf16_to_f8_row_kperm"]


def test_hot_set_directed() -> None:
    """Every kernel file the compact MoE path loads (banz_dsv41_compact_moe.hpp) has a write direction, and the gather
    kernel's rules cover every mode its main() dispatches (kernels/src/banz_moe_mme_ops_bf16.c)."""
    table = ch.json.loads((pathlib.Path(ch.__file__).parent / "kernel_writes.json").read_text(encoding="utf-8"))
    missing = [k for k in HOT_SET if not ("writes" in table.get(k, {}) or "rules" in table.get(k, {}))]
    check(not missing, f"hot set kernels without a direction: {missing}")
    for k in ("banz_moe_mme_ops_bf16", "banz_dsv41_cm_mid_inline_bf16"):
        for mode in range(8):
            got = ch.writes_of(table.get(k), {"srfs": [mode, 0, 0, 0, 0]})
            check(got is not None, f"{k} mode {mode} has a direction")


def test_strided() -> None:
    """Gate and up write alternate half rows of moe_gu (C pitch 2 x inter): disjoint byte sets with overlapping hulls."""
    gate = (0, 7 * 8192 + 4096, "w", True, 8192, 4096)
    up = (4096, 4096 + 7 * 8192 + 4096, "w", True, 8192, 4096)
    check(ch.clash(gate, up) == ("", False), "gate and up halves never clash")
    shifted = (2048, 2048 + 7 * 8192 + 4096, "w", True, 8192, 4096)
    check(ch.clash(gate, shifted) == ("WAW", True), "half rows that overlap by 2 KiB clash, sure")
    row_reader = (8192 + 100, 8192 + 200, "r", True, 0, 0)
    check(ch.clash(gate, row_reader) == ("RAW", True), "a dense read inside gate's second row is a sure RAW")
    gap_reader = (4096 + 100, 4096 + 200, "r", True, 0, 0)
    check(ch.clash(gate, gap_reader) == ("", False), "a dense read in the gap between gate's rows is no clash")
    tail = (7 * 8192 + 4096, 7 * 8192 + 4196, "r", True, 0, 0)
    check(ch.clash(gate, tail) == ("", False), "past the last row is no clash")
    other = (0, 5000, "w", True, 1024, 512)
    check(ch.clash(gate, other) == ("WAW", False), "different pitches: hull overlap, not sure")
    short = (0, 100, "w", True, 8192, 4096)
    inside = (50, 60, "r", True, 0, 0)
    check(ch.rows_of(short)[2] >= 1 and ch.clash(short, inside) == ("RAW", True),
          "a strided range shorter than one row is one dense row, never 0 rows and no clash")


def test_prove_edges() -> None:
    names = {UNPACK: {"name": "banz_dsv4_mxfp4_unpack_sram_f8_slut", "writes": [1]},
             READER: {"name": "banz_moe_mme_ops_bf16", "writes": [1]}}
    c = chain(tpc(UNPACK, W, X), mme(X, A, C, wait="tpc"), tpc(READER, C, D, wait="mme"))
    proof = ch.prove_edges(c, names)
    check(proof == {"unpack->mme": [1, 1], "mme->sink": [1, 1]},
          f"each unpack to MME and MME to sink wait is found and the chain FAILs without it {proof}")
    sample = ch.prove_sample(c, names)
    check(sample.get("unpack->mme", "").startswith("drop op 1's wait: FAIL chain") and "RAW op 0 " in sample["unpack->mme"]
          and sample.get("mme->sink", "").startswith("drop op 2's wait: FAIL chain"),
          f"the full check FAILs on the very pair once its wait is gone {sample}")
    path = ch.path_unknown(c, names)
    check(path == {"unknown": 0, "by name": {}}, f"the path has no unknown op {path}")
    loose = chain(tpc(UNPACK, W, X), mme(X, A, C, wait="tpc"), tpc("0x7777", C, D, wait="mme"))
    loose["ops"][1]["ranges"][0]["exact"] = False
    p2 = ch.path_unknown(loose, names)
    check(p2["unknown"] == 2 and p2["by name"] == {"mme inexact": 1, "tpc undirected 0x7777": 1},
          f"inexact MME and undirected kernels are counted by name {p2}")
    lost = chain(tpc(UNPACK, W, X), mme(X, A, C, wait="tpc"), tpc(READER, C, D, wait="mme", unknown="tensor 2 span unknown; "))
    p3 = ch.path_unknown(lost, names)
    check(p3["unknown"] == 1 and p3["by name"] == {"tpc span unknown banz_moe_mme_ops_bf16": 1},
          f"a directed TPC op with a tensor whose span is unknown is counted {p3}")


def test_drop_wait_report() -> None:
    c = chain(tpc(UNPACK, W, X), mme(X, A, C, wait="tpc"), tpc(READER, D, (600, 700), wait="mme"))
    needed = ch.needed_waits(c, TABLE)
    check(needed.get(1) is True and needed.get(2) is False,
          "needed_waits: the MME wait is load bearing, the last op's wait is not")


def test_records_file(tmp: pathlib.Path) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    rec = tmp / "chains_t1.jsonl"
    good = chain(tpc(UNPACK, W, X), mme(X, A, C, wait="tpc"))
    bad = chain(tpc(UNPACK, W, X), mme(X, A, C))
    rec.write_text(ch.dumps(good) + "\n" + ch.dumps(bad) + "\n", encoding="utf-8")
    total = ch.check_files([rec], TABLE)
    check(total.counts.get("PASS") == 1 and total.counts.get("FAIL") == 1, f"a records file is read chain by chain {total.counts}")
    check(ch.exit_code(total) == 1, "any FAIL exits 1")


def main() -> int:
    test_wait_kinds()
    test_rules_that_order_nothing()
    test_unknown_is_never_fine()
    test_mode_rules()
    test_open_tail()
    test_census()
    test_names_by_module(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "chain_hazard_tmp") / "names")
    test_prove_edges()
    test_strided()
    test_hot_set_directed()
    test_drop_wait_report()
    test_records_file(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("chain_hazard_tmp"))
    print(f"test_chain_hazard_check: {CHECKS[0]} checks, {len(FAILS)} failed")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())

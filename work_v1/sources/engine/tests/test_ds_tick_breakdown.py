"""Check the 4-card DeepSeek step breakdown on synthetic DEVICE_TICK snapshots (no accelerator needed)."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ds_tick_breakdown as bd

MASK = 2**32 - 1
# Each card's clock = true tick + offset; card 3's counter wraps through zero during the step.
CLOCK = {0: 1000, 1: 5_000_000, 2: 123, 3: 2**32 - 500}
UNPACK_END = {0: 400, 1: 450, 2: 700, 3: 500}  # card 2 arrives last at the first all-reduce
ATTN_END = {0: 1220, 1: 1600, 2: 1200, 3: 1210}  # card 1 arrives last at the second


def card_ops(r):
    """(name, lane, start, end) in true ticks for card r."""
    ops = [("TPC_a%d" % r, 0, 0, 100), ("MME_6x5120x24", 0, 100, 300), ("TPC_c%d" % r, 1, 150, UNPACK_END[r]),
           ("ROCE_AR_0", 0, UNPACK_END[r] + 10, 800), ("TPC_d%d" % r, 0, 900, ATTN_END[r])]
    if r == 0:
        ops.append(("TPC_e0", 0, 1400, 1450))  # leaves a 180-tick hole after the attention kernel
    if r == 3:
        ops.append(("TPC_dead", 2, 1300, 1320))  # no DEVICE_SYMBOL line for it
    last = max(o[3] for o in ops)
    ops.append(("ROCE_AR_1", 0, last + 10, 1800))
    return ops


def write_trace(folder):
    for r in range(4):
        rows = ["%d,%d,%d,%d,%s,%d,%d,%d" % (777, r, 7, i, name, lane, (s + CLOCK[r]) & MASK, (e + CLOCK[r]) & MASK)
                for i, (name, lane, s, e) in enumerate(card_ops(r))]
        rows.append("777,%d,9,0,TPC_a%d,0,0,0" % (r, r))  # a slot that did not run in this step
        (folder / ("device_b6_m%d_s5.ticks" % r)).write_text("\n".join(rows) + "\n")
        (folder / ("device_b6_m%d_s5.meta" % r)).write_text("cleared=1\nskipped_chains_in_capture=0\n")
    lines = ["DEVICE_SYMBOL,0,TPC_a1,wrong_card_name"]  # the same address on another card names nothing here
    for r in range(4):
        lines += ["DEVICE_SYMBOL,%d,TPC_a%d,k_norm" % (r, r), "DEVICE_SYMBOL,%d,TPC_c%d,k_unpack" % (r, r),
                  "DEVICE_SYMBOL,%d,TPC_d%d,k_attn" % (r, r)]
    lines.append("DEVICE_SYMBOL,0,TPC_e0,k_glue")
    log = folder / "runner.log"
    log.write_text("\n".join(lines) + "\n")
    return log


class BreakdownTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("BANZ_TEST_TMP"))
        self.folder = Path(self.tmp.name)
        self.log = write_trace(self.folder)
        symbols = bd.load_symbols(self.log)
        ranks = {r: bd.load_rank(self.folder / ("device_b6_m%d_s5.ticks" % r), symbols) for r in range(4)}
        self.aligned = bd.align(ranks, bd.ar_offsets(ranks))

    def tearDown(self):
        self.tmp.cleanup()

    def test_clocks_align_on_allreduce_ends(self):
        for r in range(4):
            got = [(o.name, o.start, o.end) for o in self.aligned[r]]
            self.assertEqual(got[0], ("k_norm", 0, 100))
            self.assertEqual([o.end for o in self.aligned[r] if o.engine == "AR"], [800, 1800])

    def test_names_are_per_card(self):
        self.assertEqual(self.aligned[1][0].name, "k_norm")
        self.assertIn("TPC_dead", [o.name for o in self.aligned[3]])
        self.assertEqual(len(self.aligned[0]), 7)  # the zero slot is not an op

    def test_rounds_find_the_late_card_and_the_skew(self):
        rounds = bd.ar_rounds(self.aligned)
        self.assertEqual([rd["critical"] for rd in rounds], [2, 1])
        self.assertAlmostEqual(rounds[0]["skew"], 710 - (410 + 460 + 710 + 510) / 4.0)
        crit = bd.kernel_table(bd.critical_ops(self.aligned, rounds))
        self.assertEqual(crit["k_unpack"], [1, 550])
        self.assertEqual(crit["k_attn"], [1, 700])

    def test_exclusive_time_skips_overlap(self):
        excl = bd.exclusive_ticks(self.aligned[2])
        by_name = {o.name: excl.get((o.segment, o.index), 0) for o in self.aligned[2]}
        # k_unpack runs 150 to 700 next to the MME until 300; k_norm runs alone; the MME is alone 100 to 150 only.
        self.assertEqual((by_name["k_unpack"], by_name["k_norm"], by_name["MME_6x5120x24"]), (400, 100, 50))

    def test_coverage_and_gaps(self):
        c = bd.coverage(self.aligned[0])
        self.assertEqual((c["tpc"], c["mme"], c["both"], c["ar"], c["idle"], c["span"]),
                         (570, 50, 150, 730, 300, 1800))
        length, before, after = bd.gaps(self.aligned[0], 1)[0]
        self.assertEqual((length, before.name, after.name), (180, "k_attn", "k_glue"))

    def test_cli_report(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bd.main([str(self.folder), str(self.log), "--csv", str(self.folder)])
        text = out.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("last to arrive: card 1 x1, card 2 x1", text)
        self.assertIn("TPC_dead", text)
        self.assertTrue((self.folder / "ops_b6_s5.csv").exists())


# A card that runs per-layer chains has no ROCE_AR stamps (rank 0 of the live b6 step: its all-reduce is posted by
# the host). Cards 1 to 3 run the in-chain all-reduce. True ticks below; T_AR is the time from the last arrival to
# the end of every card's all-reduce, card 0 resumes L0 after each end, the others after L_IN.
T_AR, L0, L_IN = 500, 800, 300
ARRIVE = [{0: 1000, 1: 1100, 2: 1900, 3: 1300},  # card 2 last
          {0: 4200, 1: 3600, 2: 3500, 3: 3700},  # card 0 last
          {0: 5900, 1: 5800, 2: 5700, 3: 6100},  # card 3 last
          {0: 8800, 1: 8300, 2: 8400, 3: 8200}]  # card 0 last
CLOSER = ["k_close_attn", "k_close_ffn"]
CLOCK_PL = {0: 777_777, 1: 40, 2: 2**32 - 3000, 3: 9_000_000}


def per_layer_ops(r):
    """(name, start, end) in true ticks: work and a round-closing op per round; ROCE_AR only on cards 1 to 3."""
    ops, resume = [], 0
    for k, arrive in enumerate(ARRIVE):
        end = max(arrive.values()) + T_AR
        ops += [("TPC_b%d" % r, resume, arrive[r] - 100), ("TPC_c%d%d" % (r, k % 2), arrive[r] - 100, arrive[r])]
        if r != 0:
            ops.append(("ROCE_AR_%d" % k, arrive[r], end))
        resume = end + (L0 if r == 0 else L_IN)
    return ops


def write_per_layer_trace(folder):
    lines = []
    for r in range(4):
        rows = ["1,%d,3,%d,%s,0,%d,%d" % (r, i, name, (s + CLOCK_PL[r]) & MASK, (e + CLOCK_PL[r]) & MASK)
                for i, (name, s, e) in enumerate(per_layer_ops(r))]
        (folder / ("device_b6_m%d_s8.ticks" % r)).write_text("\n".join(rows) + "\n")
        lines += ["DEVICE_SYMBOL,%d,TPC_b%d,k_work" % (r, r)]
        lines += ["DEVICE_SYMBOL,%d,TPC_c%d%d,%s" % (r, r, j, CLOSER[j]) for j in range(2)]
    log = folder / "runner.log"
    log.write_text("\n".join(lines) + "\n")
    return log


class ArLessCardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("BANZ_TEST_TMP"))
        self.folder = Path(self.tmp.name)
        self.log = write_per_layer_trace(self.folder)
        symbols = bd.load_symbols(self.log)
        self.ranks = {r: bd.load_rank(self.folder / ("device_b6_m%d_s8.ticks" % r), symbols) for r in range(4)}
        self.aligned = bd.align(self.ranks, bd.ar_offsets(self.ranks))

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_closers_come_from_a_card_with_allreduce(self):
        self.assertEqual(bd.round_closers(self.ranks[2]), CLOSER * 2)

    def test_card_without_allreduce_aligns_on_its_round_closers(self):
        for r in range(4):
            self.assertEqual([(o.start, o.end) for o in self.aligned[r]][:2],
                             [(0, ARRIVE[0][r] - 100), (ARRIVE[0][r] - 100, ARRIVE[0][r])])

    def test_rounds_include_the_card_without_allreduce(self):
        rounds = bd.ar_rounds(self.aligned)
        self.assertEqual([rd["critical"] for rd in rounds], [2, 0, 3, 0])
        self.assertEqual([rd["arrive"][0] for rd in rounds], [a[0] for a in ARRIVE])
        self.assertEqual(bd.balanced_ar_ticks(self.aligned), T_AR)

    def test_cli_counts_the_card_without_allreduce(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bd.main([str(self.folder), str(self.log), "--sample", "8"])
        text = out.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("card 0: no in-chain all-reduce, aligned on 4 round-closing ops", text)
        self.assertIn("last to arrive: card 0 x2, card 2 x1, card 3 x1", text)
        self.assertIn("even rounds: card 2 x1, card 3 x1; odd rounds: card 0 x2", text)


class QueueMaskTest(unittest.TestCase):
    """A matrix job on both engines counts as busy time on both (the row's mask), not on its probed lane alone."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "device_b6_m0_s5.ticks"
        self.path.write_text("7,0,1,0,MME_6x5120x24,0,100,300,0x3\n7,0,1,1,MME_6x5120x24,1,300,350,0x2\n"
                             "7,0,1,2,TPC_a0,4,100,200\n")
        self.ops = bd.load_rank(self.path, {})

    def tearDown(self):
        self.tmp.cleanup()

    def test_masks_read(self):
        self.assertEqual([o.mask for o in self.ops], [3, 16, 2])

    def test_mme_busy_counts_every_engine_of_a_job(self):
        self.assertEqual(bd.mme_engine_busy(self.ops), {0: 200, 1: 250})
        self.assertEqual(bd.mme_engine_busy([o for o in self.ops if o.engine == "TPC"]), {})

    def test_alignment_and_csv_keep_the_mask(self):
        aligned = bd.align({0: self.ops}, {0: 0})
        self.assertEqual([o.mask for o in aligned[0]], [3, 16, 2])
        out = Path(self.tmp.name) / "ops.csv"
        bd.write_csv(aligned, out)
        lines = out.read_text().splitlines()
        self.assertTrue(lines[0].endswith(",dur_us,mask"))
        self.assertIn(",MME_6x5120x24,", lines[1])
        self.assertTrue(lines[1].endswith(",0x3"))

    def test_coverage_prints_busy_by_engine(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            bd.print_coverage(bd.align({0: self.ops}, {0: 0}), {})
        self.assertIn("e0 0.004 e1 0.005", out.getvalue())


if __name__ == "__main__":
    unittest.main()

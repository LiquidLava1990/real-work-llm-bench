"""Tests of the lever register (levers/register.json) and its tool. Run: python3 -I tools/test_lever_register.py
The real tree test is the gate: every BANZ_ switch the engine reads has an entry, and no entry names a switch nobody
reads any more. Fixture trees go under BANZ_TEST_SCRATCH, else under <tree parent>/_scratch_forge (never /tmp).
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lever_register as reg  # noqa: E402

TREE = HERE.parent
SCRATCH = pathlib.Path(os.environ.get("BANZ_TEST_SCRATCH") or TREE.parent / "_scratch_forge")
FAMILIES = {
    "layouts": ["TP1", "TP2", "TP4", "TP8", "EP4", "EP8"],
    "models": {"alpha": {"name_prefixes": ["BANZ_ALPHA_"], "path_words": ["alpha"], "layouts": ["TP1", "TP4"]},
               "beta": {"name_prefixes": ["BANZ_BETA_"], "path_words": ["beta"], "layouts": ["TP4", "EP4"]}},
    "kinds": [{"kind": "path", "pattern": "_(ELF|DIR)$"}, {"kind": "debug", "pattern": "(PROF|TRACE)"}],
    "scan": {"roots": ["engine", "tools"], "suffixes": [".cpp", ".hpp"]},
}
SOURCES = {
    "engine/src/core.cpp": 'auto a = std::getenv("BANZ_GATHER");\nint b = read("BANZ_ALPHA_FAST");\n',
    "tools/banz_beta_runner.cpp": 'x("BANZ_CODE_LOAD"); y("BANZ_BETA_PROF");\nlog("\\"BANZ_ESCAPED\\" set");\n',
    "tools/banz_alpha_x.hpp": 'const char* p = "BANZ_PREFIX_";  // a prefix, not a switch\nz("BANZ_ALPHA_ELF");\n',
    "engine/tests/t.cpp": 'setenv("BANZ_ONLY_TEST", "1", 1);\n',
    "tools/test_thing.cpp": 'setenv("BANZ_ONLY_TEST2", "1", 1);\n',
    "tools/helper.py": 'os.environ["BANZ_PY_ONLY"] = "1"\n',
}
ROUND15_SWITCHES = frozenset({
    "BANZ_CHAIN_RECORD_DIR", "BANZ_CHAIN_RECORD_EVERY", "BANZ_CHAIN_RECORD_MAX", "BANZ_CHAIN_RECORD_SKIP",
    "BANZ_CORE_EXCHANGE_FP32", "BANZ_CORE_PACK_VIEW", "BANZ_DSV41_IDX_CAND_CHECK_DIR",
    "BANZ_DSV41_IDX_CAND_DENSE_CHECK", "BANZ_DSV41_IDX_REAL_ROWS", "BANZ_DSV41_PREFIX_STOPS",
    "BANZ_DSV41_PREWARM_MARKS", "BANZ_KEEP_CORE", "BANZ_LAST_WORDS", "BANZ_MOE_WINDOWS", "BANZ_QWEN4_DRAFT_PAY",
    "BANZ_ROPE_TAIL_SKIP_PREFIX", "BANZ_TPC_VARIANTS"})
ROUND15_TUNABLE = frozenset({"BANZ_DSV41_IDX_REAL_ROWS", "BANZ_ROPE_TAIL_SKIP_PREFIX", "BANZ_TPC_VARIANTS"})
WEB = ("| `GW_OLD_GATHER` | [alpha] BANZ_GATHER=exact first try | MEASURED | f |\n"
       "| `GW_NEW_GATHER` | [alpha] BANZ_GATHER=exact again, BANZ_CODE_LOAD too | MEASURED | f |\n")


def judged_entry(name: str, model: str, state: str, value: str = "1") -> dict:
    return {"name": name, "kind": "speed", "values": ["0", "1"], "default": "0", "layouts": ["TP1", "TP4"],
            "needs": {"kernels": [], "spec": [], "firmware": "", "switches": {}}, "conflicts": [], "text": "same",
            "status": {model: {"state": state, "value": value, "reason": "hand", "web": ["GW_X"]}},
            "web": ["GW_X"], "read_at": [], "reads": 0, "judged": "hand"}


class Fixture(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.root = pathlib.Path(tempfile.mkdtemp(dir=SCRATCH))
        for rel, text in SOURCES.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
        (self.root / "levers").mkdir()
        (self.root / "levers" / "families.json").write_text(json.dumps(FAMILIES), encoding="utf-8")
        self.web = self.root / "web.md"
        self.web.write_text(WEB, encoding="utf-8")
        self.families = reg.load_families(self.root)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def seeded(self, levers: list[dict] | None = None) -> dict:
        register = {"schema": reg.SCHEMA, "levers": levers or []}
        return reg.seed(register, reg.scan(self.root, self.families), self.families, self.web.read_text("utf-8"), [])


class ScanTests(Fixture):
    def test_scan_finds_exact_literals_outside_tests(self) -> None:
        found = reg.scan(self.root, self.families)
        self.assertEqual(sorted(found), ["BANZ_ALPHA_ELF", "BANZ_ALPHA_FAST", "BANZ_BETA_PROF", "BANZ_CODE_LOAD",
                                         "BANZ_GATHER"])
        self.assertEqual(found["BANZ_GATHER"], ["engine/src/core.cpp:1"])

    def test_scan_of_the_real_tree_finds_hundreds(self) -> None:
        found = reg.scan(TREE, reg.load_families(TREE))
        self.assertGreater(len(found), 500)
        self.assertIn("BANZ_QWEN4_P3_GDN_TILE4_COW", found)
        self.assertIn("BANZ_TPC_CODE_LOAD", found)


class CheckTests(Fixture):
    def test_missing_and_stale_both_fail(self) -> None:
        register = self.seeded()
        register["levers"] = [e for e in register["levers"] if e["name"] != "BANZ_GATHER"]
        register["levers"].append(judged_entry("BANZ_GONE", "alpha", "live"))
        problems = reg.check(register, reg.scan(self.root, self.families), self.families)
        text = "\n".join(problems)
        self.assertIn("missing in the register: BANZ_GATHER", text)
        self.assertIn("registered but no longer read: BANZ_GONE", text)

    def test_seeded_register_passes(self) -> None:
        self.assertEqual(reg.check(self.seeded(), reg.scan(self.root, self.families), self.families), [])

    def test_bad_fields_are_named(self) -> None:
        bad = judged_entry("BANZ_GATHER", "alpha", "maybe")
        bad["text"] = "sometimes"
        bad["layouts"] = ["TP3"]
        bad["status"]["gamma"] = {"state": "live", "value": "1", "reason": "", "web": []}
        errors = reg.validate_entry(bad, self.families)
        joined = "\n".join(errors)
        for word in ("state maybe", "text sometimes", "layout TP3", "model gamma"):
            self.assertIn(word, joined)

    def test_duplicate_entry_fails(self) -> None:
        register = self.seeded()
        register["levers"].append(dict(register["levers"][0]))
        problems = reg.check(register, reg.scan(self.root, self.families), self.families)
        self.assertTrue(any("twice" in p for p in problems))


class SeedTests(Fixture):
    def test_seed_fills_models_kind_web_and_sites(self) -> None:
        by_name = {e["name"]: e for e in self.seeded()["levers"]}
        self.assertEqual(sorted(by_name["BANZ_ALPHA_FAST"]["status"]), ["alpha"])
        self.assertEqual(sorted(by_name["BANZ_CODE_LOAD"]["status"]), ["beta"])  # read only in a beta file
        self.assertEqual(sorted(by_name["BANZ_GATHER"]["status"]), ["alpha", "beta"])  # common
        self.assertEqual(by_name["BANZ_ALPHA_ELF"]["kind"], "path")
        self.assertEqual(by_name["BANZ_BETA_PROF"]["kind"], "debug")
        self.assertEqual(by_name["BANZ_GATHER"]["web"], ["GW_OLD_GATHER", "GW_NEW_GATHER"])
        self.assertEqual(by_name["BANZ_GATHER"]["status"]["alpha"]["state"], "not judged")
        self.assertEqual(by_name["BANZ_GATHER"]["judged"], "no")

    def test_seed_keeps_hand_fields_and_drops_stale_unjudged(self) -> None:
        hand = judged_entry("BANZ_GATHER", "alpha", "candidate", "exact")
        stale = dict(judged_entry("BANZ_OLD", "alpha", "live"), judged="no")
        by_name = {e["name"]: e for e in self.seeded([hand, stale])["levers"]}
        self.assertNotIn("BANZ_OLD", by_name)
        kept = by_name["BANZ_GATHER"]
        self.assertEqual(kept["status"]["alpha"]["state"], "candidate")
        self.assertEqual(kept["web"], ["GW_X"])
        self.assertEqual(kept["read_at"], ["engine/src/core.cpp:1"])

    def test_seed_marks_release_switches(self) -> None:
        rel = [{"name": "a2", "model": "alpha", "state": "candidate",
                "switches": {"BANZ_ALPHA_FAST": "1", "BANZ_GATHER": "exact"}},
               {"name": "a1", "model": "alpha", "state": "live", "switches": {"BANZ_ALPHA_FAST": "1"}}]
        register = reg.seed({"schema": reg.SCHEMA, "levers": []}, reg.scan(self.root, self.families), self.families,
                            WEB, rel)
        by_name = {e["name"]: e for e in register["levers"]}
        fast = by_name["BANZ_ALPHA_FAST"]
        self.assertEqual((fast["status"]["alpha"]["state"], fast["status"]["alpha"]["value"]), ("live", "1"))
        self.assertIn("a1", fast["status"]["alpha"]["reason"])
        self.assertEqual(fast["judged"], "release")
        gather = by_name["BANZ_GATHER"]["status"]["alpha"]
        self.assertEqual((gather["state"], gather["value"]), ("candidate", "exact"))  # only in the candidate

    def test_previous_release_sets_nothing(self) -> None:
        rel = [{"name": "a0", "model": "alpha", "state": "previous", "switches": {"BANZ_ALPHA_FAST": "1"}}]
        register = reg.seed({"schema": reg.SCHEMA, "levers": []}, reg.scan(self.root, self.families), self.families,
                            WEB, rel)
        fast = next(e for e in register["levers"] if e["name"] == "BANZ_ALPHA_FAST")
        self.assertEqual((fast["status"]["alpha"]["state"], fast["judged"]), ("not judged", "no"))

    def test_judgements_win_and_mark_hand(self) -> None:
        hand = {"BANZ_GATHER": {"text": "changes", "status": {"alpha": {"state": "wrong", "value": "block",
                                                                         "reason": "planted", "web": ["GW_P"]}}}}
        register = reg.seed({"schema": reg.SCHEMA, "levers": []}, reg.scan(self.root, self.families), self.families,
                            WEB, [], hand)
        entry = next(e for e in register["levers"] if e["name"] == "BANZ_GATHER")
        self.assertEqual((entry["judged"], entry["text"]), ("hand", "changes"))
        self.assertEqual(entry["status"]["alpha"]["state"], "wrong")
        self.assertEqual(entry["status"]["beta"]["state"], "not judged")  # models not named keep their seed

    def test_judgement_for_an_unread_switch_fails_check(self) -> None:
        register = reg.seed({"schema": reg.SCHEMA, "levers": []}, reg.scan(self.root, self.families), self.families,
                            WEB, [], {"BANZ_NOBODY": {"text": "same"}})
        problems = reg.check(register, reg.scan(self.root, self.families), self.families)
        self.assertTrue(any("BANZ_NOBODY" in p for p in problems))


class EnvFileTests(unittest.TestCase):
    def test_env_lines(self) -> None:
        text = ('# c\nexport BANZ_A=1\nBANZ_B="${BANZ_B:-2}"\nBANZ_A=3\nOTHER=4\n  export BANZ_C="x y"\n'
                'BANZ_D=${BANZ_D:-on}  # tail\n')
        self.assertEqual(reg.parse_env_text(text), {"BANZ_A": "3", "BANZ_B": "2", "BANZ_C": "x y", "BANZ_D": "on"})


class CandidateTests(Fixture):
    def test_candidates_for_model_and_layout(self) -> None:
        register = self.seeded([judged_entry("BANZ_GATHER", "alpha", "candidate", "exact"),
                                judged_entry("BANZ_ALPHA_FAST", "alpha", "wrong")])
        names = [e["name"] for e in reg.candidates(register, "alpha", "TP1")]
        self.assertEqual(names, ["BANZ_GATHER"])
        self.assertEqual(reg.candidates(register, "alpha", "EP8"), [])
        self.assertEqual(reg.candidates(register, "beta", "TP4"), [])


class CliTests(Fixture):
    def run_cli(self, argv: list[str]) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = reg.main(argv)
        return code, out.getvalue()

    def test_seed_then_check_by_cli(self) -> None:
        code, _ = self.run_cli(["seed", "--root", str(self.root), "--web", str(self.web)])
        self.assertEqual(code, 0)
        code, text = self.run_cli(["check", "--root", str(self.root)])
        self.assertEqual(code, 0, text)
        (self.root / "engine/src/new.cpp").write_text('q("BANZ_NEW_ONE");\n', encoding="utf-8")
        code, text = self.run_cli(["check", "--root", str(self.root)])
        self.assertEqual(code, 1)
        self.assertIn("BANZ_NEW_ONE", text)


class DocTests(Fixture):
    """SPEED_LEVERS.md: written from the register only, per model and state; check fails when it is stale."""

    def register(self) -> dict:
        fast = judged_entry("BANZ_ALPHA_FAST", "alpha", "candidate", "2")
        fast["needs"]["kernels"], fast["status"]["alpha"]["reason"] = ["k_fast"], "a | pipe in the reason"
        gather = judged_entry("BANZ_GATHER", "alpha", "live", "exact")
        gather["status"]["beta"] = {"state": "off", "value": "", "reason": "slower on four cards", "web": []}
        prof = judged_entry("BANZ_BETA_PROF", "beta", "live")
        prof["kind"] = "debug"
        return self.seeded([fast, gather, prof])

    def test_doc_tables_per_model_and_state(self) -> None:
        import speed_levers_doc as doc
        text = doc.render(self.register(), self.families)
        self.assertTrue(text.startswith("# Speed levers"))
        self.assertIn("generated", text.splitlines()[3])
        alpha, beta = text.index("## alpha"), text.index("## beta")
        self.assertLess(alpha, text.index("| BANZ_ALPHA_FAST | 2 |"))
        self.assertLess(text.index("| BANZ_ALPHA_FAST | 2 |"), beta)
        self.assertIn("kernel k_fast", text)
        self.assertIn("a \\| pipe in the reason", text)
        self.assertIn("slower on four cards", text[beta:])
        self.assertNotIn("| BANZ_BETA_PROF |", text)  # debug switches are counted, not listed
        self.assertIn("not judged", text)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_doc_by_cli_and_check_sees_it_stale(self) -> None:
        reg.write_text(self.root / "levers" / "register.json", reg.dump_register(self.register()))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(reg.main(["doc", "--root", str(self.root)]), 0)
            self.assertEqual(reg.main(["check", "--root", str(self.root)]), 0)
        path = self.root / "levers" / "SPEED_LEVERS.md"
        path.write_text(path.read_text(encoding="utf-8") + "hand edit\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(reg.main(["check", "--root", str(self.root)]), 1)
        self.assertIn("SPEED_LEVERS.md", out.getvalue())


class KeyAndNoteTests(Fixture):
    """Lever keys beside the switches (canonical catalog, runner keys, autotune knobs) and notes with their source."""

    def test_key_check_names_missing_and_stale(self) -> None:
        register = {"keys": [{"name": "warm_tpc_icache", "where": ["canonical"], "notes": []},
                             {"name": "gone_key", "where": ["canonical"], "notes": []}]}
        found = {"warm_tpc_icache": ["canonical"], "new_key": ["runner banz_x_runner.cpp"]}
        problems = reg.check_keys(register, found)
        self.assertIn("lever key missing in the register: new_key (runner banz_x_runner.cpp)", problems)
        self.assertIn("lever key registered but no longer in the code: gone_key", problems)

    def test_notes_land_on_switches_keys_and_general(self) -> None:
        notes = {"switches": {"BANZ_GATHER": [{"text": "exact is faster", "source": "a.md:3"}],
                              "BANZ_NOBODY": [{"text": "x", "source": "a.md:4"}]},
                 "keys": {"warm_tpc_icache": [{"text": "keeps the cache warm", "source": "a.md:5"}]},
                 "general": [{"text": "env beats the spec", "source": "a.md:1"}]}
        register = self.seeded()
        reg.apply_notes(register, notes, {"warm_tpc_icache": ["canonical"]})
        by_name = {e["name"]: e for e in register["levers"]}
        self.assertEqual(by_name["BANZ_GATHER"]["notes"][0]["source"], "a.md:3")
        self.assertEqual(register["keys"][0]["notes"][0]["text"], "keeps the cache warm")
        self.assertEqual(register["notes"][0]["text"], "env beats the spec")
        self.assertEqual(register["orphan_notes"], ["BANZ_NOBODY"])

    def test_doc_lists_keys_knobs_and_notes(self) -> None:
        import speed_levers_doc as doc
        register = self.seeded()
        reg.apply_notes(register, {"general": [{"text": "env beats the spec", "source": "a.md:1"}],
                                   "keys": {"read_slice_rows": [{"text": "rows a slice", "source": "a.md:2"}]}},
                        {"warm_tpc_icache": ["canonical"], "read_slice_rows": ["autotune knob"]})
        text = doc.render(register, self.families)
        self.assertIn("SPDX-License-Identifier: Apache-2.0", text[:256])
        knobs = text[text.index("## Autotune knobs"):]
        self.assertIn("`read_slice_rows`", knobs)
        self.assertIn("| `warm_tpc_icache` | canonical |", text)
        self.assertIn("env beats the spec (a.md:1)", text)


CORE = {"features": [
    {"id": "gather", "area": "attention", "title": "gather", "decision": "MOVE", "target": "core/attention",
     "plan": 1, "switches": ["BANZ_GATHER", "BANZ_ALPHA_FAST", "BANZ_GONE"]},
    {"id": "ops", "area": "host", "title": "ops", "decision": "MAYBE", "target": "engine",
     "plan": 7, "switches": ["BANZ_CODE_LOAD", "BANZ_BETA_PROF", "BANZ_GATHER"]}]}


class CoreDecisionTests(Fixture):
    """levers/core.json: every read switch sits in one feature with one decision (IN, MOVE, MODEL, DROP)."""

    def test_check_core_names_unplaced_unread_bad_and_twice(self) -> None:
        problems = "\n".join(reg.check_core(self.seeded(), reg.scan(self.root, self.families), CORE))
        self.assertIn("no core decision: BANZ_ALPHA_ELF", problems)
        self.assertIn("core feature gather names a switch nobody reads: BANZ_GONE", problems)
        self.assertIn("core feature ops has decision MAYBE", problems)
        self.assertIn("BANZ_GATHER is in two core features", problems)
        self.assertIn("core feature ops has plan item 7", problems)
        self.assertNotIn("core feature gather has plan item", problems)

    def test_plan_item_is_required(self) -> None:
        core = {"features": [{"id": "loose", "area": "a", "title": "t", "decision": "IN", "target": "engine",
                              "switches": ["BANZ_GATHER"]}]}
        self.assertIn("core feature loose has no plan item", "\n".join(reg.core_index(core)[1]))
        core["features"][0]["plan"] = None  # none: no plan item touches it, it stays where it is
        self.assertEqual(reg.core_index(core)[1], [])

    def test_no_core_file_no_core_check(self) -> None:
        self.assertEqual(reg.check_core(self.seeded(), reg.scan(self.root, self.families), None), [])

    def test_seed_writes_the_field_and_a_new_switch_fails_check(self) -> None:
        good = {"features": [{"id": "all", "area": "a", "title": "t", "decision": "IN", "target": "engine",
                              "plan": None, "switches": sorted(reg.scan(self.root, self.families))}]}
        (self.root / "levers" / "core.json").write_text(json.dumps(good), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(reg.main(["seed", "--root", str(self.root), "--web", str(self.web)]), 0)
            self.assertEqual(reg.main(["check", "--root", str(self.root)]), 0)
        entry = next(e for e in reg.load_register(self.root)["levers"] if e["name"] == "BANZ_GATHER")
        self.assertEqual(entry["core"], {"feature": "all", "decision": "IN"})
        (self.root / "engine/src/new.cpp").write_text('q("BANZ_NEW_ONE");\n', encoding="utf-8")
        reg.write_text(self.root / "levers" / "register.json", reg.dump_register(reg.seed(
            reg.load_register(self.root), reg.scan(self.root, self.families), self.families, WEB, [])))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(reg.main(["check", "--root", str(self.root)]), 1)
        self.assertIn("no core decision: BANZ_NEW_ONE", out.getvalue())


class RealTreeTests(unittest.TestCase):
    """The gate on this tree: the register matches the source, and the release switches are judged by hand."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.families = reg.load_families(TREE)
        cls.register = reg.load_register(TREE)
        cls.found = reg.scan(TREE, cls.families)

    def test_register_matches_the_source(self) -> None:
        self.assertEqual(reg.check(self.register, self.found, self.families), [])

    def test_release_switches_are_judged(self) -> None:
        by_name = {e["name"]: e for e in self.register["levers"]}
        releases = reg.load_releases(TREE)
        self.assertGreaterEqual(len(releases), 3)  # live and candidate of each model; q6a went live as q6b
        live = {r["model"]: r["switches"] for r in releases if r["state"] == "live"}
        for rel in releases:
            for name, value in rel["switches"].items():
                if name not in self.found:
                    continue
                with self.subTest(release=rel["name"], switch=name):
                    entry = by_name[name]
                    self.assertIn(entry["status"].get(rel["model"], {}).get("state"), ("live", "candidate"))
                    self.assertNotEqual(entry["judged"], "no")
                    changed = live.get(rel["model"], {}).get(name) != value
                    if rel["state"] == "candidate" and changed and entry["kind"] != "path":  # each release its own files
                        self.assertEqual(entry["judged"], "hand", "a round 14 candidate switch is judged by hand")

    def test_known_incidents_are_registered(self) -> None:
        by_name = {e["name"]: e for e in self.register["levers"]}
        self.assertNotIn("BANZ_MOE_DGU_WAVES", by_name)  # removed at aad60bb; the incident stays as a note
        general = " ".join(n["text"] for n in self.register["notes"])
        self.assertIn("BANZ_MOE_DGU_WAVES", general)
        self.assertIn("GW_QWEN4_DGU_WAVES_WRONG_TEXT", general)
        tile4 = by_name["BANZ_QWEN4_P3_GDN_TILE4_COW"]["status"]["qwen4"]
        self.assertEqual((tile4["state"], tile4["value"]), ("live", "0"))
        for name in ("BANZ_ATTN_GATHER", "BANZ_TPC_CODE_LOAD"):
            self.assertEqual(by_name[name]["status"]["qwen4"]["state"], "candidate", name)
        code_load = by_name["BANZ_TPC_CODE_LOAD"]
        self.assertIn("BANZ_TPC_CODE_LOAD_SKIP", code_load["needs"]["switches"])
        for name in ("BANZ_DSV41_CM_HOT_DECODE", "BANZ_DSV41_SINK_LEAN", "BANZ_DSV41_EP4_JOIN6"):
            self.assertIn(by_name[name]["status"]["dsv41"]["state"], ("live", "candidate"), name)

    def test_round15_switches_are_judged_by_hand(self) -> None:
        """Every switch round 15 added is judged from its code: hand entry, a note naming the code, no model left
        unjudged; only switches proven text equal are tuner candidates."""
        by_name = {e["name"]: e for e in self.register["levers"]}
        for name in ROUND15_SWITCHES:
            with self.subTest(switch=name):
                entry = by_name[name]
                self.assertEqual(entry["judged"], "hand")
                self.assertTrue(entry.get("notes") and ":" in entry["notes"][0]["source"], "a note with file:line")
                for model, status in entry["status"].items():
                    self.assertNotEqual(status["state"], "not judged", model)
        tried = {e["name"] for m, l in (("dsv41", "EP4"), ("dsv41", "TP4"), ("qwen4", "TP1"))
                 for e in reg.candidates(self.register, m, l)}
        self.assertTrue({"BANZ_DSV41_IDX_REAL_ROWS", "BANZ_ROPE_TAIL_SKIP_PREFIX", "BANZ_TPC_VARIANTS"} <= tried)
        for name in ROUND15_SWITCHES - ROUND15_TUNABLE:
            self.assertNotIn(name, tried)
        self.assertEqual(by_name["BANZ_QWEN4_DRAFT_PAY"]["text"], "changes")
        self.assertIn("BANZ_TPC_VARIANTS", by_name["BANZ_ROPE_TAIL_SKIP_PREFIX"]["needs"]["switches"])

    def test_every_switch_has_a_core_decision(self) -> None:
        core = reg.load_core(TREE)
        self.assertIsNotNone(core, "levers/core.json holds the core decision of every switch")
        self.assertEqual(reg.check_core(self.register, self.found, core), [])
        for entry in self.register["levers"]:
            self.assertIn(entry.get("core", {}).get("decision"), reg.CORE_DECISIONS, entry["name"])
        for feature in core["features"]:
            if feature["decision"] == "DROP":
                self.assertRegex(feature["target"], "replaced|LOST", feature["id"])  # a drop says why and by what
            self.assertIn(feature["plan"], reg.PLAN_ITEMS, feature["id"])  # moves only with its PLAN.md item

    def test_register_file_is_written_by_the_tool(self) -> None:
        path = TREE / "levers" / "register.json"
        self.assertEqual(path.read_bytes(), reg.dump_register(self.register).encode("utf-8"))

    def test_live_releases_are_today_s(self) -> None:
        live = {r["model"]: r["name"] for r in reg.load_releases(TREE) if r["state"] == "live"}
        self.assertEqual(live["qwen4"], "q6c-20261223")  # q6b on core cc32d3a plus BANZ_PROMPT_SCRATCH=1, live 1:01 PM
        self.assertEqual(live["dsv41"], "ds4a-20261223")  # rc.env: way back is ds4a_swap.sh back to ds3b2
        for model in ("qwen4", "dsv41"):
            self.assertEqual(sum(1 for r in reg.load_releases(TREE) if r["state"] == "live" and r["model"] == model), 1)
        states = {r["name"]: r["state"] for r in reg.load_releases(TREE)}
        self.assertEqual(states["q6b-20261223"], "previous")
        self.assertEqual(states["ds3b2-20261223"], "previous")
        scratch = next(e for e in self.register["levers"] if e["name"] == "BANZ_PROMPT_SCRATCH")["status"]["qwen4"]
        self.assertEqual((scratch["state"], scratch["value"]), ("live", "1"))
        self.assertIn("q6c-20261223", scratch["reason"])

    def test_lever_keys_match_the_code(self) -> None:
        import lever_keys
        found = lever_keys.scan_keys(TREE)
        self.assertEqual(sum(1 for w in found.values() if "canonical" in w), 78)
        self.assertEqual(sum(1 for w in found.values() if "autotune knob" in w), 10)
        self.assertEqual(reg.check_keys(self.register, found), [])

    def test_root_speed_levers_points_to_the_generated_file(self) -> None:
        text = (TREE / "SPEED_LEVERS.md").read_text(encoding="utf-8")
        self.assertIn("levers/SPEED_LEVERS.md", text)
        self.assertLess(len(text.splitlines()), 8, "one paragraph; the old audit is in git history")

    def test_speed_levers_doc_is_current(self) -> None:
        import speed_levers_doc as doc
        path = TREE / "levers" / "SPEED_LEVERS.md"
        self.assertEqual(path.read_text(encoding="utf-8"), doc.render(self.register, self.families),
                         "run: python3 -I tools/lever_register.py doc")


if __name__ == "__main__":
    unittest.main(verbosity=1)

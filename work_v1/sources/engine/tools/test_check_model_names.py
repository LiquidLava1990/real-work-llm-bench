"""Tests of the model name guard (tools/check_model_names.py, NEW_MODEL_PLAN I.10). Run:
python3 -I tools/test_check_model_names.py. The real tree test is the gate: no file in the core folders names a model
unless guards/model_name_exceptions.txt lists it with its exact count. The list is two debts that only go down:
names inside the core folders (CORE_DEBT, files moved into engine/include/banz/core or engine/src/core carry their old
count there) and names outside them (BASELINE_OUTSIDE). A core file includes from tools/ only when
guards/core_tools_includes.txt lists that include with what moves or replaces it; the list only shrinks. Fixture trees go
under
BANZ_TEST_SCRATCH, else under <tree parent>/_scratch_forge (never /tmp).
"""
from __future__ import annotations

import contextlib
import io
import os
import pathlib
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_model_names as guard  # noqa: E402

TREE = HERE.parent
SCRATCH = pathlib.Path(os.environ.get("BANZ_TEST_SCRATCH") or TREE.parent / "_scratch_forge")
# Was BASELINE_TOTAL 3719 (c7ff1af 3707 over 313 files; 14c added 3 core files and 2 names). Split 12-23 by the core
# move: at 873c848 core 11, outside 3708; after the attention move (846d1e2) core 208, outside 3706. Both only go down.
BASELINE_OUTSIDE = 3706
CORE_DEBT = 219  # 873c848 11; attention move 208; list_ready and swarm_prefix moved in, then their head comments
FILES = {
    "engine/src/rows.cpp": "int qwen_rows = 0; // Qwen rows\nint glm_x = DSV4_FLAG;\n",
    "engine/src/dsv4_part.cpp": "int plain = 1;\n",
    "engine/include/clean.hpp": "struct Step { int rows; };\n",
    "engine/addons/qwen4/hook.cpp": "int qwen4_hook = 1;\n",
    "server/src/addons/glm53/serve.rs": "fn glm() {}\n",
    "kernels/src/k.c": "void deepseek_k(void) {}\n",
    "engine/src/notes.txt": "qwen qwen qwen\n",
    "tools/runner_qwen.cpp": "int qwen = 1;\n",
    "engine/include/banz/core/area/part.hpp": '#include "../../../../../tools/banz_old.hpp"\n#include "banz/x.hpp"\n',
}


class Fixture(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.root = pathlib.Path(tempfile.mkdtemp(dir=SCRATCH))
        for rel, text in FILES.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def write_tools(self, lines: list[str]) -> None:
        path = self.root / "guards" / "core_tools_includes.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# core file<TAB>include<TAB>what moves or replaces it\n" + "".join(lines), encoding="utf-8")

    def write_list(self, lines: dict[str, int]) -> None:
        path = self.root / "guards" / "model_name_exceptions.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# path count\n" + "".join(f"{p} {n}\n" for p, n in lines.items()), encoding="utf-8")


class CountTests(Fixture):
    def test_counts_tokens_and_path_in_core_folders_only(self) -> None:
        found = guard.scan(self.root)
        self.assertEqual(found, {"engine/src/rows.cpp": 4, "engine/src/dsv4_part.cpp": 1, "kernels/src/k.c": 1})


class CheckTests(Fixture):
    def test_exact_list_passes(self) -> None:
        self.write_list({"engine/src/rows.cpp": 4, "engine/src/dsv4_part.cpp": 1, "kernels/src/k.c": 1})
        self.assertEqual(guard.check(guard.scan(self.root), guard.load_list(self.root)), [])

    def test_unlisted_file_fails(self) -> None:
        self.write_list({"engine/src/rows.cpp": 4, "engine/src/dsv4_part.cpp": 1})
        problems = guard.check(guard.scan(self.root), guard.load_list(self.root))
        self.assertEqual(len(problems), 1)
        self.assertIn("kernels/src/k.c", problems[0])
        self.assertIn("add-on folder", problems[0])

    def test_count_rise_and_fall_both_fail(self) -> None:
        self.write_list({"engine/src/rows.cpp": 3, "engine/src/dsv4_part.cpp": 2, "kernels/src/k.c": 1})
        problems = "\n".join(guard.check(guard.scan(self.root), guard.load_list(self.root)))
        self.assertIn("engine/src/rows.cpp: 4 model names, the list allows 3", problems)
        self.assertIn("engine/src/dsv4_part.cpp: 1 model names, the list says 2: lower the list to 1", problems)

    def test_listed_file_without_names_must_leave_the_list(self) -> None:
        self.write_list({"engine/src/rows.cpp": 4, "engine/src/dsv4_part.cpp": 1, "kernels/src/k.c": 1,
                         "engine/include/clean.hpp": 2})
        problems = guard.check(guard.scan(self.root), guard.load_list(self.root))
        self.assertEqual(len(problems), 1)
        self.assertIn("engine/include/clean.hpp: on the list but names no model", problems[0])

    def test_write_then_check_by_cli(self) -> None:
        self.write_tools(["engine/include/banz/core/area/part.hpp\t../../../../../tools/banz_old.hpp\tmoves\n"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(guard.main(["--root", str(self.root), "--write"]), 0)
            self.assertEqual(guard.main(["--root", str(self.root)]), 0)
        (self.root / "engine/src/new.cpp").write_text("int qwen_new;\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(guard.main(["--root", str(self.root)]), 1)
        self.assertIn("engine/src/new.cpp", out.getvalue())


class SplitTests(unittest.TestCase):
    def test_core_and_outside_totals(self) -> None:
        listed = {"engine/include/banz/core/a.hpp": 5, "engine/src/core/b.cpp": 2, "engine/src/c.cpp": 7}
        self.assertEqual(guard.split_totals(listed), (7, 7))


class ToolsIncludeTests(Fixture):
    INC = ("engine/include/banz/core/area/part.hpp", "../../../../../tools/banz_old.hpp")

    def problems(self) -> list[str]:
        return guard.check_tools(guard.scan_tools_includes(self.root), guard.load_tools_list(self.root))

    def test_finds_only_tools_includes_of_core_files(self) -> None:
        self.assertEqual(guard.scan_tools_includes(self.root), {self.INC})

    def test_listed_with_reason_passes(self) -> None:
        self.write_tools([f"{self.INC[0]}\t{self.INC[1]}\tbanz_old moves to core/area\n"])
        self.assertEqual(self.problems(), [])

    def test_unlisted_include_fails(self) -> None:
        self.write_tools([])
        problems = self.problems()
        self.assertEqual(len(problems), 1)
        self.assertIn("includes ../../../../../tools/banz_old.hpp", problems[0])

    def test_listed_without_reason_fails(self) -> None:
        self.write_tools([f"{self.INC[0]}\t{self.INC[1]}\t\n"])
        self.assertIn("names no replacement", "\n".join(self.problems()))

    def test_listed_but_gone_must_leave_the_list(self) -> None:
        self.write_tools([f"{self.INC[0]}\t{self.INC[1]}\tmoves\n", f"{self.INC[0]}\t../../tools/gone.hpp\tmoves\n"])
        problems = self.problems()
        self.assertEqual(len(problems), 1)
        self.assertIn("gone.hpp: on the list but not included any more", problems[0])


class RealTreeTests(unittest.TestCase):
    def test_core_folders_match_the_list(self) -> None:
        self.assertEqual(guard.check(guard.scan(TREE), guard.load_list(TREE)), [])

    def test_core_debt_and_outside_never_rise(self) -> None:
        core, outside = guard.split_totals(guard.load_list(TREE))
        self.assertLessEqual(core, CORE_DEBT, "names inside the core folders may only go down")
        self.assertLessEqual(outside, BASELINE_OUTSIDE, "names outside the core folders may only go down")
        self.assertGreater(outside, 0)

    def test_core_tools_includes_match_the_list(self) -> None:
        self.assertEqual(guard.check_tools(guard.scan_tools_includes(TREE), guard.load_tools_list(TREE)), [])


if __name__ == "__main__":
    unittest.main(verbosity=1)

"""Tests for wv_judge: answers are judged by running them in a box without network (docker, --network none)."""
import wv_judge as jd

MOD = "def add(a, b):\n    return a + b\n"
TEST = "import m\n\ndef test_add():\n    assert m.add(2, 3) == 5\n"


def test_box_has_no_network() -> None:
    code = ("import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=3)\n    print('NET')\n"
            "except OSError:\n    print('NONET')\n")
    rc, log = jd.box({"n.py": code.encode()}, ["python3", "-I", "n.py"])
    assert rc == 0 and "NONET" in log


def test_box_time_limit() -> None:
    rc, log = jd.box({"s.py": b"while True:\n    pass\n"}, ["python3", "-I", "s.py"], seconds=3)
    assert rc != 0 and "time limit" in log


def test_python_tests_pass_and_fail() -> None:
    assert jd.run_python({"m.py": MOD, "test_m.py": TEST}, ["test_m.py"]).ok
    bad = jd.run_python({"m.py": MOD.replace("a + b", "a - b"), "test_m.py": TEST}, ["test_m.py"])
    assert not bad.ok and "test_add" in bad.log


def test_sql_compares_rows_on_every_database() -> None:
    dbs = ["CREATE TABLE t(a INT, b TEXT); INSERT INTO t VALUES (1,'x'),(2,NULL),(2,'y');",
           "CREATE TABLE t(a INT, b TEXT); INSERT INTO t VALUES (5,NULL);"]
    ref = "SELECT a, COUNT(b) FROM t GROUP BY a ORDER BY a"
    assert jd.run_sql(dbs, ref, "SELECT a, count(b) AS n FROM t GROUP BY a ORDER BY a;", ordered=True).ok
    wrong = jd.run_sql(dbs, ref, "SELECT a, COUNT(*) FROM t GROUP BY a ORDER BY a", ordered=True)
    assert not wrong.ok and "database 1" in wrong.log
    assert not jd.run_sql(dbs, ref, "DROP TABLE t", ordered=True).ok


def test_cpp_builds_and_runs_with_a_sanitizer() -> None:
    src = ("#include <cstdio>\n#include <cstdlib>\nint main(int argc, char** argv) {\n"
           "    int* volatile p = new int[2];\n    int i = argc;\n    p[i] = 3;\n"
           "    std::printf(\"%d\\n\", p[i]);\n    delete[] p;\n    return 0;\n}\n")
    assert jd.run_cpp({"a.cpp": src}, ["a.cpp"], "address", ["./a.out"]).ok
    bad = src.replace("int i = argc;", "int i = argc + 1;")
    out = jd.run_cpp({"a.cpp": bad}, ["a.cpp"], "address", ["./a.out"])
    assert not out.ok and "heap-buffer-overflow" in out.log

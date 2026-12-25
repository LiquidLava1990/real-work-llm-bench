"""Tests for wv_apply: code blocks from an answer, and putting answered functions into a source file."""
import pytest

import wv_apply as ap

PY = '''"""Doc."""
import re

LIMIT = 3


def a(x):
    return x + 1


class K:
    def m(self):
        return 1


def b(y):
    """Two."""
    return a(y) * 2
'''

CPP = '''#include "x.hpp"

namespace n {

int Pool::size() const noexcept { return 3; }

void Pool::run(int k) {
    if (k) {
        go();
    }
}

}  // namespace n
'''


def test_last_block_of_the_language_wins() -> None:
    text = "see\n```python\nold = 1\n```\nthen\n```python\nnew = 2\n```\n```sql\nSELECT 1;\n```\n"
    assert ap.code_block(text, "python") == "new = 2\n"
    assert ap.code_block(text, "sql") == "SELECT 1;\n"


def test_block_without_language_counts_for_any_language() -> None:
    assert ap.code_block("x\n```\ndef f():\n    pass\n```", "python") == "def f():\n    pass\n"


def test_no_block_is_an_error() -> None:
    with pytest.raises(ap.AnswerError):
        ap.code_block("no code here", "python")


def test_python_functions_replace_by_name_and_keep_the_rest() -> None:
    out = ap.put_python(PY, "def b(y):\n    return a(y) * 3\n")
    assert "return a(y) * 3" in out and "return a(y) * 2" not in out
    assert "def a(x):\n    return x + 1" in out and "LIMIT = 3" in out


def test_python_class_replaces_whole_class() -> None:
    out = ap.put_python(PY, "class K:\n    def m(self):\n        return 2\n")
    assert "return 2" in out and "return 1\n" not in out


def test_python_new_function_and_imports_are_added() -> None:
    out = ap.put_python(PY, "import math\n\ndef c():\n    return math.pi\n")
    assert out.count("import math") == 1 and "def c():" in out
    compile(out, "x", "exec")


def test_python_answer_that_does_not_parse_is_an_error() -> None:
    with pytest.raises(ap.AnswerError):
        ap.put_python(PY, "def b(y)\n    return 1\n")


def test_cpp_function_replaces_by_qualified_name() -> None:
    out = ap.put_cpp(CPP, "void Pool::run(int k) {\n    stop();\n}\n")
    assert "stop();" in out and "go();" not in out
    assert "int Pool::size() const noexcept { return 3; }" in out


def test_cpp_unknown_function_is_an_error() -> None:
    with pytest.raises(ap.AnswerError):
        ap.put_cpp(CPP, "void Pool::gone() {\n}\n")


def test_cpp_class_replaces_whole_class() -> None:
    src = "class Enter {\npublic:\n    ~Enter() {}\n};\n\nint f() { return 1; }\n"
    out = ap.put_cpp(src, "class Enter {\npublic:\n    ~Enter() { pop(); }\n};\n")
    assert "pop();" in out and "int f() { return 1; }" in out

"""Tests for wv_scan: no keys, passwords, tokens, person names, mail addresses or host addresses in taken files."""
import wv_scan as sc


def kinds(text: str) -> set:
    return {f.kind for f in sc.scan_text(text)}


def test_clean_engine_code_passes() -> None:
    src = 'MAX_TOKENS = 1500\nkv_tokens = 262144\ndef token_count(x):\n    return len(x)  # tokens per step\n'
    assert sc.scan_text(src) == []


def test_mail_address() -> None:
    assert kinds("contact someone@example.org now") == {"mail"}


def test_key_shapes() -> None:
    for text in ("AKIAABCDEFGHIJKLMNOP", "ghp_" + "a" * 36, "sk-" + "A1b2" * 10, "hf_" + "x" * 34,
                 "-----BEGIN OPENSSH PRIVATE KEY-----", "xoxb-1234-5678-abcdefgh"):
        assert "key" in kinds(text), text


def test_password_and_token_values() -> None:
    assert "secret" in kinds('password = "hunter22"')
    assert "secret" in kinds("API_KEY=abcd1234efgh5678")
    assert "secret" in kinds('headers = {"Authorization": "Bearer abcdef0123456789xyz"}')
    assert kinds("token_budget = 4096") == set()


def test_person_names_and_home_paths() -> None:
    assert "name" in kinds("owner beau said")
    assert "name" in kinds("/home/someone/AI/x")


def test_host_address_but_not_loopback() -> None:
    assert "host" in kinds("ssh 100.73.124.39")
    assert kinds("bind 127.0.0.1 and 0.0.0.0") == set()

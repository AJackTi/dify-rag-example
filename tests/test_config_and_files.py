import os
from pathlib import Path
import pytest

from dify_rag.config import ConfigError, load_settings
from dify_rag.files import UnsafePathError, collect_safe_files, mime_type_for, resolve_safe_file


def test_load_settings_defaults_and_non_mutating_dotenv(monkeypatch, tmp_path):
    for key in [
        "RAG_ENV_FILE",
        "DIFY_BASE_URL",
        "DIFY_DATASET_API_KEY",
        "DIFY_APP_API_KEY",
        "DIFY_DATASET_ID",
        "DIFY_USER_ID",
        "DIFY_DOCS_DIR",
        "DIFY_TIMEOUT_SECONDS",
        "DIFY_MAX_UPLOAD_MB",
    ]:
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("DIFY_BASE_URL=http://127.0.0.1/v1/\nDIFY_TIMEOUT_SECONDS=45\n", encoding="utf-8")
    settings = load_settings(env_file=env_file)
    assert settings.base_url == "http://127.0.0.1/v1"
    assert settings.timeout_seconds == 45.0
    assert settings.dataset_api_key is None
    assert settings.app_api_key is None
    assert "DIFY_TIMEOUT_SECONDS" not in os.environ

    example = load_settings(env_file=Path(".env.example"))
    assert example.dataset_api_key is None and example.app_api_key is None


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("DIFY_BASE_URL", "ftp://127.0.0.1/v1", "DIFY_BASE_URL"),
        ("DIFY_TIMEOUT_SECONDS", "0", "DIFY_TIMEOUT_SECONDS"),
        ("DIFY_MAX_UPLOAD_MB", "nan", "DIFY_MAX_UPLOAD_MB"),
    ],
)
def test_load_settings_rejects_invalid_values(monkeypatch, tmp_path, key, value, match):
    monkeypatch.setenv(key, value)
    with pytest.raises(ConfigError, match=match):
        load_settings(env_file=tmp_path / ".env.missing")


def test_file_safety_guards_traversal_symlink_loop_size_and_mime(tmp_path):
    docs = tmp_path / "kb"
    docs.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("SECRET", encoding="utf-8")

    with pytest.raises(UnsafePathError):
        resolve_safe_file(docs / ".." / "outside.md", docs, max_bytes=1024)

    ok = docs / "chargeback.md"
    ok.write_text("# Chargeback\nCBK-4855\n", encoding="utf-8")
    (docs / "alias.md").symlink_to(ok)
    assert [p.name for p in collect_safe_files(docs, max_bytes=1024)] == ["chargeback.md"]
    assert mime_type_for(ok) == "text/markdown"

    # Size limit, empty file, hidden file, disallowed extension, and escaping symlink
    big = docs / "big.txt"
    big.write_text("x" * 2048, encoding="utf-8")
    with pytest.raises(UnsafePathError, match="size"):
        resolve_safe_file(big, docs, max_bytes=1024)
    big.unlink()

    empty = docs / "empty.md"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(UnsafePathError, match="empty"):
        resolve_safe_file(empty, docs, max_bytes=1024)
    empty.unlink()

    hidden = docs / ".secret.md"
    hidden.write_text("hidden", encoding="utf-8")
    with pytest.raises(UnsafePathError, match="Hidden"):
        resolve_safe_file(hidden, docs, max_bytes=1024)
    hidden.unlink()

    bad_ext = docs / "run.bin"
    bad_ext.write_bytes(b"\x00\x01")
    with pytest.raises(UnsafePathError, match="extension"):
        resolve_safe_file(bad_ext, docs, max_bytes=1024)
    bad_ext.unlink()

    escape = docs / "escape.md"
    escape.symlink_to(outside)
    with pytest.raises(UnsafePathError):
        collect_safe_files(docs, max_bytes=1024)
    escape.unlink()

    loop_a = docs / "a.md"
    loop_b = docs / "b.md"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(UnsafePathError, match="symlink"):
        resolve_safe_file(loop_a, docs, max_bytes=1024)
    with pytest.raises(UnsafePathError, match="symlink"):
        collect_safe_files(docs, max_bytes=1024)

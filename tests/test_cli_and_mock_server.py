import socket
import pytest

from dify_rag.cli import main
from dify_rag.mock_server import MockDifyServer


def test_mock_server_binds_loopback_enforces_dual_keys_and_closes_on_error():
    with pytest.raises(ValueError, match="127.0.0.1"):
        MockDifyServer(host="0.0.0.0")
    port = 0
    with pytest.raises(RuntimeError, match="boom"):
        with MockDifyServer(dataset_api_key="ds-key", app_api_key="app-key") as srv:
            assert srv.host == "127.0.0.1"
            port = srv.port
            import httpx
            # Wrong-scope key must be rejected with 401
            r_wrong_ds = httpx.get(f"{srv.base_url}/datasets", headers={"Authorization": "Bearer app-key"})
            assert r_wrong_ds.status_code == 401
            r_wrong_app = httpx.get(f"{srv.base_url}/conversations", headers={"Authorization": "Bearer ds-key"})
            assert r_wrong_app.status_code == 401
            raise RuntimeError("boom")
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1)


def test_cli_demo_offline_and_subcommands_end_to_end(monkeypatch, tmp_path, capsys):
    for key in [
        "RAG_ENV_FILE",
        "DIFY_BASE_URL",
        "DIFY_DATASET_API_KEY",
        "DIFY_APP_API_KEY",
        "DIFY_DATASET_ID",
        "DIFY_USER_ID",
        "DIFY_DOCS_DIR",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RAG_ENV_FILE", str(tmp_path / ".env.missing"))

    assert main(["demo-offline"]) == 0
    out = capsys.readouterr().out
    assert "NovaPay" in out
    assert "completed" in out
    assert "CBK-4855" in out
    assert "- #1 chargeback_sop.md" in out  # a real citation row, not only the printed heading

    with MockDifyServer() as srv:
        monkeypatch.setenv("DIFY_BASE_URL", srv.base_url)
        monkeypatch.setenv("DIFY_DATASET_API_KEY", "ds-demo")
        monkeypatch.setenv("DIFY_APP_API_KEY", "app-demo")
        monkeypatch.setenv("DIFY_DATASET_ID", srv.default_dataset_id)

        assert main(["datasets"]) == 0
        assert srv.default_dataset_id in capsys.readouterr().out

        assert main(["upload"]) == 0
        assert "chargeback_sop.md" in capsys.readouterr().out

        assert main(["retrieve", "X-NovaPay-Signature HMAC-SHA256", "--method", "hybrid_search"]) == 0
        assert "webhook_security.md" in capsys.readouterr().out

        assert main(["ask", "What is the CBK-4855 representment window?", "--stream"]) == 0
        ask_out = capsys.readouterr().out
        assert "7-day" in ask_out or "CBK-4855" in ask_out

        assert main(["conversations"]) == 0
        assert len(capsys.readouterr().out.strip()) > 0

        assert main(["ask", "   "]) != 0
        assert "empty" in capsys.readouterr().err.lower()

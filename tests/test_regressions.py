"""Regression tests for proxy handling, SSE parsing, moderation, indexing and pagination."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from dify_rag import client as client_module
from dify_rag.cli import main
from dify_rag.client import DifyAPIError, DifyClient
from dify_rag.config import ConfigError, Settings
from dify_rag.mock_server import MockDifyServer

END = 'data: {"event":"message_end","metadata":{}}\n\n'


def _event(event: str, answer: str) -> str:
    return f"data: {json.dumps({'event': event, 'answer': answer}, ensure_ascii=False)}\n\n"


def _client(handler) -> DifyClient:
    settings = Settings(dataset_api_key="dataset-key", app_api_key="app-key")
    http_client = httpx.Client(base_url=settings.base_url, transport=httpx.MockTransport(handler))
    return DifyClient(settings, http_client=http_client)


def _stream_client(*chunks: bytes) -> DifyClient:
    return _client(
        lambda request: httpx.Response(200, content=iter(chunks), headers={"content-type": "text/event-stream"})
    )


@pytest.fixture
def proxy_hits(monkeypatch):
    """Point every proxy variable at a local server that records what it receives."""
    hits: list[str] = []

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            hits.append(self.path)
            self.send_response(502)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{server.server_port}")
    yield hits
    server.shutdown()
    server.server_close()


def test_loopback_requests_bypass_the_environment_proxy(proxy_hits):
    with MockDifyServer() as srv, DifyClient(Settings(base_url=srv.base_url)) as client:
        assert len(client.list_datasets()) == 1
    assert proxy_hits == []


def test_remote_requests_keep_the_environment_proxy(proxy_hits):
    with DifyClient(Settings(base_url="http://dify.example.com/v1")) as client:
        with pytest.raises(DifyAPIError, match="502"):
            client.list_datasets()
    assert len(proxy_hits) == 1 and proxy_hits[0].startswith("http://dify.example.com/v1/datasets")


@pytest.mark.parametrize("url", ["http://admin:hunter2@127.0.0.1/v1", "http://127.0.0.1:hunter2/v1", "ftp://a:hunter2@h"])
def test_invalid_base_url_is_a_config_error_that_does_not_echo_the_value(url):
    with pytest.raises(ConfigError) as exc_info:
        Settings(base_url=url)
    assert "hunter2" not in str(exc_info.value)


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85"])
def test_stream_keeps_unicode_line_separators_inside_json(separator):
    body = (_event("message", f"a{separator}b") + END).encode()
    assert _stream_client(body).chat_stream("q").answer == f"a{separator}b"


@pytest.mark.parametrize("eol", ["\n", "\r\n", "\r"])
def test_stream_accepts_every_sse_line_ending_split_anywhere(eol):
    raw = (_event("message", "one ") + _event("message", "two") + END).replace("\n", eol).encode()
    chunks = (raw[i : i + 1] for i in range(len(raw)))
    assert _stream_client(*chunks).chat_stream("q").answer == "one two"


def test_message_replace_discards_the_text_already_streamed():
    body = (_event("message", "harmful text") + _event("message_replace", "[moderated]") + END).encode()
    replaced: list[str] = []
    assert _stream_client(body).chat_stream("q", on_replace=replaced.append).answer == "[moderated]"
    assert replaced == ["[moderated]"]


def test_stream_error_with_a_text_status_is_an_api_error():
    body = b'data: {"event":"error","status":"failed","message":"quota exceeded"}\n\n'
    with _stream_client(body) as client, pytest.raises(DifyAPIError, match="quota exceeded"):
        client.chat_stream("q")


def _run_upload(monkeypatch, tmp_path, statuses: list[dict], *extra_args: str) -> int:
    """Run `upload` for one file while indexing-status returns `statuses` in order."""
    remaining = list(statuses)

    def next_status(self, dataset_id, batch):
        return [remaining.pop(0) if len(remaining) > 1 else remaining[0]]

    (tmp_path / "a.md").write_text("hello", encoding="utf-8")
    monkeypatch.setattr(DifyClient, "get_indexing_status", next_status)
    monkeypatch.setattr(client_module.time, "sleep", lambda seconds: None)
    with MockDifyServer() as srv:
        monkeypatch.setenv("DIFY_BASE_URL", srv.base_url)
        return main(["upload", "--dataset-id", srv.default_dataset_id, "--docs-dir", str(tmp_path), *extra_args])


def test_upload_polls_until_indexing_completes(monkeypatch, tmp_path, capsys):
    statuses = [{"indexing_status": s} for s in ("waiting", "indexing", "completed")]
    assert _run_upload(monkeypatch, tmp_path, statuses) == 0
    assert "status=completed" in capsys.readouterr().out


def test_upload_reports_indexing_errors(monkeypatch, tmp_path, capsys):
    assert _run_upload(monkeypatch, tmp_path, [{"indexing_status": "error", "error": "quota exceeded"}]) == 1
    assert "quota exceeded" in capsys.readouterr().err


def test_upload_fails_when_indexing_does_not_finish_in_time(monkeypatch, tmp_path, capsys):
    assert _run_upload(monkeypatch, tmp_path, [{"indexing_status": "waiting"}], "--wait-seconds", "0") == 1
    assert "status=waiting" in capsys.readouterr().err


def test_lists_follow_has_more():
    ids = [str(i) for i in range(5)]

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        limit = int(params["limit"])
        if request.url.path == "/v1/datasets":
            start = (int(params["page"]) - 1) * limit
        else:
            start = ids.index(params["last_id"]) + 1 if "last_id" in params else 0
        data = [{"id": i, "name": i} for i in ids[start : start + limit]]
        return httpx.Response(200, json={"data": data, "has_more": start + limit < len(ids)})

    with _client(handler) as client:
        assert [d.id for d in client.list_datasets(page_size=2)] == ids
        assert [c["id"] for c in client.list_conversations(page_size=2)] == ids

import json
import httpx
import pytest

from dify_rag.client import DifyAPIError, DifyClient
from dify_rag.config import Settings


def _make_client(
    handler,
    dataset_key: str | None = "dataset-secret-111",
    app_key: str | None = "app-secret-222",
):
    settings = Settings(
        base_url="http://127.0.0.1/v1",
        dataset_api_key=dataset_key,
        app_api_key=app_key,
        dataset_id="ds-1",
        user_id="user-1",
    )
    http_client = httpx.Client(base_url=settings.base_url, transport=httpx.MockTransport(handler))
    return DifyClient(settings, http_client=http_client)


def test_dual_key_datasets_upload_status_retrieve_and_chat_sse(tmp_path):
    docs = tmp_path / "kb"
    docs.mkdir()
    f1 = docs / "chargeback_sop.md"
    f1.write_text("# Chargeback\nCBK-4855 7-day window.\n", encoding="utf-8")

    auth_by_path: dict[str, str] = {}
    sse_ok = (
        'data: {"event":"message","message_id":"m-1","conversation_id":"conv-1","answer":"CBK-4855 has a "}\n\n'
        'data: {"event":"message","message_id":"m-1","conversation_id":"conv-1","answer":"7-day window."}\n\n'
        'data: {"event":"message_end","message_id":"m-1","conversation_id":"conv-1","metadata":{"retriever_resources":[{"position":1,"dataset_name":"NovaPay KB","document_name":"chargeback_sop.md","segment_id":"seg-1","score":0.93,"content":"CBK-4855 7-day window."}]}}\n\n'
    )
    sse_err = 'data: {"event":"error","status":400,"code":"invalid_param","message":"Model quota exceeded"}\n\n'
    sse_unclosed = 'data: {"event":"message","message_id":"m-2","conversation_id":"conv-2","answer":"partial"}\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        auth_by_path[f"{request.method} {path}"] = request.headers.get("Authorization", "")
        if path == "/v1/datasets" and request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "ds-1", "name": "NovaPay KB", "document_count": 1}]})
        if path == "/v1/datasets" and request.method == "POST":
            return httpx.Response(200, json={"id": "ds-1", "name": "NovaPay KB", "document_count": 0})
        if path == "/v1/datasets/ds-1/document/create-by-file":
            raw = request.content.decode("utf-8", errors="ignore")
            assert "Content-Type: text/markdown" in raw
            assert "high_quality" in raw
            return httpx.Response(
                200,
                json={"document": {"id": "doc-1", "name": "chargeback_sop.md", "indexing_status": "waiting"}, "batch": "batch-1"},
            )
        if path == "/v1/datasets/ds-1/documents/batch-1/indexing-status":
            return httpx.Response(
                200,
                json={"data": [{"id": "doc-1", "indexing_status": "completed", "completed_segments": 3, "total_segments": 3}]},
            )
        if path == "/v1/datasets/ds-1/retrieve":
            body = json.loads(request.content.decode())
            assert body["retrieval_model"]["search_method"] == "hybrid_search"
            return httpx.Response(
                200,
                json={
                    "query": {"content": "CBK-4855"},
                    "records": [
                        {
                            "score": 0.93,
                            "segment": {
                                "id": "seg-1",
                                "content": "CBK-4855 7-day window.",
                                "document": {"id": "doc-1", "name": "chargeback_sop.md"},
                            },
                        }
                    ],
                },
            )
        if path == "/v1/chat-messages":
            body = json.loads(request.content.decode())
            if body["response_mode"] == "streaming":
                if body["query"] == "err":
                    return httpx.Response(200, text=sse_err, headers={"content-type": "text/event-stream"})
                if body["query"] == "unclosed":
                    return httpx.Response(200, text=sse_unclosed, headers={"content-type": "text/event-stream"})
                return httpx.Response(200, text=sse_ok, headers={"content-type": "text/event-stream"})
            return httpx.Response(
                200,
                json={
                    "message_id": "m-1",
                    "conversation_id": "conv-1",
                    "answer": "7-day window.",
                    "metadata": {
                        "retriever_resources": [
                            {"position": 1, "document_name": "chargeback_sop.md", "score": 0.93, "content": "CBK-4855 7-day window."}
                        ]
                    },
                },
            )
        if path == "/v1/conversations" and request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "conv-1", "name": "Chargeback Q"}]})
        if path == "/v1/conversations/conv-1" and request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(404)

    with _make_client(handler) as client:
        assert client.list_datasets()[0].id == "ds-1"
        assert client.create_dataset("NovaPay KB").id == "ds-1"
        up = client.create_document_by_file("ds-1", f1, base_dir=docs)
        assert up.batch == "batch-1"
        st = client.get_indexing_status("ds-1", up.batch)
        assert st[0]["indexing_status"] == "completed"
        hits = client.retrieve("ds-1", "CBK-4855", search_method="hybrid_search", top_k=3, score_threshold=0.25)
        assert len(hits) == 1 and hits[0].document_name == "chargeback_sop.md"

        blk = client.chat("What is CBK-4855?")
        assert blk.answer == "7-day window." and blk.retriever_resources[0].document_name == "chargeback_sop.md"

        toks: list[str] = []
        strm = client.chat_stream("What is CBK-4855?", on_token=toks.append)
        assert "".join(toks) == "CBK-4855 has a 7-day window."
        assert strm.conversation_id == "conv-1"
        assert strm.retriever_resources[0].score == pytest.approx(0.93)

        with pytest.raises(DifyAPIError, match="quota"):
            client.chat_stream("err")
        with pytest.raises(DifyAPIError, match="SSE|Incomplete"):
            client.chat_stream("unclosed")

        assert len(client.list_conversations()) == 1
        assert client.delete_conversation("conv-1") is True

    # Verify strict dual-key separation across all dataset & app endpoints!
    assert auth_by_path["GET /v1/datasets"] == "Bearer dataset-secret-111"
    assert auth_by_path["POST /v1/datasets"] == "Bearer dataset-secret-111"
    assert auth_by_path["POST /v1/datasets/ds-1/document/create-by-file"] == "Bearer dataset-secret-111"
    assert auth_by_path["GET /v1/datasets/ds-1/documents/batch-1/indexing-status"] == "Bearer dataset-secret-111"
    assert auth_by_path["POST /v1/datasets/ds-1/retrieve"] == "Bearer dataset-secret-111"
    assert auth_by_path["POST /v1/chat-messages"] == "Bearer app-secret-222"
    assert auth_by_path["GET /v1/conversations"] == "Bearer app-secret-222"
    assert auth_by_path["DELETE /v1/conversations/conv-1"] == "Bearer app-secret-222"


def test_errors_redact_both_keys_and_validate():
    ds_secret = "dataset-top-secret-999"
    app_secret = "app-top-secret-888"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/datasets":
            return httpx.Response(401, json={"message": f"Invalid raw={ds_secret}"})
        if request.url.path == "/v1/chat-messages":
            body = json.loads(request.content.decode())
            if body.get("response_mode") == "streaming":
                if body["query"] == "html200":
                    return httpx.Response(200, text="<html>Login</html>", headers={"content-type": "text/html"})
                if body["query"] == "malformed":
                    return httpx.Response(200, text='data: {"event":"message","answer":"cut\n\n', headers={"content-type": "text/event-stream"})
            if body["query"] == "conn_err":
                raise httpx.ConnectError(f"Dial failed for {app_secret}")
            return httpx.Response(401, json={"message": f"Invalid Bearer {app_secret}"})
        if request.url.path == "/v1/conversations":
            return httpx.Response(200, text="<html>Not JSON</html>", headers={"content-type": "text/html"})
        return httpx.Response(500)

    with _make_client(handler, dataset_key=ds_secret, app_key=app_secret) as client:
        with pytest.raises(DifyAPIError) as e1:
            client.list_datasets()
        assert ds_secret not in str(e1.value)

        with pytest.raises(DifyAPIError) as e2:
            client.chat("hello")
        assert app_secret not in str(e2.value)

        with pytest.raises(DifyAPIError) as e3:
            client.chat("conn_err")
        assert app_secret not in str(e3.value)
        assert e3.value.__cause__ is None

        with pytest.raises(DifyAPIError, match="JSON"):
            client.list_conversations()

        with pytest.raises(DifyAPIError, match="event-stream|SSE"):
            client.chat_stream("html200")

        with pytest.raises(DifyAPIError, match="SSE"):
            client.chat_stream("malformed")

        with pytest.raises(ValueError, match="search_method"):
            client.retrieve("ds-1", "test", search_method="bogus")

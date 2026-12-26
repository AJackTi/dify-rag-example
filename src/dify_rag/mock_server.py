"""Loopback-only (127.0.0.1) Dify v1.21.1 Knowledge Base + Chatflow HTTP/SSE simulator."""

from __future__ import annotations

import json
import re
import threading
import uuid
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

_TOKEN_RE = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)
_MAX_REQUEST_BYTES = 15 * 1024 * 1024
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "what", "when", "where", "who", "how", "why", "can", "does", "did", "have",
        "has", "had", "not", "but", "you", "your", "our", "all", "any", "into",
        "is", "of", "in", "on", "to", "at", "by", "an", "be", "or", "it", "as",
    }
)


def _tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in _TOKEN_RE.findall(text)
        if len(t) >= 2 and t.lower() not in _STOPWORDS
    }


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], list[tuple[str, bytes]]]:
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_policy).parsebytes(header_bytes + body)
    fields: dict[str, str] = {}
    files: list[tuple[str, bytes]] = []
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename:
            files.append((str(filename), payload))
        elif name:
            fields[str(name)] = payload.decode("utf-8", errors="replace")
    return fields, files


class _MockDifyState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.default_dataset_id = "ds-novapay-demo"
        self.datasets: dict[str, dict[str, Any]] = {
            self.default_dataset_id: {
                "id": self.default_dataset_id,
                "name": "NovaPay Knowledge Base (Offline Mock)",
                "documents": [],
                "segments": [],
            }
        }
        self.batches: dict[str, list[dict[str, Any]]] = {}
        self.conversations: dict[str, dict[str, Any]] = {}

    def create_dataset(self, name: str) -> dict[str, Any]:
        ds_id = f"ds-{uuid.uuid4().hex[:8]}"
        with self.lock:
            self.datasets[ds_id] = {"id": ds_id, "name": name, "documents": [], "segments": []}
            return {"id": ds_id, "name": name, "document_count": 0}

    def list_datasets(self) -> list[dict[str, Any]]:
        with self.lock:
            return [
                {"id": ds["id"], "name": ds["name"], "document_count": len(ds["documents"])}
                for ds in self.datasets.values()
            ]

    def add_document(self, dataset_id: str, filename: str, raw: bytes) -> tuple[dict[str, Any], str] | None:
        text = raw.decode("utf-8", errors="replace").strip()
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        doc_id = f"doc-{uuid.uuid4().hex[:8]}"
        batch_id = f"batch-{uuid.uuid4().hex[:8]}"
        with self.lock:
            ds = self.datasets.get(dataset_id)
            if ds is None:
                return None
            # Replace existing doc with same filename for idempotent re-uploads
            ds["documents"] = [d for d in ds["documents"] if d["name"] != filename]
            ds["segments"] = [s for s in ds["segments"] if s["document_name"] != filename]
            doc = {"id": doc_id, "name": filename, "indexing_status": "completed"}
            ds["documents"].append(doc)
            for idx, para in enumerate(paras, start=1):
                ds["segments"].append(
                    {
                        "id": f"seg-{doc_id}-{idx}",
                        "document_id": doc_id,
                        "document_name": filename,
                        "dataset_name": ds["name"],
                        "content": para,
                    }
                )
            self.batches[batch_id] = [
                {
                    "id": doc_id,
                    "indexing_status": "completed",
                    "completed_segments": len(paras),
                    "total_segments": len(paras),
                }
            ]
            return dict(doc), batch_id

    def retrieve(
        self,
        dataset_id: str,
        query: str,
        *,
        search_method: str = "hybrid_search",
        top_k: int = 4,
        score_threshold: float = 0.0,
    ) -> list[dict[str, Any]]:
        q_toks = _tokens(query)
        with self.lock:
            ds = self.datasets.get(dataset_id)
            segs = [dict(s) for s in ds["segments"]] if ds is not None else []
        scored: list[tuple[float, dict[str, Any]]] = []
        for seg in segs:
            c_toks = _tokens(seg["content"] + " " + seg["document_name"])
            matched = q_toks & c_toks
            if not matched:
                continue
            code_bonus = 2.0 if search_method in {"hybrid_search", "full_text_search"} else 1.2
            weight = sum(code_bonus if any(ch.isdigit() or ch == "-" for ch in t) else 1.0 for t in matched)
            denom = sum(code_bonus if any(ch.isdigit() or ch == "-" for ch in t) else 1.0 for t in q_toks)
            score = min(0.99, round(weight / max(1.0, denom) * 0.85 + 0.14, 4))
            if score < score_threshold:
                continue
            scored.append(
                (
                    score,
                    {
                        "score": score,
                        "segment": {
                            "id": seg["id"],
                            "content": seg["content"],
                            "document": {"id": seg["document_id"], "name": seg["document_name"]},
                        },
                        "dataset_name": seg["dataset_name"],
                    },
                )
            )
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[: max(1, top_k)]]

    def chat(self, query: str, user: str, conversation_id: str | None) -> tuple[str, str, str, list[dict[str, Any]]]:
        hits = self.retrieve(self.default_dataset_id, query, search_method="hybrid_search", top_k=3, score_threshold=0.2)
        resources = [
            {
                "position": idx,
                "dataset_name": h.get("dataset_name", "NovaPay KB"),
                "document_name": h["segment"]["document"]["name"],
                "segment_id": h["segment"]["id"],
                "score": h["score"],
                "content": h["segment"]["content"],
            }
            for idx, h in enumerate(hits, start=1)
        ]
        if resources:
            answer = f"NovaPay Dify Chatflow answer: {resources[0]['content']}"
        else:
            answer = "No matching NovaPay Knowledge Base segments were retrieved for this question."

        conv_id = conversation_id.strip() if conversation_id and conversation_id.strip() else f"conv-{uuid.uuid4().hex[:8]}"
        msg_id = f"msg-{uuid.uuid4().hex[:8]}"
        with self.lock:
            conv = self.conversations.setdefault(
                conv_id,
                {"id": conv_id, "name": query[:48], "user": user, "messages": []},
            )
            conv["messages"].append({"id": msg_id, "query": query, "answer": answer})
        return answer, conv_id, msg_id, resources


class MockDifyServer:
    """Ephemeral loopback-only (127.0.0.1) Dify v1.21.1 simulator."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        *,
        dataset_api_key: str | None = None,
        app_api_key: str | None = None,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("MockDifyServer must bind strictly to 127.0.0.1.")
        self.host = host
        self.port: int = 0
        self.dataset_api_key = dataset_api_key
        self.app_api_key = app_api_key
        self.state = _MockDifyState()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def default_dataset_id(self) -> str:
        return self.state.default_dataset_id

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        state = self.state
        expected_ds_key = self.dataset_api_key
        expected_app_key = self.app_api_key

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _check_auth(self, scope: str) -> bool:
                expected = expected_ds_key if scope == "dataset" else expected_app_key
                if not expected:
                    return True
                auth = self.headers.get("Authorization", "")
                if auth != f"Bearer {expected}":
                    self._send_json(401, {"code": "unauthorized", "message": f"Invalid {scope} API key"})
                    return False
                return True

            def _read_body(self) -> bytes | None:
                raw_len = self.headers.get("Content-Length") or "0"
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_json(400, {"message": "Invalid Content-Length header"})
                    return None
                if length < 0:
                    self._send_json(400, {"message": "Negative Content-Length header"})
                    return None
                if length > _MAX_REQUEST_BYTES:
                    self._send_json(413, {"message": "Payload too large"})
                    return None
                return self.rfile.read(length) if length > 0 else b""

            def _read_json(self, body: bytes) -> dict[str, Any] | None:
                if not body:
                    return {}
                try:
                    parsed = json.loads(body.decode("utf-8"))
                except ValueError:
                    self._send_json(400, {"message": "Invalid JSON body"})
                    return None
                if not isinstance(parsed, dict):
                    self._send_json(400, {"message": "Expected JSON object body"})
                    return None
                return parsed

            def _send_json(self, code: int, payload: Any) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)

                if path == "/v1/datasets":
                    if not self._check_auth("dataset"):
                        return
                    self._send_json(200, {"data": state.list_datasets()})
                    return

                m_status = re.fullmatch(r"/v1/datasets/([^/]+)/documents/([^/]+)/indexing-status", path)
                if m_status:
                    if not self._check_auth("dataset"):
                        return
                    batch_id = unquote(m_status.group(2))
                    with state.lock:
                        statuses = list(state.batches.get(batch_id, []))
                    self._send_json(200, {"data": statuses})
                    return

                if path == "/v1/conversations":
                    if not self._check_auth("app"):
                        return
                    user = qs.get("user", [""])[0]
                    with state.lock:
                        convs = [
                            {"id": c["id"], "name": c["name"]}
                            for c in state.conversations.values()
                            if not user or c["user"] == user
                        ]
                    self._send_json(200, {"data": convs})
                    return

                self._send_json(404, {"message": f"Unknown endpoint: {path}"})

            def do_DELETE(self) -> None:
                path = urlparse(self.path).path
                body = self._read_body()
                if body is None:
                    return
                data = self._read_json(body)
                if data is None:
                    return
                m_conv = re.fullmatch(r"/v1/conversations/([^/]+)", path)
                if m_conv:
                    if not self._check_auth("app"):
                        return
                    conv_id = unquote(m_conv.group(1))
                    req_user = str(data.get("user") or "").strip()
                    with state.lock:
                        conv = state.conversations.get(conv_id)
                        if conv is not None and (not req_user or conv["user"] == req_user):
                            del state.conversations[conv_id]
                    self.send_response(204)
                    self.end_headers()
                    return
                self._send_json(404, {"message": f"Unknown endpoint: {path}"})

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                body = self._read_body()
                if body is None:
                    return

                if path == "/v1/datasets":
                    if not self._check_auth("dataset"):
                        return
                    data = self._read_json(body)
                    if data is None:
                        return
                    name = str(data.get("name") or "").strip()
                    if not name:
                        self._send_json(400, {"message": "name is required"})
                        return
                    self._send_json(200, state.create_dataset(name))
                    return

                m_upload = re.fullmatch(r"/v1/datasets/([^/]+)/document/create-by-file", path)
                if m_upload:
                    if not self._check_auth("dataset"):
                        return
                    ds_id = unquote(m_upload.group(1))
                    _, files = _parse_multipart(self.headers.get("Content-Type", ""), body)
                    if not files:
                        self._send_json(400, {"message": "no_file_uploaded"})
                        return
                    fname, content = files[0]
                    res = state.add_document(ds_id, fname, content)
                    if res is None:
                        self._send_json(404, {"message": "Dataset not found"})
                        return
                    doc, batch = res
                    self._send_json(200, {"document": doc, "batch": batch})
                    return

                m_ret = re.fullmatch(r"/v1/datasets/([^/]+)/retrieve", path)
                if m_ret:
                    if not self._check_auth("dataset"):
                        return
                    data = self._read_json(body)
                    if data is None:
                        return
                    ds_id = unquote(m_ret.group(1))
                    query = str(data.get("query") or "").strip()
                    if not query:
                        self._send_json(400, {"message": "query is required"})
                        return
                    rm = data.get("retrieval_model") if isinstance(data.get("retrieval_model"), dict) else {}
                    thresh = float(rm.get("score_threshold") or 0.0) if rm.get("score_threshold_enabled") else 0.0
                    records = state.retrieve(
                        ds_id,
                        query,
                        search_method=str(rm.get("search_method") or "hybrid_search"),
                        top_k=int(rm.get("top_k") or 4),
                        score_threshold=thresh,
                    )
                    self._send_json(200, {"query": {"content": query}, "records": records})
                    return

                if path == "/v1/chat-messages":
                    if not self._check_auth("app"):
                        return
                    data = self._read_json(body)
                    if data is None:
                        return
                    query = str(data.get("query") or "").strip()
                    if not query:
                        self._send_json(400, {"message": "query is required"})
                        return
                    user = str(data.get("user") or "default")
                    conv_in = str(data.get("conversation_id") or "")
                    answer, conv_id, msg_id, resources = state.chat(query, user, conv_in)

                    if data.get("response_mode") == "streaming":
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        words = answer.split(" ")
                        for idx, word in enumerate(words):
                            piece = word if idx == len(words) - 1 else word + " "
                            evt = {
                                "event": "message",
                                "message_id": msg_id,
                                "conversation_id": conv_id,
                                "answer": piece,
                            }
                            self.wfile.write(f"data: {json.dumps(evt, ensure_ascii=False)}\n\n".encode("utf-8"))
                        end_evt = {
                            "event": "message_end",
                            "message_id": msg_id,
                            "conversation_id": conv_id,
                            "metadata": {"retriever_resources": resources},
                        }
                        self.wfile.write(f"data: {json.dumps(end_evt, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        return

                    self._send_json(
                        200,
                        {
                            "event": "message",
                            "message_id": msg_id,
                            "conversation_id": conv_id,
                            "answer": answer,
                            "metadata": {"retriever_resources": resources},
                        },
                    )
                    return

                self._send_json(404, {"message": f"Unknown endpoint: {path}"})

        return Handler

    def start(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, 0), self._make_handler())
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> MockDifyServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

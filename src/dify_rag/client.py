"""Typed dual-key Dify v1.21.1 Knowledge Base & Chatflow REST/SSE client."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import httpx

from dify_rag.config import Settings
from dify_rag.files import mime_type_for, resolve_safe_file

_BEARER_RE = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_VALID_SEARCH_METHODS = frozenset({"semantic_search", "full_text_search", "hybrid_search"})


class DifyAPIError(RuntimeError):
    """Raised when Dify returns an HTTP/SSE error, invalid JSON, or connection failure."""

    def __init__(self, status_code: int, endpoint: str, detail: str) -> None:
        self.status_code = status_code
        self.endpoint = endpoint
        self.detail = detail
        super().__init__(f"Dify API error ({status_code}) on {endpoint}: {detail}")


@dataclass(frozen=True)
class DatasetSummary:
    id: str
    name: str
    document_count: int = 0


@dataclass(frozen=True)
class UploadedDocumentResult:
    document_id: str
    name: str
    batch: str
    indexing_status: str = "waiting"


@dataclass(frozen=True)
class RetrievalHit:
    segment_id: str
    document_name: str
    content: str
    score: float


@dataclass(frozen=True)
class RetrieverResource:
    position: int
    document_name: str
    content: str
    score: float | None = None
    dataset_name: str | None = None
    segment_id: str | None = None


@dataclass(frozen=True)
class ChatResponse:
    answer: str
    conversation_id: str | None = None
    message_id: str | None = None
    retriever_resources: list[RetrieverResource] = field(default_factory=list)


def _enc(segment: str, label: str = "resource ID") -> str:
    cleaned = segment.strip()
    if not cleaned:
        raise ValueError(f"Required Dify {label} must not be empty.")
    return quote(cleaned, safe="")


def _parse_retriever_resources(raw: Any) -> list[RetrieverResource]:
    if not isinstance(raw, list):
        return []
    out: list[RetrieverResource] = []
    for idx, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            continue
        score = item.get("score")
        out.append(
            RetrieverResource(
                position=int(item.get("position") or idx),
                document_name=str(item.get("document_name") or "unknown"),
                content=str(item.get("content") or ""),
                score=float(score) if isinstance(score, (int, float)) else None,
                dataset_name=str(item["dataset_name"]) if item.get("dataset_name") else None,
                segment_id=str(item["segment_id"]) if item.get("segment_id") else None,
            )
        )
    return out


class DifyClient:
    """Synchronous dual-key client for Dify v1.21.1 Dataset & Chatflow Service APIs."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(
                base_url=settings.base_url,
                timeout=httpx.Timeout(settings.timeout_seconds),
            )
        )

    def __enter__(self) -> DifyClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _headers(self, key_scope: str) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        token = (
            self.settings.dataset_api_key
            if key_scope == "dataset"
            else self.settings.app_api_key
        )
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _redact(self, text: str) -> str:
        sanitized = _BEARER_RE.sub("Bearer [REDACTED]", text)
        for secret in (self.settings.dataset_api_key, self.settings.app_api_key):
            if secret:
                sanitized = sanitized.replace(secret, "[REDACTED]")
        return sanitized

    def _raise_for_response(self, response: httpx.Response, endpoint: str) -> None:
        if response.is_success:
            return
        detail = response.text.strip()
        try:
            payload = response.json()
            if isinstance(payload, dict):
                detail = str(payload.get("message") or payload.get("code") or detail)
        except ValueError:
            pass
        raise DifyAPIError(
            response.status_code,
            endpoint,
            self._redact(detail or response.reason_phrase or "HTTP error"),
        )

    def _request_raw(self, method: str, endpoint: str, *, key_scope: str, **kwargs: Any) -> httpx.Response:
        headers = self._headers(key_scope)
        extra = kwargs.pop("headers", None)
        if extra:
            headers.update(extra)
        try:
            response = self._client.request(method, endpoint, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise DifyAPIError(0, endpoint, self._redact(str(exc))) from None
        self._raise_for_response(response, endpoint)
        return response

    def _request_json(
        self,
        method: str,
        endpoint: str,
        *,
        key_scope: str,
        allow_empty: bool = False,
        **kwargs: Any,
    ) -> Any:
        response = self._request_raw(method, endpoint, key_scope=key_scope, **kwargs)
        if allow_empty and (response.status_code == 204 or not response.content):
            return None
        try:
            return response.json()
        except ValueError:
            raise DifyAPIError(
                response.status_code,
                endpoint,
                "Expected JSON response body from Dify API.",
            ) from None

    # --- Knowledge Base (Dataset API — uses DIFY_DATASET_API_KEY) ---

    def list_datasets(self, *, page: int = 1, limit: int = 20) -> list[DatasetSummary]:
        data = self._request_json(
            "GET", "/datasets", key_scope="dataset", params={"page": page, "limit": limit}
        )
        items = data.get("data", []) if isinstance(data, dict) else []
        return [
            DatasetSummary(
                id=str(item.get("id") or ""),
                name=str(item.get("name") or ""),
                document_count=int(item.get("document_count") or 0),
            )
            for item in items
            if isinstance(item, dict)
        ]

    def create_dataset(
        self,
        name: str,
        *,
        indexing_technique: str = "high_quality",
        permission: str = "only_me",
    ) -> DatasetSummary:
        if not name or not name.strip():
            raise ValueError("Dataset name must not be empty.")
        data = self._request_json(
            "POST",
            "/datasets",
            key_scope="dataset",
            json={
                "name": name.strip(),
                "indexing_technique": indexing_technique,
                "permission": permission,
            },
        )
        d = data if isinstance(data, dict) else {}
        return DatasetSummary(
            id=str(d.get("id") or ""),
            name=str(d.get("name") or name.strip()),
            document_count=int(d.get("document_count") or 0),
        )

    def create_document_by_file(
        self,
        dataset_id: str,
        file_path: Path,
        *,
        base_dir: Path | None = None,
        indexing_technique: str = "high_quality",
        doc_form: str = "text_model",
    ) -> UploadedDocumentResult:
        """POST /datasets/{dataset_id}/document/create-by-file — upload & trigger async indexing."""
        allowed = base_dir if base_dir is not None else self.settings.docs_dir
        safe_path = resolve_safe_file(file_path, allowed, max_bytes=self.settings.max_upload_bytes)
        endpoint = f"/datasets/{_enc(dataset_id, 'dataset_id')}/document/create-by-file"
        meta_payload = json.dumps(
            {
                "indexing_technique": indexing_technique,
                "doc_form": doc_form,
                "process_rule": {"mode": "automatic"},
            }
        )
        with safe_path.open("rb") as fh:
            data = self._request_json(
                "POST",
                endpoint,
                key_scope="dataset",
                data={"data": meta_payload},
                files={"file": (safe_path.name, fh, mime_type_for(safe_path))},
            )
        d = data if isinstance(data, dict) else {}
        doc = d.get("document") if isinstance(d.get("document"), dict) else {}
        return UploadedDocumentResult(
            document_id=str(doc.get("id") or ""),
            name=str(doc.get("name") or safe_path.name),
            batch=str(d.get("batch") or ""),
            indexing_status=str(doc.get("indexing_status") or "waiting"),
        )

    def get_indexing_status(self, dataset_id: str, batch: str) -> list[dict[str, Any]]:
        """GET /datasets/{dataset_id}/documents/{batch}/indexing-status."""
        endpoint = (
            f"/datasets/{_enc(dataset_id, 'dataset_id')}"
            f"/documents/{_enc(batch, 'batch')}/indexing-status"
        )
        data = self._request_json("GET", endpoint, key_scope="dataset")
        items = data.get("data", []) if isinstance(data, dict) else []
        return [item for item in items if isinstance(item, dict)]

    def retrieve(
        self,
        dataset_id: str,
        query: str,
        *,
        search_method: str = "hybrid_search",
        top_k: int = 4,
        score_threshold: float | None = None,
        reranking_enable: bool = False,
    ) -> list[RetrievalHit]:
        """POST /datasets/{dataset_id}/retrieve — Hit Testing across search methods."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if search_method not in _VALID_SEARCH_METHODS:
            raise ValueError(
                f"Invalid search_method={search_method!r}. Expected one of {sorted(_VALID_SEARCH_METHODS)}."
            )
        if top_k <= 0:
            raise ValueError("top_k must be > 0.")
        if score_threshold is not None and (not math.isfinite(score_threshold) or not 0.0 <= score_threshold <= 1.0):
            raise ValueError("score_threshold must be a finite number between 0.0 and 1.0.")

        retrieval_model: dict[str, Any] = {
            "search_method": search_method,
            "reranking_enable": bool(reranking_enable),
            "top_k": top_k,
            "score_threshold_enabled": score_threshold is not None,
        }
        if score_threshold is not None:
            retrieval_model["score_threshold"] = score_threshold

        endpoint = f"/datasets/{_enc(dataset_id, 'dataset_id')}/retrieve"
        data = self._request_json(
            "POST",
            endpoint,
            key_scope="dataset",
            json={"query": query.strip(), "retrieval_model": retrieval_model},
        )
        records = data.get("records", []) if isinstance(data, dict) else []
        hits: list[RetrievalHit] = []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            seg = rec.get("segment") if isinstance(rec.get("segment"), dict) else {}
            doc = seg.get("document") if isinstance(seg.get("document"), dict) else {}
            hits.append(
                RetrievalHit(
                    segment_id=str(seg.get("id") or ""),
                    document_name=str(doc.get("name") or "unknown"),
                    content=str(seg.get("content") or ""),
                    score=float(rec.get("score") or 0.0),
                )
            )
        return hits

    # --- Chatflow / App API (uses DIFY_APP_API_KEY) ---

    def _chat_body(
        self,
        query: str,
        *,
        response_mode: str,
        conversation_id: str | None,
        inputs: dict[str, Any] | None,
        user: str | None,
    ) -> dict[str, Any]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        resolved_user = (user or self.settings.user_id).strip()
        if not resolved_user:
            raise ValueError("user must not be empty.")
        return {
            "inputs": dict(inputs or {}),
            "query": query.strip(),
            "response_mode": response_mode,
            "conversation_id": (conversation_id or "").strip(),
            "user": resolved_user,
        }

    def chat(
        self,
        query: str,
        *,
        conversation_id: str | None = None,
        inputs: dict[str, Any] | None = None,
        user: str | None = None,
    ) -> ChatResponse:
        """POST /chat-messages (response_mode=blocking)."""
        body = self._chat_body(
            query, response_mode="blocking", conversation_id=conversation_id, inputs=inputs, user=user
        )
        data = self._request_json("POST", "/chat-messages", key_scope="app", json=body)
        d = data if isinstance(data, dict) else {}
        meta = d.get("metadata") if isinstance(d.get("metadata"), dict) else {}
        return ChatResponse(
            answer=str(d.get("answer") or ""),
            conversation_id=str(d["conversation_id"]) if d.get("conversation_id") else conversation_id,
            message_id=str(d["message_id"]) if d.get("message_id") else None,
            retriever_resources=_parse_retriever_resources(meta.get("retriever_resources")),
        )

    def chat_stream(
        self,
        query: str,
        *,
        conversation_id: str | None = None,
        inputs: dict[str, Any] | None = None,
        user: str | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> ChatResponse:
        """POST /chat-messages (response_mode=streaming) — Dify SSE with retriever_resources."""
        endpoint = "/chat-messages"
        body = self._chat_body(
            query, response_mode="streaming", conversation_id=conversation_id, inputs=inputs, user=user
        )
        headers = self._headers("app")
        headers["Accept"] = "text/event-stream"

        tokens: list[str] = []
        resources: list[RetrieverResource] = []
        final_conv_id: str | None = conversation_id
        final_msg_id: str | None = None
        data_lines: list[str] = []
        saw_end = False

        def _dispatch(status_code: int) -> None:
            nonlocal resources, final_conv_id, final_msg_id, saw_end
            if not data_lines:
                return
            raw = "\n".join(data_lines)
            data_lines.clear()
            if not raw:
                return
            if raw == "[DONE]":
                saw_end = True
                return
            try:
                evt = json.loads(raw)
            except json.JSONDecodeError:
                raise DifyAPIError(
                    status_code, endpoint, f"Malformed SSE JSON frame: {self._redact(raw)[:120]}"
                ) from None
            if not isinstance(evt, dict):
                return
            if evt.get("conversation_id"):
                final_conv_id = str(evt["conversation_id"])
            if evt.get("message_id"):
                final_msg_id = str(evt["message_id"])
            ev_type = str(evt.get("event") or "")
            if ev_type == "error":
                raise DifyAPIError(
                    int(evt.get("status") or status_code),
                    endpoint,
                    self._redact(str(evt.get("message") or evt.get("code") or "SSE stream error")),
                )
            if ev_type in {"message", "agent_message"}:
                piece = evt.get("answer")
                if piece is not None:
                    s = str(piece)
                    if s:
                        tokens.append(s)
                        if on_token is not None:
                            on_token(s)
            elif ev_type == "message_end":
                saw_end = True
                meta = evt.get("metadata") if isinstance(evt.get("metadata"), dict) else {}
                resources = _parse_retriever_resources(meta.get("retriever_resources"))

        try:
            with self._client.stream("POST", endpoint, headers=headers, json=body) as resp:
                if not resp.is_success:
                    resp.read()
                    self._raise_for_response(resp, endpoint)
                ctype = resp.headers.get("content-type", "").lower()
                if "text/event-stream" not in ctype:
                    resp.read()
                    raise DifyAPIError(
                        resp.status_code,
                        endpoint,
                        f"Expected text/event-stream SSE response, got {ctype or 'unknown'}.",
                    )
                for raw_line in resp.iter_lines():
                    if raw_line == "":
                        _dispatch(resp.status_code)
                        continue
                    if raw_line.startswith(":") or raw_line.startswith("event:"):
                        continue
                    if raw_line.startswith("data:"):
                        val = raw_line[5:]
                        if val.startswith(" "):
                            val = val[1:]
                        data_lines.append(val)
                _dispatch(resp.status_code)
                if not saw_end:
                    raise DifyAPIError(
                        resp.status_code,
                        endpoint,
                        "Incomplete SSE stream: ended before message_end event.",
                    )
        except httpx.HTTPError as exc:
            raise DifyAPIError(0, endpoint, self._redact(str(exc))) from None

        return ChatResponse(
            answer="".join(tokens),
            conversation_id=final_conv_id,
            message_id=final_msg_id,
            retriever_resources=resources,
        )

    def list_conversations(self, *, user: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        resolved_user = (user or self.settings.user_id).strip()
        data = self._request_json(
            "GET", "/conversations", key_scope="app", params={"user": resolved_user, "limit": limit}
        )
        items = data.get("data", []) if isinstance(data, dict) else []
        return [item for item in items if isinstance(item, dict)]

    def delete_conversation(self, conversation_id: str, *, user: str | None = None) -> bool:
        resolved_user = (user or self.settings.user_id).strip()
        endpoint = f"/conversations/{_enc(conversation_id, 'conversation_id')}"
        self._request_json(
            "DELETE",
            endpoint,
            key_scope="app",
            allow_empty=True,
            json={"user": resolved_user},
        )
        return True

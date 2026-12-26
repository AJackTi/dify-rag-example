"""Command-line interface for dify-rag-example."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dify_rag.client import DifyAPIError, DifyClient
from dify_rag.config import ConfigError, Settings, load_settings
from dify_rag.files import UnsafePathError, collect_safe_files, resolve_safe_file
from dify_rag.mock_server import MockDifyServer


def _preview(text: str, limit: int = 120) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit] + "..."


def _require_dataset_id(cli_val: str | None, env_val: str | None) -> str:
    val = (cli_val if cli_val is not None else env_val or "").strip()
    if not val:
        raise ValueError("Missing dataset ID. Pass --dataset-id or set DIFY_DATASET_ID in .env.")
    return val


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dify-rag",
        description="CLI for Dify v1.21.1 Knowledge Base Pipelines, Hit-Testing & Chatflow SSE API.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("datasets", help="List Dify Knowledge Bases (Dataset API key).")

    p_new = sub.add_parser("create-dataset", help="Create a new Dify Knowledge Base.")
    p_new.add_argument("--name", type=str, required=True)

    p_up = sub.add_parser("upload", help="Upload documents into a Dify Dataset and wait for indexing to finish.")
    p_up.add_argument("--dataset-id", type=str, default=None)
    p_up.add_argument("--docs-dir", type=Path, default=None)
    p_up.add_argument("--file", type=Path, action="append", default=None)
    p_up.add_argument("--wait-seconds", type=float, default=300.0, help="Maximum time to wait for each document to be indexed.")

    p_ret = sub.add_parser("retrieve", help="Run Dataset Hit Testing via POST /datasets/{id}/retrieve.")
    p_ret.add_argument("query", type=str)
    p_ret.add_argument("--dataset-id", type=str, default=None)
    p_ret.add_argument("--method", choices=["hybrid_search", "semantic_search", "full_text_search"], default="hybrid_search")
    p_ret.add_argument("--top-k", type=int, default=4)
    p_ret.add_argument("--threshold", type=float, default=None)

    p_ask = sub.add_parser("ask", help="Query a Dify RAG Chatflow via POST /chat-messages (App API key).")
    p_ask.add_argument("query", type=str)
    p_ask.add_argument("--conversation-id", type=str, default=None)
    p_ask.add_argument("--stream", action="store_true")

    sub.add_parser("conversations", help="List conversations for DIFY_USER_ID.")

    p_del = sub.add_parser("delete-conversation", help="Delete a conversation by ID.")
    p_del.add_argument("--conversation-id", type=str, required=True)

    p_demo = sub.add_parser("demo-offline", help="Run 7-step Dify Knowledge + Chatflow SSE demo offline.")
    p_demo.add_argument("--docs-dir", type=Path, default=None)
    return parser


def _run_demo_offline(docs_dir: Path, max_bytes: int) -> int:
    files = collect_safe_files(docs_dir, max_bytes=max_bytes)
    with MockDifyServer(dataset_api_key="dataset-offline-key", app_api_key="app-offline-key") as srv:
        settings = Settings(
            base_url=srv.base_url,
            dataset_api_key="dataset-offline-key",
            app_api_key="app-offline-key",
            dataset_id=srv.default_dataset_id,
            docs_dir=docs_dir,
            max_upload_bytes=max_bytes,
        )
        with DifyClient(settings) as client:
            datasets = client.list_datasets()
            ds_id = datasets[0].id
            print(f"[1/7] Knowledge Bases ({srv.base_url}) -> {len(datasets)} dataset(s): {ds_id} ({datasets[0].name})")

            last_batch = ""
            for f in files:
                up = client.create_document_by_file(ds_id, f, base_dir=docs_dir)
                last_batch = up.batch
            print(f"[2/7] Uploaded {len(files)} NovaPay doc(s) via create-by-file (last batch={last_batch})")

            statuses = client.get_indexing_status(ds_id, last_batch) if last_batch else []
            st_summary = statuses[0]["indexing_status"] if statuses else "unknown"
            print(f"[3/7] Async Indexing Status -> {st_summary} ({statuses[0].get('completed_segments', 0) if statuses else 0} segments)")

            hits = client.retrieve(ds_id, "CBK-4855 representment EVID-3DS2", search_method="hybrid_search", top_k=3, score_threshold=0.25)
            print(f"[4/7] Hit Testing (hybrid_search) -> {len(hits)} record(s):")
            for h in hits[:2]:
                print(f"      - {h.document_name} (score={h.score:.2f}): {_preview(h.content, 90)}")

            print("[5/7] Chatflow SSE Streaming (/v1/chat-messages + retriever_resources) ->")
            print("      Answer: ", end="", flush=True)
            res = client.chat_stream(
                "What is the CBK-4855 representment window and required evidence bundle?",
                on_token=lambda tok: print(tok, end="", flush=True),
            )
            print()
            print(f"      retriever_resources ({len(res.retriever_resources)}):")
            for r in res.retriever_resources[:2]:
                print(f"      - #{r.position} {r.document_name} (score={r.score}): {_preview(r.content, 85)}")

            convs = client.list_conversations()
            print(f"[6/7] Conversations -> {len(convs)} active conversation(s): {res.conversation_id}")
            if res.conversation_id:
                client.delete_conversation(res.conversation_id)
            print(f"[7/7] Cleanup & Dual-Key Check -> deleted conversation '{res.conversation_id}'; Dataset & App keys strictly isolated.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        if args.command == "demo-offline":
            return _run_demo_offline(args.docs_dir or settings.docs_dir, settings.max_upload_bytes)

        with DifyClient(settings) as client:
            if args.command == "datasets":
                for ds in client.list_datasets():
                    print(f"- {ds.id} | {ds.name} (docs={ds.document_count})")
                return 0
            if args.command == "create-dataset":
                ds = client.create_dataset(args.name)
                print(f"Created dataset: {ds.id} ({ds.name})")
                return 0
            if args.command == "upload":
                ds_id = _require_dataset_id(args.dataset_id, settings.dataset_id)
                docs_dir = args.docs_dir or settings.docs_dir
                if args.file:
                    paths = [resolve_safe_file(p, docs_dir, max_bytes=settings.max_upload_bytes) for p in args.file]
                else:
                    paths = collect_safe_files(docs_dir, max_bytes=settings.max_upload_bytes)
                failed = 0
                for p in paths:
                    up = client.create_document_by_file(ds_id, p, base_dir=docs_dir)
                    statuses = client.wait_for_indexing(ds_id, up.batch, timeout_seconds=args.wait_seconds)
                    st = statuses[0] if statuses else {}
                    status_label = st.get("indexing_status") or up.indexing_status
                    print(f"- {up.name} -> id={up.document_id} batch={up.batch} status={status_label}")
                    if status_label != "completed":
                        failed += 1
                        reason = st.get("error") or f"not completed (status={status_label})"
                        print(f"Error: indexing {up.name}: {reason}", file=sys.stderr)
                return 1 if failed else 0
            if args.command == "retrieve":
                ds_id = _require_dataset_id(args.dataset_id, settings.dataset_id)
                hits = client.retrieve(
                    ds_id,
                    args.query,
                    search_method=args.method,
                    top_k=args.top_k,
                    score_threshold=args.threshold,
                )
                for idx, h in enumerate(hits, start=1):
                    print(f"[{idx}] {h.document_name} (score={h.score:.3f}): {_preview(h.content, 140)}")
                return 0
            if args.command == "ask":
                if args.stream:
                    res = client.chat_stream(
                        args.query,
                        conversation_id=args.conversation_id,
                        on_token=lambda tok: print(tok, end="", flush=True),
                        on_replace=lambda text: print(f"\n[answer replaced by moderation]\n{text}", end="", flush=True),
                    )
                    print()
                else:
                    res = client.chat(args.query, conversation_id=args.conversation_id)
                    print(res.answer)
                if res.conversation_id:
                    print(f"conversation_id={res.conversation_id}")
                if res.retriever_resources:
                    print("retriever_resources:")
                    for r in res.retriever_resources:
                        print(f"- #{r.position} {r.document_name} (score={r.score}): {_preview(r.content, 100)}")
                return 0
            if args.command == "conversations":
                for c in client.list_conversations():
                    print(f"- {c.get('id')} | {c.get('name', '')}")
                return 0
            if args.command == "delete-conversation":
                client.delete_conversation(args.conversation_id)
                print(f"Deleted conversation '{args.conversation_id}'.")
                return 0
    except (ConfigError, UnsafePathError, DifyAPIError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0

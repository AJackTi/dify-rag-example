# Design Document: `dify-rag-example` (Project #7 of 9)

- **Date:** 2026-12-26
- **Local Directory:** `<RAG-root>/dify-rag-example`
- **GitHub Repo:** `https://github.com/AJackTi/dify-rag-example` (public, standalone)
- **Upstream Baseline:** `langgenius/dify@1.21.1`

## Intent & Core RAG Concepts
Teaches **Enterprise LLMOps Knowledge Pipeline & Chatflow Orchestration** with **Dify v1.21.1**:
1. **Dual-Key Separation of Privilege:** Dedicated `DIFY_DATASET_API_KEY` for Knowledge Base ingestion/hit-testing vs `DIFY_APP_API_KEY` for end-user `/v1/chat-messages` & conversations.
2. **Async Indexing Pipeline (`create-by-file` → `indexing-status`):** Uploading documents with explicit `indexing_technique` (`high_quality`) + `process_rule` (`automatic` or `custom` chunking) and polling batch `indexing-status`.
3. **Hit Testing & Retrieval Strategy Tuning (`/datasets/{id}/retrieve`):** Comparing `semantic_search`, `full_text_search`, and `hybrid_search` with `top_k` and `score_threshold` directly before publishing a Chatflow.
4. **Chatflow SSE Streaming with `retriever_resources` Citations (`/chat-messages`):** Parsing Dify SSE `message` and `message_end` frames with structured `retriever_resources` citations and multi-turn `conversation_id` memory.
5. **Importable Chatflow DSL (`workflows/novapay-rag-chatflow.yml`):** Secret-free YAML blueprint (`start` → `knowledge-retrieval` → `llm` → `answer`).

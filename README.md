> 🌐 **Language:** **English** | [Tiếng Việt](README.vi.md)

# Dify v1.21.1 Knowledge Pipeline & Chatflow RAG Example (`dify-rag-example`)

> **Project #7 / 9 in the hands-on RAG Mastery Series (one standalone repo per framework):**
> Master **Production LLMOps Knowledge Pipelines & Visual Chatflow Orchestration** with **Dify v1.21.1** (`langgenius/dify`) — featuring **dual-key privilege separation** (Dataset API key vs App API key), **asynchronous document indexing**, **Hit Testing** (`semantic_search` vs `full_text_search` vs `hybrid_search`), **importable Chatflow DSL (`workflows/novapay-rag-chatflow.yml`)**, and **SSE streaming with `retriever_resources` citations**. Includes a **7-step offline loopback demo (`make demo-offline`)** so you can learn the full Dify API without running a 15-container Docker stack.

```text
data/knowledge/*.md (NovaPay Fintech Compliance & Payment API KB)
   │
   ▼  [DIFY_DATASET_API_KEY]  POST /v1/datasets/{id}/document/create-by-file
   ▼  [DIFY_DATASET_API_KEY]  GET  /v1/datasets/{id}/documents/{batch}/indexing-status
   ▼  [DIFY_DATASET_API_KEY]  POST /v1/datasets/{id}/retrieve  (Hit Testing: hybrid | semantic | full_text)
   │
   ▼  Import workflows/novapay-rag-chatflow.yml into Dify Studio (Start -> Knowledge Retrieval -> LLM -> Answer)
   ▼  [DIFY_APP_API_KEY]      POST /v1/chat-messages (SSE streaming + metadata.retriever_resources)
   ▼  [DIFY_APP_API_KEY]      GET / DELETE /v1/conversations
```

---

## 1. Five Enterprise RAG Concepts You Will Master

1. **Dual-Key API Security Separation:** Dify deliberately splits **Knowledge Base / Dataset API keys** (`DIFY_DATASET_API_KEY`, used by ETL/CI ingestion jobs) from **App / Chatflow API keys** (`DIFY_APP_API_KEY`, used by end-user chat backends).
2. **Asynchronous Ingestion & Indexing Status:** `create-by-file` returns a `batch` ID immediately; poll `GET /v1/datasets/{id}/documents/{batch}/indexing-status` to verify `indexing_status == "completed"` and segment counts. The `upload` command does this polling for you (up to `--wait-seconds`, default 300) and exits non-zero if a document does not complete.
3. **Hit Testing & Retrieval Strategy Comparison (`/retrieve`):** Benchmark `hybrid_search` vs `semantic_search` vs `full_text_search` with `top_k` and `score_threshold` directly against your Knowledge Base before touching prompts.
4. **Structured `retriever_resources` Citations in SSE:** Dify's `/v1/chat-messages` streams incremental `message` tokens and concludes with `message_end` containing ranked `retriever_resources` (document name, segment ID, score, exact snippet).
5. **Version-Controlled Chatflow DSL (`workflows/novapay-rag-chatflow.yml`):** Export and import visual RAG workflows as clean YAML alongside your code.

---

## 2. Try It in 5 Seconds (Offline Mode — Zero Docker Needed)

```bash
# 1. Create a lightweight .venv
make setup

# 2. Run the full 7-step Dify Knowledge + Hit Testing + Chatflow SSE demo offline
make demo-offline
```

---

## 3. Connecting to Real Dify v1.21.1 (Cloud Sandbox OR Self-Hosted Docker)

### Option A: Dify Cloud Free Sandbox *(0 MB local RAM — fastest on 16 GB laptop)*
1. Sign in at [cloud.dify.ai](https://cloud.dify.ai) and create a Knowledge Base (`NovaPay KB`).
2. Import [workflows/novapay-rag-chatflow.yml](workflows/novapay-rag-chatflow.yml) via **Studio → Import DSL File**, bind `NovaPay KB` on the **Knowledge Retrieval** node, and publish the Chatflow.
3. Copy your **Dataset API Key** (Knowledge → API Access) into `DIFY_DATASET_API_KEY` and your **App API Key** (Chatflow → API Access) into `DIFY_APP_API_KEY`, with `DIFY_BASE_URL=https://api.dify.ai/v1`.

### Option B: Self-Hosted Official Dify v1.21.1 Docker Stack *(~15 containers, ~4–6 GB RAM)*
```bash
git clone --branch 1.21.1 --depth 1 https://github.com/langgenius/dify.git
cd dify/docker
cp .env.example .env
# Required: generate a token and paste it into .env as DIFY_AGENT_LOCAL_SANDBOX_AUTH_TOKEN
openssl rand -hex 32
docker compose up -d
```
Open `http://127.0.0.1/install` to create the admin account, then point this repo's `.env` to `DIFY_BASE_URL=http://127.0.0.1/v1`.

> **Network exposure:** the upstream compose file publishes ports 80, 443 and 5003 on **all** network interfaces, not only `127.0.0.1`. To keep Dify on your machine, add these lines to `dify/docker/.env` before `docker compose up -d`:
> ```bash
> EXPOSE_NGINX_PORT=127.0.0.1:80
> EXPOSE_NGINX_SSL_PORT=127.0.0.1:443
> EXPOSE_PLUGIN_DEBUGGING_PORT=127.0.0.1:5003
> ```

### Five Hands-on CLI Labs Against Real Dify
```bash
cp .env.example .env
make datasets
.venv/bin/python -m dify_rag upload --dataset-id <dataset_id>
.venv/bin/python -m dify_rag retrieve "X-NovaPay-Signature HMAC-SHA256" --dataset-id <dataset_id> --method hybrid_search --top-k 3
.venv/bin/python -m dify_rag ask "What is the CBK-4855 representment window and required evidence?" --stream
make conversations
```

---

## 4. Testing & Security Practices

```bash
make test
```

* `make setup` installs the exact versions in `requirements.lock` and checks their hashes. Run `make lock` after changing dependencies.
* Strict dual-key separation: Dataset endpoints only send `DIFY_DATASET_API_KEY`; App endpoints only send `DIFY_APP_API_KEY`; `DifyAPIError` redacts both keys (`[REDACTED]`) and suppresses raw `httpx` chains (`from None`).
* Uploads enforce directory containment (`Path.resolve().is_relative_to`), circular-symlink guards, canonical deduplication, deterministic MIME mapping, and a 10 MB size cap.
* `DIFY_BASE_URL` with an embedded `user:password@` is rejected. Loopback URLs never go through `HTTP_PROXY`; remote URLs such as Dify Cloud still use your proxy.
* When output moderation sends `message_replace`, the returned answer is the replacement, not the text streamed before it.
* `MockDifyServer` binds strictly to `127.0.0.1` on an ephemeral port.

---

## 5. Official References & Complete 9-Project RAG Series

* **Official Dify Repository (`1.21.1`):** [langgenius/dify](https://github.com/langgenius/dify)
* **Official Dify Docs:** [docs.dify.ai](https://docs.dify.ai/)
* **Full Series:**
  1. [langchain-rag-example](https://github.com/AJackTi/langchain-rag-example) (Core Linear RAG)
  2. [langgraph-rag-example](https://github.com/AJackTi/langgraph-rag-example) (Agentic CRAG + Self-RAG)
  3. [flowise-rag-example](https://github.com/AJackTi/flowise-rag-example) (Visual Low-Code RAG)
  4. [anythingllm-rag-example](https://github.com/AJackTi/anythingllm-rag-example) (Private Workspace RAG + LanceDB)
  5. [pathway-rag-example](https://github.com/AJackTi/pathway-rag-example) (Real-Time Streaming RAG)
  6. [privategpt-rag-example](https://github.com/AJackTi/privategpt-rag-example) (Air-Gapped Local RAG)
  7. **dify-rag-example** *(this repo — Enterprise Knowledge Pipeline & Chatflow)*
  8. [ragflow](https://github.com/AJackTi/ragflow) (Deep Document Understanding & Layout Parsing)
  9. [production-rag-example](https://github.com/AJackTi/production-rag-example)

## License

[MIT](LICENSE)

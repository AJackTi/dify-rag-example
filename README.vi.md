> 🌐 **Language:** [English](README.md) | **Tiếng Việt**

# Dify v1.21.1 Knowledge Pipeline & Chatflow RAG Example (`dify-rag-example`)

> **Dự án #7 / 9 trong lộ trình học thực chiến RAG (mỗi thư viện một repo độc lập):**
> Làm chủ **Enterprise LLMOps Knowledge Pipeline & Chatflow Orchestration** với **Dify v1.21.1** (`langgenius/dify`) — phân tách quyền **2 API key độc lập** (Dataset API key vs App API key), nạp tài liệu bất đồng bộ (`create-by-file` → `indexing-status`), **Hit Testing** (`hybrid_search` / `semantic_search` / `full_text_search`), file **Chatflow DSL YAML** import 1-click (`workflows/novapay-rag-chatflow.yml`), và **SSE streaming kèm `retriever_resources`**. Có sẵn **demo offline 7 bước (`make demo-offline`)** để học trọn vẹn API Dify mà chưa cần chạy cụm 15 container Docker.

```text
data/knowledge/*.md (NovaPay Fintech Compliance & Payment API KB)
   │
   ▼  [DIFY_DATASET_API_KEY]  POST /v1/datasets/{id}/document/create-by-file
   ▼  [DIFY_DATASET_API_KEY]  GET  /v1/datasets/{id}/documents/{batch}/indexing-status
   ▼  [DIFY_DATASET_API_KEY]  POST /v1/datasets/{id}/retrieve  (Hit Testing: hybrid | semantic | full_text)
   │
   ▼  Import workflows/novapay-rag-chatflow.yml vào Dify Studio (Start -> Knowledge Retrieval -> LLM -> Answer)
   ▼  [DIFY_APP_API_KEY]      POST /v1/chat-messages (SSE streaming + metadata.retriever_resources)
   ▼  [DIFY_APP_API_KEY]      GET / DELETE /v1/conversations
```

---

## 1. Năm kiến thức Enterprise RAG bạn sẽ nắm vững từ Dify

1. **Phân tách quyền 2 API Key:** Dify tách biệt **Dataset API Key** (`DIFY_DATASET_API_KEY` cho luồng nạp/ETL tri thức) với **App API Key** (`DIFY_APP_API_KEY` cho ứng dụng chat đầu cuối).
2. **Nạp tài liệu bất đồng bộ & Theo dõi tiến độ:** `create-by-file` trả về mã `batch`; gọi `GET /v1/datasets/{id}/documents/{batch}/indexing-status` để kiểm tra trạng thái `completed` và số segment đã cắt. Lệnh `upload` tự động kiểm tra lặp lại (tối đa `--wait-seconds`, mặc định 300) và trả mã lỗi khác 0 nếu có tài liệu không hoàn tất.
3. **Hit Testing & So sánh thuật toán truy xuất (`/retrieve`):** So sánh trực tiếp `hybrid_search`, `semantic_search` và `full_text_search` với `top_k` và `score_threshold` trước khi gắn vào Chatflow.
4. **Trích dẫn `retriever_resources` có cấu trúc trong SSE:** `/v1/chat-messages` stream từng token `message` và kết thúc bằng `message_end` mang đầy đủ `retriever_resources` (tên tài liệu, segment ID, điểm score, nội dung trích dẫn).
5. **Quản lý Chatflow bằng DSL YAML (`workflows/novapay-rag-chatflow.yml`):** Đưa luồng RAG trực quan vào Git và import 1-click trên Dify Studio.

---

## 2. Chạy thử ngay trong 5 giây (Chế độ Offline — không cần Docker)

```bash
make setup
make demo-offline
```

---

## 3. Kết nối với Dify v1.21.1 thật (Dify Cloud miễn phí HOẶC tự host Docker)

### Cách A: Dify Cloud Free Sandbox *(0 MB RAM máy cá nhân — nhẹ nhất trên Mac 16 GB)*
1. Đăng nhập [cloud.dify.ai](https://cloud.dify.ai) và tạo Knowledge Base (`NovaPay KB`).
2. Import [workflows/novapay-rag-chatflow.yml](workflows/novapay-rag-chatflow.yml) tại **Studio → Import DSL File**, gắn `NovaPay KB` vào node **Knowledge Retrieval**, rồi Publish.
3. Dán **Dataset API Key** vào `DIFY_DATASET_API_KEY` và **App API Key** vào `DIFY_APP_API_KEY` trong `.env` với `DIFY_BASE_URL=https://api.dify.ai/v1`.

### Cách B: Tự host cụm Docker chính thức của Dify v1.21.1 *(~15 container, ~4–6 GB RAM)*
```bash
git clone --branch 1.21.1 --depth 1 https://github.com/langgenius/dify.git
cd dify/docker
cp .env.example .env
# Bắt buộc: tạo token rồi dán vào .env ở biến DIFY_AGENT_LOCAL_SANDBOX_AUTH_TOKEN
openssl rand -hex 32
docker compose up -d
```
Mở `http://127.0.0.1/install` để tạo tài khoản admin, rồi đặt `DIFY_BASE_URL=http://127.0.0.1/v1` trong `.env` của repo này.

> **Lưu ý mạng:** file compose của upstream mở cổng 80, 443 và 5003 trên **mọi** giao diện mạng, không chỉ `127.0.0.1`. Để Dify chỉ chạy trên máy bạn, thêm các dòng sau vào `dify/docker/.env` trước khi chạy `docker compose up -d`:
> ```bash
> EXPOSE_NGINX_PORT=127.0.0.1:80
> EXPOSE_NGINX_SSL_PORT=127.0.0.1:443
> EXPOSE_PLUGIN_DEBUGGING_PORT=127.0.0.1:5003
> ```

### Năm bài thực hành CLI với Dify thật
```bash
cp .env.example .env
make datasets
.venv/bin/python -m dify_rag upload --dataset-id <dataset_id>
.venv/bin/python -m dify_rag retrieve "X-NovaPay-Signature HMAC-SHA256" --dataset-id <dataset_id> --method hybrid_search --top-k 3
.venv/bin/python -m dify_rag ask "What is the CBK-4855 representment window and required evidence?" --stream
make conversations
```

---

## 4. Kiểm thử & Bảo mật

```bash
make test
```

* `make setup` cài đúng các phiên bản trong `requirements.lock` và kiểm tra hash. Chạy `make lock` sau khi đổi dependency.
* Phân tách chặt 2 khóa: API Dataset chỉ gửi `DIFY_DATASET_API_KEY`, API App chỉ gửi `DIFY_APP_API_KEY`; `DifyAPIError` tự động che cả 2 khóa (`[REDACTED]`) và không nối chuỗi traceback `httpx` (`from None`).
* Upload bảo vệ ranh giới thư mục (`Path.resolve().is_relative_to`), chặn vòng lặp symlink, khử trùng lặp, map MIME tường minh và giới hạn 10 MB; `MockDifyServer` chỉ bind `127.0.0.1`.
* `DIFY_BASE_URL` chứa `user:password@` sẽ bị từ chối. URL loopback không bao giờ đi qua `HTTP_PROXY`; URL từ xa như Dify Cloud vẫn dùng proxy của bạn.
* Khi bộ kiểm duyệt gửi `message_replace`, câu trả lời trả về là bản thay thế, không phải phần đã stream trước đó.

---

## 5. Tham chiếu chính thức & Trọn bộ 9 dự án RAG

* **Mã nguồn chính thức Dify (`1.21.1`):** [langgenius/dify](https://github.com/langgenius/dify)
* **Tài liệu chính thức:** [docs.dify.ai](https://docs.dify.ai/)
* **Lộ trình 9 dự án độc lập:**
  1. [langchain-rag-example](https://github.com/AJackTi/langchain-rag-example) · 2. [langgraph-rag-example](https://github.com/AJackTi/langgraph-rag-example) · 3. [flowise-rag-example](https://github.com/AJackTi/flowise-rag-example) · 4. [anythingllm-rag-example](https://github.com/AJackTi/anythingllm-rag-example) · 5. [pathway-rag-example](https://github.com/AJackTi/pathway-rag-example) · 6. [privategpt-rag-example](https://github.com/AJackTi/privategpt-rag-example) · 7. **dify-rag-example** *(repo này)* · 8. [ragflow](https://github.com/AJackTi/ragflow) · 9. [production-rag-example](https://github.com/AJackTi/production-rag-example)

## Giấy phép

[MIT](LICENSE)

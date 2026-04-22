# QuantumBot — Backend

A RAG-powered multi-agent sales chatbot backend for B2B tech companies. It turns uploaded brochures and scraped websites into a grounded sales conversation that captures qualified leads, subscriptions, and meeting requests.

Built with **FastAPI**, **LangGraph**, **Qdrant**, **MinIO**, **Redis**, and **OpenAI GPT-4o-mini**.

> This repository contains **only the backend API**. The chat UI lives in a separate repository — see [Frontend](#frontend).

---

## What it does

QuantumBot acts as an AI sales assistant. It retrieves relevant content from the knowledge base, generates grounded answers, and drives the conversation toward a conversion — connecting the user with sales, subscribing them to a newsletter, booking a meeting, or delivering a brochure.

Every response is grounded in uploaded content. Input and output guardrails block harmful, off-topic, or hallucinated replies before they reach the user.

### Key capabilities

- Semantic search over PDFs and scraped websites (Qdrant + HuggingFace `BAAI/bge-m3`)
- Cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) for retrieval precision
- Multi-turn stateful conversations, persisted via LangGraph's `RedisSaver` checkpointer
- CTA agent with 4 tools: connect with sales, subscribe, book a meeting, get a brochure
- Lead, subscription, and meeting capture with email validation
- PDF upload and URL ingestion endpoints, with WebSocket progress streaming
- Full LLM tracing via LangFuse (optional)

---

## Architecture

Clean Architecture layering:

```
src/
├── domain/         # Entities, value objects, repository & service interfaces
├── application/    # Use cases, LangGraph workflow, agent nodes, tools
├── infrastructure/ # Adapters — Qdrant, MinIO, Redis, SQLite, OpenAI, HuggingFace
└── presentation/   # FastAPI routers, schemas, middleware, auth
```

The LangGraph workflow routes messages through: input guard → stage router → (retrieval → reranking → sales) or CTA agent → output guard.

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | OpenAI GPT-4o-mini |
| Agent framework | LangGraph |
| Embeddings | HuggingFace `BAAI/bge-m3` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector DB | Qdrant |
| File storage | MinIO |
| Session memory | Redis (LangGraph `RedisSaver`) |
| Lead storage | SQLite |
| API | FastAPI |
| Web scraping | crawl4ai (JS rendering) + BeautifulSoup4 fallback |
| PDF extraction | PyMuPDF + pytesseract + Pillow |
| Logging | Loguru |
| Tracing | LangFuse |
| Containers | Docker Compose |

---

## Prerequisites

| Requirement | Version |
|---|---|
| Docker Desktop | Latest |
| Python | 3.11+ |
| uv | Latest (`pip install uv`) |

You will also need an **OpenAI API key** with GPT-4o access. A **LangFuse** account is optional but recommended for tracing.

---

## Setup

### 1. Clone and configure

```bash
git clone <your-backend-repo-url>
cd backend
cp .env.example .env
```

Open `.env` and set at minimum:

```
OPENAI_API_KEY=sk-...
ADMIN_API_KEY=any-secret-string
LANGFUSE_PUBLIC_KEY=...       # optional
LANGFUSE_SECRET_KEY=...       # optional
```

If the frontend is hosted on a different origin, add it to `ALLOWED_ORIGINS`:

```
ALLOWED_ORIGINS=["https://your-frontend.example.com"]
```

### 2. Start infrastructure

```bash
docker compose -f docker/docker-compose.yml up -d qdrant minio redis
```

### 3. Install Python dependencies

```bash
uv venv
# Windows
.\venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

uv pip install -r requirements.txt
```

### 4. (Optional) Seed sample brochures

```bash
python scripts/ingest.py
```

This generates three sample brochures and ingests them into the vector database.

### 5. Run the API

```bash
uvicorn src.presentation.api.server:app --reload --port 8000
```

The API is now live at **http://localhost:8000** (health check: `/health`, docs: `/docs`).

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/session` | Create a new chat session ID |
| `POST` | `/chat` | Send a message, receive a streamed SSE response |
| `POST` | `/upload/brochure` | Upload a PDF brochure for ingestion |
| `POST` | `/upload/url` | Scrape a URL and ingest into the knowledge base |
| `GET` | `/upload/status/{job_id}` | Poll an ingestion job's status |
| `WS` | `/ws/upload/{job_id}` | Stream ingestion progress over WebSocket |
| `GET` | `/leads` | List captured leads (admin) |
| `DELETE` | `/leads/{id}` | Delete a lead (admin) |
| `GET` | `/subscriptions` | List newsletter subscriptions (admin) |
| `GET` | `/meetings` | List meeting requests (admin) |
| `GET` | `/health` | Health check |

Admin endpoints require the `X-API-Key` header to match `ADMIN_API_KEY`.

---

## Environment Variables

See [.env.example](./.env.example) for the full list. Required:

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key with GPT-4o access |
| `ADMIN_API_KEY` | Shared secret for admin endpoints |
| `QDRANT_HOST` / `QDRANT_PORT` | Qdrant connection |
| `MINIO_ENDPOINT` / `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` | MinIO connection |
| `REDIS_URL` | Redis connection (e.g. `redis://localhost:6379`) |
| `ALLOWED_ORIGINS` | CORS allow-list for the frontend origin(s) |

---

## Frontend

The chat UI is a separate repository. Point its `API_BASE` at this backend's URL and make sure this backend's `ALLOWED_ORIGINS` includes the frontend origin.

---

## Docker Deployment

A `Dockerfile` is provided for the API. The supporting services (Qdrant, MinIO, Redis) are defined in `docker/docker-compose.yml`.

```bash
docker compose -f docker/docker-compose.yml up -d
```

---

## License

Proprietary — internal use only unless otherwise stated.

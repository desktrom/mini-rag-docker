# mini-rag-docker

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-local%20vector%20store-5B4BDB)](https://www.trychroma.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A lightweight, local-first Retrieval-Augmented Generation (RAG) microservice. Put
Markdown, text, Python, or PDF files in `docs/`, index them in persistent ChromaDB,
and ask questions through a FastAPI REST API backed by any OpenAI-compatible local
LLM, including LM Studio and Ollama.

Documents and embeddings stay on your machine. ChromaDB's default ONNX embedding
model runs locally; its first use may download the model files. The generated
answer request is sent only to the LLM endpoint you configure.

## Architecture

```text
docs/ files ──> FastAPI /ingest ──> text chunks ──> ChromaDB (persistent, local ONNX)
                                                    │
Question ──> FastAPI /query ──> semantic retrieval ─┴─> local OpenAI-compatible LLM
```

## Quick start: local Python

Requires Python 3.11 or newer and a running OpenAI-compatible model server.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and adjust the LLM settings if needed:

```bash
# Windows PowerShell
Copy-Item .env.example .env
# macOS/Linux
cp .env.example .env
```

Start the API from the project root:

```bash
uvicorn api:app --reload
```

The sample document is already in `docs/`. Open the interactive API at
<http://localhost:8000/docs>, or ingest and query with curl:

```bash
curl -X POST http://localhost:8000/ingest

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"How are documents stored?","top_k":4}'
```

Example query response:

```json
{
  "answer": "Documents are split into overlapping chunks and stored in local ChromaDB.",
  "sources": [
    {
      "filename": "sample.md",
      "snippet": "The service splits files in the docs/ folder into overlapping text chunks..."
    }
  ]
}
```

`GET /health` reports service status and the number of indexed chunks. Add or edit
files in `docs/` and call `POST /ingest` again to refresh the index.

## Quick start: Docker Compose

Install Docker Desktop (or Docker Engine with Compose), copy the sample environment
file, then build and start the service:

```bash
cp .env.example .env
docker compose up --build
```

Use `Copy-Item .env.example .env` in PowerShell instead of `cp`. The API is then
available at <http://localhost:8000>; Swagger UI is at
<http://localhost:8000/docs>. Compose mounts `docs/` and `chroma_data/` from the
project directory so documents and the vector index persist across container
restarts. The ONNX model cache is kept in a named Docker volume.

## Configure your local LLM

Set `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `.env`. For a local Python
process, the default LM Studio URL is `http://localhost:1234/v1`. The API key is
required by the OpenAI client, but local servers commonly accept any non-empty
value.

### LM Studio

Load a model and start LM Studio's OpenAI-compatible server (usually port `1234`).
For Docker, set:

```dotenv
LLM_BASE_URL=http://host.docker.internal:1234/v1
LLM_API_KEY=lm-studio
LLM_MODEL=local-model
```

Ensure the LM Studio server is configured to accept connections from the Docker
host. Compose defines `host.docker.internal` for Linux as well as platforms that
provide it by default.

### Ollama

Expose Ollama's OpenAI-compatible API on port `11434`. For Docker, configure:

```dotenv
LLM_BASE_URL=http://host.docker.internal:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=<your-ollama-model>
```

Replace `<your-ollama-model>` with the model identifier available in your Ollama
OpenAI-compatible endpoint. The host service must accept connections originating
from Docker; Ollama may need to be configured to listen beyond loopback.

For local Python instead of Docker, use `http://localhost:11434/v1` as the base
URL. Check your model server's documentation for its compatible endpoint and
network binding settings.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status and indexed chunk count |
| `POST` | `/ingest` | Index supported files under `DOCS_DIR` |
| `POST` | `/query` | Retrieve relevant chunks and generate a grounded answer |

`POST /query` accepts `{"question":"...","top_k":4}`. Sources in the response
include each retrieved filename and text snippet.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_BASE_URL` | `http://localhost:1234/v1` | OpenAI-compatible chat completions endpoint |
| `LLM_API_KEY` | `lm-studio` | API key value accepted by the local endpoint |
| `LLM_MODEL` | `local-model` | Model identifier exposed by the local server |
| `DOCS_DIR` | `./docs` | Directory scanned for supported documents |
| `CHROMA_DIR` | `./chroma_data` | Persistent local ChromaDB directory |

Supported document extensions are `.md`, `.txt`, `.py`, and `.pdf`. Chunk size is
800 characters with 150 characters of overlap.

## License

MIT. See [LICENSE](LICENSE).

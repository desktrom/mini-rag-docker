"""FastAPI endpoints for the local RAG service."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import _collection, ingest_documents, query_rag

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="mini-rag-docker",
    description="A local document RAG API powered by ChromaDB and an OpenAI-compatible LLM.",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)
    top_k: int = Field(default=4, ge=1, le=100)


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, str]]


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "indexed_chunks": _collection.count()}


@app.post("/ingest")
def ingest() -> dict[str, int]:
    try:
        return ingest_documents()
    except Exception as exc:
        logger.exception("Document ingestion failed")
        raise HTTPException(status_code=500, detail="Document ingestion failed") from exc


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> dict[str, Any]:
    try:
        return query_rag(request.question, request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("RAG query failed")
        raise HTTPException(status_code=502, detail="The RAG query failed") from exc

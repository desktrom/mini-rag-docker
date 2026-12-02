"""Local document ingestion and retrieval-augmented generation."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

load_dotenv()

logger = logging.getLogger(__name__)

DOCS_DIR = Path(os.getenv("DOCS_DIR", "./docs"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", "./chroma_data"))
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:1234/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "lm-studio")
LLM_MODEL = os.getenv("LLM_MODEL", "local-model")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
SUPPORTED_EXTENSIONS = {".md", ".txt", ".py", ".pdf"}

_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
_collection = _client.get_or_create_collection(name="documents")
_llm = OpenAI(
    base_url=LLM_BASE_URL,
    api_key=LLM_API_KEY,
)


def load_document(path: Path) -> str:
    """Read a supported text or PDF document into a single string."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix in {".md", ".txt", ".py"}:
        return path.read_text(encoding="utf-8")
    raise ValueError(f"Unsupported document type: {path.suffix}")


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character-based chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def ingest_documents() -> dict[str, int]:
    """Index supported documents from DOCS_DIR and return file/chunk counts."""
    if not DOCS_DIR.exists():
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
    if not DOCS_DIR.is_dir():
        raise NotADirectoryError(f"Documents path is not a directory: {DOCS_DIR}")

    indexed_files = 0
    indexed_chunks = 0
    paths = sorted(
        path
        for path in DOCS_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for path in paths:
        filename = path.relative_to(DOCS_DIR).as_posix()
        text_chunks = chunk_text(load_document(path))

        # Replace a file's previous chunks so re-ingestion also removes stale chunks.
        _collection.delete(where={"filename": filename})
        if not text_chunks:
            logger.info("Skipped empty document: %s", filename)
            continue

        ids = [f"{filename}:{index}" for index in range(len(text_chunks))]
        metadatas = [
            {"filename": filename, "chunk_index": index}
            for index in range(len(text_chunks))
        ]
        _collection.upsert(
            ids=ids,
            documents=text_chunks,
            metadatas=metadatas,
        )
        indexed_files += 1
        indexed_chunks += len(text_chunks)

    logger.info(
        "Indexed %d files into %d chunks from %s",
        indexed_files,
        indexed_chunks,
        DOCS_DIR,
    )
    return {"indexed_files": indexed_files, "indexed_chunks": indexed_chunks}


def query_rag(question: str, top_k: int = 4) -> dict[str, Any]:
    """Retrieve relevant chunks and answer the question using the local LLM."""
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    collection_count = _collection.count()
    if collection_count == 0:
        raise ValueError("No documents are indexed. Add files to docs/ and call /ingest.")

    results = _collection.query(
        query_texts=[question],
        n_results=min(top_k, collection_count),
        include=["documents", "metadatas"],
    )
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]

    sources = [
        {
            "filename": (metadata or {}).get("filename", "unknown"),
            "snippet": document,
        }
        for document, metadata in zip(documents, metadatas)
        if document
    ]
    context = "\n\n".join(
        f"[Source: {source['filename']}]\n{source['snippet']}" for source in sources
    )
    completion = _llm.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the supplied context. "
                    "If the context does not contain the answer, say that you do not "
                    "know based on the indexed documents. Do not invent citations."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            },
        ],
    )
    answer = completion.choices[0].message.content
    if answer is None:
        raise RuntimeError("The configured LLM returned an empty response")
    return {"answer": answer, "sources": sources}

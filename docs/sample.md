# Engineering FAQ

## How do I run the service?

Start the API with `uvicorn api:app --reload`, then open `http://localhost:8000/docs`.

## How are documents stored?

The service splits files in the `docs/` folder into overlapping text chunks and stores
their local embeddings in the persistent `chroma_data/` directory. Markdown, text,
Python, and PDF files are supported.

## Does document indexing send data to a cloud service?

No. Embeddings are generated locally by ChromaDB, and retrieved text is sent only to
the OpenAI-compatible LLM endpoint configured for this service.

## Which files should be committed?

Commit source code and documentation. Do not commit `.env` or `chroma_data/`, which
may contain local configuration and indexed content.

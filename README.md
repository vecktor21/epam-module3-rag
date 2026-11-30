# EPAM Module 3 - RAG System

Upload `.docx`/`.pptx` files, ask questions, get answers from local `smallthinker` grounded in vector search. Two interchangeable backends: **pgvector (default, local Postgres in Docker)** and **Pinecone (cloud)**. See [docs/PROJECT.md](docs/PROJECT.md) for design, dataset and limitations.

## Prerequisites
1. Python 3.10+
2. [Ollama](https://ollama.com) running locally.
3. Docker (for the default pgvector backend) OR a Pinecone account + API key.

## Setup (Windows cmd; adapt activation for other shells)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull smallthinker
ollama pull bge-m3
copy .env.example .env
```
Embeddings use multilingual `bge-m3` with `EMBEDDING_DIM=1024` for Russian and other languages. When switching embedding models, change `EMBEDDING_MODEL` and `EMBEDDING_DIM`, use a new `PG_COLLECTION` (or `PINECONE_INDEX_NAME`), and re-upload all documents.

Optionally regenerate sample documents: `python scripts/generate_sample_docs.py`

## Local Postgres (pgvector backend, default)
```
docker compose up -d      # pgvector/pgvector:pg16, user rag / pass ragpass / db rag, port 5432
```
The `vector` extension, tables and collection are created automatically on first upload. Stop with `docker compose down` (data persists in the `pgdata` volume).

Connection string and collection are set via `PG_CONNECTION_STRING` and `PG_COLLECTION` in `.env`.

## Switching backends
Set in `.env`:
- `VECTOR_BACKEND=pgvector` (default) - uses local Postgres, no cloud key needed.
- `VECTOR_BACKEND=pinecone` - uses Pinecone; also set `PINECONE_API_KEY`.

Documents must be re-uploaded once per backend (each backend has its own storage). `/health` shows the active backend.

## Run
```
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs.

## Tests
```
python -m unittest discover -s tests -v
```

## Test the full flow in Swagger UI
1. `GET /health` - Try it out (shows `vector_backend`).
2. `POST /upload` - choose the files from `sample_docs/` and Execute. Response lists chunk counts.
3. `POST /query` - body `{"question": "How much is the home-office stipend?"}` or `{"question": "какой юридический адрес поставщика?"}`. Response has `answer` and `sources`.
4. Re-upload a file with the same name: its raw file and vectors are replaced.

Raw uploads are saved in `store/` (`LOCAL_STORE_DIR`).

## Recording the demo video
Record your screen (e.g. Win+G, OBS) showing: starting uvicorn, `/docs`, uploading sample files, asking 2-3 questions, re-uploading a file. Upload it (YouTube unlisted / Google Drive) and paste the link into the "Demo video" line in [docs/PROJECT.md](docs/PROJECT.md) and below.

**Demo video link: _TODO - paste here_**

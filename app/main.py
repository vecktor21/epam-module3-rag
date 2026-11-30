"""FastAPI app. Swagger UI is served at /docs."""
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import config, ingest, rag

app = FastAPI(title="EPAM Module 3 RAG", description="Upload .docx/.pptx, then ask questions.")


class QueryRequest(BaseModel):
    question: str = Field(..., examples=["What are the main benefits of remote work?"])
    top_k: int | None = Field(None, ge=1, le=20)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm": config.OLLAMA_MODEL,
        "embedding_model": config.EMBEDDING_MODEL,
        "embedding_dim": config.EMBEDDING_DIM,
        "vector_backend": config.VECTOR_BACKEND,
    }


@app.post("/upload")
async def upload(
    files: list[UploadFile] = File(
        ..., json_schema_extra={"items": {"type": "string", "format": "binary"}}
    ),
):
    results = []
    for f in files:
        filename = f.filename or ""
        try:
            ingest.check_supported(filename)  # reject before reading
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        try:
            n = ingest.ingest_file(filename, await f.read())
            results.append({"file": filename, "chunks": n, "status": "ingested"})
        except Exception as exc:
            raise HTTPException(500, f"Failed on {filename}: {exc}")
    return {"results": results}


@app.post("/query")
def query(req: QueryRequest):
    try:
        return rag.answer(req.question, req.top_k)
    except rag.IndexNotReady as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(500, str(exc))

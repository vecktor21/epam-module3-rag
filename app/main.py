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
        "index": config.PINECONE_INDEX_NAME,
    }


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    results = []
    for f in files:
        try:
            n = ingest.ingest_file(f.filename or "", await f.read())
            results.append({"file": f.filename, "chunks": n, "status": "ingested"})
        except ValueError as exc:
            results.append({"file": f.filename, "status": "error", "detail": str(exc)})
        except Exception as exc:
            raise HTTPException(500, f"Failed on {f.filename}: {exc}")
    return {"results": results}


@app.post("/query")
def query(req: QueryRequest):
    try:
        return rag.answer(req.question, req.top_k)
    except Exception as exc:
        raise HTTPException(500, str(exc))

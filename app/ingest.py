"""Ingestion: parse (Unstructured) -> chunk -> embed -> Pinecone, plus raw file storage."""
from io import BytesIO
from pathlib import Path

from langchain_core.documents import Document
from pinecone.exceptions import NotFoundException
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.docx import partition_docx
from unstructured.partition.pptx import partition_pptx

from app import config
from app.vectorstore import check_dimension, delete_source, ensure_index, get_vectorstore

PARTITIONERS = {".docx": partition_docx, ".pptx": partition_pptx}


def check_supported(filename: str) -> None:
    if Path(filename).suffix.lower() not in PARTITIONERS:
        raise ValueError(f"Unsupported file type: {filename} (only .docx, .pptx)")


def save_raw(filename: str, content: bytes) -> Path:
    """Save the raw upload; a same-named file is overwritten."""
    config.LOCAL_STORE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.LOCAL_STORE_DIR / filename
    path.write_bytes(content)
    return path


def parse_and_chunk(filename: str, content: bytes) -> list[Document]:
    """Parse with Unstructured, then chunk by title (heading + its text stay together)."""
    elements = PARTITIONERS[Path(filename).suffix.lower()](file=BytesIO(content))
    chunks = chunk_by_title(
        elements,
        max_characters=config.CHUNK_SIZE,
        new_after_n_chars=config.CHUNK_SIZE,
        combine_text_under_n_chars=0,  # keep each section as its own chunk
        overlap=config.CHUNK_OVERLAP,
    )
    docs = []
    print(f"chunked to {len(chunks)} chunks")
    for el in chunks:
        text = (el.text or "").strip()
        print(f"text of chunk: {text}")
        if not text:
            continue
        meta = {"source": filename}
        page = getattr(el.metadata, "page_number", None)  # slide number for pptx
        if page is not None:
            meta["page"] = page
        docs.append(Document(page_content=text, metadata=meta))
    return docs


def ingest_file(filename: str, content: bytes) -> int:
    """Ingest one file. Replaces old raw file and old vectors with the same source name.

    Order: parse -> chunk -> embed+upsert prep -> delete old vectors -> upsert -> save raw.
    So a failure while parsing/embedding leaves the previous version intact.
    """
    filename = Path(filename).name  # strip any path components
    check_supported(filename)
    chunks = parse_and_chunk(filename, content)
    for i, c in enumerate(chunks):
        c.metadata["chunk"] = i
    ids = [f"{filename}::{i}" for i in range(len(chunks))]  # deterministic ids

    ensure_index()
    check_dimension()
    try:
        delete_source(filename)  # override: drop old vectors first
    except NotFoundException:
        pass  # namespace/index not created yet -> nothing to delete
    if chunks:
        get_vectorstore().add_documents(chunks, ids=ids)
    save_raw(filename, content)  # only overwrite after successful upsert
    return len(chunks)

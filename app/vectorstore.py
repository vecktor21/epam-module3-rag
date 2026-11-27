"""Pinecone client: index creation (configurable dimension) and LangChain vector store."""
from functools import lru_cache

from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from app import config
from app.embeddings import get_embeddings


@lru_cache
def get_pinecone() -> Pinecone:
    if not config.PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY is not set (see .env.example)")
    return Pinecone(api_key=config.PINECONE_API_KEY)


def ensure_index() -> None:
    """Create the index with EMBEDDING_DIM if it does not exist yet."""
    pc = get_pinecone()
    existing = {i["name"]: i for i in pc.list_indexes()}
    if config.PINECONE_INDEX_NAME in existing:
        dim = int(existing[config.PINECONE_INDEX_NAME]["dimension"])
        if dim != config.EMBEDDING_DIM:
            raise RuntimeError(
                f"Index '{config.PINECONE_INDEX_NAME}' has dimension {dim} but EMBEDDING_DIM="
                f"{config.EMBEDDING_DIM}. Use a new PINECONE_INDEX_NAME for the new embedding model."
            )
        return
    pc.create_index(
        name=config.PINECONE_INDEX_NAME,
        dimension=config.EMBEDDING_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION),
    )


def get_index():
    return get_pinecone().Index(config.PINECONE_INDEX_NAME)


def get_vectorstore() -> PineconeVectorStore:
    return PineconeVectorStore(index=get_index(), embedding=get_embeddings())


def delete_source(source: str) -> None:
    """Delete all vectors whose metadata 'source' equals the filename."""
    index = get_index()
    try:
        index.delete(filter={"source": {"$eq": source}})
    except Exception as exc:  # serverless: delete-by-filter fails with 404 on empty namespace
        if "404" not in str(exc) and "not found" not in str(exc).lower():
            raise

"""pgvector backend: same interface as app/vectorstore.py (Pinecone).

Functions: get_vectorstore, ensure_index, delete_source, check_dimension.
Uses langchain-postgres PGVector (SQLAlchemy + pgvector extension).
"""
from functools import lru_cache

from langchain_postgres import PGVector
from psycopg.errors import UndefinedTable
from sqlalchemy import create_engine, text
from sqlalchemy.exc import ProgrammingError

from app import config


def _connection_string() -> str:
    return config.PG_CONNECTION_STRING


@lru_cache
def _engine():
    return create_engine(_connection_string())


@lru_cache
def get_vectorstore() -> PGVector:
    return PGVector(
        embeddings=_get_embeddings(),
        connection=_connection_string(),
        embedding_length=config.EMBEDDING_DIM,  # vector(<dim>) column
        collection_name=config.PG_COLLECTION,
        distance_strategy="cosine",
        use_jsonb=True,
    )


def _get_embeddings():
    from app.embeddings import get_embeddings  # late import to avoid cycles

    return get_embeddings()


def ensure_index() -> None:
    """Create the pgvector extension, tables and collection if missing.

    Instantiating PGVector does all of this idempotently.
    """
    get_vectorstore()


def delete_source(source: str) -> None:
    """Delete all rows whose cmetadata 'source' equals the filename (no-op if none)."""
    try:
        with _engine().begin() as conn:
            conn.execute(
                text("DELETE FROM langchain_pg_embedding WHERE cmetadata->>'source' = :src"),
                {"src": source},
            )
    except ProgrammingError as exc:
        if isinstance(exc.orig, UndefinedTable):
            return  # tables not created yet -> nothing to delete
        raise


def check_dimension() -> None:
    """Verify that the configured EMBEDDING_DIM matches the actual embedding size."""
    dim = len(_get_embeddings().embed_query("dimension probe"))
    if dim != config.EMBEDDING_DIM:
        raise RuntimeError(
            f"Embedding model '{config.EMBEDDING_MODEL}' returns {dim} dims but "
            f"EMBEDDING_DIM={config.EMBEDDING_DIM}. Fix EMBEDDING_DIM and use a new "
            f"PG_COLLECTION."
        )

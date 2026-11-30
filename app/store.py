"""Vector-store selector: VECTOR_BACKEND=pgvector (default) or pinecone."""
from app import config

if config.VECTOR_BACKEND == "pinecone":
    from app import vectorstore as backend
else:
    from app import pgvector_store as backend


def get_vectorstore():
    return backend.get_vectorstore()


def ensure_index() -> None:
    backend.ensure_index()


def delete_source(source: str) -> None:
    backend.delete_source(source)


def check_dimension() -> None:
    backend.check_dimension()

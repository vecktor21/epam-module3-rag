"""Embeddings client (LangChain + Ollama)."""
from functools import lru_cache

from langchain_ollama import OllamaEmbeddings

from app import config


@lru_cache
def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_BASE_URL)

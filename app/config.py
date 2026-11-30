"""Central configuration, read from environment / .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# pgvector (default) or pinecone
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "pgvector")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "epam-rag-multilingual")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

PG_CONNECTION_STRING = os.getenv(
    "PG_CONNECTION_STRING", "postgresql+psycopg://rag:ragpass@localhost:5432/rag"
)
PG_COLLECTION = os.getenv("PG_COLLECTION", "epam_rag")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
# MUST match the output size of EMBEDDING_MODEL (bge-m3 = 1024).
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "smallthinker")

LOCAL_STORE_DIR = Path(os.getenv("LOCAL_STORE_DIR", "store"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("TOP_K", "4"))

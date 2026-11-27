"""RAG join: query -> embed -> Pinecone search -> prompt + context -> LLM."""
from app import config
from app.llm import ask
from app.vectorstore import check_dimension, ensure_index, get_vectorstore

PROMPT = """You answer questions using ONLY the context below.

Rules:
- Find the answer in the context and quote the specific figure or fact.
- If the context does not contain the answer, say: "I don't know based on the uploaded documents."
- Keep the final answer short: 1-3 sentences.

Context:
{context}

Question: {question}

Think first, then end your reply with a line in exactly this format:
Final answer: <your 1-3 sentence answer>"""


class IndexNotReady(RuntimeError):
    """Raised when the query path runs before any document was uploaded."""


def answer(question: str, top_k: int | None = None) -> dict:
    try:
        ensure_index()  # same dimension guard as ingestion
        check_dimension()
        docs = get_vectorstore().similarity_search(question, k=top_k or config.TOP_K)
    except Exception as exc:
        if "404" in str(exc) or "not found" in str(exc).lower():
            raise IndexNotReady(
                "Index not created yet - upload documents first."
            ) from exc
        raise
    if not docs:
        return {"answer": "No documents uploaded yet - upload documents first.", "sources": []}
    context = "\n\n".join(
        f"[{d.metadata.get('source')}] {d.page_content}" for d in docs
    )
    reply = ask(PROMPT.format(context=context, question=question))
    sources = [
        {
            "source": d.metadata.get("source"),
            "page": d.metadata.get("page"),
            "chunk": int(d.metadata["chunk"]) if d.metadata.get("chunk") is not None else None,
            "text": d.page_content,
        }
        for d in docs
    ]
    return {"answer": reply, "sources": sources}

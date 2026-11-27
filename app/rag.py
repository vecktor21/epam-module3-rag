"""RAG join: query -> embed -> Pinecone search -> prompt + context -> LLM."""
from app import config
from app.llm import ask
from app.vectorstore import get_vectorstore

PROMPT = """Answer the question using ONLY the context below. If the context does not contain
the answer, say you don't know.

Context:
{context}

Question: {question}

Answer:"""


def answer(question: str, top_k: int | None = None) -> dict:
    docs = get_vectorstore().similarity_search(question, k=top_k or config.TOP_K)
    context = "\n\n".join(
        f"[{d.metadata.get('source')}] {d.page_content}" for d in docs
    )
    reply = ask(PROMPT.format(context=context, question=question))
    sources = [
        {
            "source": d.metadata.get("source"),
            "page": d.metadata.get("page"),
            "chunk": d.metadata.get("chunk"),
            "text": d.page_content,
        }
        for d in docs
    ]
    return {"answer": reply, "sources": sources}

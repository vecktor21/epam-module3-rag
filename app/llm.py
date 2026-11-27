"""LLM client for Ollama `smallthinker` (simple request-response)."""
import re
from functools import lru_cache

from langchain_ollama import ChatOllama

from app import config

# Any XML-like thinking tags: <think>, <thinking>, <reasoning>...
_THINK_TAGS = re.compile(r"<\s*(think|thinking|reasoning|thought)\b.*?<\s*/\s*\1\s*>", re.DOTALL | re.IGNORECASE)
# A "Final answer:" marker — keep only the LAST such section.
_FINAL = re.compile(r"(?:\*\*)?final answer(?:\*\*)?\s*[:\-]?\s*", re.IGNORECASE)


def extract_answer(text: str) -> str:
    """Strip reasoning; return the final answer only."""
    text = _THINK_TAGS.sub("", text)
    if _FINAL.search(text):
        text = _FINAL.split(text)[-1]  # everything after the last "Final answer:"
    else:
        # Untagged reasoning: keep the last paragraph/sentence-looking chunk.
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if len(paragraphs) > 1:
            text = paragraphs[-1]
    return text.strip().strip('"')


@lru_cache
def get_llm() -> ChatOllama:
    return ChatOllama(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0.2)


def ask(prompt: str) -> str:
    text = get_llm().invoke(prompt).content
    return extract_answer(text)

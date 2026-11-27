"""LLM client for Ollama `smallthinker` (simple request-response)."""
import re
from functools import lru_cache

from langchain_ollama import ChatOllama

from app import config


@lru_cache
def get_llm() -> ChatOllama:
    return ChatOllama(model=config.OLLAMA_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0.2)


def ask(prompt: str) -> str:
    text = get_llm().invoke(prompt).content
    # smallthinker is a reasoning model and may emit <think>...</think>; strip it.
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

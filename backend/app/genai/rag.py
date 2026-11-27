"""
RAG pipeline (steps 5-7): retrieve -> build grounded prompt -> generate -> validate.

If the LLM is not available (no API key / quota / offline) the pipeline degrades to an
EXTRACTIVE answer made of the best retrieved passages, so the app still works in demos.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from app.db.seed import AI_ENGINEER_TOPICS, DATA_SCIENTIST_TOPICS
from app.genai import prompts
from app.genai.guardrails import strip_invalid_citations
from app.genai.llm import LLMUnavailable, llm_client
from app.genai.retriever import RetrievedChunk, retriever
from app.genai.schemas import SourceRef

TOPIC_TITLES: Dict[str, str] = {t["id"]: t["title"] for t in DATA_SCIENTIST_TOPICS + AI_ENGINEER_TOPICS}


def topic_title(topic_id: Optional[str]) -> str:
    return TOPIC_TITLES.get(topic_id or "", "general data science and AI")


def format_context(results: List[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{i}] ({r.chunk.title}) {r.chunk.text}" for i, r in enumerate(results, start=1))


def to_sources(results: List[RetrievedChunk]) -> List[SourceRef]:
    return [
        SourceRef(index=i, topic_id=r.chunk.topic_id, title=r.chunk.title, snippet=r.chunk.text[:160] + "...")
        for i, r in enumerate(results, start=1)
    ]


def extractive_answer(results: List[RetrievedChunk], max_passages: int = 2) -> str:
    """Offline fallback: return the most relevant passages verbatim with citations."""
    if not results:
        return "I couldn't find that in the course material. Try asking about a topic from your roadmap."
    lines = ["Here is what the course material says (offline mode, no LLM connected):"]
    for i, r in enumerate(results[:max_passages], start=1):
        first = re.split(r"(?<=[.!?])\s+", r.chunk.text)
        lines.append(f"- {' '.join(first[:3])} [{i}]")
    return "\n".join(lines)


def answer_question(
    question: str,
    topic_id: Optional[str],
    level: str,
    score: Optional[int],
    history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[str, str, List[SourceRef]]:
    """Returns (answer, mode, sources)."""
    results = retriever.search(question, topic_id=topic_id)
    sources = to_sources(results)
    if not results:
        return "I couldn't find that in the course material. Try asking about a topic from your roadmap.", "offline", []

    if llm_client.available:
        try:
            answer = llm_client.generate(
                prompts.TUTOR_USER.format(
                    context=format_context(results),
                    level=level,
                    topic=topic_title(topic_id),
                    score=score if score is not None else "unknown",
                    question=question,
                ),
                system=prompts.TUTOR_SYSTEM.format(level=level),
                history=history,
            )
            return strip_invalid_citations(answer, len(results)), "llm", sources
        except LLMUnavailable:
            pass
    return extractive_answer(results), "offline", sources

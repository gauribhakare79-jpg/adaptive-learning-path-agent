"""
Retriever (steps 2-5 of RAG): index chunks, then find the most relevant ones for a query.

Two retrieval signals are combined (HYBRID SEARCH):
  * Dense vectors  - Gemini embeddings + cosine similarity (semantic meaning). Used when an API key exists.
  * Sparse vectors - TF-IDF + cosine similarity (exact keywords). Always available, needs no download.
Scores are normalised and blended, then optionally boosted for chunks belonging to the current topic
(metadata filtering).
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

from app.core.config import settings
from app.genai.knowledge_base import Chunk, load_chunks
from app.genai.llm import LLMUnavailable, llm_client

logger = logging.getLogger("genai.retriever")

_STOP = set(
    "a an the and or of to in on for with is are was were be been it its this that these those as at by from "
    "how what why when which who do does did can could should would i you we they my your our me about into".split()
)


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in _STOP and len(t) > 1]


def cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class HybridRetriever:
    def __init__(self) -> None:
        self.chunks: List[Chunk] = []
        self._tf: List[Counter] = []
        self._idf: Dict[str, float] = {}
        self._vectors: Optional[List[List[float]]] = None
        self._built = False
        self.dense_enabled = False

    # ---- indexing ----
    def build(self, force: bool = False) -> None:
        if self._built and not force:
            return
        self.chunks = load_chunks()
        self._tf = [Counter(tokenize(c.title + " " + c.text)) for c in self.chunks]
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {t: math.log((1 + n) / (1 + d)) + 1.0 for t, d in df.items()}

        self._vectors = None
        self.dense_enabled = False
        if llm_client.available:
            try:
                self._vectors = llm_client.embed([c.title + ". " + c.text for c in self.chunks])
                self.dense_enabled = True
            except LLMUnavailable as exc:
                logger.warning("Dense embeddings unavailable, using TF-IDF only: %s", exc)
        self._built = True
        logger.info("RAG index built: %s chunks, dense=%s", len(self.chunks), self.dense_enabled)

    # ---- sparse scoring ----
    def _tfidf_vec(self, tf: Counter) -> Dict[str, float]:
        return {t: c * self._idf.get(t, 0.0) for t, c in tf.items()}

    @staticmethod
    def _sparse_cos(a: Dict[str, float], b: Dict[str, float]) -> float:
        dot = sum(v * b.get(k, 0.0) for k, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    # ---- search ----
    def search(self, query: str, top_k: Optional[int] = None, topic_id: Optional[str] = None) -> List[RetrievedChunk]:
        self.build()
        top_k = top_k or settings.RAG_TOP_K
        q_vec = self._tfidf_vec(Counter(tokenize(query)))
        sparse = [self._sparse_cos(q_vec, self._tfidf_vec(tf)) for tf in self._tf]

        dense = [0.0] * len(self.chunks)
        if self.dense_enabled and self._vectors:
            try:
                q_emb = llm_client.embed([query], task_type="RETRIEVAL_QUERY")[0]
                dense = [cosine(q_emb, v) for v in self._vectors]
            except LLMUnavailable:
                pass

        def norm(xs: List[float]) -> List[float]:
            m = max(xs) if xs else 0.0
            return [x / m for x in xs] if m > 0 else xs

        sparse_n, dense_n = norm(sparse), norm(dense)
        has_dense = any(dense)
        scored: List[RetrievedChunk] = []
        for i, chunk in enumerate(self.chunks):
            score = (0.6 * dense_n[i] + 0.4 * sparse_n[i]) if has_dense else sparse_n[i]
            if topic_id and chunk.topic_id == topic_id:
                score += 0.15  # metadata boost: prefer material from the topic the learner is studying
            scored.append(RetrievedChunk(chunk, score))
        scored.sort(key=lambda r: r.score, reverse=True)
        return [r for r in scored[:top_k] if r.score > 0.05]


retriever = HybridRetriever()

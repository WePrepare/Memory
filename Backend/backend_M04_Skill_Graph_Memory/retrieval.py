"""Hybrid retrieval over the semantic tier (§6.6, FR-4.10).

    score = 0.45·cos(q, e) + 0.20·exp(-Δdays/21) + 0.20·importance + 0.15·concept_overlap

Why four terms and not a vector search: "find things similar to this question"
surfaces a related but three-month-stale, low-importance fact over yesterday's
break point (Trap 6). Recency, importance and concept overlap are what stop it,
and each term is an ablation in the memory paper, so the weights live in
`Weights` rather than being inlined.

Search is candidate-scoped to one student's live facts, a few hundred rows at
most, so brute-force cosine in Python is sub-millisecond and identical on
SQLite and Postgres. No index, no vector store.

**The embedder is a choice, and the default is an honest one.** `HashingEmbedder`
needs no key, no download and no network, so the module runs with zero setup
(and CI never needs a secret). It is LEXICAL: it matches shared words and word
pairs, not meaning, so "hash collision" will not find "two keys, one bucket".
That is stated in its name and recorded on every vector (`embedding_model`,
`embedding_version`, FR-4.11), which is what makes swapping in a semantic model
a re-embed job and not a rebuild. Nothing here calls a model on the read path
(§11): a fact whose vector was made by a different embedder is embedded in
memory for the query and never silently mixed with the new space.
"""

from __future__ import annotations

import math
import os
import re
import struct
import uuid
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from ai_core.timeutil import utcnow
from sqlmodel import Session, select

from .models import MemoryFact

#: Candidate cap. §6.6 says "a few hundred rows"; the newest are kept, because
#: a fact older than the cap is also the one the recency term would bury.
MAX_CANDIDATES = 500

#: Recency half-shape: exp(-Δdays / 21).
RECENCY_DAYS = 21.0


@dataclass(frozen=True)
class Weights:
    """§6.6's four terms. Swept on the dev split, scored once on the test split."""

    similarity: float = 0.45
    recency: float = 0.20
    importance: float = 0.20
    concepts: float = 0.15

    def total(self) -> float:
        return self.similarity + self.recency + self.importance + self.concepts


DEFAULT_WEIGHTS = Weights()


class Embedder(Protocol):
    name: str
    version: str

    def embed(self, text: str) -> list[float]: ...


_WORD = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Signed feature hashing of words and word pairs, L2-normalised.

    Deterministic across processes (crc32, not `hash()`, which Python salts per
    run) so a stored vector means the same thing tomorrow.
    """

    name = "hashing-bow"
    version = "1"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        words = _WORD.findall(text.lower())
        features = words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        vec = [0.0] * self.dim
        for feature in features:
            h = zlib.crc32(feature.encode("utf-8"))
            vec[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        return _unit(vec)


def _unit(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


def get_embedder() -> Embedder:
    """`M04_EMBEDDER` names the embedder; only `hashing` ships.

    An unknown name is an error rather than a quiet fallback: a deployment that
    believes it has a semantic embedder and has the lexical one is the exact
    failure FR-4.11's version stamp exists to expose.
    """
    choice = os.environ.get("M04_EMBEDDER", "hashing").strip().lower()
    if choice in ("", "hashing"):
        return HashingEmbedder()
    raise ValueError(f"unknown M04_EMBEDDER {choice!r}; available: hashing")


def pack(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack(blob: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine, clamped to [0, 1]: an anti-correlated fact is unrelated, not
    negative evidence, and a negative term would let it cancel importance."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def recency(created_at: datetime, now: datetime) -> float:
    days = max(0.0, (now - created_at).total_seconds() / 86400.0)
    return math.exp(-days / RECENCY_DAYS)


def concept_overlap(query: Sequence[str], fact: Sequence[str]) -> float:
    """Share of the query's concepts the fact is about. No query concepts, no term."""
    wanted = set(query)
    return len(wanted & set(fact)) / len(wanted) if wanted else 0.0


def fact_text(fact: MemoryFact) -> str:
    """What gets embedded: the sentence the student reads plus the quote."""
    return " ".join(p for p in (fact.display_sentence, fact.quote or "") if p)


def embed_fact(fact: MemoryFact, embedder: Embedder) -> None:
    """Stamp a fact with a vector and the embedder that made it (FR-4.11)."""
    fact.embedding = pack(embedder.embed(fact_text(fact)))
    fact.embedding_model = embedder.name
    fact.embedding_version = embedder.version


@dataclass(frozen=True)
class Recalled:
    fact: MemoryFact
    score: float
    parts: dict[str, float]


def _visible(fact: MemoryFact, now: datetime) -> bool:
    """A deleted fact stays deleted (§15.9), on the read path as on the write."""
    return fact.suppressed_until is None or fact.suppressed_until <= now


def _vector(fact: MemoryFact, embedder: Embedder) -> list[float]:
    """The fact's vector in the CURRENT embedder's space, never persisted here."""
    if (
        fact.embedding
        and fact.embedding_model == embedder.name
        and fact.embedding_version == embedder.version
    ):
        return unpack(fact.embedding)
    return embedder.embed(fact_text(fact))


def recall(
    session: Session,
    candidate_id: uuid.UUID,
    query: str,
    *,
    concept_ids: Sequence[str] = (),
    k: int = 5,
    embedder: Embedder | None = None,
    weights: Weights = DEFAULT_WEIGHTS,
    now: datetime | None = None,
) -> list[Recalled]:
    """Top-`k` live facts for one student, best first.

    Superseded and suppressed facts are never candidates. Ties break on newer
    then id, so the same store answers the same query the same way.
    """
    if k <= 0:
        return []
    embedder = embedder or get_embedder()
    now = now or utcnow()
    rows = session.exec(
        select(MemoryFact)
        .where(
            MemoryFact.candidate_id == candidate_id,
            MemoryFact.superseded_by == None,  # noqa: E711
        )
        .order_by(MemoryFact.created_at.desc())
        .limit(MAX_CANDIDATES)
    ).all()
    q_vec = embedder.embed(query)

    scored: list[Recalled] = []
    for fact in rows:
        if not _visible(fact, now):
            continue
        parts = {
            "similarity": cosine(q_vec, _vector(fact, embedder)),
            "recency": recency(fact.created_at, now),
            "importance": max(0.0, min(1.0, fact.importance)),
            "concepts": concept_overlap(concept_ids, fact.concept_ids),
        }
        score = (
            weights.similarity * parts["similarity"]
            + weights.recency * parts["recency"]
            + weights.importance * parts["importance"]
            + weights.concepts * parts["concepts"]
        )
        scored.append(Recalled(fact=fact, score=score, parts=parts))

    scored.sort(key=lambda r: (-r.score, -r.fact.created_at.timestamp(), str(r.fact.id)))
    return scored[:k]


def backfill(session: Session, embedder: Embedder | None = None, *, limit: int = 1000) -> int:
    """Embed live facts that have no vector, or one from another embedder.

    A job, not a read-path step: this is the re-embed FR-4.11 promises is a job.
    Returns how many facts it wrote.
    """
    embedder = embedder or get_embedder()
    rows = session.exec(
        select(MemoryFact).where(MemoryFact.superseded_by == None).limit(limit)  # noqa: E711
    ).all()
    n = 0
    for fact in rows:
        if (
            fact.embedding
            and fact.embedding_model == embedder.name
            and fact.embedding_version == embedder.version
        ):
            continue
        embed_fact(fact, embedder)
        session.add(fact)
        n += 1
    session.commit()
    return n

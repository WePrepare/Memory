"""Hybrid retrieval (§6.6, FR-4.10): four terms, one deterministic ranking.

Offline and in-memory like the rest of the suite. The embedder is the shipped
lexical one, so every expectation here is about words, not meaning.
"""

from __future__ import annotations

import uuid
from datetime import timedelta

import pytest
from sqlmodel import Session

from backend_M04_Skill_Graph_Memory import retrieval
from backend_M04_Skill_Graph_Memory.models import MemoryFact

from .conftest import NOW

EMB = retrieval.HashingEmbedder()


def _fact(session: Session, candidate_id, sentence, *, days=0, importance=0.2, concepts=(), **kw):
    fact = MemoryFact(
        candidate_id=candidate_id,
        tier="semantic",
        kind="failure_signature",
        display_sentence=sentence,
        importance=importance,
        concept_ids=list(concepts),
        created_at=NOW - timedelta(days=days),
        **kw,
    )
    retrieval.embed_fact(fact, EMB)
    session.add(fact)
    session.commit()
    return fact


def test_embedder_is_deterministic_and_unit_length():
    a, b = EMB.embed("hash map collisions"), EMB.embed("hash map collisions")
    assert a == b
    assert sum(x * x for x in a) == pytest.approx(1.0)
    assert EMB.embed("") == [0.0] * EMB.dim


def test_pack_round_trips_float32():
    vec = EMB.embed("round trip")
    assert retrieval.unpack(retrieval.pack(vec)) == pytest.approx(vec, abs=1e-6)


def test_cosine_clamps_and_guards():
    assert retrieval.cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert retrieval.cosine([1, 0], [-1, 0]) == 0.0
    assert retrieval.cosine([0, 0], [1, 0]) == 0.0
    assert retrieval.cosine([1], [1, 0]) == 0.0


def test_default_weights_are_the_spec_and_sum_to_one():
    w = retrieval.DEFAULT_WEIGHTS
    assert (w.similarity, w.recency, w.importance, w.concepts) == (0.45, 0.20, 0.20, 0.15)
    assert w.total() == pytest.approx(1.0)


def test_score_is_the_documented_formula(session, candidate_id):
    _fact(
        session,
        candidate_id,
        "collisions make lookups linear",
        days=21,
        importance=0.9,
        concepts=["concept:hashing", "concept:big-o"],
    )
    [hit] = retrieval.recall(
        session,
        candidate_id,
        "collisions make lookups linear",
        concept_ids=["concept:hashing"],
        now=NOW,
    )
    p = hit.parts
    assert p["similarity"] == pytest.approx(1.0, abs=1e-6)
    assert p["recency"] == pytest.approx(0.36787944, abs=1e-6)  # exp(-21/21)
    assert p["importance"] == 0.9 and p["concepts"] == 1.0
    assert hit.score == pytest.approx(
        0.45 * 1 + 0.20 * 0.36787944 + 0.20 * 0.9 + 0.15 * 1.0, abs=1e-5
    )


def test_trap_6_stale_similar_fact_loses_to_fresh_important_one(session, candidate_id):
    """Vector-only would return the stale near-match first; the hybrid must not."""
    stale = _fact(
        session,
        candidate_id,
        "you were unsure how hash maps handle collisions",
        days=120,
        importance=0.2,
    )
    fresh = _fact(
        session,
        candidate_id,
        "you broke on hash map resizing yesterday",
        days=1,
        importance=0.9,
        concepts=["concept:hashing"],
    )
    q = "how hash maps handle collisions"
    vector_only = retrieval.Weights(1, 0, 0, 0)
    assert (
        retrieval.recall(session, candidate_id, q, weights=vector_only, now=NOW)[0].fact.id
        == stale.id
    )
    top = retrieval.recall(session, candidate_id, q, concept_ids=["concept:hashing"], now=NOW)
    assert top[0].fact.id == fresh.id


def test_suppressed_and_superseded_facts_never_return(session, candidate_id):
    live = _fact(session, candidate_id, "binary search off by one")
    hidden = _fact(
        session,
        candidate_id,
        "binary search off by one again",
        suppressed_until=NOW + timedelta(days=30),
    )
    old = _fact(session, candidate_id, "binary search off by one old", superseded_by=live.id)
    ids = {h.fact.id for h in retrieval.recall(session, candidate_id, "binary search", now=NOW)}
    assert ids == {live.id} and hidden.id not in ids and old.id not in ids


def test_expired_suppression_comes_back(session, candidate_id):
    f = _fact(
        session, candidate_id, "recursion base case", suppressed_until=NOW - timedelta(days=1)
    )
    assert [h.fact.id for h in retrieval.recall(session, candidate_id, "recursion", now=NOW)] == [
        f.id
    ]


def test_one_students_facts_are_never_anothers(session, candidate_id):
    _fact(session, candidate_id, "mine alone")
    assert retrieval.recall(session, uuid.uuid4(), "mine alone", now=NOW) == []


def test_ranking_is_deterministic_and_k_bounds(session, candidate_id):
    for i in range(6):
        _fact(session, candidate_id, f"same words {i % 1}", importance=0.5)
    a = [h.fact.id for h in retrieval.recall(session, candidate_id, "same words", k=4, now=NOW)]
    b = [h.fact.id for h in retrieval.recall(session, candidate_id, "same words", k=4, now=NOW)]
    assert a == b and len(a) == 4
    assert retrieval.recall(session, candidate_id, "same words", k=0, now=NOW) == []


def test_vector_from_another_embedder_is_not_mixed_in(session, candidate_id):
    f = _fact(session, candidate_id, "graph traversal order")
    f.embedding_model, f.embedding = "other-model", retrieval.pack([1.0] * 8)
    session.add(f)
    session.commit()
    [hit] = retrieval.recall(session, candidate_id, "graph traversal order", now=NOW)
    assert hit.parts["similarity"] == pytest.approx(1.0, abs=1e-6)  # re-embedded in memory
    assert f.embedding_model == "other-model"  # the read path wrote nothing


def test_backfill_embeds_missing_and_foreign_and_is_idempotent(session, candidate_id):
    bare = MemoryFact(
        candidate_id=candidate_id,
        tier="semantic",
        kind="preference",
        display_sentence="prefers written questions",
        created_at=NOW,
    )
    session.add(bare)
    session.commit()
    assert retrieval.backfill(session, EMB) == 1
    session.refresh(bare)
    assert (bare.embedding_model, bare.embedding_version) == ("hashing-bow", "1")
    assert retrieval.backfill(session, EMB) == 0


def test_unknown_embedder_is_an_error_not_a_fallback(monkeypatch):
    monkeypatch.setenv("M04_EMBEDDER", "magic")
    with pytest.raises(ValueError, match="magic"):
        retrieval.get_embedder()


def test_recall_route(client, session, candidate_id):
    _fact(session, candidate_id, "collisions make lookups linear", importance=0.9)
    r = client.post(
        f"/v1/candidates/{candidate_id}/recall", json={"query": "collisions lookups", "k": 3}
    )
    assert r.status_code == 200
    [hit] = r.json()
    assert hit["display_sentence"].startswith("collisions") and set(hit["parts"]) == {
        "similarity",
        "recency",
        "importance",
        "concepts",
    }
    assert (
        client.post(f"/v1/candidates/{candidate_id}/recall", json={"query": ""}).status_code == 422
    )

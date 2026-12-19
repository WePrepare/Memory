"""The distiller — the one writer of `MemoryFact` (§6.6, §6.6b), 2026-12-02.

What a session showed about a student, kept beyond the session: a break point
in a concept, a failure signature that recurs, a story they told, a preference
they stated. The facts reach the next interview through the profile summary
(`service.profile_summary`, top five by importance), so a failure signature
found tonight is something tomorrow's interviewer knows.

This is the ONLY model call in M04, and it writes prose about a student that
is shown straight back to them. So nothing it says is stored on trust. Four
screens, all deterministic, stand between the model and a stored fact:

1. **Constrained schema** — `evidence_turn_ids` is an enum of exactly this
   session's turns and `concept_ids` of exactly its concepts, so a made-up id,
   or another student's turn, cannot even be expressed. `kind` is closed.
   Re-checked here, because a provider may fall back to plain JSON.
2. **Quote screen** — every fact quotes one of the turns it cites, verbatim
   (whitespace aside), and the quote becomes a real evidence span checked by
   the platform's own resolver (`ai_core.evidence.resolve`), the same one
   every observation's evidence answers to.
3. **Ungrounded-term screen** — a digit or a mid-sentence proper noun in the
   sentence that the cited turns, the concept names and the student's own name
   do not support drops the fact whole (M15's `talking_points` rule).
4. **Rendering** — the sentence is written now and stored; nothing is composed
   when it is read (§11: no model on a read path).

Rejections are recorded with their reason (`DistillationRun.rejected`), and a
run where every fact was refused is its own status, because a quietly empty
night is a gap nobody notices (EC-4.23). A student's deletion holds: a fact
they deleted is not re-derived for 30 days, and never after the second time
(§15.9, EC-4.20). Nothing is written without active practice consent (FR-4.20).

Cost control is the spec's (§11): a session is distilled once, after it has
gone quiet, and each student has a monthly cap — so a student who did nothing
costs nothing.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from ai_core.evidence import (
    EvidenceRef,
    EvidenceSpan,
    EvidenceState,
    normalise_quote,
    resolve,
)
from ai_core.timeutil import utcnow
from sqlmodel import Session, func, select

from .models import (
    Artifact,
    DistillationRun,
    FactKind,
    MemoryFact,
    MemoryTier,
    Observation,
    Purpose,
    StudentProfile,
)
from .ontology import Ontology, load
from .retrieval import embed_fact, get_embedder
from .store import DbArtifactStore

log = logging.getLogger(__name__)

#: Bumped whenever the prompt or the screens change what can be written.
PROMPT_VERSION = "distill-1.0-2026-12-02"
#: §6.6's five kinds, less the communication fingerprint: that one is made of
#: delivery measures (pace, fillers) M04 does not hold, and asking a model to
#: infer them from a transcript is asking it to invent numbers.
KINDS: tuple[FactKind, ...] = (
    FactKind.break_point,
    FactKind.failure_signature,
    FactKind.story,
    FactKind.preference,
)
#: §6.6's write-time importance, by kind.
IMPORTANCE: dict[str, float] = {
    FactKind.break_point: 0.9,
    FactKind.failure_signature: 0.85,
    FactKind.story: 0.7,
    FactKind.preference: 0.4,
}
MAX_FACTS = 5
MAX_SENTENCE = 240
#: A session is over when nothing has landed for this long.
QUIET_FOR = timedelta(minutes=30)
#: §11: a cap per student per month, so a busy student cannot run up the bill.
MONTHLY_CAP = 40
#: §15.9: a deleted fact is not re-derived for this long; twice is forever.
SUPPRESS_FOR = timedelta(days=30)
#: A run in one of these states is finished: the job does not repeat it.
FINISHED = frozenset({"written", "nothing_to_say", "all_rejected", "no_evidence"})

#: A model call: (system, user, schema) → the parsed JSON object, or None.
Caller = Callable[[str, str, dict], dict | None]


# ── the window: one session, as M04 holds it ─────────────────────────────


@dataclass
class Window:
    candidate_id: uuid.UUID
    session_id: uuid.UUID
    #: turn id → (artifact, its text). Only this student's, only this session's.
    turns: dict[str, Artifact] = field(default_factory=dict)
    #: concept id → name, for the concepts this session observed directly.
    concepts: dict[str, str] = field(default_factory=dict)
    #: One line per scored observation, for the model's context.
    scores: list[str] = field(default_factory=list)
    student_name: str = ""


def window_for(
    session: Session, candidate_id: uuid.UUID, session_id: uuid.UUID, graph: Ontology
) -> Window:
    window = Window(candidate_id=candidate_id, session_id=session_id)
    for art in session.exec(
        select(Artifact).where(
            Artifact.candidate_id == candidate_id,
            Artifact.session_id == session_id,
            Artifact.tombstoned_at == None,  # noqa: E711
            Artifact.artifact_type == "transcript",
        )
    ):
        if art.turn_id is not None and art.content.strip():
            window.turns[str(art.turn_id)] = art
    for obs in session.exec(
        select(Observation)
        .where(
            Observation.candidate_id == candidate_id,
            Observation.session_id == session_id,
            Observation.retracted_at == None,  # noqa: E711
            Observation.counts_toward_n_direct == True,  # noqa: E712
        )
        .order_by(Observation.observed_at)
    ):
        if obs.concept_id not in graph:
            continue
        name = graph.get(obs.concept_id).name
        window.concepts[obs.concept_id] = name
        if obs.raw_category is not None and obs.n_categories:
            window.scores.append(
                f"{name}: {obs.raw_category} of {obs.n_categories - 1}"
                + (f" on '{obs.source_dimension_key}'" if obs.source_dimension_key else "")
                + (f" (turn {obs.turn_id})" if obs.turn_id else "")
            )
    profile = session.get(StudentProfile, candidate_id)
    window.student_name = (profile.display_name if profile else "") or ""
    return window


# ── screen 1: the schema ─────────────────────────────────────────────────


def schema_for(window: Window) -> dict:
    """A per-call schema whose ids can only be this session's."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["facts"],
        "properties": {
            "facts": {
                "type": "array",
                "maxItems": MAX_FACTS,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "kind",
                        "concept_ids",
                        "evidence_turn_ids",
                        "quote",
                        "display_sentence",
                    ],
                    "properties": {
                        "kind": {"type": "string", "enum": [str(k) for k in KINDS]},
                        "concept_ids": {
                            "type": "array",
                            "maxItems": 3,
                            "items": {"type": "string", "enum": sorted(window.concepts)},
                        },
                        "evidence_turn_ids": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 3,
                            "items": {"type": "string", "enum": sorted(window.turns)},
                        },
                        "quote": {"type": "string"},
                        "display_sentence": {"type": "string"},
                    },
                },
            }
        },
    }


SYSTEM = """You keep a coach's notes about one student's interview practice.

From ONE practice session, write at most five facts worth remembering for the
student's next interview. Each fact is one of:
- break_point: where the student's understanding of a concept stopped holding.
- failure_signature: a specific mistake they made, in a form that could recur.
- story: a real experience they told (situation, what they did, how it ended).
- preference: something they asked for about how they are interviewed.

Rules, all of them checked after you answer:
- `quote` is copied exactly from one of the turns you cite: the student's words.
- `display_sentence` speaks to the student ("You ...") in one plain sentence. No
  numbers, no names, no products or places that the quoted turns do not contain.
- Only facts the turns show. If the session shows nothing worth keeping, return
  an empty list. An empty list is a good answer; an invented fact is not.
- Never judge accent, grammar or language: only what was said."""


def user_prompt(window: Window) -> str:
    turns = "\n".join(f"[{tid}] {art.content.strip()}" for tid, art in window.turns.items())
    concepts = "\n".join(f"{cid}: {name}" for cid, name in window.concepts.items())
    scores = "\n".join(window.scores) or "(none)"
    return (
        f"The student's answers in this session, by turn id:\n{turns}\n\n"
        f"Concepts this session measured:\n{concepts}\n\n"
        f"How the answers were scored (0 is lowest):\n{scores}"
    )


# ── screens 2–3 ──────────────────────────────────────────────────────────

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9'+#./_-]*|\d[\d.,/%-]*")
#: Words that may be capitalised mid-sentence without naming anything.
_ALLOWED = frozenset({"i", "i'm", "i've", "i'd", "i'll", "you", "your", "ok", "okay"})


def ungrounded_terms(text: str, haystack: str) -> list[str]:
    """Digits and mid-sentence proper nouns `haystack` does not support
    (M15 `talking_points.ungrounded_terms`, ported for M04's prose)."""
    hay = haystack.lower()
    offenders: list[str] = []
    for match in _TOKEN.finditer(text):
        token = match.group(0).rstrip(".,'")
        if not token:
            continue
        preceding = text[: match.start()].rstrip()
        sentence_start = (not preceding) or preceding[-1] in ".!?:;\n"
        if any(ch.isdigit() for ch in token):
            if token.lower() not in hay:
                offenders.append(token)
            continue
        if token[0].isupper() and not sentence_start:
            if token.lower() in _ALLOWED:
                continue
            if token.lower() not in hay:
                offenders.append(token)
    return offenders


def _span_in(text: str, quote: str) -> tuple[int, int] | None:
    """Where `quote` sits in `text`, whitespace aside — the only normalisation
    `normalise_quote` allows."""
    words = normalise_quote(quote).split(" ")
    if not words or words == [""]:
        return None
    found = re.search(r"\s+".join(re.escape(w) for w in words), text)
    return (found.start(), found.end()) if found else None


@dataclass
class Screened:
    fact: MemoryFact | None = None
    rejection: dict | None = None


def screen(
    raw: dict,
    window: Window,
    session: Session,
    *,
    model: str,
    now: datetime,
) -> Screened:
    """Every screen, in order. A fact that fails one is dropped whole."""
    kind = str(raw.get("kind") or "")
    reject = lambda reason, **more: Screened(rejection={"kind": kind, "screen": reason, **more})  # noqa: E731

    # 1 — the schema, re-checked: a provider may have fallen back to plain JSON.
    if kind not in {str(k) for k in KINDS}:
        return reject("schema", detail="unknown kind")
    concept_ids = [str(c) for c in raw.get("concept_ids") or []]
    turn_ids = [str(t) for t in raw.get("evidence_turn_ids") or []]
    stray = [c for c in concept_ids if c not in window.concepts] + [
        t for t in turn_ids if t not in window.turns
    ]
    if stray or not turn_ids:
        return reject("schema", ids=stray or ["(no turn cited)"])

    # 2 — the quote: verbatim from a cited turn, as a span the resolver accepts.
    quote = normalise_quote(str(raw.get("quote") or ""))
    ref: EvidenceRef | None = None
    for turn_id in turn_ids:
        art = window.turns[turn_id]
        at = _span_in(art.content, quote) if quote else None
        if at is None:
            continue
        candidate = EvidenceRef(
            kind="span",
            session_id=window.session_id,
            turn_id=uuid.UUID(turn_id),
            artifact_id=art.id,
            checksum=art.checksum,
            span=EvidenceSpan(
                artifact_type="transcript",
                artifact_id=art.id,
                start=at[0],
                end=at[1],
                quote=art.content[at[0] : at[1]],
            ),
        )
        if resolve(candidate, DbArtifactStore(session)).state is EvidenceState.resolved:
            ref = candidate
            break
    if ref is None:
        return reject("quote", detail="not verbatim in any cited turn")

    # 3 — ungrounded terms in the sentence the student will read.
    sentence = " ".join(str(raw.get("display_sentence") or "").split())
    if not sentence:
        return reject("rendering", detail="no sentence")
    if len(sentence) > MAX_SENTENCE:
        return reject("rendering", detail="sentence too long")
    haystack = " ".join(
        [
            *(window.turns[t].content for t in turn_ids),
            *window.concepts.values(),
            window.student_name,
        ]
    )
    offenders = ungrounded_terms(sentence, haystack)
    if offenders:
        return reject("ungrounded", terms=offenders)

    # The student's deletion holds (§15.9): not again for 30 days, never after twice.
    for old in _same(session, window.candidate_id, kind, concept_ids):
        if old.delete_count >= 2 or (old.suppressed_until and old.suppressed_until > now):
            return reject("suppressed", detail="the student deleted this")

    # 4 — rendered now, stored; read later without a model.
    fact = MemoryFact(
        candidate_id=window.candidate_id,
        tier=MemoryTier.semantic,
        kind=kind,
        content={"session_id": str(window.session_id), "evidence_turn_ids": turn_ids},
        display_sentence=sentence,
        quote=ref.span.quote if ref.span else quote,
        # FR-4.11: versioned with its model, prompt AND embedder; stamped just
        # below by `embed_fact`, which records which embedder made the vector.
        importance=IMPORTANCE.get(kind, 0.2),
        concept_ids=sorted(set(concept_ids)),
        source_evidence=[ref.model_dump(mode="json")],
        produced_by_model=model,
        produced_by_prompt=PROMPT_VERSION,
        purpose=Purpose.practice,
        created_at=now,
    )
    embed_fact(fact, get_embedder())
    return Screened(fact=fact)


def _same(
    session: Session, candidate_id: uuid.UUID, kind: str, concept_ids: Sequence[str]
) -> list[MemoryFact]:
    """Facts of this kind about exactly these concepts — what a new one
    supersedes, and what a deletion protects."""
    wanted = sorted(set(concept_ids))
    rows = session.exec(
        select(MemoryFact).where(MemoryFact.candidate_id == candidate_id, MemoryFact.kind == kind)
    ).all()
    return [r for r in rows if sorted(set(r.concept_ids or [])) == wanted]


# ── one run ──────────────────────────────────────────────────────────────


def _active_consent(session: Session, candidate_id: uuid.UUID) -> bool:
    from .service import active_consent

    return active_consent(session, candidate_id, Purpose.practice) is not None


def runs_this_month(session: Session, candidate_id: uuid.UUID, now: datetime) -> int:
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return session.exec(
        select(func.count())
        .select_from(DistillationRun)
        .where(
            DistillationRun.candidate_id == candidate_id,
            DistillationRun.started_at >= start,
            DistillationRun.status.in_(list(FINISHED)),  # type: ignore[attr-defined]
        )
    ).one()


def distil_session(
    session: Session,
    candidate_id: uuid.UUID,
    session_id: uuid.UUID,
    *,
    call: Caller | None,
    model: str,
    graph: Ontology | None = None,
    now: datetime | None = None,
) -> DistillationRun:
    """Distil one session. Always records a run, whatever happened."""
    now = now or utcnow()
    graph = graph or load()
    run = DistillationRun(
        candidate_id=candidate_id,
        session_id=session_id,
        started_at=now,
        model=model,
        prompt_version=PROMPT_VERSION,
    )
    session.add(run)

    def done(status: str, note: str = "") -> DistillationRun:
        run.status, run.note = status, note
        session.add(run)
        session.commit()
        session.refresh(run)
        return run

    if not _active_consent(session, candidate_id):
        return done("no_consent", "FR-4.20: no active practice consent, so nothing is written")
    if runs_this_month(session, candidate_id, now) >= MONTHLY_CAP:
        return done("capped", f"{MONTHLY_CAP} runs this month already")
    window = window_for(session, candidate_id, session_id, graph)
    if not window.turns or not window.concepts:
        return done("no_evidence", "no transcript or no measured concept to cite")
    if call is None:
        return done("no_model", "no model route: yesterday's facts stand")

    try:
        answer = call(SYSTEM, user_prompt(window), schema_for(window))
    except Exception as exc:  # noqa: BLE001 — one student's run never stops the job
        log.warning("M04 distil %s/%s failed: %s", candidate_id, session_id, exc)
        return done("error", type(exc).__name__)
    if answer is None:
        return done("error", "the model gave no usable answer")

    proposed = list(answer.get("facts") or [])[:MAX_FACTS]
    written: list[MemoryFact] = []
    for raw in proposed:
        result = screen(raw if isinstance(raw, dict) else {}, window, session, model=model, now=now)
        if result.rejection is not None:
            run.rejected = [*run.rejected, result.rejection]
            continue
        fact = result.fact
        assert fact is not None
        for old in _same(session, candidate_id, fact.kind, fact.concept_ids):
            if old.superseded_by is None:
                old.superseded_by = fact.id
                session.add(old)
        session.add(fact)
        written.append(fact)
    run.facts_written = len(written)
    if written:
        return done("written")
    if proposed:
        # EC-4.23: the P1 alert — the model said something and every word was refused.
        return done("all_rejected", f"{len(proposed)} proposed, every one refused")
    return done("nothing_to_say")


# ── what to distil ───────────────────────────────────────────────────────


def due(session: Session, *, now: datetime | None = None) -> list[tuple[uuid.UUID, uuid.UUID]]:
    """(candidate, session) pairs that have gone quiet and were never finished.

    Trigger-on-session-completed without a module having to say so: a session
    whose last observation is older than `QUIET_FOR` is over."""
    now = now or utcnow()
    last: dict[tuple[uuid.UUID, uuid.UUID], datetime] = {}
    for obs in session.exec(
        select(Observation).where(
            Observation.retracted_at == None,  # noqa: E711
            Observation.counts_toward_n_direct == True,  # noqa: E712
        )
    ):
        key = (obs.candidate_id, obs.session_id)
        at = obs.observed_at
        if key not in last or at > last[key]:
            last[key] = at
    finished = {
        (r.candidate_id, r.session_id)
        for r in session.exec(
            select(DistillationRun).where(DistillationRun.status.in_(list(FINISHED)))  # type: ignore[attr-defined]
        )
    }
    quiet = now - QUIET_FOR
    return sorted(
        (key for key, at in last.items() if _aware(at) <= quiet and key not in finished),
        key=lambda k: last[k],
    )


def _aware(at: datetime) -> datetime:
    from datetime import UTC

    return at if at.tzinfo else at.replace(tzinfo=UTC)


# ── the model call ───────────────────────────────────────────────────────


def model_caller(tier: str = "extraction", *, timeout: float = 60.0) -> tuple[Caller | None, str]:
    """A structured call on the platform's cheap tier (§6.6b: the screens make
    the cheap tier safe), or None with the reason there is none."""
    from ai_core import models

    route = models.resolve(tier)  # type: ignore[arg-type]
    if not route or route.provider is None or not route.keys:
        return None, route.model if route else ""

    def call(system: str, user: str, schema: dict) -> dict | None:
        import httpx

        body = {
            "model": route.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "m04_distill", "schema": schema, "strict": True},
            },
        }
        response = httpx.post(
            f"{route.provider.base_url}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {route.keys[0]}"},
            timeout=timeout,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        try:
            return json.loads(content)
        except (TypeError, ValueError):
            return None

    return call, route.model


__all__ = [
    "FINISHED",
    "IMPORTANCE",
    "KINDS",
    "MONTHLY_CAP",
    "PROMPT_VERSION",
    "QUIET_FOR",
    "Window",
    "distil_session",
    "due",
    "model_caller",
    "schema_for",
    "screen",
    "ungrounded_terms",
    "window_for",
]

"""A student's own Groq key: checked once, kept encrypted, handed only to modules.

The platform can run on each student's free Groq key instead of one it pays for
(`ai_core.student_keys`). This module is where that key lives, because it already holds
what is the student's own: the profile, the picture, the export and the delete.

What a browser can ever get back is whether a key is saved and its last four
characters. The key itself leaves through one route that needs the service secret.

── At rest ─────────────────────────────────────────────────────────────────────

Fernet (AES-128-CBC with an HMAC), under `STUDENT_KEY_SECRET`. Without that variable a
random secret is made in a file beside the service secret, so a laptop works with
nothing configured and a stolen database file still opens nothing. The student's id is
sealed in with the key: a row copied onto another student does not open.

Lose the secret and the saved keys cannot be read. That is not a disaster: each student
pastes theirs again.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import secrets
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

from ai_core.models import PROVIDERS, USER_AGENT
from ai_core.timeutil import utcnow
from cryptography.fernet import Fernet, InvalidToken
from sqlmodel import Session

from .models import StudentAiKey

log = logging.getLogger("uvicorn.error")

SECRET_VAR = "STUDENT_KEY_SECRET"
SECRET_FILE_VAR = "STUDENT_KEY_SECRET_FILE"
MIN_SECRET_LENGTH = 32

PROBLEMS = ("day_limit", "invalid")
#: Groq's daily limits come back within a day, so an older note is no longer true.
DAY_LIMIT_HOLDS = timedelta(hours=24)

_SHAPE = re.compile(r"^gsk_[A-Za-z0-9]{20,200}$")
#: What an interview cannot run without.
NEEDED_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
CHECK_TIMEOUT_S = 10.0


class KeyRefused(Exception):
    """The key cannot be used. The message is for the student."""


class CannotCheck(Exception):
    """Groq could not be asked, so nothing is known about the key."""


# ── the secret ──────────────────────────────────────────────


def _secret_file() -> Path:
    override = os.getenv(SECRET_FILE_VAR, "").strip()
    return Path(override) if override else Path.home() / ".ai-interviewer" / "student_key_secret"


def _secret() -> str:
    value = os.getenv(SECRET_VAR, "").strip()
    if value:
        if len(value) < MIN_SECRET_LENGTH:
            raise RuntimeError(f"{SECRET_VAR} must be at least {MIN_SECRET_LENGTH} characters.")
        return value
    path = _secret_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        value = path.read_text(encoding="utf-8").strip()
        if not value:
            raise RuntimeError(f"{path} is empty; delete it or set {SECRET_VAR}") from None
        return value
    value = secrets.token_urlsafe(32)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(value)
    return value


def _box() -> Fernet:
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(_secret().encode()).digest()))


def seal(candidate_id: uuid.UUID, key: str) -> bytes:
    return _box().encrypt(json.dumps({"for": str(candidate_id), "key": key}).encode())


def unseal(candidate_id: uuid.UUID, sealed: bytes) -> str | None:
    """The key, or None when this secret does not open it or it is another student's."""
    try:
        inside = json.loads(_box().decrypt(sealed))
    except (InvalidToken, ValueError):
        return None
    if inside.get("for") != str(candidate_id):
        return None
    return str(inside.get("key") or "") or None


# ── asking Groq ─────────────────────────────────────────────

#: (url, headers, timeout) -> (status, body). Tests replace it; none opens a socket.
Transport = Callable[[str, dict[str, str], float], tuple[int, str]]


def _http(url: str, headers: dict[str, str], timeout: float) -> tuple[int, str]:
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")[:500]


_transport: Transport = _http


def set_transport(transport: Transport | None) -> None:
    global _transport
    _transport = transport or _http


def check(key: str) -> None:
    """Ask Groq whether this key works. Lists its models, which costs the student
    nothing from their daily limit. Raises `KeyRefused` or `CannotCheck`."""
    if not _SHAPE.match(key):
        raise KeyRefused("That is not a Groq key. It starts with gsk_ and has no spaces.")
    try:
        status, body = _transport(
            f"{PROVIDERS['groq'].base_url}/models",
            {
                "Authorization": f"Bearer {key}",
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
            },
            CHECK_TIMEOUT_S,
        )
    except Exception as exc:  # noqa: BLE001 - any failure here is "we do not know"
        log.warning("M04: could not check a student's key (%s)", type(exc).__name__)
        raise CannotCheck() from None
    if status == 401:
        raise KeyRefused("Groq does not recognise this key. Copy it again, or make a new one.")
    if status != 200:
        log.warning("M04: Groq answered HTTP %s to a key check", status)
        raise CannotCheck()
    try:
        offered = {row["id"] for row in json.loads(body)["data"]}
    except (ValueError, KeyError, TypeError):
        raise CannotCheck() from None
    missing = [model for model in NEEDED_MODELS if model not in offered]
    if missing:
        raise KeyRefused(
            "This key works, but its Groq account cannot use "
            + " or ".join(name.split("/")[-1] for name in missing)
            + ". Allow those models in the Groq console, then save it again."
        )


# ── the row ─────────────────────────────────────────────────


def read(session: Session, candidate_id: uuid.UUID) -> StudentAiKey | None:
    return session.get(StudentAiKey, candidate_id)


def save(session: Session, candidate_id: uuid.UUID, key: str) -> StudentAiKey:
    """Keep a checked key, replacing any earlier one and what was wrong with it."""
    row = session.get(StudentAiKey, candidate_id) or StudentAiKey(
        candidate_id=candidate_id, sealed=b"", last4=""
    )
    row.sealed, row.last4 = seal(candidate_id, key), key[-4:]
    row.problem, row.problem_at = "", None
    row.saved_at = utcnow()
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def value(session: Session, candidate_id: uuid.UUID) -> str | None:
    """The key itself, for another module. None when there is none to use."""
    row = session.get(StudentAiKey, candidate_id)
    if row is None:
        return None
    key = unseal(candidate_id, row.sealed)
    if key is None:
        log.error("M04: a saved key does not open with this %s", SECRET_VAR)
    return key


def note_problem(session: Session, candidate_id: uuid.UUID, problem: str) -> bool:
    row = session.get(StudentAiKey, candidate_id)
    if row is None:
        return False
    row.problem, row.problem_at = problem, utcnow()
    session.add(row)
    session.commit()
    return True


def remove(session: Session, candidate_id: uuid.UUID) -> bool:
    row = session.get(StudentAiKey, candidate_id)
    if row is None:
        return False
    session.delete(row)
    session.commit()
    return True


def current_problem(row: StudentAiKey) -> str:
    """What is wrong now. A used-up day stops being true after a day."""
    if row.problem == "day_limit" and row.problem_at is not None:
        at = row.problem_at
        now = utcnow()
        if at.tzinfo is None:  # SQLite hands a time back without its zone
            now = now.replace(tzinfo=None)
        if now - at > DAY_LIMIT_HOLDS:
            return ""
    return row.problem

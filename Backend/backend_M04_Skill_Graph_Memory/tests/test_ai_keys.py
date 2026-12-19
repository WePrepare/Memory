"""The student's own Groq key (2026-12-17).

What is pinned: it is checked with Groq before it is kept, it is never in the database,
the export, a log or any answer a browser can get, one student's row does not open as
another's, and it goes with the delete.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import timedelta

import pytest
from ai_core.guard import identity_headers
from ai_core.service import headers as service_headers
from ai_core.timeutil import utcnow

from backend_M04_Skill_Graph_Memory import ai_keys
from backend_M04_Skill_Graph_Memory.models import StudentAiKey

KEY = "gsk_" + "Ab3" * 16 + "wxyz"
MODELS = json.dumps({"data": [{"id": m} for m in (*ai_keys.NEEDED_MODELS, "whisper-large-v3")]})


@pytest.fixture(autouse=True)
def groq(monkeypatch, tmp_path):
    """Groq, answering as it really does. `groq.status` and `.body` change its mind."""

    class Groq:
        status, body, asked, down = 200, MODELS, 0, False

        def __call__(self, url, headers, timeout):
            self.asked += 1
            assert url == "https://api.groq.com/openai/v1/models"
            assert headers["Authorization"] == f"Bearer {KEY}"
            if self.down:
                raise TimeoutError
            return self.status, self.body

    fake = Groq()
    monkeypatch.delenv(ai_keys.SECRET_VAR, raising=False)
    monkeypatch.delenv("STUDENT_KEYS", raising=False)
    monkeypatch.setenv(ai_keys.SECRET_FILE_VAR, str(tmp_path / "student_key_secret"))
    ai_keys.set_transport(fake)
    yield fake
    ai_keys.set_transport(None)


def _url(candidate_id, tail: str = "") -> str:
    return f"/v1/candidates/{candidate_id}/ai-key{tail}"


def _save(client, candidate_id, key: str = KEY):
    return client.put(_url(candidate_id), json={"key": key}, headers=identity_headers(candidate_id))


def _module(candidate_id) -> dict[str, str]:
    return {**service_headers(), **identity_headers(candidate_id)}


def test_a_key_is_checked_kept_and_never_shown_again(client, candidate_id, session):
    assert client.get(_url(candidate_id)).json()["saved"] is False
    saved = _save(client, candidate_id, f"  {KEY}\n")
    assert saved.status_code == 200, saved.text
    assert saved.json()["saved"] is True and saved.json()["last4"] == "wxyz"
    read = client.get(_url(candidate_id))
    assert KEY not in saved.text and KEY not in read.text
    row = session.get(StudentAiKey, candidate_id)
    assert KEY.encode() not in row.sealed and KEY not in str(row.model_dump())


def test_another_module_gets_the_key_and_a_browser_does_not(client, candidate_id):
    _save(client, candidate_id)
    got = client.get(_url(candidate_id, "/value"), headers=_module(candidate_id))
    assert got.status_code == 200 and got.json() == {"key": KEY}
    assert got.headers["cache-control"] == "no-store"
    browser = {**identity_headers(candidate_id), "X-Service-Secret": ""}
    own = client.get(_url(candidate_id, "/value"), headers=browser)
    assert own.status_code == 401 and KEY not in own.text


def test_a_module_acting_for_one_student_cannot_take_anothers(client, candidate_id):
    _save(client, candidate_id)
    other = _module(uuid.uuid4())
    assert client.get(_url(candidate_id, "/value"), headers=other).status_code == 403


def test_only_the_student_saves_their_own(client, candidate_id, groq):
    staff = {"X-Role": "admin"}
    refused = client.put(_url(candidate_id), json={"key": KEY}, headers=staff)
    assert refused.status_code == 403 and groq.asked == 0


@pytest.mark.parametrize("wrong", ["", "sk-abc", "gsk_short", "gsk_has spaces " + "a" * 30])
def test_something_that_is_not_a_groq_key_is_not_sent_anywhere(client, candidate_id, groq, wrong):
    answer = _save(client, candidate_id, wrong)
    assert answer.status_code == 422 and "gsk_" in answer.json()["detail"]
    assert groq.asked == 0


def test_a_key_groq_refuses_is_not_kept(client, candidate_id, groq):
    groq.status, groq.body = 401, '{"error":{"message":"Invalid API Key"}}'
    answer = _save(client, candidate_id)
    assert answer.status_code == 422 and "does not recognise" in answer.json()["detail"]
    assert client.get(_url(candidate_id)).json()["saved"] is False


def test_a_key_without_the_models_we_use_says_which(client, candidate_id, groq):
    groq.body = json.dumps({"data": [{"id": "openai/gpt-oss-20b"}]})
    answer = _save(client, candidate_id)
    assert answer.status_code == 422 and "gpt-oss-120b" in answer.json()["detail"]


def test_groq_being_down_keeps_the_key_already_saved(client, candidate_id, groq):
    _save(client, candidate_id)
    groq.down = True
    answer = _save(client, candidate_id)
    assert answer.status_code == 503 and "Nothing was saved" in answer.json()["detail"]
    assert client.get(_url(candidate_id)).json()["saved"] is True


def test_what_groq_said_reaches_settings_and_a_new_key_clears_it(client, candidate_id, session):
    _save(client, candidate_id)
    tell = client.post(
        _url(candidate_id, "/problem"), json={"problem": "day_limit"}, headers=_module(candidate_id)
    )
    assert tell.status_code == 204
    assert client.get(_url(candidate_id)).json()["problem"] == "day_limit"
    # Tomorrow it is no longer true.
    row = session.get(StudentAiKey, candidate_id)
    row.problem_at = utcnow() - timedelta(hours=25)
    session.add(row)
    session.commit()
    assert client.get(_url(candidate_id)).json()["problem"] == ""
    client.post(
        _url(candidate_id, "/problem"), json={"problem": "invalid"}, headers=_module(candidate_id)
    )
    assert client.get(_url(candidate_id)).json()["problem"] == "invalid"
    assert _save(client, candidate_id).json()["problem"] == ""


def test_the_page_is_told_when_a_key_is_needed(client, candidate_id, monkeypatch):
    assert client.get(_url(candidate_id)).json()["required"] is False
    monkeypatch.setenv("STUDENT_KEYS", "required")
    assert client.get(_url(candidate_id)).json()["required"] is True


def test_a_row_copied_to_another_student_does_not_open(candidate_id):
    sealed = ai_keys.seal(candidate_id, KEY)
    assert ai_keys.unseal(candidate_id, sealed) == KEY
    assert ai_keys.unseal(uuid.uuid4(), sealed) is None


def test_another_secret_does_not_open_it_and_says_so(client, candidate_id, monkeypatch, caplog):
    _save(client, candidate_id)
    monkeypatch.setenv(ai_keys.SECRET_VAR, "x" * 40)
    with caplog.at_level(logging.ERROR):
        answer = client.get(_url(candidate_id, "/value"), headers=_module(candidate_id))
    assert answer.status_code == 404
    assert ai_keys.SECRET_VAR in caplog.text and KEY not in caplog.text


def test_a_short_secret_is_refused(candidate_id, monkeypatch):
    monkeypatch.setenv(ai_keys.SECRET_VAR, "too-short")
    with pytest.raises(RuntimeError, match="32"):
        ai_keys.seal(candidate_id, KEY)


def test_the_export_names_it_without_it_and_the_delete_takes_it(client, candidate_id):
    _save(client, candidate_id)
    export = client.get(f"/v1/candidates/{candidate_id}/export")
    assert export.json()["ai_key"][0]["last4"] == "wxyz" and KEY not in export.text
    gone = client.delete(f"/v1/candidates/{candidate_id}/memory").json()
    assert gone["deleted"]["m04_student_ai_key"] == 1
    assert client.get(_url(candidate_id)).json()["saved"] is False


def test_removing_it_is_one_click(client, candidate_id):
    _save(client, candidate_id)
    assert client.delete(_url(candidate_id)).status_code == 204
    assert client.get(_url(candidate_id)).json()["saved"] is False
    gone = client.get(_url(candidate_id, "/value"), headers=_module(candidate_id))
    assert gone.status_code == 404

"""Post JSON bodies that hold a lone surrogate escape to every write route.

A lone surrogate (U+D800..U+DFFF) is valid JSON text but cannot be encoded as
UTF-8. The service must refuse it at validation time with 422, keep the request
id, and never store or echo it.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from rag_eval_service.app import Settings, create_app
from rag_eval_service.store import InMemoryVectorStore

LONE = "\ud800"
DOC = {"id": "doc1", "text": "Readiness checks verify the vector store."}
CASE = {"id": "c1", "query": "readiness vector store", "relevant_ids": ["doc1"]}


def _client() -> tuple[TestClient, InMemoryVectorStore]:
    store = InMemoryVectorStore()
    app = create_app(Settings(allow_no_auth=True), store)
    return TestClient(app, raise_server_exceptions=False), store


def _post(client: TestClient, path: str, body: dict):
    # ensure_ascii keeps the surrogate as a \ud800 escape, as a real client would send it.
    raw = json.dumps(body, ensure_ascii=True).encode("ascii")
    return client.post(
        path,
        content=raw,
        headers={"content-type": "application/json", "x-request-id": "surrogate-probe"},
    )


def _assert_refused(response) -> None:
    assert response.status_code == 422, response.text
    assert response.headers["x-request-id"] == "surrogate-probe"
    body = response.content.decode("utf-8")  # strict: the answer is valid UTF-8
    assert "detail" in json.loads(body)
    # The refused value is not echoed, neither raw nor as a JSON escape.
    assert LONE not in json.dumps(json.loads(body), ensure_ascii=False)
    assert r"\ud800" not in body.lower()


def _case(**change):
    return {**CASE, **change}


CASE_BODIES = {
    "case_id": _case(id=LONE),
    "case_query": _case(query="ready " + LONE),
    "case_answer": _case(answer="answer " + LONE),
    "case_relevant_id": _case(relevant_ids=["doc1", LONE]),
}


@pytest.mark.parametrize("path", ["/evaluate", "/check"])
@pytest.mark.parametrize(
    "field", ["case_id", "case_query", "case_answer", "case_relevant_id", "doc_metadata"]
)
def test_eval_routes_refuse_lone_surrogate(path, field):
    client, _ = _client()
    if field == "doc_metadata":
        body = {"docs": [{**DOC, "metadata": {"team": LONE}}], "cases": [CASE]}
    else:
        body = {"docs": [DOC], "cases": [CASE_BODIES[field]]}
    _assert_refused(_post(client, path, body))


def test_check_freeze_refuses_lone_surrogate():
    client, _ = _client()
    body = {"docs": [DOC], "cases": [_case(id=LONE)], "freeze": True}
    _assert_refused(_post(client, "/check", body))


@pytest.mark.parametrize(
    "doc",
    [
        {**DOC, "id": "doc" + LONE},
        {**DOC, "text": "text " + LONE},
        {**DOC, "metadata": {"team": LONE}},
        {**DOC, "metadata": {"team" + LONE: "platform"}},
        {**DOC, "metadata": {"owners": ["ok", {"name": LONE}]}},
    ],
    ids=["id", "text", "metadata_value", "metadata_key", "metadata_nested"],
)
def test_ingest_refuses_lone_surrogate_and_stores_nothing(doc):
    client, store = _client()
    _assert_refused(_post(client, "/ingest", {"documents": [doc]}))
    assert store.count() == 0
    # The store stays usable: a later query still answers.
    follow = _post(client, "/query", {"query": "readiness vector store"})
    assert follow.status_code == 200


def test_query_refuses_lone_surrogate():
    client, _ = _client()
    _assert_refused(_post(client, "/query", {"query": "ready " + LONE}))


def test_valid_non_ascii_metadata_is_still_stored_and_echoed():
    client, store = _client()
    meta = {"team": "café λ 🙂", "tags": ["naïve", {"note": "ok"}], "n": 3}
    ingest = _post(client, "/ingest", {"documents": [{**DOC, "metadata": meta}]})
    assert ingest.status_code == 200, ingest.text
    assert store.count() == 1
    answer = _post(client, "/query", {"query": "readiness vector store"})
    assert answer.status_code == 200
    assert answer.json()["contexts"][0]["metadata"]["team"] == "café λ 🙂"

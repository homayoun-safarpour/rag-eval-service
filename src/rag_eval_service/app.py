"""Hardened FastAPI surface for ingestion, query, and evaluation."""

from __future__ import annotations

import json
import logging
import os
import secrets
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from pydantic_core import PydanticCustomError

from rag_eval_service.baseline import check_against_baseline, freeze_baseline
from rag_eval_service.generate import ExtractiveGenerator, OpenAICompatibleGenerator
from rag_eval_service.ingest import SourceDocument, ingest_documents
from rag_eval_service.judges import LexicalJudge, OpenAICompatibleJudge
from rag_eval_service.metrics import evaluate_cases
from rag_eval_service.qdrant import QdrantVectorStore
from rag_eval_service.store import InMemoryVectorStore, VectorStoreProtocol

logger = logging.getLogger("rag_eval_service")
RATE_WINDOW_SECONDS = 60
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(message)s")


@dataclass(frozen=True)
class Settings:
    api_key: str = ""
    allow_no_auth: bool = False
    max_request_bytes: int = 1_000_000
    requests_per_minute: int = 120
    max_documents: int = 100
    vector_backend: str = "memory"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "rag_documents"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            api_key=os.getenv("RAG_API_KEY", ""),
            allow_no_auth=os.getenv("RAG_ALLOW_NO_AUTH", "") == "1",
            max_request_bytes=int(os.getenv("RAG_MAX_REQUEST_BYTES", "1000000")),
            requests_per_minute=int(os.getenv("RAG_REQUESTS_PER_MINUTE", "120")),
            max_documents=int(os.getenv("RAG_MAX_DOCUMENTS", "100")),
            vector_backend=os.getenv("RAG_VECTOR_BACKEND", "memory").lower(),
            qdrant_url=os.getenv("QDRANT_URL", "http://qdrant:6333"),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "rag_documents"),
        )


def _utf8_text(value: str) -> str:
    """Refuse text that cannot be written as UTF-8, such as a lone surrogate.

    JSON allows an escape like \\ud800 on its own, and pydantic lets it through
    in fields without constraints. Such text cannot be echoed or stored, so it is
    refused here with the same error pydantic gives for constrained fields.
    """
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise PydanticCustomError(
            "string_unicode",
            "Input should be a valid string, unable to parse raw data as a unicode string",
        ) from None
    return value


def _utf8_tree(value: Any) -> Any:
    """Apply _utf8_text to every key and string inside a JSON value."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            _utf8_text(item)
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
    return value


Utf8Str = Annotated[str, AfterValidator(_utf8_text)]
Utf8Json = Annotated[dict[str, Any], AfterValidator(_utf8_tree)]


class DocIn(BaseModel):
    id: Utf8Str = Field(min_length=1, max_length=200)
    text: Utf8Str = Field(min_length=1, max_length=200_000)
    metadata: Utf8Json = Field(default_factory=dict)


class CaseIn(BaseModel):
    id: Utf8Str
    query: Utf8Str
    relevant_ids: list[Utf8Str] = Field(default_factory=list)
    answer: Utf8Str = ""


class EvaluateRequest(BaseModel):
    docs: list[DocIn] = Field(min_length=1, max_length=100)
    cases: list[CaseIn] = Field(min_length=1, max_length=500)
    k: int = Field(default=3, ge=1, le=50)


class CheckRequest(EvaluateRequest):
    baseline: dict[str, Any] | None = None
    freeze: bool = False
    tolerance: float = 0.05


class IngestRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "documents": [
                        {
                            "id": "runbook",
                            "text": "Readiness checks verify the vector store.",
                            "metadata": {"team": "platform"},
                        }
                    ],
                    "chunk_size": 180,
                    "chunk_overlap": 30,
                }
            ]
        }
    )

    documents: list[DocIn] = Field(min_length=1, max_length=100)
    chunk_size: int = Field(default=180, ge=10, le=2_000)
    chunk_overlap: int = Field(default=30, ge=0, le=500)


class QueryRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "query": "What does readiness verify?",
                    "top_k": 3,
                    "generator": "extractive",
                    "judge": "lexical",
                }
            ]
        }
    )

    query: Utf8Str = Field(min_length=1, max_length=4_000)
    top_k: int = Field(default=5, ge=1, le=50)
    generator: str = Field(default="extractive", pattern="^(extractive|llm)$")
    judge: str = Field(default="lexical", pattern="^(lexical|llm)$")


def _validation_details(exc: RequestValidationError) -> list[dict[str, Any]]:
    """Return valid text diagnostics without echoing raw input or context."""
    def safe_text(value: str) -> str:
        return value.encode("utf-8", errors="replace").decode("utf-8")

    return [
        {
            "type": safe_text(error["type"]),
            "loc": [
                safe_text(part) if isinstance(part, str) else part
                for part in error["loc"]
            ],
            "msg": safe_text(error["msg"]),
        }
        for error in exc.errors()
    ]


def _build_store(docs: list[DocIn]) -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    for d in docs:
        store.upsert(d.id, d.text, d.metadata)
    return store


def _configured_store(settings: Settings) -> VectorStoreProtocol:
    if settings.vector_backend == "memory":
        return InMemoryVectorStore()
    if settings.vector_backend == "qdrant":
        return QdrantVectorStore(
            url=settings.qdrant_url,
            collection=settings.qdrant_collection,
        )
    raise ValueError(f"unsupported RAG_VECTOR_BACKEND: {settings.vector_backend}")


def create_app(  # noqa: PLR0915
    settings: Settings | None = None,
    store: VectorStoreProtocol | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    store = store or _configured_store(settings)
    rate_windows: dict[str, deque[float]] = defaultdict(deque)
    api = FastAPI(
        title="rag-eval-service",
        description="Ingest, query, score, and regression-gate RAG retrieval.",
        version="0.2.0",
    )
    api.state.store = store
    api.state.settings = settings

    @api.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": _validation_details(exc)})

    if not settings.api_key:
        logger.warning(
            json.dumps(
                {
                    "event": "api_key_not_configured",
                    "protected_routes": "open" if settings.allow_no_auth else "refused_503",
                },
                sort_keys=True,
            )
        )

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if not settings.api_key:
            if settings.allow_no_auth:
                return
            raise HTTPException(
                status_code=503,
                detail="no API key configured; set RAG_API_KEY (or RAG_ALLOW_NO_AUTH=1)",
            )
        if (
            x_api_key is None or not secrets.compare_digest(x_api_key, settings.api_key)
        ):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    @api.middleware("http")
    async def hardening_middleware(request: Request, call_next):
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        header_length = request.headers.get("content-length")
        try:
            content_length = int(header_length) if header_length else None
        except ValueError:
            return _json_response(400, {"detail": "invalid content-length"}, request_id)
        if content_length is None and request.method in {"POST", "PUT", "PATCH"}:
            # A chunked body has no Content-Length, so measure the bytes read.
            content_length = len(await request.body())
        if (content_length or 0) > settings.max_request_bytes:
            return _json_response(413, {"detail": "request body too large"}, request_id)

        client = request.client.host if request.client else "unknown"
        now = time.monotonic()
        window = rate_windows[client]
        while window and now - window[0] >= RATE_WINDOW_SECONDS:
            window.popleft()
        if len(window) >= settings.requests_per_minute:
            return _json_response(429, {"detail": "rate limit exceeded"}, request_id)
        window.append(now)

        started = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        logger.info(
            json.dumps(
                {
                    "event": "http_request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1_000, 3),
                },
                sort_keys=True,
            )
        )
        return response

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/ready")
    def ready() -> dict[str, Any]:
        is_ready = store.ready()
        if not is_ready:
            raise HTTPException(status_code=503, detail="vector store unavailable")
        return {"status": "ready", "backend": settings.vector_backend, "documents": store.count()}

    @api.post("/ingest", dependencies=[Depends(require_api_key)])
    def ingest(req: IngestRequest) -> dict[str, Any]:
        if len(req.documents) > settings.max_documents:
            raise HTTPException(status_code=422, detail="document limit exceeded")
        try:
            summary = ingest_documents(
                store,
                [
                    SourceDocument(id=doc.id, text=doc.text, metadata=doc.metadata)
                    for doc in req.documents
                ],
                chunk_size=req.chunk_size,
                chunk_overlap=req.chunk_overlap,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return summary.to_dict()

    @api.post("/query", dependencies=[Depends(require_api_key)])
    def query(req: QueryRequest) -> dict[str, Any]:
        contexts = store.search(req.query, k=req.top_k)
        try:
            generator = (
                ExtractiveGenerator()
                if req.generator == "extractive"
                else OpenAICompatibleGenerator.from_env()
            )
            judge = (
                LexicalJudge()
                if req.judge == "lexical"
                else OpenAICompatibleJudge.from_env()
            )
            answer = generator.generate(req.query, contexts)
            evaluation = judge.evaluate(req.query, answer, contexts)
        except (OSError, RuntimeError, KeyError, ValueError) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"optional model backend failed: {exc}",
            ) from exc
        return {
            "query": req.query,
            "contexts": [
                {
                    "id": item.doc_id,
                    "text": item.text,
                    "score": item.score,
                    "metadata": item.metadata,
                }
                for item in contexts
            ],
            "answer": answer,
            "generator": generator.name,
            "evaluation": evaluation.to_dict(),
        }

    @api.post("/evaluate", dependencies=[Depends(require_api_key)])
    def evaluate(req: EvaluateRequest) -> dict[str, Any]:
        eval_store = _build_store(req.docs)
        report = evaluate_cases(eval_store, [c.model_dump() for c in req.cases], k=req.k)
        return report.to_dict()

    @api.post("/check", dependencies=[Depends(require_api_key)])
    def check(req: CheckRequest) -> dict[str, Any]:
        eval_store = _build_store(req.docs)
        report = evaluate_cases(eval_store, [c.model_dump() for c in req.cases], k=req.k)
        payload = report.to_dict()
        if req.freeze:
            baseline = freeze_baseline(payload, eval_store.docs, tolerance=req.tolerance)
            return {"report": payload, "baseline": baseline, "verdict": {"status": "FROZEN"}}
        verdict = check_against_baseline(payload, eval_store.docs, req.baseline)
        return {"report": payload, "verdict": verdict.to_dict()}

    return api


def _json_response(status_code: int, body: dict[str, Any], request_id: str):
    return JSONResponse(
        status_code=status_code,
        content=body,
        headers={"x-request-id": request_id},
    )


app = create_app()

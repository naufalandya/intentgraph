from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from intentgraph.application.orchestrator import IntentGraphOrchestrator
from intentgraph.infrastructure.onnx_scorer import OnnxIntentScorer
from intentgraph.infrastructure.session_store import SQLiteSessionStore


class IntentSpecPayload(BaseModel):
    key: str = Field(..., min_length=1)
    label: str = ""
    description: str = ""
    priority_tier: int = Field(2, ge=0, le=3)
    depends_on: list[str] = Field(default_factory=list)
    requires_auth: bool = False
    is_mutating: bool = False
    mutex_with: list[str] = Field(default_factory=list)
    required_slots: list[str] = Field(default_factory=list)


class PlanRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=16384)
    specs: list[IntentSpecPayload] = Field(..., min_length=1, max_length=64)
    auth_verified: bool = False
    initial_slots: dict[str, str] = Field(default_factory=dict)
    include_mermaid: bool = False


class TurnRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=16384)
    specs: list[IntentSpecPayload] = Field(..., min_length=1, max_length=64)
    auth_verified: bool | None = None
    extra_slots: dict[str, str] = Field(default_factory=dict)
    idempotency_key: str | None = None
    include_mermaid: bool = False


class CompleteRequest(BaseModel):
    intent_key: str = Field(..., min_length=1)
    result_summary: str | None = None
    produced_slots: dict[str, str] = Field(default_factory=dict)
    condition_outcomes: dict[str, bool] = Field(default_factory=dict)


class FailRequest(BaseModel):
    intent_key: str = Field(..., min_length=1)
    error_message: str = Field(..., min_length=1)


class RetryRequest(BaseModel):
    intent_key: str = Field(..., min_length=1)


class DiscoverRequest(BaseModel):
    utterances: list[str] | None = None
    similarity_threshold: float = Field(0.45, ge=0.1, le=0.99)
    min_cluster_size: int = Field(3, ge=2, le=50)
    max_clusters: int = Field(20, ge=1, le=100)


class CalibrationSamplePayload(BaseModel):
    text: str = Field(..., min_length=1)
    expected_intent: str | None = None


class CalibrateRequest(BaseModel):
    specs: list[IntentSpecPayload] = Field(..., min_length=1, max_length=64)
    samples: list[CalibrationSamplePayload] = Field(..., min_length=2, max_length=1000)
    apply: bool = True


def create_app(
    artifact_dir: Path | str = "artifacts",
    *,
    orchestrator: IntentGraphOrchestrator | None = None,
    sqlite_path: Path | str | None = None,
) -> FastAPI:
    if orchestrator is not None:
        active_orch = orchestrator
    else:
        store = SQLiteSessionStore(sqlite_path) if sqlite_path else None
        active_orch = IntentGraphOrchestrator(OnnxIntentScorer(artifact_dir), session_store=store)

    app = FastAPI(title="IntentGraph Zero-LLM Multi-Intent DAG Orchestrator", version="0.3.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.3.0",
            "active_sessions": active_orch.active_session_count,
            "ood_buffer_size": len(active_orch.ood_buffer),
            "llm_disambiguator_configured": active_orch.disambiguator is not None,
        }

    @app.get("/v1/telemetry")
    def telemetry() -> dict[str, Any]:
        return active_orch.telemetry.to_dict()

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        return active_orch.telemetry.to_prometheus(active_sessions=active_orch.active_session_count)

    @app.post("/v1/plan")
    def plan_turn(req: PlanRequest) -> dict[str, Any]:
        plan = active_orch.plan(
            req.text,
            [s.model_dump() for s in req.specs],
            auth_verified=req.auth_verified,
            initial_slots=req.initial_slots,
        )
        out = plan.to_dict()
        if req.include_mermaid:
            out["mermaid"] = plan.to_mermaid()
        return out

    @app.post("/v1/sessions/{session_id}/turn")
    def ingest_turn(session_id: str, req: TurnRequest) -> dict[str, Any]:
        plan = active_orch.ingest_turn(
            session_id,
            req.text,
            [s.model_dump() for s in req.specs],
            auth_verified=req.auth_verified,
            extra_slots=req.extra_slots,
            idempotency_key=req.idempotency_key,
        )
        out = plan.to_dict()
        if req.include_mermaid:
            out["mermaid"] = plan.to_mermaid()
        return out

    @app.get("/v1/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        try:
            return active_orch.get_session(session_id).to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/sessions/{session_id}/events")
    def get_session_events(session_id: str) -> dict[str, Any]:
        try:
            sess = active_orch.get_session(session_id)
            return {"session_id": session_id, "count": len(sess.events), "events": [e.to_dict() for e in sess.events]}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/sessions/{session_id}/complete")
    def complete_intent(session_id: str, req: CompleteRequest) -> dict[str, Any]:
        try:
            return active_orch.mark_completed(
                session_id,
                req.intent_key,
                result_summary=req.result_summary,
                produced_slots=req.produced_slots,
                condition_outcomes=req.condition_outcomes or None,
            ).to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/sessions/{session_id}/fail")
    def fail_intent(session_id: str, req: FailRequest) -> dict[str, Any]:
        try:
            return active_orch.mark_failed(
                session_id,
                req.intent_key,
                error_message=req.error_message,
            ).to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/sessions/{session_id}/retry")
    def retry_intent(session_id: str, req: RetryRequest) -> dict[str, Any]:
        try:
            return active_orch.retry_intent(session_id, req.intent_key).to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/discover")
    def discover_intents(req: DiscoverRequest) -> dict[str, Any]:
        return active_orch.discover_emerging_intents(
            req.utterances,
            similarity_threshold=req.similarity_threshold,
            min_cluster_size=req.min_cluster_size,
            max_clusters=req.max_clusters,
        ).to_dict()

    @app.post("/v1/calibrate")
    def calibrate_thresholds(req: CalibrateRequest) -> dict[str, Any]:
        return active_orch.calibrate(
            [s.model_dump() for s in req.specs],
            [smp.model_dump() for smp in req.samples],
            apply=req.apply,
        ).to_dict()

    return app

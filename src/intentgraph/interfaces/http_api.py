from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from intentgraph.application.orchestrator import IntentGraphOrchestrator
from intentgraph.infrastructure.onnx_scorer import OnnxIntentScorer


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
    text: str = Field(..., min_length=1)
    specs: list[IntentSpecPayload] = Field(..., min_length=1, max_length=64)
    auth_verified: bool = False
    initial_slots: dict[str, str] = Field(default_factory=dict)
    include_mermaid: bool = False


class TurnRequest(BaseModel):
    text: str = Field(..., min_length=1)
    specs: list[IntentSpecPayload] = Field(..., min_length=1, max_length=64)
    auth_verified: bool | None = None
    extra_slots: dict[str, str] = Field(default_factory=dict)
    include_mermaid: bool = False


class CompleteRequest(BaseModel):
    intent_key: str = Field(..., min_length=1)
    result_summary: str | None = None
    produced_slots: dict[str, str] = Field(default_factory=dict)


class FailRequest(BaseModel):
    intent_key: str = Field(..., min_length=1)
    error_message: str = Field(..., min_length=1)


def create_app(
    artifact_dir: Path | str = "artifacts",
    *,
    orchestrator: IntentGraphOrchestrator | None = None,
) -> FastAPI:
    active_orch = orchestrator or IntentGraphOrchestrator(OnnxIntentScorer(artifact_dir))
    app = FastAPI(title="IntentGraph Zero-LLM Multi-Intent DAG Orchestrator", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.1.0",
            "active_sessions": len(active_orch.sessions),
            "llm_disambiguator_configured": active_orch.disambiguator is not None,
        }

    @app.get("/v1/telemetry")
    def telemetry() -> dict[str, Any]:
        return active_orch.telemetry.to_dict()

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

    @app.post("/v1/sessions/{session_id}/complete")
    def complete_intent(session_id: str, req: CompleteRequest) -> dict[str, Any]:
        try:
            return active_orch.mark_completed(
                session_id,
                req.intent_key,
                result_summary=req.result_summary,
                produced_slots=req.produced_slots,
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

    return app

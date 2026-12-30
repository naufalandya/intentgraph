from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from intentgraph.application.orchestrator import IntentGraphOrchestrator
from intentgraph.infrastructure.onnx_scorer import OnnxIntentScorer


def _cmd_plan(args: argparse.Namespace) -> int:
    specs = json.loads(Path(args.specs).read_text(encoding="utf-8"))
    orch = IntentGraphOrchestrator(OnnxIntentScorer(Path(args.artifact_dir)))
    plan = orch.plan(args.text, specs, auth_verified=args.auth_verified)
    out = plan.to_dict()
    if args.mermaid:
        out["mermaid"] = plan.to_mermaid()
    sys.stdout.write(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from intentgraph.interfaces.http_api import create_app

    app = create_app(Path(args.artifact_dir))
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="intentgraph",
        description="Sub-5ms Zero-LLM Multi-Intent Decomposer, 4-Way Triage & Priority DAG Orchestrator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Decompose and schedule a multi-intent utterance into a JSON DAG plan")
    p_plan.add_argument("text", help="Multi-intent user message")
    p_plan.add_argument("--specs", required=True, help="Path to JSON file containing IntentSpec list")
    p_plan.add_argument("--artifact-dir", default="artifacts", help="Directory containing ONNX artifacts")
    p_plan.add_argument("--auth-verified", action="store_true", help="Skip synthetic auth gate injection")
    p_plan.add_argument("--mermaid", action="store_true", help="Include Mermaid DAG diagram in JSON output")
    p_plan.set_defaults(func=_cmd_plan)

    p_srv = sub.add_parser("serve", help="Start the FastAPI orchestration microservice")
    p_srv.add_argument("--artifact-dir", default="artifacts")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8091)
    p_srv.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

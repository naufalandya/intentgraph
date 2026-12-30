from __future__ import annotations

import json
import re
import urllib.request

from intentgraph.application.ports import DisambiguationResult
from intentgraph.domain.models import IntentSpec, TriagedSpan

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


class OpenAICompatibleDisambiguator:
    """Zero-dependency OpenAI-compatible Stage-2 fallback invoked ONLY on AMBIGUOUS clauses.

    Works with Ollama, vLLM, OpenAI, LiteLLM, or Groq via Python stdlib `urllib.request`.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "qwen2.5:7b",
        api_key: str = "local",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def disambiguate(
        self,
        triaged: TriagedSpan,
        specs: list[IntentSpec],
        full_utterance: str,
    ) -> DisambiguationResult:
        valid_keys = {s.key for s in specs}
        rules = "\n".join(f'- "{s.key}": {s.label} — {s.description}' for s in specs)
        sys_prompt = (
            "You disambiguate a single ambiguous clause extracted from a multi-intent user message. "
            "If the clause clearly maps to one allowed intent key given full context, return that key. "
            "If it is genuinely underspecified or out of scope, return null for intent_key and provide a concise clarification_prompt. "
            'Respond ONLY with JSON: {"intent_key": "<key_or_null>", "confidence": <0.0-1.0>, "clarification_prompt": "<string_or_null>"}.'
        )
        usr_prompt = (
            f"Allowed intents:\n{rules}\n\n"
            f"Full message: {full_utterance}\n"
            f"Ambiguous clause: {triaged.span.text}\n"
            f"Stage-1 candidates: {list(triaged.candidate_intents)}"
        )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": usr_prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        raw = str(body["choices"][0]["message"]["content"]).strip()
        m = _JSON_RE.search(raw)
        parsed = json.loads(m.group(0) if m else raw)
        ik = parsed.get("intent_key")
        chosen = str(ik).strip() if ik and str(ik).strip() in valid_keys else None
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
        clar = parsed.get("clarification_prompt")
        return DisambiguationResult(
            intent_key=chosen,
            confidence=conf,
            clarification_prompt=str(clar) if clar else None,
            provider=f"openai_compat:{self.model}",
        )

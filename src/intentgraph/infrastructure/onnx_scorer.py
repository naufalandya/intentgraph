from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from model2vec import StaticModel

from intentgraph.domain.models import ClauseScore, IntentSpec

_WORD_RE = re.compile(r"[a-z0-9]+")
_GENERIC_TITLE_STOPWORDS = frozenset({
    "cek", "tanya", "info", "lihat", "minta", "mau", "dan", "atau", "ke", "di", "yang", "untuk",
    "check", "get", "find", "show", "search", "ask", "and", "or", "to", "for", "the", "a", "of",
})


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else np.zeros_like(arr)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, np.where(norms > 1e-12, norms, 1.0), out=np.zeros_like(arr))


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(temperature, 1e-6)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class OnnxIntentScorer:
    """Sub-millisecond batched Zero-LLM ONNX Dual-Space Scorer (zero PyTorch required).

    Encodes ALL decomposed clauses (1..15+) in a single vectorized Model2Vec + ONNX Runtime CPU pass,
    with LRU-cached workflow rule projections and piggybacked 3-class sentiment scoring.
    """

    def __init__(
        self,
        artifact_dir: Path | str,
        *,
        backbone: StaticModel | None = None,
        rule_cache_size: int = 512,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.manifest: dict[str, Any] = json.loads(
            (self.artifact_dir / "dynamic_manifest.json").read_text(encoding="utf-8")
        )
        self.backbone = backbone or StaticModel.from_pretrained(self.manifest["backbone_id"])
        self.logit_scale = float(self.manifest["logit_scale"])
        self._min_cosine_floor = float(self.manifest["min_cosine_floor"])
        self.sentiment_labels: tuple[str, ...] = tuple(self.manifest["sentiment_labels"])
        self.sentiment_temperature = float(self.manifest["sentiment_temperature"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._q_sess = ort.InferenceSession(
            str(self.artifact_dir / "query_proj.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._r_sess = ort.InferenceSession(
            str(self.artifact_dir / "rule_proj.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._s_sess = ort.InferenceSession(
            str(self.artifact_dir / "sentiment_head.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )

        self._rule_cache_size = rule_cache_size
        self._rule_cache: OrderedDict[str, tuple[list[str], np.ndarray, np.ndarray, list[set[str]], list[set[str]]]] = OrderedDict()

        # Full warmup so request #1 runs at sub-millisecond latency
        w = _l2_normalize(self.backbone.encode("warmup")).astype(np.float32)[np.newaxis, :]
        self._q_sess.run(["projected"], {"embedding": w})
        self._r_sess.run(["projected"], {"embedding": w})
        self._s_sess.run(["logits"], {"embedding": w})

    @property
    def min_cosine_floor(self) -> float:
        return self._min_cosine_floor

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode arbitrary utterances into L2-normalized 256-D multilingual embeddings (CPU)."""
        if not texts:
            return np.zeros((0, 256), dtype=np.float32)
        return _l2_normalize(self.backbone.encode(texts)).astype(np.float32)

    def _get_or_encode_rules(
        self, specs: list[IntentSpec]
    ) -> tuple[list[str], np.ndarray, np.ndarray, list[set[str]], list[set[str]]]:
        sig_payload = json.dumps([(s.key, s.label, s.description) for s in specs], ensure_ascii=False)
        cache_key = hashlib.blake2b(sig_payload.encode("utf-8"), digest_size=12).hexdigest()
        hit = self._rule_cache.get(cache_key)
        if hit is not None:
            self._rule_cache.move_to_end(cache_key)
            return hit

        keys = [s.key for s in specs]
        rule_texts = [s.to_rule_text() for s in specs]
        embs = _l2_normalize(self.backbone.encode(rule_texts)).astype(np.float32)
        projected = self._r_sess.run(["projected"], {"embedding": np.ascontiguousarray(embs)})[0]
        title_sets = [
            {w for w in _WORD_RE.findall(f"{s.key.replace('_', ' ')} {s.label}".lower()) if len(w) >= 3 and w not in _GENERIC_TITLE_STOPWORDS}
            for s in specs
        ]
        token_sets = [
            {w for w in _WORD_RE.findall(rt.lower()) if len(w) >= 3 and w not in _GENERIC_TITLE_STOPWORDS}
            for rt in rule_texts
        ]

        val = (keys, projected, embs, title_sets, token_sets)
        self._rule_cache[cache_key] = val
        if len(self._rule_cache) > self._rule_cache_size:
            self._rule_cache.popitem(last=False)
        return val

    def score_batch(self, clauses: list[str], specs: list[IntentSpec]) -> list[ClauseScore]:
        if not clauses or not specs:
            return []

        keys, rule_proj, rule_raw, title_tokens, rule_tokens = self._get_or_encode_rules(specs)

        # Single vectorized pass for ALL clauses (both intent projection AND sentiment!)
        q_raw = _l2_normalize(self.backbone.encode(clauses)).astype(np.float32)
        q_raw_c = np.ascontiguousarray(q_raw)
        q_proj = self._q_sess.run(["projected"], {"embedding": q_raw_c})[0]
        s_logits = self._s_sess.run(["logits"], {"embedding": q_raw_c})[0]
        s_probs = _softmax(s_logits, temperature=self.sentiment_temperature)

        # Dual-space cosine matrix: (N_clauses, N_rules)
        cos_mat = (0.55 * (q_proj @ rule_proj.T) + 0.45 * (q_raw @ rule_raw.T)).astype(np.float64)

        results: list[ClauseScore] = []
        cos_floor = self._min_cosine_floor

        for i, clause_text in enumerate(clauses):
            cos_row = cos_mat[i]
            q_words = set(_WORD_RE.findall(clause_text.lower()))
            if q_words:
                title_boost = np.array(
                    [0.12 * (len(q_words & tset) / max(1, min(len(tset), 2))) if tset else 0.0 for tset in title_tokens],
                    dtype=np.float64,
                )
                desc_boost = np.array(
                    [0.05 * (len(q_words & rset) / max(1, min(len(q_words), 6))) if rset else 0.0 for rset in rule_tokens],
                    dtype=np.float64,
                )
                fused = cos_row + title_boost + desc_boost
            else:
                fused = cos_row

            probs = _softmax(fused * self.logit_scale, temperature=1.0)
            order = np.argsort(-fused)
            best_i = int(order[0])
            second_i = int(order[1]) if len(order) > 1 else None

            best_cos = float(cos_row[best_i])
            second_cos = float(cos_row[second_i]) if second_i is not None else 0.0
            margin = float(fused[best_i] - fused[second_i]) if second_i is not None else 1.0
            raw_prob = float(probs[best_i])

            # Decoupled OOD-aware confidence (same calibrated formula verified in intentpulse v4)
            if best_cos < cos_floor and margin < 0.14:
                final_conf = raw_prob * max(0.0, best_cos / max(cos_floor, 1e-6)) * 0.45
            else:
                rel_cert = float(1.0 / (1.0 + np.exp(-14.0 * (best_cos - cos_floor))))
                final_conf = max(raw_prob, 0.65 * rel_cert + 0.35 * raw_prob)

            s_idx = int(np.argmax(s_probs[i]))
            results.append(
                ClauseScore(
                    best_key=keys[best_i],
                    second_key=keys[second_i] if second_i is not None else None,
                    best_cosine=best_cos,
                    second_cosine=second_cos,
                    margin=margin,
                    confidence=float(final_conf),
                    sentiment=self.sentiment_labels[s_idx],
                    sentiment_confidence=float(s_probs[i, s_idx]),
                    scores={k: float(probs[j]) for j, k in enumerate(keys)},
                )
            )
        return results

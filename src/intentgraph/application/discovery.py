from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from intentgraph.domain.models import IntentSpec

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = frozenset({
    # Indonesian common stopwords
    "yang", "dan", "atau", "ini", "itu", "untuk", "dengan", "dari", "pada", "adalah", "bisa",
    "mau", "tolong", "dong", "kak", "min", "admin", "saya", "aku", "gue", "kami", "kita",
    "ada", "apa", "gimana", "bagaimana", "berapa", "dimana", "kapan", "apakah", "sudah", "belum",
    "akan", "tidak", "gak", "nggak", "bukan", "juga", "aja", "saja", "banget", "sekali", "yaa",
    "halo", "hai", "selamat", "pagi", "siang", "sore", "malam", "hari", "kalau", "jika", "terus",
    # English common stopwords
    "the", "and", "for", "with", "from", "that", "this", "have", "has", "was", "were", "are",
    "can", "could", "would", "should", "will", "please", "want", "need", "how", "what", "where",
    "when", "why", "who", "you", "your", "our", "their", "they", "them", "about", "into", "out",
    "hello", "hey", "hi", "thanks", "thank", "just", "very", "also", "then",
})


@dataclass(frozen=True)
class DiscoveredIntentCluster:
    """An emerging unlabeled intent cluster surfaced from accumulated OOD / irrelevant utterances."""

    cluster_id: int
    size: int
    suggested_key: str
    suggested_label: str
    representative_utterance: str
    top_keywords: tuple[str, ...]
    cohesion_score: float
    utterances: tuple[str, ...]

    def to_intent_spec(self) -> IntentSpec:
        desc = (
            f"Auto-discovered intent cluster ({self.size} examples; keywords: {', '.join(self.top_keywords)}). "
            f"Example: {self.representative_utterance}"
        )
        return IntentSpec(
            key=self.suggested_key,
            label=self.suggested_label,
            description=desc,
            priority_tier=2,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "size": self.size,
            "suggested_key": self.suggested_key,
            "suggested_label": self.suggested_label,
            "representative_utterance": self.representative_utterance,
            "top_keywords": list(self.top_keywords),
            "cohesion_score": round(self.cohesion_score, 4),
            "utterances": list(self.utterances),
        }


@dataclass(frozen=True)
class DiscoveryReport:
    """Summary of offline Open Intent Discovery over OOD / irrelevant utterance logs."""

    total_utterances: int
    clustered_utterances: int
    noise_singletons: int
    clusters: tuple[DiscoveredIntentCluster, ...]
    latency_ms: float

    def suggested_specs(self) -> list[IntentSpec]:
        return [c.to_intent_spec() for c in self.clusters]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_utterances": self.total_utterances,
            "clustered_utterances": self.clustered_utterances,
            "noise_singletons": self.noise_singletons,
            "clusters": [c.to_dict() for c in self.clusters],
            "suggested_specs": [s.to_dict() for s in self.suggested_specs()],
            "latency_ms": round(self.latency_ms, 3),
        }


class OpenIntentDiscoverer:
    """Zero-dependency pure-NumPy Open Intent Discovery engine over 256-D static embeddings.

    Clusters accumulated out-of-domain (`irrelevant_spans`) logs using dense cosine-graph
    community clustering + TF-IDF keyword naming to surface emerging user intents that do not
    yet exist in the workflow's `IntentSpec` catalog.
    """

    def __init__(self, scorer: Any) -> None:
        """Accepts any scorer exposing `encode_texts(texts) -> np.ndarray` (e.g. `OnnxIntentScorer`)."""
        self.scorer = scorer

    def discover(
        self,
        utterances: list[str],
        *,
        similarity_threshold: float = 0.45,
        min_cluster_size: int = 3,
        max_clusters: int = 20,
    ) -> DiscoveryReport:
        t0 = time.perf_counter()
        cleaned = [u.strip() for u in utterances if u and len(u.strip()) >= 3]
        n = len(cleaned)
        if n == 0:
            return DiscoveryReport(0, 0, 0, (), (time.perf_counter() - t0) * 1000.0)

        embs = self.scorer.encode_texts(cleaned)  # (N, D) L2-normalized float32
        sim = np.asarray(embs @ embs.T, dtype=np.float64)
        np.fill_diagonal(sim, 1.0)

        # Greedy density-seeded spherical clustering:
        # 1. Rank unassigned points by neighborhood density (count of neighbors >= similarity_threshold)
        # 2. Form cluster around densest medoid, then refine with centroid cosine check
        assigned = np.zeros(n, dtype=bool)
        raw_groups: list[list[int]] = []

        while True:
            unassigned_idx = np.where(~assigned)[0]
            if len(unassigned_idx) < min_cluster_size:
                break
            sub_sim = sim[np.ix_(unassigned_idx, unassigned_idx)]
            degrees = np.sum(sub_sim >= similarity_threshold, axis=1)
            best_local = int(np.argmax(degrees))
            if int(degrees[best_local]) < min_cluster_size:
                break

            seed = int(unassigned_idx[best_local])
            # Initial members strongly connected to seed
            members = [int(i) for i in unassigned_idx if sim[seed, i] >= similarity_threshold]
            # Centroid refinement: keep members aligned with group centroid (prevents chaining drift)
            centroid = embs[members].mean(axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-12:
                centroid = centroid / c_norm
                refined = [i for i in members if float(np.dot(embs[i], centroid)) >= max(similarity_threshold * 0.90, 0.35)]
                if len(refined) >= min_cluster_size:
                    members = refined
            if len(members) < min_cluster_size:
                assigned[seed] = True
                continue
            for m in members:
                assigned[m] = True
            raw_groups.append(members)
            if len(raw_groups) >= max_clusters:
                break

        # Build corpus DF for crisp TF-IDF cluster keyword extraction
        doc_tokens: list[list[str]] = [
            [tok for tok in _TOKEN_RE.findall(txt.lower()) if tok not in _STOPWORDS and not tok.isdigit()]
            for txt in cleaned
        ]
        df: Counter[str] = Counter()
        for toks in doc_tokens:
            for tok in set(toks):
                df[tok] += 1

        clusters: list[DiscoveredIntentCluster] = []
        used_keys: set[str] = set()
        raw_groups.sort(key=lambda g: -len(g))

        for cid, members in enumerate(raw_groups, start=1):
            c_embs = embs[members]
            centroid = c_embs.mean(axis=0)
            c_norm = float(np.linalg.norm(centroid))
            centroid = centroid / c_norm if c_norm > 1e-12 else centroid

            sims_to_c = c_embs @ centroid
            rep_local = int(np.argmax(sims_to_c))
            rep_text = cleaned[members[rep_local]]
            cohesion = float(np.mean(sims_to_c))

            # TF-IDF top keywords inside this cluster
            tf: Counter[str] = Counter()
            for idx in members:
                tf.update(doc_tokens[idx])
            scored_kw = sorted(
                tf.items(),
                key=lambda kv: -(kv[1] * (math.log((n + 1.0) / (df[kv[0]] + 1.0)) + 1.0)),
            )
            top_kw = tuple(k for k, _ in scored_kw[:4])

            base_key = "_".join(top_kw[:2]) if len(top_kw) >= 2 else (top_kw[0] if top_kw else f"discovered_{cid}")
            base_key = f"discovered_{base_key}" if not base_key.startswith("discovered_") else base_key
            key = base_key
            suffix = 2
            while key in used_keys:
                key = f"{base_key}_{suffix}"
                suffix += 1
            used_keys.add(key)

            label = " ".join(w.capitalize() for w in top_kw[:3]) if top_kw else f"Discovered Intent {cid}"
            clusters.append(
                DiscoveredIntentCluster(
                    cluster_id=cid,
                    size=len(members),
                    suggested_key=key,
                    suggested_label=label,
                    representative_utterance=rep_text,
                    top_keywords=top_kw,
                    cohesion_score=cohesion,
                    utterances=tuple(cleaned[i] for i in members),
                )
            )

        clustered_count = sum(c.size for c in clusters)
        return DiscoveryReport(
            total_utterances=n,
            clustered_utterances=clustered_count,
            noise_singletons=n - clustered_count,
            clusters=tuple(clusters),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

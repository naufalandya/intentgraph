from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass

from intentgraph.domain.models import (
    DependencyEdge,
    DependencyType,
    ExecutionWave,
    IntentSpec,
    IntentStatus,
    TrackedIntent,
)

AUTH_NODE_KEY = "verify_identity"

_EDGE_STRENGTH = {
    DependencyType.AUTH_GATE: 4,
    DependencyType.SCHEMA_PREREQ: 3,
    DependencyType.DISCOURSE_CONDITIONAL: 2,
    DependencyType.DISCOURSE_SEQUENTIAL: 1,
}


@dataclass(frozen=True)
class ScheduleResult:
    ordered_plan: tuple[TrackedIntent, ...]
    execution_waves: tuple[ExecutionWave, ...]
    edges: tuple[DependencyEdge, ...]
    mutex_conflicts: tuple[tuple[str, str], ...]
    cycles_broken: tuple[tuple[str, str], ...]


class PriorityDAGScheduler:
    """Deterministic Lexicographic Topological Sort (Kahn's Algorithm + Priority Heap) for multi-intent DAGs.

    Guarantees:
    - Zero dependency violations (safety/auth gates, schema prerequisites, and conditional edges respected).
    - Cycle safety (breaks lowest-strength discourse edge if a cycle is detected).
    - Deterministic multi-tier ordering:
        1. Safety / Auth / Priority Tier (`0` = safety/auth, `1` = urgent, `2` = standard, `3` = low)
        2. Emotional Urgency (`negative` sentiment boosted ahead of neutral/positive within same tier)
        3. Read/Grounding before Irreversible Mutation (`is_mutating=False` before `is_mutating=True`)
        4. Critical-Path Depth (nodes unblocking the most downstream tasks execute earlier)
        5. Explicit User Priority (`pertama`, `prioritasin`, etc.)
        6. Mention Order in Utterance
    - Parallel Execution Wave partitioning (`Wave 0`, `Wave 1`, ...).
    """

    def schedule(
        self,
        nodes: dict[str, TrackedIntent],
        specs_by_key: dict[str, IntentSpec],
        discourse_edges: list[DependencyEdge],
        *,
        auth_verified: bool = False,
    ) -> ScheduleResult:
        active_nodes: dict[str, TrackedIntent] = {
            k: n
            for k, n in nodes.items()
            if n.status not in {IntentStatus.CANCELLED, IntentStatus.COMPLETED, IntentStatus.SKIPPED}
        }
        if not active_nodes:
            return ScheduleResult((), (), (), (), ())

        edge_map: dict[tuple[str, str], DependencyEdge] = {}

        def _add_edge(e: DependencyEdge) -> None:
            if e.source == e.target:
                return
            if e.source not in active_nodes or e.target not in active_nodes:
                return
            pair = (e.source, e.target)
            existing = edge_map.get(pair)
            if existing is None:
                edge_map[pair] = e
            else:
                merged_cond = e.condition or existing.condition
                best_type = e.edge_type if _EDGE_STRENGTH[e.edge_type] > _EDGE_STRENGTH[existing.edge_type] else existing.edge_type
                edge_map[pair] = DependencyEdge(e.source, e.target, best_type, condition=merged_cond)

        # 1. Auto-inject synthetic auth gate when any active intent requires authentication
        auth_targets = [
            k
            for k in active_nodes
            if k in specs_by_key and specs_by_key[k].requires_auth and not auth_verified
        ]
        if auth_targets and AUTH_NODE_KEY not in active_nodes:
            auth_node = TrackedIntent(
                intent_key=AUTH_NODE_KEY,
                label="Verify Identity / Auth Gate",
                status=IntentStatus.READY,
                confidence=1.0,
                sentiment="neutral",
                source_spans=["[auto-injected security gate]"],
                synthetic=True,
                mention_order=-1,
                explicit_priority_rank=-1,
            )
            active_nodes[AUTH_NODE_KEY] = auth_node
            nodes[AUTH_NODE_KEY] = auth_node
        for tgt in auth_targets:
            _add_edge(DependencyEdge(AUTH_NODE_KEY, tgt, DependencyType.AUTH_GATE))

        # 2. Schema-declared prerequisites (`depends_on`)
        for key in list(active_nodes.keys()):
            spec = specs_by_key.get(key)
            if not spec:
                continue
            for dep in spec.depends_on:
                # Only enforce edge if prerequisite is active (not already completed in earlier turn)
                if dep in active_nodes:
                    _add_edge(DependencyEdge(dep, key, DependencyType.SCHEMA_PREREQ))

        # 3. Utterance-inferred discourse edges (sequential / conditional)
        # Safety Preemption Invariant: a soft DISCOURSE_SEQUENTIAL connector ("lalu", "terus")
        # must NEVER delay a Safety/Emergency or Urgent intent (priority_tier <= 1) behind a lower-priority node.
        for de in discourse_edges:
            if de.edge_type == DependencyType.DISCOURSE_SEQUENTIAL:
                src_spec = specs_by_key.get(de.source)
                tgt_spec = specs_by_key.get(de.target)
                src_tier = src_spec.priority_tier if src_spec else 2
                tgt_tier = tgt_spec.priority_tier if tgt_spec else 2
                if tgt_tier <= 1 and src_tier > tgt_tier:
                    continue
            _add_edge(de)

        # 4. Detect mutual exclusion conflicts (`mutex_with`)
        mutex_pairs: set[tuple[str, str]] = set()
        for k, spec in specs_by_key.items():
            if k not in active_nodes:
                continue
            for other in spec.mutex_with:
                if other in active_nodes and other != k:
                    pair = (min(k, other), max(k, other))
                    mutex_pairs.add(pair)

        # 5. Break any cycles safely by dropping weakest discourse edge inside a cycle
        cycles_broken: list[tuple[str, str]] = []
        while True:
            cycle_edges = self._find_cycle_edges(active_nodes.keys(), edge_map)
            if not cycle_edges:
                break
            # Pick weakest edge in cycle to break (never break AUTH_GATE if avoidable)
            weakest = min(cycle_edges, key=lambda e: (_EDGE_STRENGTH[e.edge_type], e.source, e.target))
            del edge_map[(weakest.source, weakest.target)]
            cycles_broken.append((weakest.source, weakest.target))

        final_edges = sorted(edge_map.values(), key=lambda e: (e.source, e.target))

        # Build adjacency & in-degree
        adj: dict[str, list[str]] = defaultdict(list)
        parents: dict[str, list[DependencyEdge]] = defaultdict(list)
        indeg: dict[str, int] = {k: 0 for k in active_nodes}
        for e in final_edges:
            adj[e.source].append(e.target)
            parents[e.target].append(e)
            indeg[e.target] += 1

        # 6. Compute critical-path downstream depth (longest path from u to any sink)
        memo_depth: dict[str, int] = {}

        def _depth(u: str) -> int:
            if u in memo_depth:
                return memo_depth[u]
            if not adj[u]:
                memo_depth[u] = 0
            else:
                memo_depth[u] = 1 + max(_depth(v) for v in adj[u])
            return memo_depth[u]

        for k in active_nodes:
            _depth(k)

        # 7. Priority key function for Kahn's Min-Heap
        def _priority_tuple(k: str) -> tuple[int, int, int, int, int, int, str]:
            node = active_nodes[k]
            spec = specs_by_key.get(k)
            if node.synthetic or k == AUTH_NODE_KEY:
                safety_tier = 0
                is_mut = 0
            else:
                safety_tier = spec.priority_tier if spec else 2
                is_mut = 1 if (spec and spec.is_mutating) else 0

            # Negative sentiment boosts urgency within same safety tier
            if node.sentiment == "negative" or safety_tier <= 1:
                urgency_tier = 0
            elif node.sentiment == "neutral":
                urgency_tier = 1
            else:
                urgency_tier = 2

            exp_rank = node.explicit_priority_rank if node.explicit_priority_rank is not None else 999
            return (
                safety_tier,
                urgency_tier,
                is_mut,
                -memo_depth[k],
                exp_rank,
                node.mention_order,
                k,
            )

        # 8. Lexicographic Kahn's Topological Sort
        heap: list[tuple[tuple[int, int, int, int, int, int, str], str]] = []
        for k, deg in indeg.items():
            if deg == 0:
                heapq.heappush(heap, (_priority_tuple(k), k))

        ordered_keys: list[str] = []
        while heap:
            prio, u = heapq.heappop(heap)
            active_nodes[u].priority_score = prio[:6]
            ordered_keys.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(heap, (_priority_tuple(v), v))

        # 9. Compute parallel execution wave index (longest path from any root)
        wave_idx: dict[str, int] = {}
        for u in ordered_keys:
            if not parents[u]:
                wave_idx[u] = 0
            else:
                wave_idx[u] = 1 + max(wave_idx[e.source] for e in parents[u])

        waves_bucket: dict[int, list[str]] = defaultdict(list)
        ordered_plan: list[TrackedIntent] = []
        for rank, k in enumerate(ordered_keys, start=1):
            node = active_nodes[k]
            node.execution_rank = rank
            node.wave_index = wave_idx[k]
            blockers = [e.source for e in parents[k]]
            node.blocked_by = blockers
            cond_edges = [e.condition for e in parents[k] if e.condition]
            if cond_edges:
                node.condition = cond_edges[0]

            # Derive runtime lifecycle status cleanly without clobbering FAILED / IN_PROGRESS
            if node.status not in {IntentStatus.FAILED, IntentStatus.IN_PROGRESS}:
                if blockers:
                    node.status = IntentStatus.BLOCKED
                elif node.missing_slots:
                    node.status = IntentStatus.WAITING_SLOTS
                else:
                    node.status = IntentStatus.READY

            # Human-readable deterministic scheduling explainability
            spec_k = specs_by_key.get(k)
            tier_val = 0 if (node.synthetic or k == AUTH_NODE_KEY) else (spec_k.priority_tier if spec_k else 2)
            reasons = [f"tier={tier_val}", f"wave={wave_idx[k]}"]
            if node.synthetic or k == AUTH_NODE_KEY:
                reasons.append("auto_auth_gate")
            if node.sentiment == "negative":
                reasons.append("urgent_negative_sentiment")
            if memo_depth[k] > 0:
                reasons.append(f"critical_path_depth={memo_depth[k]}")
            if node.explicit_priority_rank is not None and node.explicit_priority_rank >= 0:
                reasons.append(f"explicit_rank={node.explicit_priority_rank}")
            if blockers:
                blk_str = ",".join(blockers)
                if node.condition:
                    reasons.append(f"blocked_by=[{blk_str}](if:{node.condition})")
                else:
                    reasons.append(f"blocked_by=[{blk_str}]")
            node.rank_reason = "; ".join(reasons)

            waves_bucket[wave_idx[k]].append(k)
            ordered_plan.append(node)

        waves = tuple(
            ExecutionWave(
                wave_index=w,
                intent_keys=tuple(keys),
                parallelizable=len(keys) > 1,
            )
            for w, keys in sorted(waves_bucket.items())
        )

        return ScheduleResult(
            ordered_plan=tuple(ordered_plan),
            execution_waves=waves,
            edges=tuple(final_edges),
            mutex_conflicts=tuple(sorted(mutex_pairs)),
            cycles_broken=tuple(cycles_broken),
        )

    @staticmethod
    def _find_cycle_edges(
        node_keys,
        edge_map: dict[tuple[str, str], DependencyEdge],
    ) -> list[DependencyEdge]:
        adj: dict[str, list[str]] = defaultdict(list)
        for src, dst in edge_map:
            adj[src].append(dst)

        color: dict[str, int] = {k: 0 for k in node_keys}  # 0=white, 1=gray, 2=black
        parent: dict[str, str | None] = {}

        for start in node_keys:
            if color[start] != 0:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            color[start] = 1
            parent[start] = None
            while stack:
                u, idx = stack[-1]
                nbrs = adj[u]
                if idx < len(nbrs):
                    stack[-1] = (u, idx + 1)
                    v = nbrs[idx]
                    if color[v] == 0:
                        color[v] = 1
                        parent[v] = u
                        stack.append((v, 0))
                    elif color[v] == 1:
                        # Found back-edge u -> v; reconstruct cycle edges
                        cyc = [edge_map[(u, v)]]
                        cur = u
                        while cur != v and cur is not None:
                            prev = parent.get(cur)
                            if prev is None:
                                break
                            cyc.append(edge_map[(prev, cur)])
                            cur = prev
                        return cyc
                else:
                    color[u] = 2
                    stack.pop()
        return []

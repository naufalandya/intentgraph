from __future__ import annotations

import random

import pytest

from intentgraph import (
    AUTH_NODE_KEY,
    DependencyEdge,
    DependencyType,
    IntentSpec,
    IntentStatus,
    PriorityDAGScheduler,
    TrackedIntent,
)


def _node(key: str, *, sentiment: str = "neutral", mention: int = 1, exp_rank: int | None = None) -> TrackedIntent:
    return TrackedIntent(
        intent_key=key,
        label=key,
        status=IntentStatus.READY,
        confidence=0.9,
        sentiment=sentiment,
        mention_order=mention,
        explicit_priority_rank=exp_rank,
    )


def test_auto_injects_auth_gate_before_requires_auth_intent() -> None:
    specs = {
        "cek_promo": IntentSpec("cek_promo", priority_tier=3),
        "ganti_alamat": IntentSpec("ganti_alamat", priority_tier=2, requires_auth=True, is_mutating=True),
    }
    nodes = {"cek_promo": _node("cek_promo", mention=1), "ganti_alamat": _node("ganti_alamat", mention=2)}
    res = PriorityDAGScheduler().schedule(nodes, specs, [], auth_verified=False)

    order = [n.intent_key for n in res.ordered_plan]
    assert order[0] == AUTH_NODE_KEY
    assert order.index(AUTH_NODE_KEY) < order.index("ganti_alamat")
    assert nodes["ganti_alamat"].status == IntentStatus.BLOCKED
    assert AUTH_NODE_KEY in nodes["ganti_alamat"].blocked_by

    # When already authenticated, no synthetic auth node is injected
    nodes2 = {"cek_promo": _node("cek_promo", mention=1), "ganti_alamat": _node("ganti_alamat", mention=2)}
    res2 = PriorityDAGScheduler().schedule(nodes2, specs, [], auth_verified=True)
    assert AUTH_NODE_KEY not in [n.intent_key for n in res2.ordered_plan]


def test_priority_tiers_safety_then_urgent_negative_then_read_before_mutate() -> None:
    specs = {
        "cek_promo": IntentSpec("cek_promo", priority_tier=3, is_mutating=False),
        "ganti_email": IntentSpec("ganti_email", priority_tier=2, is_mutating=True),
        "cek_stok": IntentSpec("cek_stok", priority_tier=2, is_mutating=False),
        "komplain": IntentSpec("komplain", priority_tier=1, is_mutating=False),
        "blokir_kartu": IntentSpec("blokir_kartu", priority_tier=0, is_mutating=True),
    }
    nodes = {
        "cek_promo": _node("cek_promo", mention=1),
        "ganti_email": _node("ganti_email", mention=2),
        "cek_stok": _node("cek_stok", mention=3),
        "komplain": _node("komplain", sentiment="negative", mention=4),
        "blokir_kartu": _node("blokir_kartu", sentiment="negative", mention=5),
    }
    res = PriorityDAGScheduler().schedule(nodes, specs, [], auth_verified=True)
    order = [n.intent_key for n in res.ordered_plan]
    assert order == ["blokir_kartu", "komplain", "cek_stok", "ganti_email", "cek_promo"]


def test_critical_path_depth_prioritizes_root_unblocking_longest_chain() -> None:
    specs = {
        "leaf_solo": IntentSpec("leaf_solo", priority_tier=2),
        "chain_a": IntentSpec("chain_a", priority_tier=2),
        "chain_b": IntentSpec("chain_b", priority_tier=2, depends_on=("chain_a",)),
        "chain_c": IntentSpec("chain_c", priority_tier=2, depends_on=("chain_b",)),
    }
    nodes = {
        "leaf_solo": _node("leaf_solo", mention=1),
        "chain_a": _node("chain_a", mention=2),
        "chain_b": _node("chain_b", mention=3),
        "chain_c": _node("chain_c", mention=4),
    }
    res = PriorityDAGScheduler().schedule(nodes, specs, [], auth_verified=True)
    order = [n.intent_key for n in res.ordered_plan]
    assert order[0] == "chain_a"  # depth=2 beats leaf_solo depth=0 despite later mention!
    assert len(res.execution_waves) == 3
    assert set(res.execution_waves[0].intent_keys) == {"chain_a", "leaf_solo"}
    assert res.execution_waves[0].parallelizable is True
    assert res.execution_waves[1].intent_keys == ("chain_b",)
    assert res.execution_waves[2].intent_keys == ("chain_c",)


def test_detects_mutex_conflicts_and_breaks_cycles_preserving_strong_edges() -> None:
    specs = {
        "cancel_order": IntentSpec("cancel_order", priority_tier=2, mutex_with=("expedite_shipping",)),
        "expedite_shipping": IntentSpec("expedite_shipping", priority_tier=2, mutex_with=("cancel_order",)),
        "cek_resi": IntentSpec("cek_resi", priority_tier=2),
        "refund": IntentSpec("refund", priority_tier=2, depends_on=("cek_resi",)),
    }
    nodes = {k: _node(k, mention=i) for i, k in enumerate(specs, start=1)}
    # Introduce a contradictory sequential discourse edge refund -> cek_resi creating a cycle!
    bad_edges = [DependencyEdge("refund", "cek_resi", DependencyType.DISCOURSE_SEQUENTIAL)]
    res = PriorityDAGScheduler().schedule(nodes, specs, bad_edges, auth_verified=True)

    assert ("cancel_order", "expedite_shipping") in res.mutex_conflicts
    assert ("refund", "cek_resi") in res.cycles_broken
    order = [n.intent_key for n in res.ordered_plan]
    assert order.index("cek_resi") < order.index("refund")


def test_soft_sequential_connector_cannot_delay_safety_tier0_behind_low_priority() -> None:
    specs = {
        "cek_promo": IntentSpec("cek_promo", priority_tier=3),
        "blokir_kartu": IntentSpec("blokir_kartu", priority_tier=0, is_mutating=True),
    }
    nodes = {"cek_promo": _node("cek_promo", mention=1), "blokir_kartu": _node("blokir_kartu", mention=2)}
    # User said "Cek promo bulan ini, lalu blokir kartu debit saya yang hilang"
    soft_seq = [DependencyEdge("cek_promo", "blokir_kartu", DependencyType.DISCOURSE_SEQUENTIAL)]
    res = PriorityDAGScheduler().schedule(nodes, specs, soft_seq, auth_verified=True)
    order = [n.intent_key for n in res.ordered_plan]
    assert order == ["blokir_kartu", "cek_promo"]


@pytest.mark.parametrize("seed", range(50))
def test_random_10_intent_dags_guarantee_zero_dependency_violations(seed: int) -> None:
    """Property test: across 50 random 10-intent graphs (including cycles + auth gates),
    every surviving DAG edge (u -> v) MUST have rank(u) < rank(v) and wave(u) < wave(v)."""
    rng = random.Random(seed)
    keys = [f"intent_{i}" for i in range(10)]
    specs: dict[str, IntentSpec] = {}
    nodes: dict[str, TrackedIntent] = {}
    for i, k in enumerate(keys):
        deps = tuple(keys[j] for j in range(i) if rng.random() < 0.25)
        specs[k] = IntentSpec(
            key=k,
            priority_tier=rng.randint(0, 3),
            depends_on=deps,
            requires_auth=(rng.random() < 0.2),
            is_mutating=(rng.random() < 0.4),
        )
        nodes[k] = _node(k, sentiment=rng.choice(["negative", "neutral", "positive"]), mention=i + 1)

    # Also inject 2 random discourse edges (may create cycles!)
    d_edges = [
        DependencyEdge(
            rng.choice(keys),
            rng.choice(keys),
            rng.choice([DependencyType.DISCOURSE_SEQUENTIAL, DependencyType.DISCOURSE_CONDITIONAL]),
        )
        for _ in range(2)
    ]

    res = PriorityDAGScheduler().schedule(nodes, specs, d_edges, auth_verified=False)
    rank_of = {n.intent_key: n.execution_rank for n in res.ordered_plan}
    wave_of = {n.intent_key: n.wave_index for n in res.ordered_plan}

    assert len(rank_of) == len([n for n in nodes.values()])
    for edge in res.edges:
        assert rank_of[edge.source] < rank_of[edge.target], f"Violated rank on {edge}"
        assert wave_of[edge.source] < wave_of[edge.target], f"Violated wave on {edge}"

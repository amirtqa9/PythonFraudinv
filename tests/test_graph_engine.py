import os
import random
import subprocess
import sys

import networkx as nx

from models.graph_engine import FraudGraphEngine, _canonical_cycle


def add_edges(engine, edges, amount=9500.0, ip="10.0.0.1"):
    for i, (u, v) in enumerate(edges):
        engine.add_transaction({
            "transaction_id": f"t{len(engine.transactions)}", "sender_id": u, "receiver_id": v,
            "amount": amount, "timestamp": i, "sender_ip": ip, "receiver_ip": ip,
        })


def cycles(engine):
    return {k[1] for k in engine._candidates if k[0] == "cycle"}


def ring(n, prefix="R"):
    nodes = [f"{prefix}{i}" for i in range(n)]
    return nodes, [(nodes[i], nodes[(i + 1) % n]) for i in range(n)]


def test_ring_is_detected_when_last_edge_closes_it():
    engine = FraudGraphEngine()
    nodes, edges = ring(5)
    add_edges(engine, edges[:-1])
    assert cycles(engine) == set()
    assert not engine.is_circle_member("R0")
    add_edges(engine, edges[-1:])
    assert cycles(engine) == {tuple(nodes)}
    assert all(engine.is_circle_member(n) for n in nodes)


def test_chain_without_return_edge_is_not_a_ring():
    engine = FraudGraphEngine()
    add_edges(engine, [("A", "B"), ("B", "C"), ("C", "D"), ("D", "E")])
    assert cycles(engine) == set()
    assert engine.fraud_circles == []


def test_mule_fan_out_fan_in_has_no_cycle_until_money_returns():
    engine = FraudGraphEngine()
    mules = [f"M{i}" for i in range(4)]
    add_edges(engine, [("SRC", m) for m in mules] + [(m, "COL") for m in mules])
    assert cycles(engine) == set()
    # The collector sends money back to the source: one 3-cycle per mule.
    add_edges(engine, [("COL", "SRC")])
    assert cycles(engine) == {("COL", "SRC", m) for m in mules}


def test_two_node_loop_is_a_round_trip_not_a_cycle():
    engine = FraudGraphEngine()
    add_edges(engine, [("A", "B"), ("B", "A")], amount=20000)
    assert cycles(engine) == set()
    circle = engine.get_fraud_circles_for_account("A")[0]
    assert circle["detection_method"] == "roundtrip" and circle["members"] == ["A", "B"]


def test_cycle_longer_than_limit_is_not_a_cycle_candidate():
    engine = FraudGraphEngine(max_cycle_length=8)
    _, edges = ring(9)
    add_edges(engine, edges)
    assert cycles(engine) == set()
    # It is still one small strongly connected component.
    assert any(k[0] == "scc" for k in engine._candidates)


def test_repeat_payments_on_existing_pair_do_not_add_cycles():
    engine = FraudGraphEngine()
    _, edges = ring(3)
    add_edges(engine, edges)
    before = set(engine._candidates)
    add_edges(engine, edges * 3)
    assert set(engine._candidates) == before


def test_canonical_cycle_rotation_keeps_direction():
    assert _canonical_cycle(["C", "A", "B"]) == ("A", "B", "C")
    assert _canonical_cycle(["B", "A", "C"]) == ("A", "C", "B")


def test_incremental_cycles_match_networkx_on_random_graphs():
    for seed in range(5):
        rng = random.Random(seed)
        nodes = [f"N{i}" for i in range(12)]
        edges = [tuple(rng.sample(nodes, 2)) for _ in range(30)]
        engine = FraudGraphEngine(max_cycle_length=6, max_cycles_per_edge=10_000)
        add_edges(engine, edges)
        expected = {
            _canonical_cycle(c)
            for c in nx.simple_cycles(nx.DiGraph(edges), length_bound=6) if len(c) >= 3
        }
        assert cycles(engine) == expected


def test_detection_does_not_depend_on_hash_seed():
    code = (
        "import random; from models.graph_engine import FraudGraphEngine\n"
        "rng = random.Random(3); nodes = [f'N{i}' for i in range(40)]\n"
        "e = FraudGraphEngine(max_cycles_per_edge=5)\n"
        "for i in range(300):\n"
        "    u, v = rng.sample(nodes, 2)\n"
        "    e.add_transaction({'transaction_id': str(i), 'sender_id': u, 'receiver_id': v,"
        " 'amount': rng.uniform(1, 2e4), 'timestamp': i})\n"
        "print(sorted(e._candidates), [c['circle_id'] for c in e.fraud_circles])\n"
    )
    outputs = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                       env={"PYTHONHASHSEED": seed, "PATH": ""},
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).stdout
        for seed in ("0", "1", "123")
    }
    assert len(outputs) == 1

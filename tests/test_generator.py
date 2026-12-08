import json
from collections import defaultdict

import pytest

from generator import transaction_generator as tg
from generator.transaction_generator import PATTERNS, TransactionGenerator, to_payload
from models.schemas import Transaction


@pytest.fixture(scope="module")
def data():
    return TransactionGenerator(seed=11).generate_dataset(500, 2)


def by_pattern(data):
    groups = defaultdict(list)
    for tx in data.transactions:
        groups[tx["fraud_pattern"]].append(tx)
    return groups


def test_every_payload_validates_against_the_api_schema(data):
    for tx in data.transactions:
        body = to_payload(tx)
        assert "recipient_id" not in body and "is_fraud" not in body
        Transaction(**body)  # extra fields are forbidden, so this checks names too


def test_uses_the_real_api_route():
    assert tg.TRANSACTIONS_ENDPOINT == "/api/v1/transactions"


def test_same_seed_same_data_different_seed_different_data():
    a = TransactionGenerator(seed=3).generate_dataset(200, 1).transactions
    b = TransactionGenerator(seed=3).generate_dataset(200, 1).transactions
    c = TransactionGenerator(seed=4).generate_dataset(200, 1).transactions
    assert a == b
    assert a != c


def test_all_six_patterns_are_generated(data):
    assert set(by_pattern(data)) == set(PATTERNS)


def test_transactions_are_time_ordered_with_sequential_ids(data):
    times = [t["timestamp"] for t in data.transactions]
    assert times == sorted(times)
    assert data.transactions[0]["transaction_id"] == "TX_11_000001"


def test_labels_are_consistent(data):
    labels = data.account_labels
    for tx in data.transactions:
        assert tx["is_fraud"] == (tx["fraud_pattern"] != "legitimate")
        if not tx["is_fraud"]:
            assert labels[tx["sender_id"]] == labels[tx["receiver_id"]] == "legitimate"
    prefixes = {"RING1": "circular", "RING2": "layering", "MULE": "layering",
                "RING3": "structuring", "RTRIP": "round_trip", "DROP": "rapid_fire",
                "LEGIT": "legitimate", "MERCH": "legitimate", "EMPLOYER": "legitimate"}
    for account, label in labels.items():
        assert prefixes[account.split("_")[0]] == label


def test_circular_pattern_forms_closed_rings(data):
    edges = {(t["sender_id"], t["receiver_id"]) for t in by_pattern(data)["circular"]}
    for sender, _ in edges:
        # Following the ring from any member gets back to it in 5 hops.
        node = sender
        for _ in range(5):
            node = next(v for u, v in edges if u == node)
        assert node == sender


def test_layering_goes_source_to_mules_to_collector(data):
    for tx in by_pattern(data)["layering"]:
        s, r = tx["sender_id"], tx["receiver_id"]
        assert (s.startswith("RING2") and r.startswith("MULE")) or \
            (s.startswith("MULE") and r.startswith("RING2"))


def test_structuring_amounts_are_just_below_10k(data):
    assert all(9000 <= t["amount"] < 10000 for t in by_pattern(data)["structuring"])


def test_round_trips_return_most_of_the_money(data):
    txs = by_pattern(data)["round_trip"]
    out = sum(t["amount"] for t in txs if t["sender_id"] < t["receiver_id"])
    back = sum(t["amount"] for t in txs if t["sender_id"] > t["receiver_id"])
    assert 0.9 < back / out < 1.0


def test_rapid_fire_is_a_burst_from_a_hijacked_legit_account(data):
    bursts = defaultdict(list)
    for t in by_pattern(data)["rapid_fire"]:
        assert t["sender_id"].startswith("LEGIT") and t["receiver_id"].startswith("DROP")
        bursts[t["sender_id"]].append(t["timestamp"])
    for times in bursts.values():
        assert len(times) >= 8
        assert max(times) - min(times) < tg.timedelta(minutes=10)


def test_dry_run_writes_labelled_jsonl_and_sends_nothing(tmp_path, monkeypatch):
    def fail(*a, **k):
        raise AssertionError("dry run must not send")
    monkeypatch.setattr(tg.requests, "post", fail)
    monkeypatch.setattr(tg.requests, "get", fail)
    out = tmp_path / "data.jsonl"
    assert tg.main(["--seed", "1", "--legit", "100", "--instances", "1",
                    "--dry-run", "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows and {"is_fraud", "fraud_pattern", "receiver_id"} <= set(rows[0])
    assert json.loads((tmp_path / "data.accounts.json").read_text())


def test_send_posts_each_transaction_to_the_api(monkeypatch):
    calls = []

    class Resp:
        def __init__(self, body):
            self.body = body

        def raise_for_status(self):
            pass

        def json(self):
            return self.body

    monkeypatch.setattr(tg.requests, "get", lambda url, timeout: Resp({}))

    def post(url, json, timeout):
        calls.append((url, json))
        return Resp({"risk_level": "LOW"})
    monkeypatch.setattr(tg.requests, "post", post)

    gen = TransactionGenerator(api_url="http://api:8000/", seed=2)
    data = gen.generate_dataset(50, 1)
    levels = gen.send(data)
    assert levels == {"LOW": len(data.transactions)}
    assert {url for url, _ in calls} == {"http://api:8000/api/v1/transactions"}
    assert all("receiver_id" in body and "is_fraud" not in body for _, body in calls)

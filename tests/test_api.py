import pytest
from fastapi.testclient import TestClient

import api.main as api_main

TX = {
    "transaction_id": "tx-1",
    "sender_id": "alice",
    "receiver_id": "bob",
    "amount": 120.0,
    "timestamp": "2026-01-01T10:00:00Z",
    "transaction_type": "transfer",
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("FRAUD_DB_PATH", raising=False)
    with TestClient(api_main.app) as c:
        yield c


def test_score_route_accepts_receiver_id(client):
    r = client.post("/api/v1/transactions", json=TX)
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == "tx-1"
    assert body["risk_level"] == "LOW"
    assert set(body["component_scores"]) == {"circle_membership", "account_risk",
                                              "transaction_anomaly", "velocity",
                                              "network_structure"}


def test_old_generator_route_does_not_exist(client):
    assert client.post("/api/v1/transactions/score", json=TX).status_code in (404, 405)


def test_recipient_id_is_rejected(client):
    bad = {k: v for k, v in TX.items() if k != "receiver_id"} | {"recipient_id": "bob"}
    r = client.post("/api/v1/transactions", json=bad)
    assert r.status_code == 422
    fields = {e["loc"][-1] for e in r.json()["detail"]}
    assert {"receiver_id", "recipient_id"} <= fields


@pytest.mark.parametrize("change", [{"amount": 0}, {"amount": -5}, {"timestamp": "not a date"},
                                    {"transaction_type": "teleport"}])
def test_bad_payloads_are_rejected(client, change):
    assert client.post("/api/v1/transactions", json=TX | change).status_code == 422


def test_batch_scores_in_order_and_finds_ring(client):
    ring = ["A", "B", "C"]
    batch = [TX | {"transaction_id": f"r{i}", "sender_id": ring[i], "receiver_id": ring[(i + 1) % 3],
                   "amount": 9500, "sender_ip": "10.0.0.1", "receiver_ip": "10.0.0.1"}
             for i in range(3)]
    r = client.post("/api/v1/transactions/batch", json=batch)
    assert r.status_code == 200
    flags = [x["is_fraud_circle_member"] for x in r.json()]
    assert flags == [False, False, True]
    assert client.get("/api/v1/circles").json()
    assert client.get("/api/v1/accounts/A/risk").json()["is_circle_member"] is True
    stats = client.get("/api/v1/graph/stats").json()
    assert stats["total_transactions"] == 3 and stats["detected_circles"] >= 1


def test_duplicate_transaction_id_is_rejected(client):
    assert client.post("/api/v1/transactions", json=TX).status_code == 200
    assert client.post("/api/v1/transactions", json=TX).status_code == 409
    batch = [TX | {"transaction_id": "x"}, TX | {"transaction_id": "x"}]
    assert client.post("/api/v1/transactions/batch", json=batch).status_code == 409
    assert client.get("/api/v1/health").json()["transactions_processed"] == 1


def test_cors_settings():
    assert api_main.cors_settings(None) is None
    assert api_main.cors_settings("") is None
    wildcard = api_main.cors_settings("*")
    assert wildcard["allow_origins"] == ["*"] and wildcard["allow_credentials"] is False
    explicit = api_main.cors_settings("https://a.example, https://b.example")
    assert explicit["allow_origins"] == ["https://a.example", "https://b.example"]
    assert explicit["allow_credentials"] is True


def test_no_cors_headers_by_default(client):
    r = client.get("/api/v1/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_state_survives_restart_with_sqlite(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_DB_PATH", str(tmp_path / "fraud.db"))
    ring = ["A", "B", "C"]
    with TestClient(api_main.app) as c:
        for i in range(3):
            c.post("/api/v1/transactions", json=TX | {
                "transaction_id": f"r{i}", "sender_id": ring[i], "receiver_id": ring[(i + 1) % 3],
                "amount": 9500, "sender_ip": "10.0.0.1", "receiver_ip": "10.0.0.1"})
        before = c.get("/api/v1/circles").json()
    with TestClient(api_main.app) as c:
        assert c.get("/api/v1/health").json()["transactions_processed"] == 3
        assert c.get("/api/v1/circles").json() == before

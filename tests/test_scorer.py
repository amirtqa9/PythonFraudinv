from datetime import datetime, timezone

from models.fraud_scorer import FraudScorer, ScoringConfig
from models.graph_engine import FraudGraphEngine


def scorer(config=None):
    return FraudScorer(FraudGraphEngine(), config)


def names(result):
    return {i.indicator_name for i in result.indicators}


def test_small_payment_between_new_accounts_is_low(make_tx):
    result = scorer().score_transaction(make_tx("alice", "shop", 42.5))
    # Only the one-directional-flow account factor fires for a first payment.
    assert result.overall_fraud_score < 0.05
    assert result.risk_level == "LOW"
    assert result.indicators == []


def test_score_grows_with_amount(make_tx):
    scores = [scorer().score_transaction(make_tx("a", "b", amount)).overall_fraud_score
              for amount in (500, 12_000, 60_000)]
    assert scores[0] < scores[1] < scores[2]


def test_structuring_amount_is_flagged(make_tx):
    result = scorer().score_transaction(make_tx("a", "b", 9_500))
    assert "POSSIBLE_STRUCTURING" in names(result)
    assert result.component_scores["transaction_anomaly"] == 0.35


def test_amount_threshold_is_configurable(make_tx):
    result = scorer(ScoringConfig(very_high_amount=20_000)).score_transaction(make_tx("a", "b", 25_000))
    assert "VERY_HIGH_AMOUNT" in names(result)


def test_closing_a_ring_raises_the_score(make_tx):
    s = scorer()
    nodes = ["R0", "R1", "R2", "R3", "R4"]
    results = [s.score_transaction(make_tx(nodes[i], nodes[(i + 1) % 5], 9_500,
                                           sender_ip="10.0.0.1", receiver_ip="10.0.0.1"))
               for i in range(5)]
    first, closing = results[0], results[-1]
    assert not first.is_fraud_circle_member
    assert closing.is_fraud_circle_member
    assert "SHARED_FRAUD_CIRCLE" in names(closing)
    assert closing.overall_fraud_score > first.overall_fraud_score
    assert closing.component_scores["circle_membership"] > 0.3


def test_fan_out_counts_distinct_receivers_not_payments(make_tx):
    s = scorer(ScoringConfig(fan_threshold=5))
    for i in range(20):  # the same shop, 20 times
        result = s.score_transaction(make_tx("alice", "shop", 20, minute=i * 60))
    assert "HIGH_FAN_OUT" not in names(result)
    for i in range(6):   # six different people
        result = s.score_transaction(make_tx("bob", f"p{i}", 20, minute=i * 60))
    assert "HIGH_FAN_OUT" in names(result)


def test_velocity_burst_is_flagged(make_tx):
    s = scorer()
    for i in range(10):
        result = s.score_transaction(make_tx("victim", f"drop{i % 3}", 300, minute=i))
    assert "EXTREME_VELOCITY" in names(result)
    assert result.component_scores["velocity"] == 0.8


def test_risk_levels_follow_the_high_threshold():
    s = scorer(ScoringConfig(high_threshold=0.2))
    assert [s._get_risk_level(x) for x in (0.05, 0.1, 0.2, 0.7)] == ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    d = scorer()
    assert [d._get_risk_level(x) for x in (0.2, 0.25, 0.5, 0.75)] == ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def test_naive_and_aware_timestamps_can_be_mixed(make_tx):
    s = scorer()
    for i in range(3):
        s.score_transaction(make_tx("a", "b", 10))
    naive = make_tx("a", "b", 10)
    naive_body = naive.model_dump()
    naive_body["timestamp"] = datetime(2026, 1, 1, 0, 5)  # no tzinfo
    from models.schemas import Transaction
    tx = Transaction(**naive_body)
    assert tx.timestamp.tzinfo == timezone.utc
    s.score_transaction(tx)  # used to raise TypeError

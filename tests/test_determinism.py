from generator.transaction_generator import TransactionGenerator, to_payload
from models.fraud_scorer import FraudScorer
from models.graph_engine import FraudGraphEngine
from models.schemas import Transaction


def score_all(transactions):
    s = FraudScorer(FraudGraphEngine())
    return [s.score_transaction(Transaction(**to_payload(t))).model_dump() for t in transactions]


def test_same_input_gives_identical_scores():
    data = TransactionGenerator(seed=5).generate_dataset(400, 1)
    assert score_all(data.transactions) == score_all(data.transactions)


def test_ring_completed_mid_batch_is_caught(make_tx):
    """1,000 transactions in one batch, the ring closes at #600.

    With the old 30-second wall-clock throttle, detection ran on the first
    transaction only, so this ring was never seen inside the batch.
    """
    s = FraudScorer(FraudGraphEngine())
    ring = [f"RING1_{i:03d}" for i in range(5)]
    hops = {100: 0, 250: 1, 400: 2, 500: 3, 600: 4}
    results = {}
    for n in range(1000):
        if n in hops:
            i = hops[n]
            tx = make_tx(ring[i], ring[(i + 1) % 5], 9_400, sender_ip="10.0.0.9",
                         receiver_ip="10.0.0.9")
        else:
            tx = make_tx(f"LEGIT_{n % 37}", f"MERCH_{n % 5}", 25)
        results[n] = s.score_transaction(tx)
    assert not results[500].is_fraud_circle_member
    assert results[600].is_fraud_circle_member
    assert any(i.indicator_name == "SHARED_FRAUD_CIRCLE" for i in results[600].indicators)
    later = s.score_transaction(make_tx(ring[0], ring[1], 9_300))
    assert later.is_fraud_circle_member

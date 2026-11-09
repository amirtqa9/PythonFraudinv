import unittest
from datetime import datetime, timezone

from api import main as api_main
from models.schemas import Transaction, TransactionType


class FraudApiStartupTests(unittest.IsolatedAsyncioTestCase):
    async def test_lifespan_wires_scorer_to_graph(self):
        async with api_main.lifespan(api_main.app):
            self.assertIs(api_main.fraud_scorer.graph_engine, api_main.graph_engine)
            response = api_main.fraud_scorer.score_transaction(Transaction(
                transaction_id="tx-1",
                sender_id="account-a",
                receiver_id="account-b",
                amount=100.0,
                timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                transaction_type=TransactionType.TRANSFER,
            ))
            self.assertEqual(response.transaction_id, "tx-1")
            self.assertGreaterEqual(response.overall_fraud_score, 0.0)


if __name__ == "__main__":
    unittest.main()

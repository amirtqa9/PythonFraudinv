import os
import sys
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.schemas import Transaction  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def make_tx():
    """Build a Transaction; ``minute`` sets the time after T0."""
    counter = {"n": 0}

    def _make(sender, receiver, amount=100.0, minute=None, **extra):
        counter["n"] += 1
        n = counter["n"]
        return Transaction(
            transaction_id=extra.pop("transaction_id", f"tx-{n}"),
            sender_id=sender,
            receiver_id=receiver,
            amount=amount,
            timestamp=T0 + timedelta(minutes=n if minute is None else minute),
            transaction_type=extra.pop("transaction_type", "transfer"),
            **extra,
        )
    return _make

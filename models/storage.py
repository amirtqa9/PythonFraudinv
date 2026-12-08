"""Optional SQLite log of accepted transactions.

The graph lives in memory. If FRAUD_DB_PATH is set, every scored transaction
is also appended to SQLite and replayed on startup. Scoring is deterministic,
so replaying the same transactions in the same order rebuilds the same graph.
"""
import json
import sqlite3
from typing import Iterator


class TransactionStore:
    def __init__(self, path: str):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS transactions ("
            " seq INTEGER PRIMARY KEY AUTOINCREMENT,"
            " transaction_id TEXT NOT NULL,"
            " body TEXT NOT NULL)"
        )
        self.conn.commit()

    def append(self, transaction_json: str, transaction_id: str) -> None:
        self.conn.execute("INSERT INTO transactions (transaction_id, body) VALUES (?, ?)",
                          (transaction_id, transaction_json))
        self.conn.commit()

    def replay(self) -> Iterator[dict]:
        """Stored transactions in the order they were scored."""
        for (body,) in self.conn.execute("SELECT body FROM transactions ORDER BY seq"):
            yield json.loads(body)

    def close(self) -> None:
        self.conn.close()

"""Synthetic labelled transactions for the fraud API.

The data mixes normal activity with six patterns (the five fraud patterns are
labelled per transaction and per account):

  1. legitimate   - everyday payments to usual payees and shops, payroll,
                    friends paying each other back, the odd large purchase
  2. circular     - money goes round a ring A->B->C->D->E->A (RING1_*)
  3. layering     - one account fans out to mules, which fan in to a
                    collector (RING2_* source/collector, MULE_* in between)
  4. structuring  - several "smurfs" send amounts just under $10,000 to one
                    beneficiary (RING3_*)
  5. round_trip   - A sends B a large amount and B sends nearly all of it back
                    within a day (RTRIP_*)
  6. rapid_fire   - an account takeover: a real customer's account suddenly
                    sends a burst of transfers to drop accounts from a new
                    device and IP (DROP_* receive; the victim stays a LEGIT_*
                    account, only the burst transactions are fraud)

Everything comes from one seeded ``random.Random``, so a seed always gives the
same dataset.

    python -m generator --seed 7 --dry-run --out data.jsonl
    python -m generator --seed 7 --api-url http://localhost:8000
"""
import argparse
import json
import logging
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

PATTERNS = ("legitimate", "circular", "layering", "structuring", "round_trip", "rapid_fire")
FRAUD_PATTERNS = PATTERNS[1:]
TRANSACTIONS_ENDPOINT = "/api/v1/transactions"
BATCH_ENDPOINT = "/api/v1/transactions/batch"
LABEL_FIELDS = ("is_fraud", "fraud_pattern")


@dataclass
class Dataset:
    transactions: List[dict]                 # API payload fields + labels
    account_labels: Dict[str, str]           # account -> pattern ("legitimate" if clean)
    seed: Optional[int] = None
    meta: dict = field(default_factory=dict)


def to_payload(tx: dict) -> dict:
    """The API body for a generated transaction: labels removed, JSON-ready."""
    body = {k: v for k, v in tx.items() if k not in LABEL_FIELDS}
    if isinstance(body["timestamp"], datetime):
        body["timestamp"] = body["timestamp"].isoformat()
    return body


class TransactionGenerator:
    def __init__(
        self,
        api_url: str = "http://localhost:8000",
        seed: Optional[int] = None,
        n_legit_accounts: int = 200,
        n_merchants: int = 12,
        n_employers: int = 2,
        start: datetime = datetime(2026, 1, 1, tzinfo=timezone.utc),
        days: int = 7,
    ):
        self.api_url = api_url.rstrip("/")
        self.seed = seed
        self.rng = random.Random(seed)
        self.start = start
        self.span = timedelta(days=days)
        self.n_legit_accounts = n_legit_accounts
        self.n_merchants = n_merchants
        self.n_employers = n_employers
        self._reset()

    # ------------------------------------------------------------ helpers

    def _reset(self) -> None:
        rng = self.rng
        self.transactions: List[dict] = []
        self.account_labels: Dict[str, str] = {}
        self._counters: Dict[str, int] = {}
        self.home_ip: Dict[str, str] = {}
        self.device: Dict[str, str] = {}

        self.legitimate_accounts = [self._new_account("LEGIT", "legitimate", width=4)
                                    for _ in range(self.n_legit_accounts)]
        self.merchants = [self._new_account("MERCH", "legitimate")
                          for _ in range(self.n_merchants)]
        self.employers = [self._new_account("EMPLOYER", "legitimate")
                          for _ in range(self.n_employers)]
        everyone = self.legitimate_accounts + self.merchants
        # Each customer has a few usual payees (shops and people).
        self.usual_payees = {
            acc: rng.sample(self.merchants, rng.randint(2, 4))
            + rng.sample([a for a in self.legitimate_accounts if a != acc], rng.randint(1, 3))
            for acc in self.legitimate_accounts
        }
        self._everyone = everyone
        # Fraudsters operate from a small pool of shared IPs.
        self.shared_fraud_ip_pool = [self._ip("10.0") for _ in range(3)]

    def _ip(self, prefix: str) -> str:
        return f"{prefix}.{self.rng.randint(0, 255)}.{self.rng.randint(1, 254)}"

    def _hex(self, n: int = 8) -> str:
        return f"{self.rng.getrandbits(4 * n):0{n}x}"

    def _new_account(self, prefix: str, label: str, width: int = 3,
                     ip: Optional[str] = None, device: Optional[str] = None) -> str:
        n = self._counters.get(prefix, 0)
        self._counters[prefix] = n + 1
        account = f"{prefix}_{n:0{width}d}"
        self.account_labels[account] = label
        self.home_ip[account] = ip or self._ip("192.168")
        self.device[account] = device or f"DEV_{self._hex()}"
        return account

    def _random_time(self, margin: timedelta = timedelta(hours=12)) -> datetime:
        seconds = (self.span - margin).total_seconds()
        return self.start + timedelta(seconds=self.rng.uniform(0, seconds))

    def _add(self, sender: str, receiver: str, amount: float, timestamp: datetime,
             pattern: str = "legitimate", tx_type: str = "transfer",
             sender_ip: Optional[str] = None, sender_device: Optional[str] = None) -> None:
        self.transactions.append({
            "transaction_id": None,  # assigned after sorting by time
            "sender_id": sender,
            "receiver_id": receiver,
            "amount": round(amount, 2),
            "timestamp": timestamp,
            "transaction_type": tx_type,
            "currency": "USD",
            "sender_ip": sender_ip or self.home_ip[sender],
            "receiver_ip": self.home_ip[receiver],
            "sender_device_id": sender_device or self.device[sender],
            "receiver_device_id": self.device[receiver],
            "description": None,  # never put the label here: the scorer could see it
            "is_fraud": pattern != "legitimate",
            "fraud_pattern": pattern,
        })

    # ----------------------------------------------------------- patterns

    def _generate_legitimate_transactions(self, count: int) -> None:
        """Normal traffic, including look-alikes of the fraud patterns."""
        rng = self.rng
        n_payroll = 0
        for employer in self.employers:
            # Payroll: one account pays many people (a legitimate fan-out).
            staff = rng.sample(self.legitimate_accounts, rng.randint(20, 35))
            payday = self.start + timedelta(days=rng.randint(1, 5), hours=9)
            for person in staff:
                self._add(employer, person, rng.uniform(2500, 6000),
                          payday + timedelta(seconds=rng.randint(0, 3600)))
                n_payroll += 1

        for _ in range(max(count - n_payroll, 0)):
            sender = rng.choice(self.legitimate_accounts)
            ts = self._random_time(timedelta(0))
            roll = rng.random()
            if roll < 0.80:
                receiver = rng.choice(self.usual_payees[sender])
            else:
                receiver = rng.choice([a for a in self._everyone if a != sender])
            is_shop = receiver.startswith("MERCH")
            amount = rng.lognormvariate(4.0, 1.0) if is_shop else rng.lognormvariate(5.0, 1.1)
            if rng.random() < 0.01:
                amount = rng.uniform(10000, 60000)   # car, deposit on a flat
            elif rng.random() < 0.005:
                amount = rng.uniform(9000, 9999)     # honest just-under amounts exist too
            self._add(sender, receiver, max(amount, 1.0), ts,
                      tx_type="payment" if is_shop else "transfer")
            if not is_shop and receiver.startswith("LEGIT") and rng.random() < 0.15:
                # A friend pays back: a legitimate round trip.
                self._add(receiver, sender, amount * rng.uniform(0.3, 1.0),
                          ts + timedelta(hours=rng.uniform(1, 48)))

    def _generate_circular_fraud(self, size: int = 5, rounds: int = 2) -> None:
        """A ring passes money round and round, losing a little each hop."""
        rng = self.rng
        shared_device = f"DEV_SHARED_{self._hex(6)}"
        ring = []
        for i in range(size):
            ring.append(self._new_account(
                "RING1", "circular", ip=rng.choice(self.shared_fraud_ip_pool),
                device=shared_device if i < 3 else None))
        ts = self._random_time()
        amount = rng.uniform(5000, 9999)
        for _ in range(rounds):
            for i, sender in enumerate(ring):
                amount *= rng.uniform(0.92, 0.99)
                ts += timedelta(minutes=rng.uniform(10, 90))
                self._add(sender, ring[(i + 1) % size], amount, ts, "circular")

    def _generate_layering_fraud(self, n_mules: int = 5) -> None:
        """Fan-out from a source to mules, then fan-in to a collector."""
        rng = self.rng
        source = self._new_account("RING2", "layering", ip=rng.choice(self.shared_fraud_ip_pool))
        collector = self._new_account("RING2", "layering", ip=rng.choice(self.shared_fraud_ip_pool))
        mules = [self._new_account("MULE", "layering") for _ in range(n_mules)]
        total = rng.uniform(20000, 80000)
        ts = self._random_time()
        for mule in mules:
            part = total / n_mules * rng.uniform(0.8, 1.2)
            sent = ts + timedelta(minutes=rng.uniform(1, 60))
            self._add(source, mule, part, sent, "layering")
            self._add(mule, collector, part * rng.uniform(0.95, 0.99),
                      sent + timedelta(hours=rng.uniform(1, 12)), "layering")

    def _generate_structuring_fraud(self, n_smurfs: int = 3) -> None:
        """Several accounts send amounts just under $10,000 to one beneficiary."""
        rng = self.rng
        beneficiary = self._new_account("RING3", "structuring")
        smurfs = [self._new_account("RING3", "structuring") for _ in range(n_smurfs)]
        ts = self._random_time(timedelta(days=2))
        for smurf in smurfs:
            for _ in range(rng.randint(3, 5)):
                self._add(smurf, beneficiary, rng.uniform(9000, 9950),
                          ts + timedelta(hours=rng.uniform(0, 48)), "structuring")

    def _generate_round_trip_fraud(self, legs: int = 2) -> None:
        """A large sum goes out and nearly all of it comes back within a day."""
        rng = self.rng
        a = self._new_account("RTRIP", "round_trip")
        b = self._new_account("RTRIP", "round_trip")
        ts = self._random_time(timedelta(days=2))
        for _ in range(legs):
            amount = rng.uniform(15000, 60000)
            ts += timedelta(hours=rng.uniform(1, 12))
            self._add(a, b, amount, ts, "round_trip")
            self._add(b, a, amount * rng.uniform(0.95, 0.995),
                      ts + timedelta(hours=rng.uniform(1, 24)), "round_trip")

    def _generate_rapid_fire_fraud(self, n_drops: int = 3) -> None:
        """Account takeover: a burst of transfers from a hijacked account."""
        rng = self.rng
        victim = rng.choice(self.legitimate_accounts)
        drops = [self._new_account("DROP", "rapid_fire") for _ in range(n_drops)]
        attacker_ip, attacker_device = rng.choice(self.shared_fraud_ip_pool), f"DEV_{self._hex()}"
        ts = self._random_time()
        for _ in range(rng.randint(8, 14)):
            ts += timedelta(seconds=rng.uniform(5, 40))
            self._add(victim, rng.choice(drops), rng.uniform(200, 2500), ts, "rapid_fire",
                      sender_ip=attacker_ip, sender_device=attacker_device)

    # -------------------------------------------------------------- public

    def generate_dataset(self, n_legit_transactions: int = 2000,
                         instances_per_pattern: int = 3) -> Dataset:
        """Build a full labelled dataset, sorted by time."""
        self._reset()
        self._generate_legitimate_transactions(n_legit_transactions)
        for _ in range(instances_per_pattern):
            self._generate_circular_fraud()
            self._generate_layering_fraud()
            self._generate_structuring_fraud()
            self._generate_round_trip_fraud()
            self._generate_rapid_fire_fraud()

        self.transactions.sort(key=lambda t: (t["timestamp"], t["sender_id"], t["receiver_id"]))
        # The seed is part of the id so two generated datasets never collide.
        tag = "x" if self.seed is None else self.seed
        for i, tx in enumerate(self.transactions, start=1):
            tx["transaction_id"] = f"TX_{tag}_{i:06d}"
        return Dataset(
            transactions=self.transactions,
            account_labels=dict(self.account_labels),
            seed=self.seed,
            meta={"n_legit_transactions": n_legit_transactions,
                  "instances_per_pattern": instances_per_pattern},
        )

    def send(self, dataset: Dataset, batch_size: int = 1, timeout: float = 10.0) -> dict:
        """POST the dataset to the API and count the returned risk levels."""
        requests.get(f"{self.api_url}/api/v1/health", timeout=timeout).raise_for_status()
        levels: Dict[str, int] = {}
        payloads = [to_payload(t) for t in dataset.transactions]
        for i in range(0, len(payloads), batch_size):
            chunk = payloads[i:i + batch_size]
            if batch_size == 1:
                resp = requests.post(f"{self.api_url}{TRANSACTIONS_ENDPOINT}",
                                     json=chunk[0], timeout=timeout)
            else:
                resp = requests.post(f"{self.api_url}{BATCH_ENDPOINT}", json=chunk, timeout=timeout)
            resp.raise_for_status()
            body = resp.json()
            for result in body if isinstance(body, list) else [body]:
                levels[result["risk_level"]] = levels.get(result["risk_level"], 0) + 1
        return levels


def write_jsonl(dataset: Dataset, path: str) -> None:
    with open(path, "w") as fh:
        for tx in dataset.transactions:
            row = to_payload(tx)
            row.update({k: tx[k] for k in LABEL_FIELDS})
            fh.write(json.dumps(row) + "\n")
    with open(path.rsplit(".", 1)[0] + ".accounts.json", "w") as fh:
        json.dump(dataset.account_labels, fh, indent=1, sort_keys=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--legit", type=int, default=2000, help="legitimate transactions")
    parser.add_argument("--instances", type=int, default=3, help="instances of each fraud pattern")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="1 = POST /api/v1/transactions, >1 = POST .../batch")
    parser.add_argument("--out", help="write labelled JSONL here (+ .accounts.json)")
    parser.add_argument("--dry-run", action="store_true", help="generate only, send nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    gen = TransactionGenerator(api_url=args.api_url, seed=args.seed)
    data = gen.generate_dataset(args.legit, args.instances)
    n_fraud = sum(t["is_fraud"] for t in data.transactions)
    logger.info("Generated %d transactions (%d fraud) for %d accounts",
                len(data.transactions), n_fraud, len(data.account_labels))
    if args.out:
        write_jsonl(data, args.out)
        logger.info("Wrote %s", args.out)
    if not args.dry_run:
        levels = gen.send(data, batch_size=args.batch_size)
        logger.info("Risk levels returned: %s", levels)
    return 0


if __name__ == "__main__":
    sys.exit(main())

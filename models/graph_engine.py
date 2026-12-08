"""Transaction graph and fraud-circle detection.

Detection is driven by the data, never by the wall clock: every transaction
updates the circles it can affect before it is scored, so the same input
always gives the same circles and scores.
"""
import hashlib
import logging
from collections import defaultdict
from datetime import timedelta
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)


def _canonical_cycle(nodes: List[str]) -> Tuple[str, ...]:
    """Rotate a cycle so it starts at its smallest node.

    A->B->C and B->C->A are the same cycle; rotating both to start at "A"
    gives one key for it. The direction is kept, so A->C->B stays different.
    """
    start = nodes.index(min(nodes))
    return tuple(nodes[start:] + nodes[:start])


class FraudGraphEngine:
    """Keeps the transaction graph and the fraud circles found in it.

    Three kinds of candidate circle are tracked:
      * simple cycles of 3..max_cycle_length accounts (A->B->C->A),
      * small strongly connected components (every member can reach every other),
      * round trips between two accounts (A->B and B->A).
    A candidate counts as a fraud circle when its risk score is above
    ``circle_risk_threshold``.
    """

    def __init__(
        self,
        max_cycle_length: int = 8,
        max_cycles_per_edge: int = 50,
        max_scc_size: int = 12,
        circle_risk_threshold: float = 0.3,
    ):
        # Every transaction is an edge, so A can pay B many times.
        self.graph = nx.MultiDiGraph()
        # One edge per (sender, receiver) pair; cycle search runs on this.
        self._pairs = nx.DiGraph()
        self.transactions: Dict[str, dict] = {}
        self.account_stats: Dict[str, dict] = defaultdict(lambda: {
            "total_sent": 0.0,
            "total_received": 0.0,
            "send_count": 0,
            "receive_count": 0,
            "unique_counterparties": set(),
            "timestamps": [],
            "ips": set(),
            "devices": set(),
            "amounts": [],
        })

        self.max_cycle_length = max_cycle_length
        self.max_cycles_per_edge = max_cycles_per_edge
        self.max_scc_size = max_scc_size
        self.circle_risk_threshold = circle_risk_threshold

        # Candidate circles, keyed by ("cycle"|"scc"|"roundtrip", members).
        self._candidates: Dict[Tuple[str, Tuple[str, ...]], dict] = {}
        # account -> keys of the candidates it belongs to, so a transaction
        # only re-scores the circles it touches.
        self._candidates_by_account: Dict[str, Set[tuple]] = defaultdict(set)
        self._scc_keys: Set[tuple] = set()
        # Per-account circle lists, valid until the next transaction.
        self._account_cache: Dict[str, List[dict]] = {}

        self.RAPID_TRANSACTION_WINDOW = timedelta(minutes=10)
        self.RAPID_TRANSACTION_THRESHOLD = 5
        self.HIGH_AMOUNT_THRESHOLD = 10000
        self.ROUND_TRIP_TIME_WINDOW = timedelta(hours=24)

    # ------------------------------------------------------------------ ingest

    def add_transaction(self, transaction: dict) -> None:
        """Add a transaction and update every circle it can change."""
        sender = transaction["sender_id"]
        receiver = transaction["receiver_id"]
        tx_id = transaction["transaction_id"]
        amount = transaction["amount"]
        timestamp = transaction["timestamp"]

        if tx_id in self.transactions:
            raise ValueError(f"duplicate transaction_id {tx_id!r}")
        self.transactions[tx_id] = transaction
        self._account_cache.clear()
        for node in (sender, receiver):
            if not self.graph.has_node(node):
                self.graph.add_node(node, account_type="user", first_seen=timestamp)
                self._pairs.add_node(node)

        new_pair = not self._pairs.has_edge(sender, receiver)
        self.graph.add_edge(
            sender, receiver, key=tx_id, amount=amount, timestamp=timestamp,
            tx_type=transaction.get("transaction_type", "transfer"), tx_id=tx_id,
        )
        self._update_account_stats(sender, receiver, transaction)

        if new_pair and sender != receiver:
            self._pairs.add_edge(sender, receiver)
            # Only a new sender->receiver pair can create a new cycle, round
            # trip or component. Extra money on an existing pair cannot.
            self._discover_candidates(sender, receiver)

        # The two accounts' stats changed, so re-score their circles.
        self._rescore_candidates_of(sender, receiver)
        logger.debug("Transaction %s: %s -> %s | $%.2f", tx_id, sender, receiver, amount)

    def _update_account_stats(self, sender: str, receiver: str, tx: dict) -> None:
        amount = tx["amount"]
        timestamp = tx["timestamp"]
        for account, counterparty, side in ((sender, receiver, "sender"),
                                             (receiver, sender, "receiver")):
            stats = self.account_stats[account]
            if side == "sender":
                stats["total_sent"] += amount
                stats["send_count"] += 1
            else:
                stats["total_received"] += amount
                stats["receive_count"] += 1
            stats["unique_counterparties"].add(counterparty)
            stats["timestamps"].append(timestamp)
            stats["amounts"].append(amount)
            if tx.get(f"{side}_ip"):
                stats["ips"].add(tx[f"{side}_ip"])
            if tx.get(f"{side}_device_id"):
                stats["devices"].add(tx[f"{side}_device_id"])

    # --------------------------------------------------------- cycle detection

    def _discover_candidates(self, u: str, v: str) -> None:
        """Find the candidates created by the new pair edge u -> v."""
        # Round trip: the money already flowed v -> u, and now flows back u -> v.
        if self._pairs.has_edge(v, u):
            self._add_candidate("roundtrip", tuple(sorted((u, v))))

        # Cycles: every new cycle must use the new edge u -> v.
        for cycle in self._cycles_through_edge(u, v):
            self._add_candidate("cycle", _canonical_cycle(cycle))

        # Components can only merge when an edge is added, so recompute them
        # now. This is linear in the graph size.
        self._refresh_sccs()

    def _cycles_through_edge(self, u: str, v: str) -> List[List[str]]:
        """Return simple cycles of 3..max_cycle_length nodes that use edge u -> v.

        Key idea: the edge u -> v closes a cycle exactly when v can already
        reach u. So each cycle is u, then v, then a path from v back to u.
        We find those paths with a depth-first search from v.
        """
        max_len = self.max_cycle_length
        # Step 1: breadth-first search backwards from u, giving how many hops
        # each node needs to reach u. Stop at max_len - 1 hops, since a longer
        # return path makes the cycle too long.
        hops_to_u = nx.single_source_shortest_path_length(
            self._pairs.reverse(copy=False), u, cutoff=max_len - 1
        )
        if v not in hops_to_u:
            return []  # v cannot reach u, so this edge closes no cycle

        cycles: List[List[str]] = []
        path = [v]          # the path walked so far, starting at v
        on_path = {v}       # the same nodes as a set, for O(1) checks

        def walk(node: str) -> None:
            # Step 2: extend the path one hop at a time. Neighbours are
            # visited in sorted order so the result never depends on dict or
            # set ordering (or on PYTHONHASHSEED).
            for nxt in sorted(self._pairs.successors(node)):
                if len(cycles) >= self.max_cycles_per_edge:
                    return  # safety cap per new edge (bounded, deterministic)
                if nxt == u:
                    # Back at u: u -> v -> ... -> node -> u is a cycle.
                    # A path of one node (v -> u directly) is just a round
                    # trip, which is handled separately, so it needs 2+ nodes.
                    if len(path) >= 2:
                        cycles.append([u] + path)
                    continue
                if nxt in on_path:
                    continue  # simple cycles never repeat a node
                # Prune: the cycle would be u + path + nxt + the hops from
                # nxt back to u. If that is longer than max_len, or nxt cannot
                # reach u at all, nothing down this branch can work.
                if nxt not in hops_to_u or 1 + len(path) + hops_to_u[nxt] > max_len:
                    continue
                path.append(nxt)
                on_path.add(nxt)
                walk(nxt)
                path.pop()  # backtrack and try the next neighbour
                on_path.remove(nxt)

        walk(v)
        return cycles

    def _refresh_sccs(self) -> None:
        """Track small strongly connected components as candidate circles.

        A component of 3..max_scc_size accounts where everyone can reach
        everyone looks like a closed ring. Bigger components are usually just
        the normal economy (shops, payroll, friends), so they are skipped.
        """
        current = set()
        for component in nx.strongly_connected_components(self._pairs):
            if 3 <= len(component) <= self.max_scc_size:
                key = ("scc", tuple(sorted(component)))
                current.add(key)
                if key not in self._candidates:
                    self._add_candidate(*key)
        # A component that merged into a bigger one is gone, so drop it.
        for key in self._scc_keys - current:
            self._remove_candidate(key)
        self._scc_keys = current

    def _add_candidate(self, kind: str, members: Tuple[str, ...]) -> None:
        key = (kind, members)
        if key in self._candidates:
            return
        self._candidates[key] = {}
        for account in members:
            self._candidates_by_account[account].add(key)
        self._candidates[key] = self._analyze_candidate(key)

    def _remove_candidate(self, key: tuple) -> None:
        self._candidates.pop(key, None)
        for account in key[1]:
            self._candidates_by_account[account].discard(key)

    def _rescore_candidates_of(self, *accounts: str) -> None:
        keys = set()
        for account in accounts:
            keys |= self._candidates_by_account.get(account, set())
        for key in keys:
            self._candidates[key] = self._analyze_candidate(key)

    def _analyze_candidate(self, key: tuple) -> Optional[dict]:
        kind, members = key
        if kind == "roundtrip":
            return self._analyze_roundtrip(*members)
        method = "simple_cycle" if kind == "cycle" else "strongly_connected"
        return self._analyze_circle(list(members), method)

    # ---------------------------------------------------------------- scoring

    def _analyze_roundtrip(self, a: str, b: str) -> Optional[dict]:
        """Score money going A -> B and coming back B -> A."""
        out_edges = self.graph.get_edge_data(a, b) or {}
        in_edges = self.graph.get_edge_data(b, a) or {}
        if not out_edges or not in_edges:
            return None
        total_out = sum(e["amount"] for e in out_edges.values())
        total_in = sum(e["amount"] for e in in_edges.values())
        tx_count = len(out_edges) + len(in_edges)
        # Similar amounts both ways (close to 1.0) look more suspicious.
        similarity = min(total_out, total_in) / max(total_out, total_in)

        risk_score = 0.0
        if similarity > 0.8:
            risk_score += 0.4
        if similarity > 0.95:
            risk_score += 0.2
        if tx_count > 4:
            risk_score += 0.2
        if total_out > self.HIGH_AMOUNT_THRESHOLD:
            risk_score += 0.2

        circle_id = hashlib.md5(f"roundtrip_{(a, b)}".encode()).hexdigest()[:12]
        return {
            "circle_id": f"RT_{circle_id}",
            "members": [a, b],
            "circle_size": 2,
            "total_amount": round(total_out + total_in, 2),
            "transaction_count": tx_count,
            "risk_score": round(min(risk_score, 1.0), 4),
            "detection_method": "roundtrip",
            "similarity_ratio": similarity,
        }

    def _analyze_circle(self, members: List[str], detection_method: str) -> Optional[dict]:
        """Score a group of accounts that move money among themselves."""
        if len(members) < 2:
            return None

        amounts = []
        for u in members:
            for v in members:
                if u != v and self.graph.has_edge(u, v):
                    amounts.extend(d["amount"] for d in self.graph.get_edge_data(u, v).values())
        if not amounts:
            return None
        total_amount = sum(amounts)
        risk_score = 0.0

        # How many of the possible member->member transfers happened.
        possible_edges = len(members) * (len(members) - 1)
        risk_score += min(len(amounts) / possible_edges, 1.0) * 0.3

        # Very similar amounts (low coefficient of variation) suggest layering.
        if len(amounts) > 1:
            mean = total_amount / len(amounts)
            std = (sum((a - mean) ** 2 for a in amounts) / len(amounts)) ** 0.5
            cv = std / mean
            if cv < 0.2:
                risk_score += 0.3
            elif cv < 0.5:
                risk_score += 0.15

        if total_amount > self.HIGH_AMOUNT_THRESHOLD * len(members):
            risk_score += 0.2
        elif total_amount > self.HIGH_AMOUNT_THRESHOLD:
            risk_score += 0.1

        if len(members) >= 5:
            risk_score += 0.2
        elif len(members) >= 3:
            risk_score += 0.1

        # An IP address used by every member suggests a single operator.
        ip_sets = [self.account_stats[m]["ips"] for m in members
                   if m in self.account_stats and self.account_stats[m]["ips"]]
        if len(ip_sets) >= 2 and set.intersection(*ip_sets):
            risk_score += 0.2

        circle_id = hashlib.md5(
            f"{detection_method}_{'_'.join(sorted(members))}".encode()
        ).hexdigest()[:12]
        return {
            "circle_id": f"{detection_method[:3].upper()}_{circle_id}",
            "members": sorted(members),
            "circle_size": len(members),
            "total_amount": round(total_amount, 2),
            "transaction_count": len(amounts),
            "risk_score": round(min(risk_score, 1.0), 4),
            "detection_method": detection_method,
        }

    # ---------------------------------------------------------------- queries

    def _circles_above_threshold(self, keys) -> List[dict]:
        circles = [self._candidates[k] for k in keys if self._candidates.get(k)]
        return [c for c in circles if c["risk_score"] > self.circle_risk_threshold]

    def get_fraud_circles_for_account(self, account_id: str) -> List[dict]:
        """Fraud circles that include ``account_id``, highest risk first."""
        if account_id not in self._account_cache:
            circles = self._circles_above_threshold(self._candidates_by_account.get(account_id, ()))
            self._account_cache[account_id] = self._deduplicate_circles(circles)
        return self._account_cache[account_id]

    def is_circle_member(self, account_id: str) -> bool:
        return bool(self.get_fraud_circles_for_account(account_id))

    @property
    def fraud_circles(self) -> List[dict]:
        """All current fraud circles, deduplicated, highest risk first."""
        return self._deduplicate_circles(self._circles_above_threshold(self._candidates))

    @property
    def circle_members(self) -> Set[str]:
        members: Set[str] = set()
        for circle in self.fraud_circles:
            members.update(circle["members"])
        return members

    def detect_fraud_circles(self) -> List[dict]:
        """Re-score every candidate and return the current fraud circles.

        Detection already runs on every transaction; this is a manual refresh.
        """
        self._account_cache.clear()
        for key in list(self._candidates):
            self._candidates[key] = self._analyze_candidate(key)
        circles = self.fraud_circles
        logger.info("Detected %d fraud circles", len(circles))
        return circles

    def _deduplicate_circles(self, circles: List[dict]) -> List[dict]:
        """Drop circles that are subsets of, or >80% overlap with, a riskier one."""
        # Ties are broken by members so the order is always the same.
        ordered = sorted(circles, key=lambda c: (-c["risk_score"], c["members"],
                                                 c["detection_method"]))
        unique, seen = [], []
        for circle in ordered:
            members = frozenset(circle["members"])
            duplicate = any(
                members <= s or s <= members or len(members & s) / len(members | s) > 0.8
                for s in seen
            )
            if not duplicate:
                unique.append(circle)
                seen.append(members)
        return unique

    def get_account_risk_score(self, account_id: str) -> float:
        """Risk score for one account, from 0.0 to 1.0."""
        if account_id not in self.account_stats:
            return 0.0
        stats = self.account_stats[account_id]
        risk_score = 0.0

        # Being in a fraud circle.
        circles = self.get_fraud_circles_for_account(account_id)
        if circles:
            risk_score += circles[0]["risk_score"] * 0.4

        # A burst of RAPID_TRANSACTION_THRESHOLD transactions inside the window.
        n = self.RAPID_TRANSACTION_THRESHOLD
        timestamps = sorted(stats["timestamps"])
        for i in range(len(timestamps) - n + 1):
            if timestamps[i + n - 1] - timestamps[i] < self.RAPID_TRANSACTION_WINDOW:
                risk_score += 0.2
                break

        counterparties = len(stats["unique_counterparties"])
        if counterparties > 20:
            risk_score += 0.15
        elif counterparties > 10:
            risk_score += 0.08

        if len(stats["ips"]) > 5:
            risk_score += 0.1
        if len(stats["devices"]) > 3:
            risk_score += 0.1

        amounts = stats["amounts"]
        if amounts:
            # Several amounts just under the $10,000 reporting threshold.
            if sum(1 for a in amounts if 9000 <= a <= 9999) >= 3:
                risk_score += 0.25
            if stats["total_sent"] + stats["total_received"] > 100000:
                risk_score += 0.1

        # Money almost only flows one way.
        total = stats["total_sent"] + stats["total_received"]
        if total > 0 and abs(stats["total_sent"] - stats["total_received"]) / total > 0.9:
            risk_score += 0.1

        return round(min(risk_score, 1.0), 4)

    def get_graph_stats(self) -> dict:
        risk_scores = [self.get_account_risk_score(node) for node in self.graph.nodes()]
        circles = self.fraud_circles
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "total_transactions": len(self.transactions),
            "detected_circles": len(circles),
            "high_risk_accounts": sum(1 for s in risk_scores if s > 0.6),
            "avg_fraud_score": round(float(np.mean(risk_scores)), 4) if risk_scores else 0.0,
            "top_fraud_circles": circles[:10],
        }

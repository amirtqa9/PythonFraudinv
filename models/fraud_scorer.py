"""Combine graph signals and transaction features into one fraud score."""
import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Dict, List, Tuple

import networkx as nx

from models.graph_engine import FraudGraphEngine
from models.schemas import FraudCircle, FraudIndicator, FraudScoreResponse, Transaction

logger = logging.getLogger(__name__)

COMPONENTS = ("circle_membership", "account_risk", "transaction_anomaly",
              "velocity", "network_structure")


@dataclass
class ScoringConfig:
    """Weights and thresholds of the scorer.

    The defaults are the original hand-picked values. ``evaluation/`` measures
    them against labelled synthetic data, and ``TUNED_CONFIG`` holds the values
    it picked.
    """
    weights: Dict[str, float] = field(default_factory=lambda: {
        "circle_membership": 0.30,
        "account_risk": 0.25,
        "transaction_anomaly": 0.25,
        "velocity": 0.10,
        "network_structure": 0.10,
    })
    very_high_amount: float = 50000      # VERY_HIGH_AMOUNT indicator
    high_amount: float = 10000           # HIGH_AMOUNT indicator
    fan_threshold: int = 15              # distinct counterparties for fan-in / fan-out
    circle_risk_threshold: float = 0.3   # candidate circles above this count as fraud circles
    # Scores at or above this are HIGH ("hold for review"): the flag used in
    # the evaluation. MEDIUM starts at half of it and CRITICAL halfway from it
    # to 1.0, which gives the original 0.25 / 0.50 / 0.75 for the default.
    high_threshold: float = 0.50


# Picked by `python -m evaluation.evaluate` on the training seeds (synthetic
# data); test-seed results are in evaluation/RESULTS.md. The API uses this.
TUNED_CONFIG = ScoringConfig(
    weights={
        "circle_membership": 0.15,
        "account_risk": 0.00,
        "transaction_anomaly": 0.60,
        "velocity": 0.25,
        "network_structure": 0.00,
    },
    very_high_amount=10000,
    fan_threshold=15,
    circle_risk_threshold=0.3,
    high_threshold=0.1462,
)


class FraudScorer:
    def __init__(self, graph_engine: FraudGraphEngine, config: ScoringConfig = None):
        self.graph_engine = graph_engine
        self.config = config or ScoringConfig()
        graph_engine.circle_risk_threshold = self.config.circle_risk_threshold

    @property
    def weights(self) -> Dict[str, float]:
        return self.config.weights

    def score_transaction(self, transaction: Transaction) -> FraudScoreResponse:
        """Add the transaction to the graph, then score it."""
        self.graph_engine.add_transaction(transaction.model_dump())
        sender, receiver = transaction.sender_id, transaction.receiver_id
        indicators: List[FraudIndicator] = []

        circle_score, found = self._analyze_circle_membership(sender, receiver)
        indicators.extend(found)

        sender_risk = self.graph_engine.get_account_risk_score(sender)
        receiver_risk = self.graph_engine.get_account_risk_score(receiver)
        for role, account, risk in (("SENDER", sender, sender_risk),
                                    ("RECEIVER", receiver, receiver_risk)):
            if risk > 0.5:
                indicators.append(FraudIndicator(
                    indicator_name=f"HIGH_RISK_{role}", indicator_score=risk,
                    details=f"{role.capitalize()} {account} has risk score {risk:.3f}",
                ))

        anomaly_score, found = self._analyze_transaction_anomalies(transaction)
        indicators.extend(found)
        velocity_score, found = self._analyze_velocity(sender, transaction.timestamp)
        indicators.extend(found)
        network_score, found = self._analyze_network_structure(sender, receiver)
        indicators.extend(found)

        components = {
            "circle_membership": circle_score,
            "account_risk": max(sender_risk, receiver_risk),
            "transaction_anomaly": anomaly_score,
            "velocity": velocity_score,
            "network_structure": network_score,
        }
        overall = round(min(self.combine(components), 1.0), 4)
        risk_level = self._get_risk_level(overall)

        fraud_circles, seen = [], set()
        for account in (sender, receiver):
            for circle in self.graph_engine.get_fraud_circles_for_account(account):
                if circle["circle_id"] not in seen:
                    seen.add(circle["circle_id"])
                    fraud_circles.append(FraudCircle(**{
                        k: circle[k] for k in FraudCircle.model_fields
                    }))

        return FraudScoreResponse(
            transaction_id=transaction.transaction_id,
            overall_fraud_score=overall,
            risk_level=risk_level,
            is_fraud_circle_member=(self.graph_engine.is_circle_member(sender)
                                    or self.graph_engine.is_circle_member(receiver)),
            fraud_circles=fraud_circles,
            indicators=indicators,
            sender_risk_score=sender_risk,
            receiver_risk_score=receiver_risk,
            recommendation=self._get_recommendation(risk_level),
            component_scores={k: round(v, 4) for k, v in components.items()},
        )

    def combine(self, components: Dict[str, float]) -> float:
        """Weighted sum of the component scores."""
        return sum(self.weights[name] * components[name] for name in COMPONENTS)

    def _analyze_circle_membership(
        self, sender_id: str, receiver_id: str
    ) -> Tuple[float, List[FraudIndicator]]:
        """Highest circle risk of either party, plus 0.3 if they share a circle."""
        indicators = []
        max_score = 0.0
        circle_ids = {}
        for account_id, role in ((sender_id, "sender"), (receiver_id, "receiver")):
            circles = self.graph_engine.get_fraud_circles_for_account(account_id)
            circle_ids[role] = {c["circle_id"] for c in circles}
            if circles:
                best = circles[0]  # sorted highest risk first
                max_score = max(max_score, best["risk_score"])
                indicators.append(FraudIndicator(
                    indicator_name=f"FRAUD_CIRCLE_{role.upper()}",
                    indicator_score=best["risk_score"],
                    details=(f"{role.capitalize()} {account_id} is in {len(circles)} "
                             f"fraud circle(s); riskiest {best['circle_id']} has "
                             f"{best['circle_size']} members, risk {best['risk_score']:.3f}"),
                ))

        shared = circle_ids["sender"] & circle_ids["receiver"]
        if shared:
            max_score = min(max_score + 0.3, 1.0)
            indicators.append(FraudIndicator(
                indicator_name="SHARED_FRAUD_CIRCLE", indicator_score=0.9,
                details=f"Sender and receiver share fraud circle(s): {', '.join(sorted(shared))}",
            ))
        return max_score, indicators

    def _analyze_transaction_anomalies(
        self, transaction: Transaction
    ) -> Tuple[float, List[FraudIndicator]]:
        """Amount size, just-under-threshold amounts, round amounts, self-transfers."""
        cfg = self.config
        amount = transaction.amount
        indicators = []
        score = 0.0

        if amount > cfg.very_high_amount:
            score += 0.4
            indicators.append(FraudIndicator(
                indicator_name="VERY_HIGH_AMOUNT", indicator_score=0.6,
                details=f"Amount ${amount:,.2f} exceeds ${cfg.very_high_amount:,.0f}",
            ))
        elif amount > cfg.high_amount:
            score += 0.2
            indicators.append(FraudIndicator(
                indicator_name="HIGH_AMOUNT", indicator_score=0.3,
                details=f"Amount ${amount:,.2f} exceeds ${cfg.high_amount:,.0f}",
            ))

        if 9000 <= amount <= 9999:
            score += 0.35
            indicators.append(FraudIndicator(
                indicator_name="POSSIBLE_STRUCTURING", indicator_score=0.5,
                details=f"Amount ${amount:,.2f} is just below the $10,000 reporting threshold",
            ))

        if amount >= 1000 and amount % 1000 == 0:
            score += 0.05
            indicators.append(FraudIndicator(
                indicator_name="ROUND_AMOUNT", indicator_score=0.1,
                details=f"Exact round amount: ${amount:,.2f}",
            ))

        if transaction.sender_id == transaction.receiver_id:
            score += 0.5
            indicators.append(FraudIndicator(
                indicator_name="SELF_TRANSACTION", indicator_score=0.7,
                details="Sender and receiver are the same account",
            ))
        return min(score, 1.0), indicators

    def _analyze_velocity(self, account_id: str, current_timestamp) -> Tuple[float, List[FraudIndicator]]:
        """How many transactions the sender took part in during the last 10 minutes."""
        stats = self.graph_engine.account_stats.get(account_id)
        if not stats or len(stats["timestamps"]) < 3:
            return 0.0, []
        window = timedelta(minutes=10)
        # Only count the past; later transactions (out-of-order input) don't count.
        recent = sum(1 for ts in stats["timestamps"]
                     if timedelta(0) <= current_timestamp - ts <= window)
        if recent >= 10:
            return 0.8, [FraudIndicator(indicator_name="EXTREME_VELOCITY", indicator_score=0.9,
                                        details=f"{recent} transactions in the last 10 minutes")]
        if recent >= 5:
            return 0.4, [FraudIndicator(indicator_name="HIGH_VELOCITY", indicator_score=0.5,
                                        details=f"{recent} transactions in the last 10 minutes")]
        return 0.0, []

    def _analyze_network_structure(
        self, sender_id: str, receiver_id: str
    ) -> Tuple[float, List[FraudIndicator]]:
        """Two-way flow, fan-out, fan-in and short paths back to the sender."""
        engine = self.graph_engine
        pairs = engine._pairs  # one edge per (sender, receiver) pair
        indicators = []
        score = 0.0

        if pairs.has_edge(sender_id, receiver_id) and pairs.has_edge(receiver_id, sender_id):
            score += 0.3
            indicators.append(FraudIndicator(
                indicator_name="BIDIRECTIONAL_FLOW", indicator_score=0.4,
                details="Bidirectional money flow detected between accounts",
            ))

        # Distinct counterparties, not transaction counts: paying the same shop
        # 20 times is not a fan-out.
        fan = self.config.fan_threshold
        out_degree = pairs.out_degree(sender_id) if pairs.has_node(sender_id) else 0
        if out_degree > fan:
            score += 0.3
            indicators.append(FraudIndicator(
                indicator_name="HIGH_FAN_OUT", indicator_score=0.4,
                details=f"Sender pays {out_degree} distinct accounts (fan-out pattern)",
            ))
        in_degree = pairs.in_degree(receiver_id) if pairs.has_node(receiver_id) else 0
        if in_degree > fan:
            score += 0.3
            indicators.append(FraudIndicator(
                indicator_name="HIGH_FAN_IN", indicator_score=0.4,
                details=f"Receiver is paid by {in_degree} distinct accounts (collection pattern)",
            ))

        if sender_id != receiver_id and pairs.has_node(receiver_id):
            hops = nx.single_source_shortest_path_length(pairs, receiver_id, cutoff=3)
            if sender_id in hops:
                score += 0.4
                indicators.append(FraudIndicator(
                    indicator_name="SHORT_RETURN_PATH", indicator_score=0.5,
                    details=(f"Short path ({hops[sender_id]} hops) from receiver back "
                             f"to sender (circular flow indicator)"),
                ))
        return min(score, 1.0), indicators

    def _get_risk_level(self, score: float) -> str:
        high = self.config.high_threshold
        if score >= high + (1 - high) / 2:
            return "CRITICAL"
        if score >= high:
            return "HIGH"
        if score >= high / 2:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _get_recommendation(risk_level: str) -> str:
        return {
            "CRITICAL": ("BLOCK TRANSACTION. Multiple critical fraud indicators detected. "
                         "Escalate to fraud investigation team immediately."),
            "HIGH": ("HOLD TRANSACTION for manual review. Significant fraud risk detected. "
                     "Verify account holder identity before processing."),
            "MEDIUM": ("FLAG TRANSACTION for monitoring. Some suspicious indicators found. "
                       "Allow transaction but add accounts to watchlist."),
        }.get(risk_level, "ALLOW TRANSACTION. Low fraud risk detected.")

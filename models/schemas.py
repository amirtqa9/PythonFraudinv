"""Request and response models."""
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TransactionType(str, Enum):
    TRANSFER = "transfer"
    PAYMENT = "payment"
    WITHDRAWAL = "withdrawal"
    DEPOSIT = "deposit"


class Transaction(BaseModel):
    # Unknown fields (e.g. a misspelt "recipient_id") are rejected, not ignored.
    model_config = ConfigDict(extra="forbid")

    transaction_id: str
    sender_id: str
    receiver_id: str
    amount: float = Field(..., gt=0)
    timestamp: datetime
    transaction_type: TransactionType
    currency: str = "USD"
    sender_ip: Optional[str] = None
    receiver_ip: Optional[str] = None
    sender_device_id: Optional[str] = None
    receiver_device_id: Optional[str] = None
    description: Optional[str] = None

    @field_validator("timestamp")
    @classmethod
    def _to_utc(cls, value: datetime) -> datetime:
        # Naive timestamps are taken as UTC, so naive and aware inputs can be
        # compared (mixing them used to raise TypeError inside the scorer).
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class FraudIndicator(BaseModel):
    indicator_name: str
    indicator_score: float  # 0.0 - 1.0
    details: str


class FraudCircle(BaseModel):
    circle_id: str
    members: List[str]
    circle_size: int
    total_amount: float
    transaction_count: int
    risk_score: float


class FraudScoreResponse(BaseModel):
    transaction_id: str
    overall_fraud_score: float  # 0.0 - 1.0
    risk_level: str  # LOW, MEDIUM, HIGH, CRITICAL
    is_fraud_circle_member: bool
    fraud_circles: List[FraudCircle]
    indicators: List[FraudIndicator]
    sender_risk_score: float
    receiver_risk_score: float
    recommendation: str
    component_scores: Dict[str, float] = {}


class GraphStatsResponse(BaseModel):
    total_nodes: int
    total_edges: int
    total_transactions: int
    detected_circles: int
    high_risk_accounts: int
    avg_fraud_score: float
    top_fraud_circles: List[FraudCircle]
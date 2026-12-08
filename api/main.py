"""FastAPI service that scores transactions with graph-based fraud signals.

Environment variables:
  CORS_ALLOW_ORIGINS  comma-separated origins allowed to call the API from a
                      browser ("*" for any). Unset means no CORS headers.
  FRAUD_DB_PATH       SQLite file to keep transactions across restarts.
                      Unset means state is in memory only.
"""
import logging
import os
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models.fraud_scorer import TUNED_CONFIG, FraudScorer
from models.graph_engine import FraudGraphEngine
from models.schemas import FraudCircle, FraudScoreResponse, GraphStatsResponse, Transaction
from models.storage import TransactionStore

logger = logging.getLogger(__name__)

graph_engine: Optional[FraudGraphEngine] = None
fraud_scorer: Optional[FraudScorer] = None
store: Optional[TransactionStore] = None


def _circle_model(circle: dict) -> FraudCircle:
    return FraudCircle(**{k: circle[k] for k in FraudCircle.model_fields})


@asynccontextmanager
async def lifespan(app: FastAPI):
    global graph_engine, fraud_scorer, store
    graph_engine = FraudGraphEngine()
    fraud_scorer = FraudScorer(graph_engine, TUNED_CONFIG)
    db_path = os.getenv("FRAUD_DB_PATH")
    if db_path:
        store = TransactionStore(db_path)
        replayed = 0
        for body in store.replay():
            graph_engine.add_transaction(Transaction(**body).model_dump())
            replayed += 1
        logger.info("Replayed %d stored transactions from %s", replayed, db_path)
    logger.info("Fraud engine initialized")
    yield
    if store:
        store.close()
        store = None


def cors_settings(raw: Optional[str]) -> Optional[dict]:
    """CORS options from CORS_ALLOW_ORIGINS, or None to add no CORS headers.

    Credentials are only allowed with an explicit list of origins: browsers
    reject "*" together with credentials, and allowing both would let any site
    make authenticated calls.
    """
    origins = [o.strip() for o in (raw or "").split(",") if o.strip()]
    if not origins:
        return None
    wildcard = "*" in origins
    return {
        "allow_origins": ["*"] if wildcard else origins,
        "allow_credentials": not wildcard,
        "allow_methods": ["GET", "POST"],
        "allow_headers": ["Content-Type", "Authorization"],
    }


app = FastAPI(
    title="Graph-Based Fraud Detection API",
    description="Scores transactions using fraud circles and account graph signals.",
    version="1.1.0",
    lifespan=lifespan,
)

_cors = cors_settings(os.getenv("CORS_ALLOW_ORIGINS"))
if _cors:
    app.add_middleware(CORSMiddleware, **_cors)


def _reject_duplicates(transactions: List[Transaction]) -> None:
    ids = [t.transaction_id for t in transactions]
    dupes = sorted({i for i in ids if i in graph_engine.transactions or ids.count(i) > 1})
    if dupes:
        raise HTTPException(status_code=409, detail=f"duplicate transaction_id: {', '.join(dupes)}")


def _score(transaction: Transaction) -> FraudScoreResponse:
    result = fraud_scorer.score_transaction(transaction)
    if store:
        store.append(transaction.model_dump_json(), transaction.transaction_id)
    return result


@app.post("/api/v1/transactions", response_model=FraudScoreResponse)
async def score_transaction(transaction: Transaction):
    """Add a transaction to the graph and return its fraud score and indicators."""
    _reject_duplicates([transaction])
    try:
        return _score(transaction)
    except Exception as e:
        logger.error("error scoring transaction: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"error scoring transaction: {e}")


@app.post("/api/v1/transactions/batch", response_model=List[FraudScoreResponse])
async def score_batch_transactions(transactions: List[Transaction]):
    """Score a batch in order; each transaction sees the ones before it."""
    _reject_duplicates(transactions)
    try:
        return [_score(t) for t in transactions]
    except Exception as e:
        logger.error("error scoring batch: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"error scoring batch: {e}")


@app.get("/api/v1/graph/stats", response_model=GraphStatsResponse)
async def get_graph_stats():
    stats = graph_engine.get_graph_stats()
    stats["top_fraud_circles"] = [_circle_model(c) for c in stats["top_fraud_circles"]]
    return GraphStatsResponse(**stats)


@app.get("/api/v1/accounts/{account_id}/risk")
async def get_account_risk(account_id: str):
    risk_score = graph_engine.get_account_risk_score(account_id)
    circles = graph_engine.get_fraud_circles_for_account(account_id)
    return {
        "account_id": account_id,
        "risk_score": risk_score,
        "risk_level": (
            "CRITICAL" if risk_score >= 0.75 else
            "HIGH" if risk_score >= 0.50 else
            "MEDIUM" if risk_score >= 0.25 else
            "LOW"
        ),
        "fraud_circles": [_circle_model(c) for c in circles],
        "is_circle_member": bool(circles),
    }


@app.get("/api/v1/circles", response_model=List[FraudCircle])
async def get_fraud_circles():
    return [_circle_model(c) for c in graph_engine.fraud_circles]


@app.post("/api/v1/circles/detect")
async def trigger_circle_detection():
    """Re-score all candidate circles (detection already runs on every transaction)."""
    circles = graph_engine.detect_fraud_circles()
    return {"status": "completed", "circles_detected": len(circles),
            "circles": [_circle_model(c) for c in circles]}


@app.get("/api/v1/health")
async def health_check():
    return {
        "status": "healthy",
        "graph_nodes": graph_engine.graph.number_of_nodes() if graph_engine else 0,
        "graph_edges": graph_engine.graph.number_of_edges() if graph_engine else 0,
        "transactions_processed": len(graph_engine.transactions) if graph_engine else 0,
    }

"""
main.py — FastAPI entrypoint for Store Intelligence API.

Production features:
- Structured JSON logging (trace_id, store_id, endpoint, latency_ms, status_code)
- Graceful degradation: DB unavailable → 503 with structured body
- Idempotent ingest (event_id deduplication)
- CORS enabled for dashboard
- Auto-loads POS data and demo events on startup
"""
import os
import time
import uuid
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import structlog
from fastapi import FastAPI, Depends, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy.exc import OperationalError

from database import init_db, get_db
from models import (
    IngestRequest, IngestResponse,
    MetricsResponse, FunnelResponse, HeatmapResponse,
    AnomaliesResponse, HealthResponse,
)
from ingestion import ingest_events, load_pos_from_csv, load_events_from_jsonl
from metrics import get_metrics
from funnel import get_funnel
from anomalies import get_anomalies
from health import get_health

# ── Logging setup ────────────────────────────────────────────────────────
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.BoundLogger,
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)
logger = structlog.get_logger()

POS_CSV_PATH = os.environ.get("POS_CSV_PATH", "/app/data/pos_transactions.csv")
EVENTS_JSONL_PATH = os.environ.get("EVENTS_JSONL_PATH", "/app/data/events.jsonl")


# ── Startup ──────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("startup", msg="Initialising database")
    init_db()

    from database import SessionLocal
    db = SessionLocal()
    try:
        # Load POS transactions
        if os.path.exists(POS_CSV_PATH):
            n = load_pos_from_csv(db, POS_CSV_PATH)
            logger.info("startup", msg=f"Loaded {n} POS transactions from {POS_CSV_PATH}")

        # Load pre-generated events
        if os.path.exists(EVENTS_JSONL_PATH):
            accepted, dup = load_events_from_jsonl(db, EVENTS_JSONL_PATH)
            logger.info("startup", msg=f"Loaded {accepted} events ({dup} duplicates) from {EVENTS_JSONL_PATH}")
        else:
            # Generate demo events if no pipeline output exists
            logger.info("startup", msg="No events.jsonl found — generating demo events")
            import sys, subprocess
            subprocess.run(
                [sys.executable, "/app/../pipeline/detect.py", "--demo",
                 "--layout", "/app/data/store_layout.json",
                 "--out", EVENTS_JSONL_PATH],
                capture_output=True
            )
            if os.path.exists(EVENTS_JSONL_PATH):
                accepted, dup = load_events_from_jsonl(db, EVENTS_JSONL_PATH)
                logger.info("startup", msg=f"Demo events loaded: {accepted}")
    finally:
        db.close()

    yield
    logger.info("shutdown", msg="API shutting down")


# ── App ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Store Intelligence API",
    version="1.0.0",
    description="Real-time retail store analytics from CCTV event streams",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Middleware: structured request logging ────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    trace_id = str(uuid.uuid4())[:8]
    request.state.trace_id = trace_id
    store_id = request.path_params.get("store_id", "-")
    start = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception as e:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.error(
            "request_error",
            trace_id=trace_id,
            store_id=store_id,
            endpoint=str(request.url.path),
            method=request.method,
            latency_ms=latency_ms,
            error=str(e),
        )
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "trace_id": trace_id},
        )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "request",
        trace_id=trace_id,
        store_id=store_id,
        endpoint=str(request.url.path),
        method=request.method,
        latency_ms=latency_ms,
        status_code=response.status_code,
    )
    response.headers["X-Trace-Id"] = trace_id
    return response


def db_error_response(trace_id: str = ""):
    return JSONResponse(
        status_code=503,
        content={
            "error": "Database unavailable",
            "message": "The database is temporarily unavailable. Please retry.",
            "trace_id": trace_id,
        },
    )


# ── Endpoints ─────────────────────────────────────────────────────────────

@app.post("/events/ingest", response_model=IngestResponse)
def ingest(request: Request, payload: IngestRequest, db: Session = Depends(get_db)):
    """
    Ingest up to 500 events per batch.
    Idempotent by event_id — safe to call twice with the same payload.
    Returns partial success on malformed events.
    """
    trace_id = getattr(request.state, "trace_id", "-")
    try:
        events_data = [e.model_dump() for e in payload.events]
        accepted, rejected, duplicate, errors = ingest_events(db, events_data)
        logger.info(
            "ingest",
            trace_id=trace_id,
            event_count=len(events_data),
            accepted=accepted,
            rejected=rejected,
            duplicate=duplicate,
        )
        return IngestResponse(accepted=accepted, rejected=rejected, duplicate=duplicate, errors=errors)
    except OperationalError:
        return db_error_response(trace_id)


@app.get("/stores/{store_id}/metrics", response_model=MetricsResponse)
def metrics(request: Request, store_id: str, db: Session = Depends(get_db)):
    """Real-time store metrics including conversion rate, dwell, and queue depth."""
    trace_id = getattr(request.state, "trace_id", "-")
    try:
        result = get_metrics(db, store_id)
        return MetricsResponse(**result)
    except OperationalError:
        return db_error_response(trace_id)


@app.get("/stores/{store_id}/funnel", response_model=FunnelResponse)
def funnel(request: Request, store_id: str, db: Session = Depends(get_db)):
    """Session-based conversion funnel: Entry → Zone Visit → Billing → Purchase."""
    trace_id = getattr(request.state, "trace_id", "-")
    try:
        result = get_funnel(db, store_id)
        return FunnelResponse(**result)
    except OperationalError:
        return db_error_response(trace_id)


@app.get("/stores/{store_id}/heatmap", response_model=HeatmapResponse)
def heatmap(request: Request, store_id: str, db: Session = Depends(get_db)):
    """Zone visit frequency and dwell heatmap, normalised 0–100."""
    trace_id = getattr(request.state, "trace_id", "-")
    try:
        result = _compute_heatmap(db, store_id)
        return HeatmapResponse(**result)
    except OperationalError:
        return db_error_response(trace_id)


@app.get("/stores/{store_id}/anomalies", response_model=AnomaliesResponse)
def anomalies(request: Request, store_id: str, db: Session = Depends(get_db)):
    """Active operational anomalies: queue spike, conversion drop, dead zones."""
    trace_id = getattr(request.state, "trace_id", "-")
    try:
        result = get_anomalies(db, store_id)
        return AnomaliesResponse(**result)
    except OperationalError:
        return db_error_response(trace_id)


@app.get("/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)):
    """Service health: DB status and per-store feed freshness."""
    try:
        result = get_health(db)
        return HealthResponse(**result)
    except Exception:
        return HealthResponse(
            status="degraded",
            stores=[],
            db_connected=False,
            checked_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )


@app.get("/")
def root():
    return {
        "service": "Store Intelligence API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


# ── Heatmap helper ────────────────────────────────────────────────────────
def _compute_heatmap(db: Session, store_id: str) -> dict:
    from sqlalchemy import func
    from database import EventRecord

    ZONE_NAMES = {
        "ENTRY_ZONE": "Entry / Exit",
        "SKINCARE_WALL": "Skincare Wall",
        "FOH": "Front of House",
        "FRAGRANCE": "Fragrance & Nail",
        "MAKEUP_UNIT": "Makeup Unit",
        "MAKEUP_WALL": "Makeup Wall",
        "MENS_CARE": "Mens Care",
        "CASH_COUNTER": "Cash Counter",
        "BILLING_QUEUE": "Billing Queue",
    }

    results = (
        db.query(
            EventRecord.zone_id,
            func.count(EventRecord.visitor_id.distinct()).label("session_count"),
            func.avg(EventRecord.dwell_ms).label("avg_dwell"),
        )
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]),
            EventRecord.is_staff == False,
            EventRecord.zone_id.isnot(None),
        )
        .group_by(EventRecord.zone_id)
        .all()
    )

    if not results:
        return {
            "store_id": store_id,
            "data_confidence": False,
            "zones": [],
        }

    max_visits = max(r.session_count for r in results) or 1
    total_sessions = sum(r.session_count for r in results)
    data_confidence = total_sessions >= 20

    zones = []
    for r in results:
        normalised = round((r.session_count / max_visits) * 100, 1)
        zones.append({
            "zone_id": r.zone_id,
            "zone_name": ZONE_NAMES.get(r.zone_id, r.zone_id),
            "visit_frequency": normalised,
            "avg_dwell_ms": round(r.avg_dwell or 0, 1),
            "session_count": r.session_count,
        })

    zones.sort(key=lambda z: z["visit_frequency"], reverse=True)

    return {
        "store_id": store_id,
        "data_confidence": data_confidence,
        "zones": zones,
    }

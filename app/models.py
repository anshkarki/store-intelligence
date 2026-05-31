"""
models.py — Pydantic models for event validation and API responses.
"""
from typing import Optional, List, Any
from pydantic import BaseModel, field_validator, model_validator
import uuid


# ── Ingest ──────────────────────────────────────────────────────────────

class EventMetadataIn(BaseModel):
    queue_depth: Optional[int] = None
    sku_zone: Optional[str] = None
    session_seq: int = 0


VALID_EVENT_TYPES = {
    "ENTRY", "EXIT", "ZONE_ENTER", "ZONE_EXIT", "ZONE_DWELL",
    "BILLING_QUEUE_JOIN", "BILLING_QUEUE_ABANDON", "REENTRY",
}


class StoreEventIn(BaseModel):
    event_id: str
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: str
    timestamp: str
    zone_id: Optional[str] = None
    dwell_ms: int = 0
    is_staff: bool = False
    confidence: float
    metadata: EventMetadataIn = EventMetadataIn()

    @field_validator("event_type")
    @classmethod
    def validate_event_type(cls, v):
        if v not in VALID_EVENT_TYPES:
            raise ValueError(f"Unknown event_type: {v}. Must be one of {VALID_EVENT_TYPES}")
        return v

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v):
        if not (0.0 <= v <= 1.0):
            raise ValueError("confidence must be between 0.0 and 1.0")
        return v

    @field_validator("event_id")
    @classmethod
    def validate_event_id(cls, v):
        try:
            uuid.UUID(v)
        except ValueError:
            raise ValueError("event_id must be a valid UUID v4")
        return v


class IngestRequest(BaseModel):
    events: List[StoreEventIn]

    @field_validator("events")
    @classmethod
    def validate_batch_size(cls, v):
        if len(v) > 500:
            raise ValueError("Batch size cannot exceed 500 events")
        return v


class IngestResponse(BaseModel):
    accepted: int
    rejected: int
    duplicate: int
    errors: List[dict] = []


# ── Metrics ─────────────────────────────────────────────────────────────

class ZoneDwell(BaseModel):
    zone_id: str
    avg_dwell_ms: float
    visit_count: int


class MetricsResponse(BaseModel):
    store_id: str
    period: str
    unique_visitors: int
    conversion_rate: float          # 0.0 – 1.0
    avg_dwell_ms: float
    zone_dwell: List[ZoneDwell]
    queue_depth: int
    abandonment_rate: float
    total_transactions: int
    computed_at: str


# ── Funnel ──────────────────────────────────────────────────────────────

class FunnelStage(BaseModel):
    stage: str
    count: int
    drop_off_pct: float


class FunnelResponse(BaseModel):
    store_id: str
    period: str
    stages: List[FunnelStage]
    total_sessions: int


# ── Heatmap ─────────────────────────────────────────────────────────────

class HeatmapZone(BaseModel):
    zone_id: str
    zone_name: str
    visit_frequency: float          # normalised 0–100
    avg_dwell_ms: float
    session_count: int


class HeatmapResponse(BaseModel):
    store_id: str
    data_confidence: bool           # False if < 20 sessions
    zones: List[HeatmapZone]


# ── Anomalies ────────────────────────────────────────────────────────────

class Anomaly(BaseModel):
    anomaly_type: str
    severity: str                   # INFO | WARN | CRITICAL
    description: str
    suggested_action: str
    detected_at: str
    metadata: dict = {}


class AnomaliesResponse(BaseModel):
    store_id: str
    active_anomalies: List[Anomaly]
    checked_at: str


# ── Health ───────────────────────────────────────────────────────────────

class StoreHealth(BaseModel):
    store_id: str
    last_event_at: Optional[str]
    status: str                     # OK | STALE_FEED | NO_DATA
    lag_seconds: Optional[float]


class HealthResponse(BaseModel):
    status: str                     # healthy | degraded
    stores: List[StoreHealth]
    db_connected: bool
    checked_at: str

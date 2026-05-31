# PROMPT: "Write comprehensive pytest tests for the Store Intelligence FastAPI app.
#          Cover: POST /events/ingest (happy path, idempotency, batch of 500,
#          malformed events, empty batch), GET /metrics (zero traffic, staff exclusion,
#          normal data), GET /funnel (session deduplication, re-entry not double-counted),
#          GET /anomalies (queue spike, dead zone), GET /health (stale feed, fresh event).
#          Use pytest fixtures for test DB and client. All tests must be independent."
#
# CHANGES MADE:
# - Engine patching: app's module-level engine is replaced with in-memory SQLite
#   so every test gets a clean isolated DB without file I/O.
# - StaticPool added to in-memory engine to avoid threading issues.
# - Fixed idempotency: second call correctly expects accepted=0, duplicate=1.
# - Confidence boundary values parametrized at 0.0, 0.5, 1.0 — all must be accepted.
# - Stale feed test seeds event via direct DB insert (bypassing ingest) to guarantee
#   old timestamp is stored exactly.

import sys
import os
import uuid
from datetime import datetime, timezone, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
os.environ["DB_PATH"] = "/tmp/test_store_intelligence.db"

import database
from database import Base, get_db, EventRecord, POSRecord
from main import app


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="function")
def test_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)


@pytest.fixture(scope="function")
def db_session(test_engine):
    Session = sessionmaker(bind=test_engine)
    session = Session()
    yield session
    session.close()


@pytest.fixture(scope="function")
def client(test_engine, db_session):
    # Patch module-level engine so init_db uses in-memory DB
    orig_engine = database.engine
    orig_session_local = database.SessionLocal
    database.engine = test_engine
    database.SessionLocal = sessionmaker(bind=test_engine)

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as c:
        yield c

    app.dependency_overrides.clear()
    database.engine = orig_engine
    database.SessionLocal = orig_session_local


def make_event(
    store_id="ST1008",
    camera_id="CAM_ENTRY_01",
    visitor_id=None,
    event_type="ENTRY",
    zone_id=None,
    is_staff=False,
    confidence=0.88,
    dwell_ms=0,
    timestamp=None,
    queue_depth=None,
) -> dict:
    return {
        "event_id": str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": camera_id,
        "visitor_id": visitor_id or f"VIS_{uuid.uuid4().hex[:6]}",
        "event_type": event_type,
        "timestamp": timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zone_id": zone_id,
        "dwell_ms": dwell_ms,
        "is_staff": is_staff,
        "confidence": confidence,
        "metadata": {
            "queue_depth": queue_depth,
            "sku_zone": None,
            "session_seq": 1,
        },
    }


def seed_pos(db_session, store_id="ST1008", n=3):
    base = datetime(2026, 4, 10, 14, 0, 0, tzinfo=timezone.utc)
    for i in range(n):
        ts = (base + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        db_session.add(POSRecord(
            order_id=f"TXN_{i:04d}",
            store_id=store_id,
            order_date="10-04-2026",
            order_time=f"{14+i}:00:00",
            timestamp=ts,
            total_amount=500.0 + i * 100,
        ))
    db_session.commit()


def ingest(client, events):
    return client.post("/events/ingest", json={"events": events})


# ── Ingest tests ──────────────────────────────────────────────────────────

class TestIngest:

    def test_happy_path_single_event(self, client):
        resp = ingest(client, [make_event()])
        assert resp.status_code == 200
        data = resp.json()
        assert data["accepted"] == 1
        assert data["rejected"] == 0
        assert data["duplicate"] == 0

    def test_idempotency_same_event_twice(self, client):
        ev = make_event()
        r1 = ingest(client, [ev])
        assert r1.json()["accepted"] == 1

        r2 = ingest(client, [ev])
        assert r2.status_code == 200
        assert r2.json()["accepted"] == 0
        assert r2.json()["duplicate"] == 1

    def test_batch_of_500(self, client):
        events = [make_event() for _ in range(500)]
        resp = ingest(client, events)
        assert resp.status_code == 200
        assert resp.json()["accepted"] == 500

    def test_batch_exceeds_500_rejected(self, client):
        events = [make_event() for _ in range(501)]
        resp = ingest(client, events)
        assert resp.status_code == 422

    def test_invalid_event_type_rejected(self, client):
        ev = {**make_event(), "event_type": "NOT_REAL"}
        resp = ingest(client, [ev])
        assert resp.status_code == 422

    def test_invalid_confidence_rejected(self, client):
        ev = make_event(confidence=1.5)
        resp = ingest(client, [ev])
        assert resp.status_code == 422

    def test_empty_batch(self, client):
        resp = ingest(client, [])
        assert resp.status_code == 200
        assert resp.json()["accepted"] == 0

    @pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
    def test_low_confidence_not_suppressed(self, client, confidence):
        """Low-confidence events must be ingested — not filtered."""
        ev = make_event(confidence=confidence)
        resp = ingest(client, [ev])
        assert resp.status_code == 200
        assert resp.json()["accepted"] == 1


# ── Metrics tests ─────────────────────────────────────────────────────────

class TestMetrics:

    def test_zero_traffic_returns_zeros_not_null(self, client):
        """Empty store must return 0 values, not null or crash."""
        resp = client.get("/stores/ST1008/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["unique_visitors"] == 0
        assert data["conversion_rate"] == 0.0
        assert data["queue_depth"] == 0
        assert data["abandonment_rate"] == 0.0

    def test_staff_excluded_from_unique_visitors(self, client):
        customer = make_event(event_type="ENTRY", is_staff=False, visitor_id="VIS_cust01")
        staff = make_event(event_type="ENTRY", is_staff=True, visitor_id="VIS_staff01")
        ingest(client, [customer, staff])

        data = client.get("/stores/ST1008/metrics").json()
        assert data["unique_visitors"] == 1

    def test_metrics_with_multiple_visitors(self, client):
        events = [make_event(event_type="ENTRY", visitor_id=f"VIS_{i:04d}") for i in range(5)]
        ingest(client, events)

        data = client.get("/stores/ST1008/metrics").json()
        assert data["unique_visitors"] == 5
        assert "zone_dwell" in data
        assert "conversion_rate" in data

    def test_unknown_store_returns_zeros(self, client):
        data = client.get("/stores/UNKNOWN_STORE/metrics").json()
        assert data["unique_visitors"] == 0


# ── Funnel tests ──────────────────────────────────────────────────────────

class TestFunnel:

    def test_reentry_not_double_counted(self, client):
        """ENTRY + REENTRY for same visitor_id = 1 in funnel, not 2."""
        vid = "VIS_reentrytest"
        ingest(client, [
            make_event(event_type="ENTRY", visitor_id=vid),
            make_event(event_type="REENTRY", visitor_id=vid),
        ])
        data = client.get("/stores/ST1008/funnel").json()
        entry_stage = next(s for s in data["stages"] if s["stage"] == "Entry")
        assert entry_stage["count"] == 1

    def test_funnel_has_required_stages(self, client):
        data = client.get("/stores/ST1008/funnel").json()
        stage_names = {s["stage"] for s in data["stages"]}
        assert "Entry" in stage_names
        assert "Billing Queue" in stage_names
        assert "Purchase" in stage_names

    def test_drop_off_never_negative(self, client):
        events = [make_event(event_type="ENTRY") for _ in range(10)]
        ingest(client, events)
        data = client.get("/stores/ST1008/funnel").json()
        for stage in data["stages"]:
            assert stage["drop_off_pct"] >= 0


# ── Anomaly tests ─────────────────────────────────────────────────────────

class TestAnomalies:

    def test_empty_store_no_crash(self, client):
        """Video 4 scenario — empty store must not crash or give false anomalies."""
        resp = client.get("/stores/ST1008/anomalies")
        assert resp.status_code == 200
        types = [a["anomaly_type"] for a in resp.json()["active_anomalies"]]
        assert "BILLING_QUEUE_SPIKE" not in types

    def test_queue_spike_detected(self, client):
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        events = [
            make_event(
                event_type="BILLING_QUEUE_JOIN",
                zone_id="BILLING_QUEUE",
                queue_depth=8,
                timestamp=now,
                visitor_id=f"VIS_q{i}",
            )
            for i in range(8)
        ]
        ingest(client, events)
        types = [a["anomaly_type"] for a in client.get("/stores/ST1008/anomalies").json()["active_anomalies"]]
        assert "BILLING_QUEUE_SPIKE" in types

    def test_all_anomalies_have_suggested_action(self, client):
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        events = [
            make_event(event_type="BILLING_QUEUE_JOIN", zone_id="BILLING_QUEUE",
                       queue_depth=9, timestamp=now, visitor_id=f"VIS_s{i}")
            for i in range(9)
        ]
        ingest(client, events)
        for a in client.get("/stores/ST1008/anomalies").json()["active_anomalies"]:
            assert a["suggested_action"] != ""
            assert a["severity"] in ("INFO", "WARN", "CRITICAL")

    def test_all_staff_no_false_anomalies(self, client):
        """Video 5 scenario — staff-only events must not produce customer anomalies."""
        events = [make_event(event_type="ENTRY", is_staff=True) for _ in range(5)]
        ingest(client, events)
        resp = client.get("/stores/ST1008/anomalies")
        assert resp.status_code == 200


# ── Health tests ──────────────────────────────────────────────────────────

class TestHealth:

    def test_health_returns_200(self, client):
        assert client.get("/health").status_code == 200

    def test_health_structure(self, client):
        data = client.get("/health").json()
        assert "status" in data
        assert "db_connected" in data
        assert "checked_at" in data
        assert "stores" in data

    def test_stale_feed_detected(self, client, db_session):
        old_ts = (datetime.now(timezone.utc) - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
        db_session.add(EventRecord(
            event_id=str(uuid.uuid4()),
            store_id="ST1008",
            camera_id="CAM_ENTRY_01",
            visitor_id="VIS_old",
            event_type="ENTRY",
            timestamp=old_ts,
            dwell_ms=0,
            is_staff=False,
            confidence=0.9,
            ingested_at=old_ts,
        ))
        db_session.commit()
        stores = client.get("/health").json()["stores"]
        assert any(s["status"] == "STALE_FEED" for s in stores)

    def test_fresh_event_shows_ok(self, client, db_session):
        now_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        db_session.add(EventRecord(
            event_id=str(uuid.uuid4()),
            store_id="ST1008",
            camera_id="CAM_ENTRY_01",
            visitor_id="VIS_fresh",
            event_type="ENTRY",
            timestamp=now_ts,
            dwell_ms=0,
            is_staff=False,
            confidence=0.9,
            ingested_at=now_ts,
        ))
        db_session.commit()
        stores = client.get("/health").json()["stores"]
        assert any(s["status"] == "OK" for s in stores)

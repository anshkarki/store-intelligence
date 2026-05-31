"""
health.py — Service health endpoint.
Checks DB connectivity and detects stale event feeds per store.
"""
from datetime import datetime, timezone, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import func, text

from database import EventRecord

STALE_FEED_MINUTES = 10


def get_health(db: Session) -> dict:
    """Return service health status."""
    now = datetime.now(timezone.utc)
    db_connected = True
    stores = []

    try:
        # Check DB connectivity
        db.execute(text("SELECT 1"))
    except Exception:
        db_connected = False

    if db_connected:
        # Get last event per store
        results = (
            db.query(
                EventRecord.store_id,
                func.max(EventRecord.timestamp).label("last_event_at"),
            )
            .group_by(EventRecord.store_id)
            .all()
        )

        for row in results:
            try:
                last_ts = datetime.fromisoformat(row.last_event_at.replace("Z", "+00:00"))
                lag = (now - last_ts).total_seconds()
                status = "OK" if lag < STALE_FEED_MINUTES * 60 else "STALE_FEED"
            except Exception:
                lag = None
                status = "NO_DATA"

            stores.append({
                "store_id": row.store_id,
                "last_event_at": row.last_event_at,
                "status": status,
                "lag_seconds": round(lag, 1) if lag is not None else None,
            })

    overall_status = "healthy"
    if not db_connected:
        overall_status = "degraded"
    elif any(s["status"] != "OK" for s in stores):
        overall_status = "degraded"

    return {
        "status": overall_status,
        "stores": stores,
        "db_connected": db_connected,
        "checked_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

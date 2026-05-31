"""
metrics.py — Real-time store metrics computation.

Conversion rate logic:
A visitor "converted" if their visitor_id had a ZONE_ENTER or ZONE_DWELL
in CASH_COUNTER or BILLING_QUEUE within the 5 minutes before any POS
transaction timestamp at the same store.
No customer_id in POS — correlation is by time window + store only.
"""
from datetime import datetime, timezone, timedelta
from typing import List, Optional
from sqlalchemy.orm import Session
from sqlalchemy import func, and_, or_

from database import EventRecord, POSRecord


BILLING_ZONE_IDS = {"CASH_COUNTER", "BILLING_QUEUE"}
CONVERSION_WINDOW_MIN = 5
TODAY_WINDOW_HOURS = 24


def _today_start() -> str:
    """ISO timestamp for start of current analysis window (last 24h)."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=TODAY_WINDOW_HOURS)
    return cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_ts(ts_str: str) -> datetime:
    return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))


def get_metrics(db: Session, store_id: str) -> dict:
    """Compute real-time metrics for a store."""
    # All customer events (is_staff=False) for this store in the window
    base_q = db.query(EventRecord).filter(
        EventRecord.store_id == store_id,
        EventRecord.is_staff == False,
    )

    # Unique visitors (customers who ENTERED)
    entry_events = base_q.filter(
        EventRecord.event_type.in_(["ENTRY", "REENTRY"])
    ).all()
    unique_visitors = len(set(e.visitor_id for e in entry_events))

    # Conversion rate
    conversion_rate = _compute_conversion_rate(db, store_id)

    # Average dwell across all zones
    dwell_events = base_q.filter(
        EventRecord.event_type == "ZONE_DWELL"
    ).all()
    avg_dwell = (
        sum(e.dwell_ms for e in dwell_events) / len(dwell_events)
        if dwell_events else 0.0
    )

    # Per-zone dwell
    zone_dwell = _compute_zone_dwell(db, store_id)

    # Current queue depth (visitors in billing zone with no subsequent EXIT)
    queue_depth = _compute_queue_depth(db, store_id)

    # Abandonment rate
    abandonment_rate = _compute_abandonment_rate(db, store_id)

    # Total POS transactions
    txn_count = db.query(POSRecord).filter(
        POSRecord.store_id == store_id
    ).count()

    return {
        "store_id": store_id,
        "period": "today",
        "unique_visitors": unique_visitors,
        "conversion_rate": round(conversion_rate, 4),
        "avg_dwell_ms": round(avg_dwell, 1),
        "zone_dwell": zone_dwell,
        "queue_depth": queue_depth,
        "abandonment_rate": round(abandonment_rate, 4),
        "total_transactions": txn_count,
        "computed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _compute_conversion_rate(db: Session, store_id: str) -> float:
    """
    Conversion = visitors in billing zone within 5 min before a POS transaction.
    Denominator = unique customer visitors (ENTRY events, is_staff=False).
    """
    # Get all POS transactions for this store
    transactions = db.query(POSRecord).filter(
        POSRecord.store_id == store_id
    ).all()

    if not transactions:
        return 0.0

    # Get all visitors who entered
    entry_visitors = set(
        e.visitor_id for e in db.query(EventRecord).filter(
            EventRecord.store_id == store_id,
            EventRecord.event_type.in_(["ENTRY", "REENTRY"]),
            EventRecord.is_staff == False,
        ).all()
    )

    if not entry_visitors:
        return 0.0

    # For each transaction, find visitors in billing zone within the window before it
    converted_visitors = set()
    for txn in transactions:
        txn_ts = _parse_ts(txn.timestamp)
        window_start = (txn_ts - timedelta(minutes=CONVERSION_WINDOW_MIN)).strftime("%Y-%m-%dT%H:%M:%SZ")
        window_end = txn.timestamp

        billing_visitors = db.query(EventRecord.visitor_id).filter(
            EventRecord.store_id == store_id,
            EventRecord.zone_id.in_(list(BILLING_ZONE_IDS)),
            EventRecord.is_staff == False,
            EventRecord.timestamp >= window_start,
            EventRecord.timestamp <= window_end,
        ).distinct().all()

        for (vid,) in billing_visitors:
            if vid in entry_visitors:
                converted_visitors.add(vid)

    return len(converted_visitors) / len(entry_visitors) if entry_visitors else 0.0


def _compute_zone_dwell(db: Session, store_id: str) -> List[dict]:
    """Average dwell time per zone for customer events."""
    results = (
        db.query(
            EventRecord.zone_id,
            func.avg(EventRecord.dwell_ms).label("avg_dwell"),
            func.count(EventRecord.event_id).label("visit_count"),
        )
        .filter(
            EventRecord.store_id == store_id,
            EventRecord.event_type == "ZONE_DWELL",
            EventRecord.is_staff == False,
            EventRecord.zone_id.isnot(None),
        )
        .group_by(EventRecord.zone_id)
        .all()
    )
    return [
        {
            "zone_id": r.zone_id,
            "avg_dwell_ms": round(r.avg_dwell or 0, 1),
            "visit_count": r.visit_count,
        }
        for r in results
    ]


def _compute_queue_depth(db: Session, store_id: str) -> int:
    """
    Current queue depth = distinct visitors who joined billing queue
    and have not exited the store since.
    """
    joined = db.query(EventRecord.visitor_id).filter(
        EventRecord.store_id == store_id,
        EventRecord.event_type == "BILLING_QUEUE_JOIN",
        EventRecord.is_staff == False,
    ).subquery()

    exited = db.query(EventRecord.visitor_id).filter(
        EventRecord.store_id == store_id,
        EventRecord.event_type == "EXIT",
        EventRecord.is_staff == False,
    ).subquery()

    still_in_queue = db.query(joined.c.visitor_id).filter(
        ~joined.c.visitor_id.in_(db.query(exited.c.visitor_id))
    ).distinct().count()

    return still_in_queue


def _compute_abandonment_rate(db: Session, store_id: str) -> float:
    """
    Abandonment = visitors who joined billing queue but exited
    without a correlated POS transaction.
    """
    queue_joiners = set(
        e.visitor_id for e in db.query(EventRecord).filter(
            EventRecord.store_id == store_id,
            EventRecord.event_type == "BILLING_QUEUE_JOIN",
            EventRecord.is_staff == False,
        ).all()
    )
    if not queue_joiners:
        return 0.0

    transactions = db.query(POSRecord).filter(
        POSRecord.store_id == store_id
    ).all()

    converted = set()
    for txn in transactions:
        txn_ts = _parse_ts(txn.timestamp)
        window_start = (txn_ts - timedelta(minutes=CONVERSION_WINDOW_MIN)).strftime("%Y-%m-%dT%H:%M:%SZ")
        billing_v = db.query(EventRecord.visitor_id).filter(
            EventRecord.store_id == store_id,
            EventRecord.zone_id.in_(list(BILLING_ZONE_IDS)),
            EventRecord.is_staff == False,
            EventRecord.timestamp >= window_start,
            EventRecord.timestamp <= txn.timestamp,
        ).distinct().all()
        for (vid,) in billing_v:
            if vid in queue_joiners:
                converted.add(vid)

    abandoned = queue_joiners - converted
    return len(abandoned) / len(queue_joiners)

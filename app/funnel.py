"""
funnel.py — Session-based conversion funnel.

Session = all events for one visitor_id between their ENTRY and EXIT.
Re-entries are treated as the same visitor (not double-counted).
Funnel stages:
  1. Entry      — had an ENTRY event
  2. Zone Visit — had at least one ZONE_ENTER event (any zone)
  3. Billing    — had a BILLING_QUEUE_JOIN or zone event in CASH_COUNTER/BILLING_QUEUE
  4. Purchase   — had a correlated POS transaction (5-min window)
"""
from datetime import datetime, timedelta, timezone
from typing import List, Dict
from sqlalchemy.orm import Session

from database import EventRecord, POSRecord

BILLING_ZONE_IDS = {"CASH_COUNTER", "BILLING_QUEUE"}
CONVERSION_WINDOW_MIN = 5


def _parse_ts(ts_str: str) -> datetime:
    return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))


def get_funnel(db: Session, store_id: str) -> dict:
    """Compute conversion funnel for a store."""
    # All customer events
    all_events = db.query(EventRecord).filter(
        EventRecord.store_id == store_id,
        EventRecord.is_staff == False,
    ).order_by(EventRecord.timestamp).all()

    # All POS transactions
    transactions = db.query(POSRecord).filter(
        POSRecord.store_id == store_id
    ).all()
    txn_timestamps = [_parse_ts(t.timestamp) for t in transactions]

    # Group events by visitor_id
    visitor_events: Dict[str, List] = {}
    for ev in all_events:
        if ev.visitor_id not in visitor_events:
            visitor_events[ev.visitor_id] = []
        visitor_events[ev.visitor_id].append(ev)

    stage_entry = set()
    stage_zone_visit = set()
    stage_billing = set()
    stage_purchase = set()

    for visitor_id, events in visitor_events.items():
        event_types = {e.event_type for e in events}
        zone_ids = {e.zone_id for e in events if e.zone_id}

        # Stage 1: Entry
        if "ENTRY" in event_types or "REENTRY" in event_types:
            stage_entry.add(visitor_id)
        else:
            continue  # If no entry, don't count in funnel

        # Stage 2: Zone Visit (any non-billing zone)
        non_billing_zones = zone_ids - BILLING_ZONE_IDS
        if non_billing_zones or any(e.event_type in ("ZONE_ENTER", "ZONE_DWELL") for e in events):
            stage_zone_visit.add(visitor_id)

        # Stage 3: Billing zone reached
        if (
            zone_ids & BILLING_ZONE_IDS or
            any(e.event_type == "BILLING_QUEUE_JOIN" for e in events)
        ):
            stage_billing.add(visitor_id)

        # Stage 4: Purchase (within 5-min window before any transaction)
        visitor_billing_times = [
            _parse_ts(e.timestamp)
            for e in events
            if e.zone_id in BILLING_ZONE_IDS or e.event_type == "BILLING_QUEUE_JOIN"
        ]
        for txn_ts in txn_timestamps:
            window_start = txn_ts - timedelta(minutes=CONVERSION_WINDOW_MIN)
            for bt in visitor_billing_times:
                if window_start <= bt <= txn_ts:
                    stage_purchase.add(visitor_id)
                    break

    total = len(stage_entry)
    counts = [
        ("Entry", len(stage_entry)),
        ("Zone Visit", len(stage_zone_visit)),
        ("Billing Queue", len(stage_billing)),
        ("Purchase", len(stage_purchase)),
    ]

    stages = []
    for i, (stage_name, count) in enumerate(counts):
        prev_count = counts[i - 1][1] if i > 0 else count
        drop_off = 0.0
        if prev_count > 0 and i > 0:
            drop_off = round((prev_count - count) / prev_count * 100, 1)
        stages.append({
            "stage": stage_name,
            "count": count,
            "drop_off_pct": drop_off,
        })

    return {
        "store_id": store_id,
        "period": "today",
        "stages": stages,
        "total_sessions": total,
    }

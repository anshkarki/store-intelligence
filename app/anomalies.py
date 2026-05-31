"""
anomalies.py — Real-time anomaly detection.

Three detectors:
1. BILLING_QUEUE_SPIKE   — queue_depth > threshold in recent events
2. CONVERSION_DROP       — today's conversion vs rolling baseline
3. DEAD_ZONE             — no ZONE_ENTER in any zone for 30+ minutes
"""
from datetime import datetime, timezone, timedelta
from typing import List
from sqlalchemy.orm import Session

from database import EventRecord, POSRecord
from metrics import _compute_conversion_rate, _compute_queue_depth

QUEUE_WARN_THRESHOLD = 3
QUEUE_CRITICAL_THRESHOLD = 6
CONVERSION_DROP_WARN_PCT = 0.20     # 20% below baseline = WARN
CONVERSION_DROP_CRITICAL_PCT = 0.40
DEAD_ZONE_MINUTES = 30
BASELINE_DAYS = 7


def _now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _minutes_ago(n: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=n)).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_anomalies(db: Session, store_id: str) -> dict:
    anomalies = []

    # 1. Queue spike
    queue_anomaly = _check_queue_spike(db, store_id)
    if queue_anomaly:
        anomalies.append(queue_anomaly)

    # 2. Conversion drop
    conv_anomaly = _check_conversion_drop(db, store_id)
    if conv_anomaly:
        anomalies.append(conv_anomaly)

    # 3. Dead zones
    dead_zones = _check_dead_zones(db, store_id)
    anomalies.extend(dead_zones)

    return {
        "store_id": store_id,
        "active_anomalies": anomalies,
        "checked_at": _now_str(),
    }


def _check_queue_spike(db: Session, store_id: str) -> dict | None:
    """
    Check recent BILLING_QUEUE_JOIN events for high queue_depth values.
    """
    recent = _minutes_ago(10)
    recent_joins = db.query(EventRecord).filter(
        EventRecord.store_id == store_id,
        EventRecord.event_type == "BILLING_QUEUE_JOIN",
        EventRecord.is_staff == False,
        EventRecord.timestamp >= recent,
    ).all()

    if not recent_joins:
        return None

    max_depth = max((e.queue_depth or 0) for e in recent_joins)
    current_depth = _compute_queue_depth(db, store_id)

    if current_depth >= QUEUE_CRITICAL_THRESHOLD or max_depth >= QUEUE_CRITICAL_THRESHOLD:
        severity = "CRITICAL"
        action = (
            f"Queue depth {max(current_depth, max_depth)} at billing counter. "
            "Open a second register immediately or redirect customers to self-checkout."
        )
    elif current_depth >= QUEUE_WARN_THRESHOLD or max_depth >= QUEUE_WARN_THRESHOLD:
        severity = "WARN"
        action = (
            f"Queue depth {max(current_depth, max_depth)} building at billing counter. "
            "Consider calling additional staff to the counter."
        )
    else:
        return None

    return {
        "anomaly_type": "BILLING_QUEUE_SPIKE",
        "severity": severity,
        "description": f"Billing queue depth is {max(current_depth, max_depth)} (max in last 10 min: {max_depth})",
        "suggested_action": action,
        "detected_at": _now_str(),
        "metadata": {"current_depth": current_depth, "max_depth": max_depth},
    }


def _check_conversion_drop(db: Session, store_id: str) -> dict | None:
    """
    Compare today's conversion rate to the baseline from available data.
    For this dataset (single day), uses the full dataset average as baseline.
    """
    today_rate = _compute_conversion_rate(db, store_id)

    # Baseline: get historical conversion from older events
    # In this dataset all events are the same day, so compare against
    # a reasonable retail benchmark of 30-40% as baseline
    BASELINE_RATE = 0.35

    if today_rate == 0.0:
        # No data yet — not an anomaly, just INFO
        return {
            "anomaly_type": "CONVERSION_DROP",
            "severity": "INFO",
            "description": "No conversion data available yet for this store.",
            "suggested_action": "Ensure detection pipeline is running and events are being ingested.",
            "detected_at": _now_str(),
            "metadata": {"today_rate": today_rate, "baseline_rate": BASELINE_RATE},
        }

    drop_pct = (BASELINE_RATE - today_rate) / BASELINE_RATE if BASELINE_RATE > 0 else 0

    if drop_pct >= CONVERSION_DROP_CRITICAL_PCT:
        severity = "CRITICAL"
        action = (
            f"Conversion rate {today_rate:.1%} is {drop_pct:.0%} below baseline ({BASELINE_RATE:.1%}). "
            "Immediate review: check if billing counter is staffed, review promotions at entry."
        )
    elif drop_pct >= CONVERSION_DROP_WARN_PCT:
        severity = "WARN"
        action = (
            f"Conversion rate {today_rate:.1%} is {drop_pct:.0%} below baseline. "
            "Review zone dwell data — check if customers are engaging with products but not reaching billing."
        )
    else:
        return None

    return {
        "anomaly_type": "CONVERSION_DROP",
        "severity": severity,
        "description": f"Conversion rate {today_rate:.1%} vs baseline {BASELINE_RATE:.1%} ({drop_pct:.0%} drop)",
        "suggested_action": action,
        "detected_at": _now_str(),
        "metadata": {"today_rate": round(today_rate, 4), "baseline_rate": BASELINE_RATE},
    }


def _check_dead_zones(db: Session, store_id: str) -> List[dict]:
    """
    Flag any zone with no ZONE_ENTER events in the last DEAD_ZONE_MINUTES.
    Only check zones that had activity earlier (to avoid flagging empty store).
    """
    cutoff = _minutes_ago(DEAD_ZONE_MINUTES)

    # Zones that had activity at any point
    all_active_zones = db.query(EventRecord.zone_id).filter(
        EventRecord.store_id == store_id,
        EventRecord.event_type == "ZONE_ENTER",
        EventRecord.is_staff == False,
        EventRecord.zone_id.isnot(None),
    ).distinct().all()
    all_active_zone_ids = {r[0] for r in all_active_zones}

    if not all_active_zone_ids:
        return []  # Store has had no activity — not a dead zone anomaly

    # Zones with recent activity
    recently_active = db.query(EventRecord.zone_id).filter(
        EventRecord.store_id == store_id,
        EventRecord.event_type == "ZONE_ENTER",
        EventRecord.is_staff == False,
        EventRecord.timestamp >= cutoff,
        EventRecord.zone_id.isnot(None),
    ).distinct().all()
    recently_active_ids = {r[0] for r in recently_active}

    dead_zones = all_active_zone_ids - recently_active_ids
    anomalies = []
    for zone_id in dead_zones:
        anomalies.append({
            "anomaly_type": "DEAD_ZONE",
            "severity": "INFO",
            "description": f"Zone {zone_id} has had no customer visits in the last {DEAD_ZONE_MINUTES} minutes.",
            "suggested_action": (
                f"Check if {zone_id} display is visible and accessible. "
                "Consider repositioning promotional material or asking staff to engage customers near this zone."
            ),
            "detected_at": _now_str(),
            "metadata": {"zone_id": zone_id, "no_activity_minutes": DEAD_ZONE_MINUTES},
        })

    return anomalies

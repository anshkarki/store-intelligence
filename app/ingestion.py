"""
ingestion.py — Event ingest with idempotency, deduplication, and POS loading.
"""
import os
import json
import pandas as pd
from datetime import datetime, timezone
from typing import List, Tuple
from sqlalchemy.orm import Session
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from database import EventRecord, POSRecord


def ingest_events(db: Session, events: list) -> Tuple[int, int, int, List[dict]]:
    """
    Ingest a batch of validated event dicts.
    Returns (accepted, rejected, duplicate, errors).
    Idempotent by event_id — same event ingested twice = no duplicate row.
    """
    accepted = 0
    rejected = 0
    duplicate = 0
    errors = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for ev in events:
        try:
            existing = db.query(EventRecord).filter(
                EventRecord.event_id == ev["event_id"]
            ).first()

            if existing:
                duplicate += 1
                continue

            record = EventRecord(
                event_id=ev["event_id"],
                store_id=ev["store_id"],
                camera_id=ev["camera_id"],
                visitor_id=ev["visitor_id"],
                event_type=ev["event_type"],
                timestamp=ev["timestamp"],
                zone_id=ev.get("zone_id"),
                dwell_ms=ev.get("dwell_ms", 0),
                is_staff=ev.get("is_staff", False),
                confidence=ev["confidence"],
                queue_depth=ev.get("metadata", {}).get("queue_depth"),
                sku_zone=ev.get("metadata", {}).get("sku_zone"),
                session_seq=ev.get("metadata", {}).get("session_seq", 0),
                ingested_at=now,
            )
            db.add(record)
            accepted += 1
        except Exception as e:
            rejected += 1
            errors.append({"event_id": ev.get("event_id", "unknown"), "error": str(e)})

    try:
        db.commit()
    except Exception as e:
        db.rollback()
        return 0, len(events), 0, [{"error": str(e)}]

    return accepted, rejected, duplicate, errors


def load_pos_from_csv(db: Session, csv_path: str) -> int:
    """
    Load POS transactions from CSV into the database.
    Idempotent — skips existing order_ids.
    Returns number of new records inserted.
    """
    if not os.path.exists(csv_path):
        return 0

    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset=["order_id", "invoice_number"])

    # Aggregate to one row per order_id (multiple items per order)
    orders = df.groupby("order_id").agg(
        order_date=("order_date", "first"),
        order_time=("order_time", "first"),
        store_id=("store_id", "first"),
        total_amount=("total_amount", "sum"),
        customer_name=("customer_name", "first"),
        customer_number=("customer_number", "first"),
        dep_name=("dep_name", "first"),
    ).reset_index()

    inserted = 0
    for _, row in orders.iterrows():
        existing = db.query(POSRecord).filter(
            POSRecord.order_id == str(row["order_id"])
        ).first()
        if existing:
            continue

        # Parse timestamp — format: DD-MM-YYYY HH:MM:SS
        try:
            date_str = str(row["order_date"]).strip()
            time_str = str(row["order_time"]).strip()
            # Handle both DD-MM-YYYY and YYYY-MM-DD formats
            for fmt in ["%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y"]:
                try:
                    dt = datetime.strptime(f"{date_str} {time_str}", f"{fmt} %H:%M:%S")
                    break
                except ValueError:
                    continue
            else:
                continue
            iso_ts = dt.replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            continue

        record = POSRecord(
            order_id=str(row["order_id"]),
            store_id=str(row["store_id"]),
            order_date=str(row["order_date"]),
            order_time=str(row["order_time"]),
            timestamp=iso_ts,
            total_amount=float(row["total_amount"]),
            customer_name=str(row.get("customer_name", "")),
            customer_number=str(row.get("customer_number", "")),
            dep_name=str(row.get("dep_name", "")),
        )
        db.add(record)
        inserted += 1

    db.commit()
    return inserted


def load_events_from_jsonl(db: Session, jsonl_path: str) -> Tuple[int, int]:
    """
    Bulk-load events from a JSONL file produced by the detection pipeline.
    Returns (accepted, skipped).
    """
    if not os.path.exists(jsonl_path):
        return 0, 0

    events = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    # Batch in chunks of 500
    total_accepted = 0
    total_dup = 0
    for i in range(0, len(events), 500):
        batch = events[i:i+500]
        accepted, rejected, dup, _ = ingest_events(db, batch)
        total_accepted += accepted
        total_dup += dup

    return total_accepted, total_dup

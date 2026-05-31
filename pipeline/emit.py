"""
Event schema definitions and emission helpers.
Every event emitted by the detection pipeline must conform to this schema.
"""
import uuid
import json
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, asdict


EVENT_TYPES = [
    "ENTRY",
    "EXIT",
    "ZONE_ENTER",
    "ZONE_EXIT",
    "ZONE_DWELL",
    "BILLING_QUEUE_JOIN",
    "BILLING_QUEUE_ABANDON",
    "REENTRY",
]


@dataclass
class EventMetadata:
    queue_depth: Optional[int] = None
    sku_zone: Optional[str] = None
    session_seq: int = 0


@dataclass
class StoreEvent:
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: str
    timestamp: str           # ISO-8601 UTC
    zone_id: Optional[str]
    dwell_ms: int
    is_staff: bool
    confidence: float
    metadata: EventMetadata
    event_id: str = None

    def __post_init__(self):
        if self.event_id is None:
            self.event_id = str(uuid.uuid4())

    def to_dict(self) -> dict:
        d = asdict(self)
        d["is_staff"] = bool(d["is_staff"])
        d["confidence"] = float(d["confidence"])
        d["dwell_ms"] = int(d["dwell_ms"])
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


def make_timestamp(clip_start: datetime, frame_idx: int, fps: float) -> str:
    """Convert frame index to ISO-8601 UTC timestamp."""
    offset_seconds = frame_idx / fps
    ts = clip_start.timestamp() + offset_seconds
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def emit_entry(
    store_id: str,
    camera_id: str,
    visitor_id: str,
    timestamp: str,
    is_staff: bool,
    confidence: float,
    session_seq: int,
) -> StoreEvent:
    return StoreEvent(
        store_id=store_id,
        camera_id=camera_id,
        visitor_id=visitor_id,
        event_type="ENTRY",
        timestamp=timestamp,
        zone_id=None,
        dwell_ms=0,
        is_staff=is_staff,
        confidence=confidence,
        metadata=EventMetadata(session_seq=session_seq),
    )


def emit_exit(
    store_id: str,
    camera_id: str,
    visitor_id: str,
    timestamp: str,
    is_staff: bool,
    confidence: float,
    session_seq: int,
) -> StoreEvent:
    return StoreEvent(
        store_id=store_id,
        camera_id=camera_id,
        visitor_id=visitor_id,
        event_type="EXIT",
        timestamp=timestamp,
        zone_id=None,
        dwell_ms=0,
        is_staff=is_staff,
        confidence=confidence,
        metadata=EventMetadata(session_seq=session_seq),
    )


def emit_zone_enter(
    store_id: str,
    camera_id: str,
    visitor_id: str,
    timestamp: str,
    zone_id: str,
    sku_zone: Optional[str],
    is_staff: bool,
    confidence: float,
    session_seq: int,
) -> StoreEvent:
    return StoreEvent(
        store_id=store_id,
        camera_id=camera_id,
        visitor_id=visitor_id,
        event_type="ZONE_ENTER",
        timestamp=timestamp,
        zone_id=zone_id,
        dwell_ms=0,
        is_staff=is_staff,
        confidence=confidence,
        metadata=EventMetadata(sku_zone=sku_zone, session_seq=session_seq),
    )


def emit_zone_exit(
    store_id: str,
    camera_id: str,
    visitor_id: str,
    timestamp: str,
    zone_id: str,
    dwell_ms: int,
    sku_zone: Optional[str],
    is_staff: bool,
    confidence: float,
    session_seq: int,
) -> StoreEvent:
    return StoreEvent(
        store_id=store_id,
        camera_id=camera_id,
        visitor_id=visitor_id,
        event_type="ZONE_EXIT",
        timestamp=timestamp,
        zone_id=zone_id,
        dwell_ms=dwell_ms,
        is_staff=is_staff,
        confidence=confidence,
        metadata=EventMetadata(sku_zone=sku_zone, session_seq=session_seq),
    )


def emit_zone_dwell(
    store_id: str,
    camera_id: str,
    visitor_id: str,
    timestamp: str,
    zone_id: str,
    dwell_ms: int,
    sku_zone: Optional[str],
    is_staff: bool,
    confidence: float,
    session_seq: int,
) -> StoreEvent:
    return StoreEvent(
        store_id=store_id,
        camera_id=camera_id,
        visitor_id=visitor_id,
        event_type="ZONE_DWELL",
        timestamp=timestamp,
        zone_id=zone_id,
        dwell_ms=dwell_ms,
        is_staff=is_staff,
        confidence=confidence,
        metadata=EventMetadata(sku_zone=sku_zone, session_seq=session_seq),
    )


def emit_billing_queue_join(
    store_id: str,
    camera_id: str,
    visitor_id: str,
    timestamp: str,
    queue_depth: int,
    is_staff: bool,
    confidence: float,
    session_seq: int,
) -> StoreEvent:
    return StoreEvent(
        store_id=store_id,
        camera_id=camera_id,
        visitor_id=visitor_id,
        event_type="BILLING_QUEUE_JOIN",
        timestamp=timestamp,
        zone_id="BILLING_QUEUE",
        dwell_ms=0,
        is_staff=is_staff,
        confidence=confidence,
        metadata=EventMetadata(queue_depth=queue_depth, session_seq=session_seq),
    )


def emit_reentry(
    store_id: str,
    camera_id: str,
    visitor_id: str,
    timestamp: str,
    is_staff: bool,
    confidence: float,
    session_seq: int,
) -> StoreEvent:
    return StoreEvent(
        store_id=store_id,
        camera_id=camera_id,
        visitor_id=visitor_id,
        event_type="REENTRY",
        timestamp=timestamp,
        zone_id=None,
        dwell_ms=0,
        is_staff=is_staff,
        confidence=confidence,
        metadata=EventMetadata(session_seq=session_seq),
    )


class EventWriter:
    """Writes events to a JSONL file."""

    def __init__(self, output_path: str):
        self.output_path = output_path
        self._file = open(output_path, "w")
        self._count = 0

    def write(self, event: StoreEvent):
        self._file.write(event.to_json() + "\n")
        self._count += 1

    def flush(self):
        self._file.flush()

    def close(self):
        self._file.close()
        print(f"[EventWriter] Wrote {self._count} events to {self.output_path}")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

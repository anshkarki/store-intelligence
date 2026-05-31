"""
database.py — SQLite database with WAL mode for concurrent reads.

Design choice: SQLite over PostgreSQL.
Brigade Rd store has ~100 transactions/day and short video clips.
Event volume doesn't justify Postgres overhead. SQLite WAL mode
handles concurrent API reads without locking.
See CHOICES.md for full reasoning.
"""
import os
from sqlalchemy import (
    create_engine, Column, String, Integer, Float, Boolean,
    Text, Index, event
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from sqlalchemy.pool import StaticPool

DB_PATH = os.environ.get("DB_PATH", "/app/data/store_intelligence.db")

# Use StaticPool for SQLite to avoid connection issues in async context
engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
    echo=False,
)


@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_conn, _):
    """Enable WAL mode and foreign keys on every connection."""
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


Base = declarative_base()
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


class EventRecord(Base):
    __tablename__ = "events"

    event_id = Column(String, primary_key=True)
    store_id = Column(String, nullable=False, index=True)
    camera_id = Column(String, nullable=False)
    visitor_id = Column(String, nullable=False, index=True)
    event_type = Column(String, nullable=False, index=True)
    timestamp = Column(String, nullable=False, index=True)
    zone_id = Column(String, nullable=True)
    dwell_ms = Column(Integer, default=0)
    is_staff = Column(Boolean, default=False, index=True)
    confidence = Column(Float, nullable=False)
    queue_depth = Column(Integer, nullable=True)
    sku_zone = Column(String, nullable=True)
    session_seq = Column(Integer, default=0)
    ingested_at = Column(String, nullable=False)


class POSRecord(Base):
    __tablename__ = "pos_transactions"

    order_id = Column(String, primary_key=True)
    store_id = Column(String, nullable=False, index=True)
    order_date = Column(String, nullable=False)
    order_time = Column(String, nullable=False)
    timestamp = Column(String, nullable=False, index=True)   # ISO-8601
    total_amount = Column(Float, nullable=False)
    customer_name = Column(String, nullable=True)
    customer_number = Column(String, nullable=True)
    dep_name = Column(String, nullable=True)


# Compound index for fast store+timestamp queries
Index("ix_events_store_ts", EventRecord.store_id, EventRecord.timestamp)
Index("ix_events_store_type", EventRecord.store_id, EventRecord.event_type)
Index("ix_pos_store_ts", POSRecord.store_id, POSRecord.timestamp)


def init_db():
    """Create all tables."""
    db_dir = os.path.dirname(DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    Base.metadata.create_all(bind=engine)


def get_db() -> Session:
    """FastAPI dependency — yields a DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

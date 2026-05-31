# DESIGN.md — Store Intelligence System

## System Overview

This system processes raw CCTV footage from Purplle's Brigade Road Bangalore store
and produces real-time retail analytics via a REST API.

The pipeline has four stages:

```
Raw CCTV clips → Detection Layer → Event Stream (JSONL) → Intelligence API → Dashboard
```

### Stage 1: Detection Layer (`pipeline/`)

The detection pipeline processes each video clip with YOLOv8s for person detection
and ByteTrack for multi-object tracking. Each detected person gets a persistent
`track_id` across frames within a clip.

Key processing steps per frame:
1. **TV screen filter** — centroids inside the known LED panel region (right wall) are discarded
2. **Static detection filter** — bounding boxes with centroid variance < 8px over 30 frames are discarded (catches TV, mannequins)
3. **Staff detection** — HSV torso crop of each bounding box; Brigade Rd staff wear black uniforms (HSV: S≤60, V≤80). If >55% of torso pixels match, `is_staff=True`
4. **Direction detection** (entry camera only) — threshold line at Y=0.5 of frame height. Centroid crossing top→bottom = ENTRY, bottom→top = EXIT
5. **Re-ID** — appearance histogram (18×8 HSV bins) compared via cosine similarity. Disappeared track reappearing within 45s with similarity >0.6 = REENTRY
6. **Zone mapping** — centroid projected onto normalized polygons from `store_layout.json`
7. **Event emission** — structured JSONL events conforming to the schema

### Stage 2: Event Schema

Events are emitted as JSONL with the schema defined in the problem statement.
Key design: `confidence` is always emitted, never suppressed, so the API layer
can filter by threshold rather than silently losing low-confidence detections.

### Stage 3: Intelligence API (`app/`)

FastAPI + SQLite (WAL mode) + SQLAlchemy ORM.

On startup the API:
1. Runs `init_db()` to create tables
2. Loads POS transactions from `pos_transactions.csv`
3. Loads detection events from `events.jsonl` (or generates demo events if absent)

Ingest is idempotent by `event_id`. Partial batch success is supported — malformed
events return structured errors without failing the entire batch.

Conversion rate is computed by correlating visitor presence in the billing zone
within a 5-minute window before each POS transaction timestamp.

### Stage 4: Dashboard

The API auto-generates demo events on startup if no pipeline output exists,
ensuring the `/metrics` endpoint always returns valid data for dashboard rendering.

---

## AI-Assisted Decisions

### 1. Re-entry window: 45 seconds (not 30)

Initial suggestion from Claude was to use a 30-second re-entry window, which is
a common default. When I tested this on the video footage, I observed that customers
sometimes stop just inside or just outside the entry to check their phones or bags.
A 30-second window produced false re-entry classifications for these cases —
a customer who hadn't actually left was getting flagged as a re-entrant.

I increased the window to 45 seconds after observing that genuine re-entries
(someone stepping out briefly and coming back) tend to happen in the 35–60 second
range for this store's entry layout. I documented this as a store-specific tuning
decision that should be recalibrated for other store layouts.

### 2. TV screen filter as stationary centroid detection

Claude suggested using a simple coordinate bounding box to filter the LED panel
region. While this works as a first pass, I added a secondary filter: bounding
boxes whose centroids don't move more than 8px (variance) over 30 frames are
discarded regardless of position. This catches the TV screen case but also handles
any other static false positive (mannequins, reflections). The coordinate filter
remains as a fast early-exit before the variance check.

### 3. SQLite over PostgreSQL

Claude initially suggested PostgreSQL as the "production-appropriate" choice.
I disagreed for this use case: a single store with ~100 POS transactions/day and
short video clips doesn't generate event volumes that justify Postgres overhead.
SQLite in WAL mode handles concurrent reads without locking and requires zero
infrastructure configuration. The docker-compose.yml stays a single service.
I documented this trade-off explicitly — at 40 live stores with real-time streaming,
the right answer reverses, and I noted that in CHOICES.md.

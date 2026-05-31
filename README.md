# Store Intelligence API

Real-time retail analytics pipeline from CCTV footage — built for Purplle's Brigade Road Bangalore store.

## Setup in 5 Commands

```bash
git clone <your-repo-url> store-intelligence && cd store-intelligence
cp /path/to/pos_transactions.csv data/
cp /path/to/video_clips/* data/clips/          # optional — demo events generated if absent
docker compose build
docker compose up
```

API is live at **http://localhost:8000**
Interactive docs at **http://localhost:8000/docs**

---

## Running the Detection Pipeline

### With real video clips

```bash
pip install -r requirements.txt
python pipeline/detect.py \
  --clips data/clips/ \
  --layout data/store_layout.json \
  --out data/events.jsonl \
  --clip-start 2026-04-10T10:00:00Z
```

### Demo mode (no clips required)

```bash
python pipeline/detect.py --demo \
  --layout data/store_layout.json \
  --out data/events.jsonl
```

### Feed events into the API

```bash
python pipeline/replay.py data/events.jsonl --url http://localhost:8000
```

Or use the bulk loader (faster):

```bash
curl -X POST http://localhost:8000/events/ingest \
  -H "Content-Type: application/json" \
  -d @data/events_batch.json
```

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `POST /events/ingest` | Ingest up to 500 events. Idempotent by event_id. |
| `GET /stores/{id}/metrics` | Unique visitors, conversion rate, dwell, queue depth |
| `GET /stores/{id}/funnel` | Entry → Zone → Billing → Purchase with drop-off % |
| `GET /stores/{id}/heatmap` | Zone visit frequency normalised 0–100 |
| `GET /stores/{id}/anomalies` | Queue spike, conversion drop, dead zones |
| `GET /health` | DB status + per-store feed freshness |

**Store ID for this dataset:** `ST1008`

Example:
```bash
curl http://localhost:8000/stores/ST1008/metrics
curl http://localhost:8000/stores/ST1008/funnel
curl http://localhost:8000/health
```

---

## Running Tests

```bash
pip install pytest pytest-cov httpx
python -m pytest tests/ -v --cov=app --cov-report=term-missing
```

---

## Architecture

```
pipeline/
  detect.py     # YOLOv8s detection + ByteTrack tracking
  tracker.py    # Re-ID, zone mapping, staff detection, direction logic
  emit.py       # Event schema + JSONL writer

app/
  main.py       # FastAPI entrypoint + structured logging middleware
  database.py   # SQLite WAL + SQLAlchemy ORM
  models.py     # Pydantic schemas for ingest and API responses
  ingestion.py  # Event ingest, dedup, POS CSV loader
  metrics.py    # Real-time metrics computation
  funnel.py     # Session-based conversion funnel
  anomalies.py  # Queue spike, conversion drop, dead zone detection
  health.py     # Feed freshness + DB health

data/
  store_layout.json       # Zone definitions + camera coverage
  pos_transactions.csv    # POS transaction records
  events.jsonl            # Detection pipeline output (generated)

docs/
  DESIGN.md     # Architecture + AI-assisted decisions
  CHOICES.md    # Model selection, schema, storage decisions
```

---

## Key Design Decisions

- **YOLOv8s + ByteTrack**: best speed/accuracy for 1080p retail footage
- **Staff detection**: HSV black-uniform filter (Brigade Rd staff wear black)
- **TV screen filter**: stationary centroid detection discards LED panel false positives
- **Re-entry window**: 45s (tested; 30s caused false positives near entry)
- **SQLite WAL**: sufficient for single-store event volumes; swap URL for Postgres at scale
- **Confidence never suppressed**: all events emitted regardless of confidence score

See `docs/CHOICES.md` for full reasoning on each decision.

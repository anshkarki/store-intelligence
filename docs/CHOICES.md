# CHOICES.md — Engineering Decisions

## Decision 1: Detection Model — YOLOv8s + ByteTrack

**Options considered:**
- YOLOv8n (nano): fastest, ~3ms/frame, but lowest mAP (~37)
- YOLOv8s (small): balanced, ~6ms/frame, mAP ~44
- YOLOv8m (medium): most accurate, ~12ms/frame, mAP ~50
- RT-DETR: transformer-based, better with occluded persons, heavier to set up

**What AI suggested:**
Claude suggested YOLOv8n as the starting point for speed. ChatGPT suggested
RT-DETR for better occlusion handling. I evaluated both suggestions against
the actual footage characteristics.

**What I chose and why:**
YOLOv8s. After watching the footage I found:
1. The videos are 1080p at 15fps — processing every frame at nano resolution
   was producing false negatives on partially visible people near displays.
2. The billing zone footage has overlapping people during queue buildup —
   nano missed approximately 30% of detections in crowded frames in my manual review.
3. RT-DETR setup time wasn't justified: the occlusion cases in this footage
   are mild (people partially behind shelving), not severe.
4. YOLOv8s + ByteTrack is already a well-understood pairing with `tracker="bytetrack.yaml"`
   built into Ultralytics — zero additional tracking configuration.

The specific detection challenge I didn't anticipate: the 55" LED panel on the
right wall shows a woman's face in video 2. YOLOv8s detected this as a real person
with confidence ~0.71. I added a stationary centroid filter (variance < 8px over
30 frames) to catch this. This is documented in DESIGN.md.

**Re-ID approach:** Cosine similarity on 18×8 HSV histograms extracted from the
torso region of bounding boxes. Threshold 0.6 after testing; lower values produced
false re-ID matches between people in similar-colored clothing.

---

## Decision 2: Event Schema Design

**Options considered:**
- Flat schema: one row per detection frame (very high volume, redundant)
- Session-aggregated schema: one event per zone visit (loses temporal detail)
- Hybrid schema (chosen): event-per-transition with dwell events every 30s

**What AI suggested:**
Claude suggested the flat schema initially for simplicity. I pushed back
because emitting every frame as an event (15fps × 20min = 18,000 frames/clip)
would create an ingest bottleneck and make the API queries expensive.

**What I chose and why:**
The hybrid schema from the problem statement: emit events on state transitions
(ENTRY, EXIT, ZONE_ENTER, ZONE_EXIT) plus periodic ZONE_DWELL every 30 seconds
of continuous presence. This gives:
- Low event volume (typically 5–15 events per visitor session)
- Accurate dwell time via the `dwell_ms` field on ZONE_EXIT
- Billing queue correlation via BILLING_QUEUE_JOIN events with `queue_depth`

Key schema decision I made independently: `confidence` is always emitted and
never filtered at the pipeline level. The problem statement explicitly says
"do not suppress low-confidence events." Most tutorials filter at the pipeline.
I don't — the API layer or downstream analytics decides the threshold.

`session_seq` is incremented per event within a visitor's session. This makes
it possible to reconstruct session timelines without a full DB scan.

---

## Decision 3: API Storage — SQLite with WAL Mode

**Options considered:**
- SQLite (default mode): simple, file-based, serialised writes
- SQLite (WAL mode): file-based, concurrent reads, near-zero config
- PostgreSQL: full RDBMS, concurrent writes, separate service

**What AI suggested:**
Claude initially recommended PostgreSQL as the "production-aware" choice,
citing concurrent write safety and connection pooling. This is correct at scale.

**What I chose and why:**
SQLite with WAL mode, for this specific submission context:

1. **Event volume is low**: Brigade Rd store has 24 unique POS transactions
   in the dataset. Even with 5 camera feeds × 15fps, after frame-skipping (process
   5fps) and event-per-transition schema, peak ingest is ~50 events/minute.
   SQLite WAL handles this without contention.

2. **WAL mode specifically**: `PRAGMA journal_mode=WAL` enables concurrent readers
   without blocking writers. This matters because the health endpoint and metrics
   endpoint query simultaneously during dashboard updates.

3. **Operational simplicity**: `docker compose up` starts one service, not two.
   The reviewer doesn't need to configure a Postgres password or run migrations.
   For a take-home submission, this is a real advantage.

4. **The reversal point**: At 40 live stores sending events in real time with
   concurrent dashboard viewers, SQLite becomes the bottleneck. WAL mode helps
   with reads but writes are still serialised per file. The right migration path
   is PostgreSQL + connection pooling (pgBouncer). I would make this switch if
   moving to production. The SQLAlchemy ORM layer means swapping the engine URL
   is the only code change required.

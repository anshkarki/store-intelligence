"""
replay.py — Replay events.jsonl into the API in real or simulated real time.
Used for the live dashboard bonus (Part E).

Usage:
    python pipeline/replay.py data/events.jsonl --url http://localhost:8000
    python pipeline/replay.py data/events.jsonl --url http://localhost:8000 --realtime
"""
import argparse
import json
import time
import httpx
from datetime import datetime, timezone

BATCH_SIZE = 50


def replay(jsonl_path: str, api_url: str, realtime: bool = False):
    events = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    if not events:
        print("[WARN] No events found in file.")
        return

    print(f"[INFO] Replaying {len(events)} events to {api_url}")

    if realtime:
        # Sort by timestamp and replay with real delays
        events.sort(key=lambda e: e.get("timestamp", ""))
        base_ts = None
        base_wall = time.time()
        for ev in events:
            ts_str = ev.get("timestamp", "")
            try:
                ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
                if base_ts is None:
                    base_ts = ts
                delay = (ts - base_ts) - (time.time() - base_wall)
                if delay > 0:
                    time.sleep(min(delay, 1.0))  # cap at 1s for demo purposes
            except Exception:
                pass
            resp = httpx.post(f"{api_url}/events/ingest", json={"events": [ev]}, timeout=5)
            print(f"  [{ev.get('event_type', '?')}] {ev.get('visitor_id', '?')} → {resp.status_code}")
    else:
        # Batch replay as fast as possible
        for i in range(0, len(events), BATCH_SIZE):
            batch = events[i:i + BATCH_SIZE]
            try:
                resp = httpx.post(
                    f"{api_url}/events/ingest",
                    json={"events": batch},
                    timeout=10,
                )
                data = resp.json()
                print(f"  Batch {i//BATCH_SIZE + 1}: accepted={data.get('accepted', 0)}, "
                      f"dup={data.get('duplicate', 0)}, rejected={data.get('rejected', 0)}")
            except Exception as e:
                print(f"  [ERROR] Batch {i//BATCH_SIZE + 1}: {e}")

    print(f"\n[DONE] Replay complete. Check metrics at {api_url}/stores/ST1008/metrics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", help="Path to events.jsonl")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--realtime", action="store_true", help="Replay with real timing delays")
    args = parser.parse_args()
    replay(args.jsonl, args.url, args.realtime)

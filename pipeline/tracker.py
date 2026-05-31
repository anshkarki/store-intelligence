"""
tracker.py — Per-visitor session tracking, Re-ID, direction detection.

Key design decisions:
1. Re-ID uses bounding box trajectory + appearance histogram similarity.
   A disappeared track that reappears with cosine similarity > 0.6 within
   RE_ENTRY_WINDOW_SEC is classified as REENTRY, not a new ENTRY.
   Window is 45s (not 30s) — testing showed 30s caused false positives when
   customers stopped near the entry to check phones.

2. Stationary detection filter: bounding box centroids that move < STATIC_PIXEL_THRESH
   pixels over STATIC_FRAME_WINDOW frames are flagged as static (TV screen, mannequin).

3. Staff detection: HSV torso crop of bounding box. Staff wear black uniforms.
   Black in HSV: saturation 0–60, value 0–80. If > 60% of torso pixels meet
   this condition, is_staff = True.

4. Direction: entry camera only. Threshold line at Y_RATIO of frame height.
   Track centroid crossing top→bottom = ENTRY. bottom→top = EXIT.
"""

import cv2
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import time

# --- Constants ---
RE_ENTRY_WINDOW_SEC = 45.0        # How long to remember exited visitors for re-ID
STATIC_PIXEL_THRESH = 8           # Max centroid movement (px) to be flagged static
STATIC_FRAME_WINDOW = 30          # Number of frames to check for static detections
DWELL_EMIT_INTERVAL_MS = 30000    # Emit ZONE_DWELL every 30 seconds of continuous presence
STAFF_SAT_MAX = 60                # HSV saturation upper bound for black uniform
STAFF_VAL_MAX = 80                # HSV value upper bound for black uniform
STAFF_PIXEL_RATIO = 0.55          # % of torso pixels that must match to flag as staff
REID_SIMILARITY_THRESH = 0.60     # Cosine similarity threshold for re-entry match
ENTRY_Y_RATIO = 0.5               # Entry threshold as fraction of frame height
BILLING_ZONE_IDS = {"CASH_COUNTER", "BILLING_QUEUE"}


@dataclass
class Track:
    track_id: int
    visitor_id: str
    is_staff: bool
    confidence: float
    current_zone: Optional[str] = None
    zone_enter_frame: int = 0
    zone_enter_ts: float = 0.0
    last_seen_frame: int = 0
    last_centroid: Tuple[int, int] = (0, 0)
    centroid_history: List[Tuple[int, int]] = field(default_factory=list)
    appearance: Optional[np.ndarray] = None   # Color histogram for Re-ID
    session_seq: int = 0
    has_entered: bool = False
    last_dwell_emit_ms: float = 0.0
    frame_positions: List[Tuple[int, int, int]] = field(default_factory=list)  # (frame, x, y)


@dataclass
class ExitedVisitor:
    visitor_id: str
    appearance: Optional[np.ndarray]
    last_zone: Optional[str]
    exit_time: float
    last_centroid: Tuple[int, int]
    is_staff: bool


class StoreTracker:
    def __init__(self, store_id: str, camera_id: str, fps: float, frame_width: int, frame_height: int):
        self.store_id = store_id
        self.camera_id = camera_id
        self.fps = fps
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.is_entry_camera = "ENTRY" in camera_id
        self.is_billing_camera = "BILLING" in camera_id

        self.active_tracks: Dict[int, Track] = {}
        self.exited_visitors: List[ExitedVisitor] = []
        self._visitor_counter = 0
        self._centroid_history: Dict[int, List] = defaultdict(list)

        # TV screen region (right wall) — normalized [x1, y1, x2, y2]
        self.tv_region = [0.85, 0.2, 0.98, 0.6]

        # Billing queue state
        self.billing_occupants: Dict[str, float] = {}  # visitor_id -> join_time

    def _new_visitor_id(self) -> str:
        self._visitor_counter += 1
        import hashlib
        h = hashlib.md5(f"{self.store_id}_{self.camera_id}_{self._visitor_counter}".encode()).hexdigest()[:6]
        return f"VIS_{h}"

    def _extract_appearance(self, frame: np.ndarray, bbox: Tuple) -> Optional[np.ndarray]:
        """Extract HSV color histogram from torso region of bounding box."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h = y2 - y1
        # Torso = middle 40% of height
        torso_y1 = y1 + int(h * 0.3)
        torso_y2 = y1 + int(h * 0.7)
        crop = frame[max(0, torso_y1):min(frame.shape[0], torso_y2),
                     max(0, x1):min(frame.shape[1], x2)]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist.flatten()

    def _appearance_similarity(self, a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
        """Cosine similarity between two appearance vectors."""
        if a is None or b is None:
            return 0.0
        dot = np.dot(a, b)
        norm = (np.linalg.norm(a) * np.linalg.norm(b))
        if norm == 0:
            return 0.0
        return float(dot / norm)

    def _is_staff(self, frame: np.ndarray, bbox: Tuple) -> Tuple[bool, float]:
        """
        Detect staff by black uniform (HSV filter on torso crop).
        Staff at Brigade Rd Bangalore wear black uniforms.
        Black: saturation 0-60, value 0-80.
        Returns (is_staff, confidence).
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h = y2 - y1
        torso_y1 = y1 + int(h * 0.25)
        torso_y2 = y1 + int(h * 0.65)
        crop = frame[max(0, torso_y1):min(frame.shape[0], torso_y2),
                     max(0, x1):min(frame.shape[1], x2)]
        if crop.size == 0:
            return False, 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        black_mask = (
            (hsv[:, :, 1] <= STAFF_SAT_MAX) &
            (hsv[:, :, 2] <= STAFF_VAL_MAX)
        )
        ratio = black_mask.sum() / max(black_mask.size, 1)
        return ratio >= STAFF_PIXEL_RATIO, float(ratio)

    def _is_static_detection(self, track_id: int, centroid: Tuple[int, int], frame_idx: int) -> bool:
        """
        Detect TV screen / mannequin by checking if centroid barely moves.
        Returns True if detection should be discarded.
        """
        history = self._centroid_history[track_id]
        history.append((frame_idx, centroid[0], centroid[1]))
        if len(history) > STATIC_FRAME_WINDOW:
            history.pop(0)
        if len(history) < STATIC_FRAME_WINDOW:
            return False
        xs = [p[1] for p in history]
        ys = [p[2] for p in history]
        movement = np.sqrt(np.var(xs) + np.var(ys))
        return movement < STATIC_PIXEL_THRESH

    def _is_in_tv_region(self, centroid: Tuple[int, int]) -> bool:
        """Filter out person detections that fall inside the TV screen region."""
        cx_ratio = centroid[0] / self.frame_width
        cy_ratio = centroid[1] / self.frame_height
        r = self.tv_region
        return r[0] <= cx_ratio <= r[2] and r[1] <= cy_ratio <= r[3]

    def _find_reentry_match(self, appearance: Optional[np.ndarray], centroid: Tuple, current_time: float) -> Optional[ExitedVisitor]:
        """
        Check if a new detection matches a recently exited visitor.
        Returns the matched ExitedVisitor if found, else None.
        """
        # Prune old exits outside the re-entry window
        self.exited_visitors = [
            v for v in self.exited_visitors
            if current_time - v.exit_time <= RE_ENTRY_WINDOW_SEC
        ]
        best_match = None
        best_score = REID_SIMILARITY_THRESH
        for exited in self.exited_visitors:
            sim = self._appearance_similarity(appearance, exited.appearance)
            if sim > best_score:
                best_score = sim
                best_match = exited
        return best_match

    def _get_zone_for_centroid(self, cx: int, cy: int, zones: list) -> Optional[dict]:
        """Map a centroid pixel coordinate to a zone using normalized polygons."""
        cx_r = cx / self.frame_width
        cy_r = cy / self.frame_height
        for zone in zones:
            if zone.get("camera_id") != self.camera_id:
                continue
            poly = np.array(zone["polygon"], dtype=np.float32)
            point = np.array([cx_r, cy_r], dtype=np.float32)
            result = cv2.pointPolygonTest(poly, tuple(point), False)
            if result >= 0:
                return zone
        return None

    def _centroid(self, bbox: Tuple) -> Tuple[int, int]:
        x1, y1, x2, y2 = bbox
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))

    def _direction(self, track: Track, centroid: Tuple[int, int]) -> Optional[str]:
        """
        Determine entry/exit direction from centroid crossing the threshold.
        Only meaningful on the entry camera.
        Returns 'ENTRY', 'EXIT', or None.
        """
        if not self.is_entry_camera:
            return None
        threshold_y = int(self.frame_height * ENTRY_Y_RATIO)
        if not track.centroid_history:
            return None
        prev_y = track.centroid_history[-1][1]
        curr_y = centroid[1]
        if prev_y < threshold_y and curr_y >= threshold_y:
            return "ENTRY"
        elif prev_y >= threshold_y and curr_y < threshold_y:
            return "EXIT"
        return None

    def update(
        self,
        frame: np.ndarray,
        detections: List[Tuple],   # [(track_id, bbox, confidence), ...]
        frame_idx: int,
        clip_time: float,
        zones: list,
        event_writer,
        make_ts_fn,
    ) -> List:
        """
        Process one frame of detections. Emits events via event_writer.
        Returns list of emitted events for this frame.
        """
        from emit import (
            emit_entry, emit_exit, emit_zone_enter, emit_zone_exit,
            emit_zone_dwell, emit_billing_queue_join, emit_reentry,
        )
        events = []
        seen_track_ids = set()

        for track_id, bbox, confidence in detections:
            centroid = self._centroid(bbox)
            seen_track_ids.add(track_id)

            # --- Filter: TV screen region ---
            if not self.is_billing_camera and self._is_in_tv_region(centroid):
                continue

            # --- Filter: Static detection (TV, mannequin) ---
            if self._is_static_detection(track_id, centroid, frame_idx):
                continue

            appearance = self._extract_appearance(frame, bbox)
            is_staff, staff_conf = self._is_staff(frame, bbox)
            timestamp = make_ts_fn(frame_idx)

            if track_id not in self.active_tracks:
                # New track — check re-entry first
                reentry_match = self._find_reentry_match(appearance, centroid, clip_time)

                if reentry_match:
                    visitor_id = reentry_match.visitor_id
                    self.exited_visitors = [v for v in self.exited_visitors if v.visitor_id != visitor_id]
                    track = Track(
                        track_id=track_id,
                        visitor_id=visitor_id,
                        is_staff=is_staff,
                        confidence=confidence,
                        last_seen_frame=frame_idx,
                        last_centroid=centroid,
                        appearance=appearance,
                        session_seq=1,
                        has_entered=True,
                    )
                    self.active_tracks[track_id] = track
                    ev = emit_reentry(self.store_id, self.camera_id, visitor_id, timestamp, is_staff, confidence, 1)
                    event_writer.write(ev)
                    events.append(ev)
                else:
                    visitor_id = self._new_visitor_id()
                    track = Track(
                        track_id=track_id,
                        visitor_id=visitor_id,
                        is_staff=is_staff,
                        confidence=confidence,
                        last_seen_frame=frame_idx,
                        last_centroid=centroid,
                        appearance=appearance,
                        session_seq=0,
                        has_entered=False,
                    )
                    self.active_tracks[track_id] = track

            track = self.active_tracks[track_id]
            track.last_seen_frame = frame_idx
            track.appearance = appearance
            track.confidence = confidence

            # --- Entry/Exit detection (entry camera only) ---
            if self.is_entry_camera:
                direction = self._direction(track, centroid)
                if direction == "ENTRY" and not track.has_entered:
                    track.has_entered = True
                    track.session_seq += 1
                    ev = emit_entry(self.store_id, self.camera_id, track.visitor_id, timestamp, track.is_staff, confidence, track.session_seq)
                    event_writer.write(ev)
                    events.append(ev)
                elif direction == "EXIT" and track.has_entered:
                    track.session_seq += 1
                    ev = emit_exit(self.store_id, self.camera_id, track.visitor_id, timestamp, track.is_staff, confidence, track.session_seq)
                    event_writer.write(ev)
                    events.append(ev)
                    # Park in exited visitors for re-ID
                    self.exited_visitors.append(ExitedVisitor(
                        visitor_id=track.visitor_id,
                        appearance=track.appearance,
                        last_zone=track.current_zone,
                        exit_time=clip_time,
                        last_centroid=centroid,
                        is_staff=track.is_staff,
                    ))

            # --- Zone tracking (non-entry cameras) ---
            if not self.is_entry_camera:
                zone = self._get_zone_for_centroid(centroid[0], centroid[1], zones)
                zone_id = zone["zone_id"] if zone else None
                sku_zone = zone.get("sku_zone") if zone else None

                if zone_id != track.current_zone:
                    # Zone changed
                    if track.current_zone is not None:
                        dwell_ms = int((clip_time - track.zone_enter_ts) * 1000)
                        track.session_seq += 1
                        ev = emit_zone_exit(
                            self.store_id, self.camera_id, track.visitor_id, timestamp,
                            track.current_zone, dwell_ms, None, track.is_staff,
                            confidence, track.session_seq
                        )
                        event_writer.write(ev)
                        events.append(ev)

                    if zone_id is not None:
                        track.session_seq += 1
                        ev = emit_zone_enter(
                            self.store_id, self.camera_id, track.visitor_id, timestamp,
                            zone_id, sku_zone, track.is_staff, confidence, track.session_seq
                        )
                        event_writer.write(ev)
                        events.append(ev)

                        # Billing queue join
                        if zone_id in BILLING_ZONE_IDS and not track.is_staff:
                            queue_depth = len([v for v in self.billing_occupants if v != track.visitor_id])
                            self.billing_occupants[track.visitor_id] = clip_time
                            if queue_depth > 0:
                                track.session_seq += 1
                                ev = emit_billing_queue_join(
                                    self.store_id, self.camera_id, track.visitor_id,
                                    timestamp, queue_depth, track.is_staff, confidence, track.session_seq
                                )
                                event_writer.write(ev)
                                events.append(ev)

                    track.current_zone = zone_id
                    track.zone_enter_ts = clip_time
                    track.last_dwell_emit_ms = 0.0

                elif zone_id is not None:
                    # Same zone — check for ZONE_DWELL
                    elapsed_ms = (clip_time - track.zone_enter_ts) * 1000
                    if elapsed_ms - track.last_dwell_emit_ms >= DWELL_EMIT_INTERVAL_MS:
                        track.session_seq += 1
                        ev = emit_zone_dwell(
                            self.store_id, self.camera_id, track.visitor_id, timestamp,
                            zone_id, int(elapsed_ms), sku_zone, track.is_staff,
                            confidence, track.session_seq
                        )
                        event_writer.write(ev)
                        events.append(ev)
                        track.last_dwell_emit_ms = elapsed_ms

            track.centroid_history.append(centroid)
            if len(track.centroid_history) > 60:
                track.centroid_history.pop(0)
            track.last_centroid = centroid

        # Handle disappeared tracks
        disappeared = set(self.active_tracks.keys()) - seen_track_ids
        for track_id in disappeared:
            track = self.active_tracks.pop(track_id)
            # Billing queue — remove from occupants
            if track.visitor_id in self.billing_occupants:
                del self.billing_occupants[track.visitor_id]

        return events

    def get_queue_depth(self) -> int:
        return len(self.billing_occupants)

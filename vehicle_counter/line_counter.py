"""Line-crossing counter for tracked objects.

Pure numpy, no model or OpenCV dependency, so it can be unit tested in isolation.

Direction convention
--------------------
Each line goes from ``start`` (A) to ``end`` (B). Standing on A and looking towards B in
image coordinates (y grows downwards), a track that moves from the LEFT side to the RIGHT
side is counted as ``in``; RIGHT -> LEFT is ``out``. For a horizontal line drawn
left-to-right that means ``in`` = moving down the frame, ``out`` = moving up.
Both directions can be renamed per line (e.g. "northbound" / "southbound").

Robustness
----------
* Hysteresis: a track's side of a line is only updated while its anchor point is more than
  ``dead_zone`` pixels from the line, so box jitter around the line cannot flip the side
  back and forth and produce double counts.
* Finite segment: the move between the last confirmed position and the current one must
  cross the line *segment*, not just its infinite extension, so vehicles in other lanes
  passing beside the end of a short line are not counted.
* Class voting: the class reported for a crossing is the confidence-weighted majority over
  the track's whole history, which smooths out per-frame car/truck flicker.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

ANCHORS = ("lower_half_center", "bottom_center", "center", "top_center")
IN, OUT = "in", "out"


@dataclass(frozen=True)
class CountLine:
    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    in_label: str = IN
    out_label: str = OUT

    def __post_init__(self):
        if np.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1]) == 0:
            raise ValueError(f"line {self.name!r} has zero length")

    def signed_distance(self, p) -> float:
        """Perpendicular distance of ``p`` from the infinite line; > 0 on the right side."""
        ax, ay = self.start
        bx, by = self.end
        dx, dy = bx - ax, by - ay
        return (dx * (p[1] - ay) - dy * (p[0] - ax)) / np.hypot(dx, dy)

    def crosses_segment(self, p, q) -> bool:
        """True if the move p -> q (on opposite sides of the line) passes through the segment."""
        dp, dq = self.signed_distance(p), self.signed_distance(q)
        if dp == dq:
            return False
        s = dp / (dp - dq)  # fraction along p -> q where the infinite line is hit
        hit = (p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1]))
        ax, ay = self.start
        dx, dy = self.end[0] - ax, self.end[1] - ay
        t = ((hit[0] - ax) * dx + (hit[1] - ay) * dy) / (dx * dx + dy * dy)
        return 0.0 <= t <= 1.0


@dataclass(frozen=True)
class CrossingEvent:
    frame_idx: int
    timestamp: float
    track_id: int
    line: str
    direction: str  # line.in_label or line.out_label
    class_id: int
    class_name: str


@dataclass
class _TrackState:
    last_seen: int
    class_votes: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    # per line name: (confirmed side +1/-1, anchor point where it was confirmed)
    sides: dict[str, tuple[int, tuple[float, float]]] = field(default_factory=dict)
    counted: set[str] = field(default_factory=set)

    def voted_class(self) -> int:
        return max(self.class_votes.items(), key=lambda kv: kv[1])[0]


def anchor_points(boxes_xyxy: np.ndarray, anchor: str = "lower_half_center") -> np.ndarray:
    """(N, 4) xyxy boxes -> (N, 2) anchor points.

    ``lower_half_center`` is the centre of the box's lower half (x centre, 75% down the box): it stays on the
    vehicle body, so it is less sensitive than the bottom edge to wheels/shadows and to the box bottom being
    clipped by occlusion.
    """
    boxes = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    if anchor == "lower_half_center":
        y = boxes[:, 1] + 0.75 * (boxes[:, 3] - boxes[:, 1])
    elif anchor == "bottom_center":
        y = boxes[:, 3]
    elif anchor == "center":
        y = (boxes[:, 1] + boxes[:, 3]) / 2
    elif anchor == "top_center":
        y = boxes[:, 1]
    else:
        raise ValueError(f"unknown anchor {anchor!r}, expected one of {ANCHORS}")
    return np.stack([x, y], axis=1)


class LineCrossingCounter:
    def __init__(
        self,
        lines: list[CountLine],
        class_names: dict[int, str],
        anchor: str = "lower_half_center",
        dead_zone: float = 4.0,
        count_once: bool = True,
        max_track_age: int = 90,
    ):
        names = [ln.name for ln in lines]
        if len(set(names)) != len(names):
            raise ValueError(f"line names must be unique, got {names}")
        if anchor not in ANCHORS:
            raise ValueError(f"unknown anchor {anchor!r}, expected one of {ANCHORS}")
        self.lines = list(lines)
        self.class_names = dict(class_names)
        self.anchor = anchor
        self.dead_zone = float(dead_zone)
        self.count_once = count_once
        self.max_track_age = int(max_track_age)
        self._tracks: dict[int, _TrackState] = {}
        # counts[line][direction][class_name] -> int
        self.counts: dict[str, dict[str, dict[str, int]]] = {
            ln.name: {ln.in_label: defaultdict(int), ln.out_label: defaultdict(int)} for ln in self.lines
        }

    def update(self, frame_idx, track_ids, boxes_xyxy, class_ids, confidences=None, timestamp=0.0):
        """Feed one frame of tracker output; returns the CrossingEvents that happened in it."""
        track_ids = np.asarray(track_ids, dtype=int).reshape(-1)
        class_ids = np.asarray(class_ids, dtype=int).reshape(-1)
        confs = np.ones(len(track_ids)) if confidences is None else np.asarray(confidences, dtype=float).reshape(-1)
        points = anchor_points(boxes_xyxy, self.anchor)
        if not (len(track_ids) == len(class_ids) == len(confs) == len(points)):
            raise ValueError("track_ids, boxes, class_ids and confidences must have the same length")

        events = []
        for tid, cid, conf, pt in zip(track_ids.tolist(), class_ids.tolist(), confs.tolist(), points):
            state = self._tracks.get(tid)
            if state is None:
                state = self._tracks[tid] = _TrackState(last_seen=frame_idx)
            state.last_seen = frame_idx
            state.class_votes[cid] += conf
            pt = (float(pt[0]), float(pt[1]))

            for line in self.lines:
                d = line.signed_distance(pt)
                if abs(d) <= self.dead_zone:
                    continue  # inside the hysteresis band, keep the previous side
                side = 1 if d > 0 else -1
                prev = state.sides.get(line.name)
                state.sides[line.name] = (side, pt)
                if prev is None or prev[0] == side:
                    continue
                if not line.crosses_segment(prev[1], pt):
                    continue
                if self.count_once and line.name in state.counted:
                    continue
                state.counted.add(line.name)
                direction = line.in_label if side > 0 else line.out_label
                cls = state.voted_class()
                cls_name = self.class_names.get(cls, str(cls))
                self.counts[line.name][direction][cls_name] += 1
                events.append(CrossingEvent(frame_idx, timestamp, tid, line.name, direction, cls, cls_name))

        self._purge(frame_idx)
        return events

    def _purge(self, frame_idx):
        stale = [tid for tid, s in self._tracks.items() if frame_idx - s.last_seen > self.max_track_age]
        for tid in stale:
            del self._tracks[tid]

    def track_class(self, track_id: int) -> int | None:
        state = self._tracks.get(track_id)
        return None if state is None else state.voted_class()

    @property
    def active_tracks(self) -> int:
        return len(self._tracks)

    def totals(self) -> dict[str, dict[str, int]]:
        """Per line, per direction total over all classes."""
        return {ln: {d: sum(c.values()) for d, c in dirs.items()} for ln, dirs in self.counts.items()}

    def summary(self) -> dict:
        return {
            ln: {d: dict(sorted(c.items())) for d, c in dirs.items()} for ln, dirs in self.counts.items()
        }

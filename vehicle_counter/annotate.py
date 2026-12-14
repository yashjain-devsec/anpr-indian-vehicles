"""OpenCV drawing of tracks, counting lines and the count panel."""

from __future__ import annotations

import cv2
import numpy as np

from .line_counter import CountLine, LineCrossingCounter, anchor_points

_PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72),
            (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0)]
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _color(i: int):
    return _PALETTE[int(i) % len(_PALETTE)]


def _label(img, text, org, color, scale=0.5, thickness=1):
    (w, h), base = cv2.getTextSize(text, _FONT, scale, thickness)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x, y - h - base - 2), (x + w + 2, y), color, -1)
    cv2.putText(img, text, (x + 1, y - base), _FONT, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_line(img, line: CountLine, totals: dict[str, int], flash: bool = False, s: float = 1.0):
    a = tuple(int(v) for v in line.start)
    b = tuple(int(v) for v in line.end)
    cv2.line(img, a, b, (0, 255, 255) if flash else (255, 255, 255), round((3 if flash else 2) * s), cv2.LINE_AA)
    # arrow towards the "in" side, from the midpoint along the right-hand normal
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = np.hypot(dx, dy)
    nx, ny = -dy / n, dx / n
    cv2.arrowedLine(img, (int(mx), int(my)), (int(mx + 30 * s * nx), int(my + 30 * s * ny)), (0, 255, 0),
                    round(2 * s), tipLength=0.4)
    text = f"{line.name}  {line.in_label}:{totals[line.in_label]}  {line.out_label}:{totals[line.out_label]}"
    _label(img, text, (a[0], a[1] - round(6 * s)), (40, 40, 40), 0.6 * s, round(2 * s))


def draw_frame(img, tracks, counter: LineCrossingCounter, flashing_lines=(), fps: float | None = None,
               box_ids=None):
    """box_ids: track ids to draw boxes for (e.g. vehicles that just crossed a line); None draws every track."""
    s = max(1.0, img.shape[0] / 720)  # keep text and strokes readable on 1080p / 4K
    names = counter.class_names
    for tid, box, pt in zip(tracks.ids, tracks.boxes, anchor_points(tracks.boxes, counter.anchor)):
        if box_ids is not None and int(tid) not in box_ids:
            continue
        cid = counter.track_class(int(tid))
        color = _color(cid if cid is not None else 0)
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, round(2 * s))
        cv2.circle(img, (int(pt[0]), int(pt[1])), round(4 * s), color, -1)
        _label(img, f"#{int(tid)} {names.get(cid, cid)}", (x1, y1), color, 0.5 * s, round(s))

    totals = counter.totals()
    for line in counter.lines:
        draw_line(img, line, totals[line.name], flash=line.name in flashing_lines, s=s)

    # per class panel, top-left
    rows = []
    for line in counter.lines:
        per_dir = counter.counts[line.name]
        for cls in sorted({c for d in per_dir.values() for c in d}):
            rows.append(f"{line.name} {cls:<11} {line.in_label}:{per_dir[line.in_label].get(cls, 0):>4}"
                        f"  {line.out_label}:{per_dir[line.out_label].get(cls, 0):>4}")
    if fps is not None:
        rows.insert(0, f"FPS {fps:5.1f}   tracks {len(tracks)}")
    if rows:
        fs, th, step = 0.6 * s, round(1.5 * s), round(26 * s)
        w = max(cv2.getTextSize(r, _FONT, fs, th)[0][0] for r in rows) + round(16 * s)
        h = min(step * len(rows) + round(12 * s), img.shape[0])
        w = min(w, img.shape[1])
        roi = img[:h, :w]
        roi[:] = (roi * 0.45).astype(img.dtype)  # translucent black panel
        for i, r in enumerate(rows):
            cv2.putText(img, r, (round(8 * s), round(8 * s) + step * (i + 1) - round(6 * s)), _FONT, fs,
                        (255, 255, 255), th, cv2.LINE_AA)
    return img

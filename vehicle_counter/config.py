"""YAML config loading and line parsing."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .line_counter import ANCHORS, CountLine

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "model": {
        "weights": "weights/yolo26m.pt",
        "classes": None,  # class names to keep; None = every class the model has
        "conf": 0.1,  # keep low so ByteTrack's second (low-score) association stage gets boxes
        "iou": 0.7,
        "imgsz": 640,
        "device": 0,
        "half": True,
    },
    "tracker": "configs/bytetrack.yaml",
    "counting": {
        "anchor": "lower_half_center",
        "dead_zone": 4.0,
        "count_once": True,
        "max_track_age": 90,
        "line_coords": "normalized",  # or "pixels"
    },
    "lines": [],
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve_path(p: str | Path) -> Path:
    """Relative paths in the config are relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path) as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    if cfg["counting"]["anchor"] not in ANCHORS:
        raise ValueError(f"counting.anchor must be one of {ANCHORS}")
    if cfg["counting"]["line_coords"] not in ("normalized", "pixels"):
        raise ValueError("counting.line_coords must be 'normalized' or 'pixels'")
    return cfg


def parse_line_arg(arg: str) -> dict:
    """CLI form ``name:x1,y1,x2,y2[:in_label,out_label]`` -> line dict."""
    parts = arg.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"bad --line {arg!r}, expected name:x1,y1,x2,y2[:in_label,out_label]")
    coords = [float(v) for v in parts[1].split(",")]
    if len(coords) != 4:
        raise ValueError(f"bad --line {arg!r}, need 4 coordinates")
    line = {"name": parts[0], "start": coords[:2], "end": coords[2:]}
    if len(parts) == 3:
        labels = parts[2].split(",")
        if len(labels) != 2:
            raise ValueError(f"bad --line {arg!r}, need exactly two direction labels")
        line["labels"] = {"in": labels[0], "out": labels[1]}
    return line


def build_lines(line_cfgs: list[dict], frame_w: int, frame_h: int, coords: str = "normalized") -> list[CountLine]:
    if not line_cfgs:
        raise ValueError("no counting lines configured (config 'lines:' or --line)")
    sx, sy = (frame_w, frame_h) if coords == "normalized" else (1, 1)
    lines = []
    for i, lc in enumerate(line_cfgs):
        (x1, y1), (x2, y2) = lc["start"], lc["end"]
        if coords == "normalized" and not all(0.0 <= v <= 1.0 for v in (x1, y1, x2, y2)):
            raise ValueError(f"line {lc.get('name', i)!r}: normalized coords must be within [0, 1]")
        labels = lc.get("labels") or {}
        lines.append(
            CountLine(
                name=str(lc.get("name", f"line{i}")),
                start=(x1 * sx, y1 * sy),
                end=(x2 * sx, y2 * sy),
                in_label=labels.get("in", "in"),
                out_label=labels.get("out", "out"),
            )
        )
    return lines

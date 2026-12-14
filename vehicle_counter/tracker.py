"""YOLO26 detection + ByteTrack tracking via Ultralytics' built-in tracker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Tracks:
    """One frame of confirmed tracks."""

    ids: np.ndarray  # (N,) int
    boxes: np.ndarray  # (N, 4) xyxy float, pixels
    class_ids: np.ndarray  # (N,) int
    confs: np.ndarray  # (N,) float

    def __len__(self):
        return len(self.ids)

    @classmethod
    def empty(cls) -> "Tracks":
        return cls(np.zeros(0, int), np.zeros((0, 4), float), np.zeros(0, int), np.zeros(0, float))


def tracks_from_result(result) -> Tracks:
    """Ultralytics Results -> Tracks. Boxes without a track id (unconfirmed) are dropped."""
    boxes = result.boxes
    if boxes is None or boxes.id is None or len(boxes) == 0:
        return Tracks.empty()
    return Tracks(
        ids=boxes.id.int().cpu().numpy(),
        boxes=boxes.xyxy.float().cpu().numpy(),
        class_ids=boxes.cls.int().cpu().numpy(),
        confs=boxes.conf.float().cpu().numpy(),
    )


def resolve_class_ids(model_names: dict[int, str], wanted: list[str] | None) -> list[int] | None:
    """Map class names from the config to model class ids. None keeps every class."""
    if not wanted:
        return None
    by_name = {n.lower(): i for i, n in model_names.items()}
    missing = [w for w in wanted if w.lower() not in by_name]
    if missing:
        raise ValueError(f"classes {missing} not in model classes {sorted(by_name)}")
    return [by_name[w.lower()] for w in wanted]


class VehicleTracker:
    def __init__(self, weights, tracker_cfg, classes=None, conf=0.1, iou=0.7, imgsz=640, device=0, half=True):
        from ultralytics import YOLO  # imported lazily so the counting logic has no torch dependency

        self.model = YOLO(str(weights), task="detect")
        self.names: dict[int, str] = dict(self.model.names)
        self.class_ids = resolve_class_ids(self.names, classes)
        self.kwargs = dict(
            persist=True,
            tracker=str(tracker_cfg),
            classes=self.class_ids,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        # newer Ultralytics replaced `half` with `quantize` and warns on every call if `half` is passed
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            self.kwargs["quantize"] = 16 if half else None
        else:
            self.kwargs["half"] = half

    def __call__(self, frame_bgr: np.ndarray) -> Tracks:
        return tracks_from_result(self.model.track(frame_bgr, **self.kwargs)[0])

    def reset(self):
        """Drop tracker state, e.g. after a stream reconnect."""
        for t in getattr(self.model.predictor, "trackers", None) or []:
            t.reset()

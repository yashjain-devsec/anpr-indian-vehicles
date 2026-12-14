from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vehicle_counter.config import build_lines, load_config, parse_line_arg, resolve_path
from vehicle_counter.tracker import Tracks, resolve_class_ids, tracks_from_result

COCO_SUBSET = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def test_default_config_loads():
    cfg = load_config(resolve_path("configs/default.yaml"))
    assert cfg["model"]["classes"] == ["car", "motorcycle", "bus", "truck"]
    assert resolve_path(cfg["tracker"]).is_file()
    assert resolve_path(cfg["model"]["weights"]) == resolve_path("weights/yolo26m.pt")  # scripts/download_weights.py
    assert cfg["model"]["conf"] <= 0.1  # must not starve ByteTrack's low-score stage
    assert cfg["counting"]["dead_zone"] == 4


def test_example_config_loads():
    cfg = load_config(resolve_path("configs/example_two_carriageways.yaml"))
    assert [ln["name"] for ln in cfg["lines"]] == ["Left", "Right"]
    assert cfg["model"]["classes"] == ["car", "motorcycle", "bus", "truck"]
    assert len(build_lines(cfg["lines"], 3840, 2160)) == 2


def test_partial_config_merges_with_defaults(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("counting:\n  anchor: center\n")
    cfg = load_config(p)
    assert cfg["counting"]["anchor"] == "center"
    assert cfg["counting"]["dead_zone"] == 4.0
    assert cfg["model"]["imgsz"] == 640


def test_bad_config_values_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("counting:\n  anchor: left\n")
    with pytest.raises(ValueError):
        load_config(p)
    p.write_text("counting:\n  line_coords: inches\n")
    with pytest.raises(ValueError):
        load_config(p)


def test_build_lines_normalized_scales_to_frame():
    (ln,) = build_lines([{"name": "A", "start": [0.1, 0.5], "end": [0.9, 0.5]}], 1920, 1080)
    assert ln.start == pytest.approx((192, 540)) and ln.end == pytest.approx((1728, 540))
    assert (ln.in_label, ln.out_label) == ("in", "out")


def test_build_lines_pixels_and_labels():
    (ln,) = build_lines([{"name": "A", "start": [10, 20], "end": [300, 20], "labels": {"in": "S", "out": "N"}}],
                        1920, 1080, coords="pixels")
    assert ln.start == (10, 20) and (ln.in_label, ln.out_label) == ("S", "N")


def test_build_lines_errors():
    with pytest.raises(ValueError):
        build_lines([], 100, 100)
    with pytest.raises(ValueError):
        build_lines([{"name": "A", "start": [10, 20], "end": [300, 20]}], 100, 100)  # pixels given as normalized


def test_parse_line_arg():
    assert parse_line_arg("gate:0.1,0.6,0.9,0.6") == {"name": "gate", "start": [0.1, 0.6], "end": [0.9, 0.6]}
    assert parse_line_arg("g:1,2,3,4:S,N")["labels"] == {"in": "S", "out": "N"}
    for bad in ["gate", "g:1,2,3", "g:1,2,3,4:S", "g:1,2,3,4:S,N:x"]:
        with pytest.raises(ValueError):
            parse_line_arg(bad)


def test_resolve_class_ids():
    assert resolve_class_ids(COCO_SUBSET, ["car", "Bus", "truck", "motorcycle"]) == [2, 5, 7, 3]
    assert resolve_class_ids(COCO_SUBSET, None) is None
    with pytest.raises(ValueError):
        resolve_class_ids(COCO_SUBSET, ["tractor"])


class _FakeBoxes:
    """Mimics the attributes of ultralytics.engine.results.Boxes that tracks_from_result reads."""

    def __init__(self, ids, xyxy, cls, conf):
        self.id = None if ids is None else torch.tensor(ids, dtype=torch.float32)
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4)
        self.cls = torch.tensor(cls, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)

    def __len__(self):
        return len(self.cls)


def _fake_result(ids, xyxy, cls, conf):
    return SimpleNamespace(boxes=_FakeBoxes(ids, xyxy, cls, conf))


def test_tracks_from_result():
    t = tracks_from_result(_fake_result([3, 9], [[0, 0, 10, 10], [5, 5, 20, 30]], [2, 7], [0.8, 0.4]))
    assert t.ids.tolist() == [3, 9] and t.class_ids.tolist() == [2, 7]
    assert t.boxes.shape == (2, 4) and np.allclose(t.confs, [0.8, 0.4])


def test_tracks_from_result_without_ids_is_empty():
    assert len(tracks_from_result(_fake_result(None, [[0, 0, 1, 1]], [2], [0.9]))) == 0
    assert len(tracks_from_result(SimpleNamespace(boxes=None))) == 0
    e = Tracks.empty()
    assert e.boxes.shape == (0, 4)

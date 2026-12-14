import numpy as np

from vehicle_counter.annotate import draw_frame
from vehicle_counter.line_counter import CountLine, LineCrossingCounter
from vehicle_counter.tracker import Tracks


def test_draw_frame_on_blank_image():
    c = LineCrossingCounter([CountLine("L1", (50, 200), (590, 200), "down", "up")], {2: "car"})
    tracks = Tracks(np.array([1]), np.array([[100.0, 150, 140, 190]]), np.array([2]), np.array([0.9]))
    c.update(0, tracks.ids, tracks.boxes, tracks.class_ids, tracks.confs)
    c.update(1, tracks.ids, tracks.boxes + [0, 60, 0, 60], tracks.class_ids, tracks.confs)
    img = np.zeros((360, 640, 3), np.uint8)
    out = draw_frame(img, tracks, c, flashing_lines=["L1"], fps=42.0)
    assert out is img and out.shape == (360, 640, 3) and out.any()
    assert c.totals() == {"L1": {"down": 1, "up": 0}}


def test_draw_frame_only_boxes_selected_tracks():
    c = LineCrossingCounter([CountLine("L1", (50, 300), (590, 300))], {2: "car"})
    tracks = Tracks(np.array([1, 2]), np.array([[100.0, 50, 140, 90], [400.0, 50, 440, 90]]), np.array([2, 2]),
                    np.array([0.9, 0.9]))
    c.update(0, tracks.ids, tracks.boxes, tracks.class_ids, tracks.confs)
    img = draw_frame(np.zeros((360, 640, 3), np.uint8), tracks, c, box_ids={2})
    assert not img[60:80, 95:145].any()  # track 1 not drawn
    assert img[60:80, 395:445].any()  # track 2 drawn

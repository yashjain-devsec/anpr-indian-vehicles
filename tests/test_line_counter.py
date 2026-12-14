import numpy as np
import pytest

from vehicle_counter.line_counter import CountLine, LineCrossingCounter, anchor_points

NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
HLINE = CountLine("L1", (100, 500), (900, 500), in_label="down", out_label="up")


def box_at(x, y, w=40, h=30):
    """xyxy box whose lower-half centre (the default anchor) is (x, y)."""
    return [x - w / 2, y - 0.75 * h, x + w / 2, y + 0.25 * h]


def run(counter, frames):
    """frames: list of lists of (track_id, (x, y), class_id[, conf]). Returns all events."""
    events = []
    for i, dets in enumerate(frames):
        ids = [d[0] for d in dets]
        boxes = np.array([box_at(*d[1]) for d in dets]).reshape(-1, 4)
        cls = [d[2] for d in dets]
        conf = [d[3] if len(d) > 3 else 0.9 for d in dets]
        events += counter.update(i, ids, boxes, cls, conf, timestamp=i / 30)
    return events


def straight(tid, x, y0, y1, steps, cls=2):
    return [[(tid, (x, y), cls)] for y in np.linspace(y0, y1, steps)]


def test_signed_distance_sign_convention():
    assert HLINE.signed_distance((500, 600)) == pytest.approx(100)  # below = right side = "in"
    assert HLINE.signed_distance((500, 400)) == pytest.approx(-100)


def test_down_counts_in_up_counts_out():
    c = LineCrossingCounter([HLINE], NAMES)
    ev = run(c, straight(1, 500, 300, 700, 20))
    assert [(e.track_id, e.direction, e.class_name) for e in ev] == [(1, "down", "car")]

    c = LineCrossingCounter([HLINE], NAMES)
    ev = run(c, straight(1, 500, 700, 300, 20, cls=7))
    assert [(e.direction, e.class_name) for e in ev] == [("up", "truck")]
    assert c.summary() == {"L1": {"down": {}, "up": {"truck": 1}}}
    assert c.totals() == {"L1": {"down": 0, "up": 1}}


def test_no_count_without_crossing():
    c = LineCrossingCounter([HLINE], NAMES)
    assert run(c, straight(1, 500, 100, 480, 20)) == []
    assert c.totals() == {"L1": {"down": 0, "up": 0}}


def test_track_first_seen_past_line_not_counted():
    c = LineCrossingCounter([HLINE], NAMES)
    assert run(c, straight(1, 500, 520, 800, 10)) == []


def test_crossing_outside_segment_extent_ignored():
    c = LineCrossingCounter([HLINE], NAMES)
    assert run(c, straight(1, 950, 300, 700, 20)) == []  # beyond x=900 end
    assert run(c, straight(2, 50, 300, 700, 20)) == []  # before x=100 start
    assert len(run(c, straight(3, 899, 300, 700, 20))) == 1


def test_jitter_inside_dead_zone_does_not_count():
    c = LineCrossingCounter([HLINE], NAMES, dead_zone=5)
    ys = [480, 498, 502, 497, 503, 499, 501, 496]  # parked on the line, wobbling ±4 px
    assert run(c, [[(1, (500, y), 2)] for y in ys]) == []


def test_jitter_across_line_counts_once_with_count_once():
    c = LineCrossingCounter([HLINE], NAMES, dead_zone=2)
    ys = [480, 510, 490, 510, 490, 520, 600]
    ev = run(c, [[(1, (500, y), 2)] for y in ys])
    assert [e.direction for e in ev] == ["down"]


def test_count_once_false_counts_each_crossing():
    c = LineCrossingCounter([HLINE], NAMES, count_once=False)
    ev = run(c, [[(1, (500, y), 2)] for y in [400, 600, 400, 600]])
    assert [e.direction for e in ev] == ["down", "up", "down"]
    assert c.totals() == {"L1": {"down": 2, "up": 1}}


def test_fast_object_jumping_over_line_in_one_frame():
    c = LineCrossingCounter([HLINE], NAMES)
    assert len(run(c, [[(1, (500, 100), 2)], [(1, (500, 900), 2)]])) == 1


def test_class_is_majority_vote_over_track_history():
    c = LineCrossingCounter([HLINE], NAMES)
    ys = np.linspace(300, 700, 20)
    frames = [[(1, (500, y), 7 if i in (9, 10) else 2)] for i, y in enumerate(ys)]  # flickers to truck at the line
    ev = run(c, frames)
    assert [e.class_name for e in ev] == ["car"]


def test_class_vote_is_confidence_weighted():
    c = LineCrossingCounter([HLINE], NAMES)
    frames = [[(1, (500, 300), 2, 0.2)], [(1, (500, 350), 2, 0.2)], [(1, (500, 400), 5, 0.9)],
              [(1, (500, 600), 2, 0.2)]]
    assert run(c, frames)[0].class_name == "bus"  # 0.9 bus > 0.6 car


def test_multiple_tracks_and_classes():
    c = LineCrossingCounter([HLINE], NAMES)
    frames = []
    for i, t in enumerate(np.linspace(0, 1, 30)):
        frames.append([
            (1, (200, 300 + 400 * t), 2),  # car down
            (2, (400, 700 - 400 * t), 3),  # motorcycle up
            (3, (600, 300 + 400 * t), 5),  # bus down
            (4, (800, 300 + 150 * t), 7),  # truck never reaches the line
        ])
    run(c, frames)
    assert c.summary() == {"L1": {"down": {"bus": 1, "car": 1}, "up": {"motorcycle": 1}}}


def test_multiple_lines_and_diagonal_line():
    diag = CountLine("D", (0, 0), (1000, 1000))  # "in" side = below-left of the diagonal
    c = LineCrossingCounter([HLINE, diag], NAMES)
    ev = run(c, [[(1, (700, 300), 2)], [(1, (300, 700), 2)]])  # crosses both lines
    assert {(e.line, e.direction) for e in ev} == {("L1", "down"), ("D", "in")}


def test_line_direction_is_by_endpoint_order():
    reversed_line = CountLine("R", (900, 500), (100, 500))
    c = LineCrossingCounter([reversed_line], NAMES)
    assert [e.direction for e in run(c, straight(1, 500, 300, 700, 10))] == ["out"]


def test_stale_tracks_are_purged_and_id_reuse_starts_fresh():
    c = LineCrossingCounter([HLINE], NAMES, max_track_age=5)
    run(c, [[(1, (500, 300), 2)]])
    for i in range(1, 8):
        c.update(i, [], np.zeros((0, 4)), [], [])
    assert c.active_tracks == 0
    # same id reappears below the line: no remembered side, so no phantom count
    assert c.update(8, [1], [box_at(500, 700)], [2], [0.9]) == []


def test_track_kept_through_short_gap():
    c = LineCrossingCounter([HLINE], NAMES, max_track_age=10)
    c.update(0, [1], [box_at(500, 400)], [2], [0.9])
    for i in range(1, 5):
        c.update(i, [], np.zeros((0, 4)), [], [])  # occluded
    ev = c.update(5, [1], [box_at(500, 600)], [2], [0.9])
    assert len(ev) == 1 and ev[0].frame_idx == 5


def test_anchor_choice_matters():
    boxes = np.array([[480, 470, 520, 530]])  # spans the line at y=500
    assert anchor_points(boxes).tolist() == [[500, 515]]  # default: centre of the lower half
    assert anchor_points(boxes, "lower_half_center").tolist() == [[500, 515]]
    assert anchor_points(boxes, "bottom_center").tolist() == [[500, 530]]
    assert anchor_points(boxes, "center").tolist() == [[500, 500]]
    assert anchor_points(boxes, "top_center").tolist() == [[500, 470]]
    with pytest.raises(ValueError):
        anchor_points(boxes, "left")


def test_event_fields():
    c = LineCrossingCounter([HLINE], NAMES)
    ev = run(c, [[(42, (500, 400), 3)], [(42, (500, 600), 3)]])[0]
    assert (ev.frame_idx, ev.track_id, ev.line, ev.class_id, ev.class_name) == (1, 42, "L1", 3, "motorcycle")
    assert ev.timestamp == pytest.approx(1 / 30)


def test_unknown_class_id_falls_back_to_str():
    c = LineCrossingCounter([HLINE], NAMES)
    assert run(c, straight(1, 500, 300, 700, 5, cls=99))[0].class_name == "99"


def test_empty_frame_and_validation():
    c = LineCrossingCounter([HLINE], NAMES)
    assert c.update(0, [], np.zeros((0, 4)), [], []) == []
    with pytest.raises(ValueError):
        c.update(1, [1, 2], [box_at(1, 1)], [2], [0.9])
    with pytest.raises(ValueError):
        LineCrossingCounter([HLINE, HLINE], NAMES)
    with pytest.raises(ValueError):
        CountLine("zero", (1, 1), (1, 1))
    with pytest.raises(ValueError):
        LineCrossingCounter([HLINE], NAMES, anchor="nope")


def test_default_anchor_is_lower_half_center():
    c = LineCrossingCounter([HLINE], NAMES, dead_zone=0)
    # box 440..520: lower-half centre y=500 -> exactly on the line, so no side yet; bottom edge (520) would be past it
    c.update(0, [1], [[480, 400, 520, 440]], [2], [0.9])  # anchor y=430, above
    assert c.update(1, [1], [[480, 440, 520, 520]], [2], [0.9]) == []
    assert len(c.update(2, [1], [[480, 450, 520, 530]], [2], [0.9])) == 1  # anchor y=510, crossed

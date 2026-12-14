"""Real-time vehicle detection, tracking and line-crossing counting.

Examples
--------
  python run.py --source traffic.mp4 --output out.mp4
  python run.py --source rtsp://cam/stream --show
  python run.py --source 0 --line "gate:0.1,0.6,0.9,0.6:southbound,northbound"
  python run.py --source traffic.mp4 --weights weights/yolo26m.engine   # TensorRT, see export_trt.py
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import signal
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from vehicle_counter.annotate import draw_frame
from vehicle_counter.config import build_lines, load_config, parse_line_arg, resolve_path
from vehicle_counter.line_counter import LineCrossingCounter
from vehicle_counter.tracker import VehicleTracker

FLASH_FRAMES = 6
CROSSING_BOX_SECONDS = 0.5  # how long a crossing vehicle keeps its box


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file, RTSP/HTTP URL or webcam index")
    ap.add_argument("--config", default=str(resolve_path("configs/default.yaml")))
    ap.add_argument("--weights", help="override model.weights (.pt or TensorRT .engine)")
    ap.add_argument("--device", help="override model.device, e.g. 0 or cpu")
    ap.add_argument("--line", action="append", default=[],
                    help="name:x1,y1,x2,y2[:in_label,out_label]; repeatable, replaces config lines")
    ap.add_argument("--output", help="write annotated video here")
    ap.add_argument("--events", help="CSV of crossing events (default: next to --output, else runs/events.csv)")
    ap.add_argument("--show", action="store_true", help="display a live window (q to quit)")
    ap.add_argument("--draw-all", action="store_true",
                    help="box every tracked vehicle (default: only vehicles while they cross a line)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = until the end)")
    ap.add_argument("--h264", action="store_true",
                    help="re-encode --output to H.264 with ffmpeg when done (plays in browsers)")
    ap.add_argument("--reconnects", type=int, default=5, help="reopen attempts for dropped live streams")
    return ap.parse_args()


def open_capture(source: str):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {source!r}")
    return cap


def is_live(source: str) -> bool:
    return source.isdigit() or source.split("://")[0].lower() in ("rtsp", "rtmp", "http", "https", "udp")


def to_h264(path: Path):
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found, leaving the mp4v output as is")
        return
    tmp = path.with_name(path.stem + ".h264-tmp" + path.suffix)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-c:v", "libx264", "-preset", "fast",
                    "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(path)


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    args = parse_args()
    # `docker stop` sends SIGTERM: stop like Ctrl-C so the video is finalized and the summary written
    signal.signal(signal.SIGTERM, _raise_interrupt)
    cfg = load_config(args.config)
    mcfg, ccfg = cfg["model"], cfg["counting"]
    if args.weights:
        mcfg["weights"] = args.weights
    if args.device:
        mcfg["device"] = args.device
    line_cfgs = [parse_line_arg(s) for s in args.line] or cfg["lines"]

    cap = open_capture(args.source)
    live = is_live(args.source)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if src_fps <= 0 or src_fps > 240:
        src_fps = 30.0

    tracker = VehicleTracker(
        resolve_path(mcfg["weights"]), resolve_path(cfg["tracker"]), classes=mcfg["classes"], conf=mcfg["conf"],
        iou=mcfg["iou"], imgsz=mcfg["imgsz"], device=mcfg["device"], half=mcfg["half"],
    )
    counter = LineCrossingCounter(
        build_lines(line_cfgs, w, h, ccfg["line_coords"]), tracker.names, anchor=ccfg["anchor"],
        dead_zone=ccfg["dead_zone"], count_once=ccfg["count_once"], max_track_age=ccfg["max_track_age"],
    )

    writer = None
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
    events_path = Path(args.events or (Path(args.output).with_suffix(".events.csv") if args.output
                                       else resolve_path("runs/events.csv")))
    events_path.parent.mkdir(parents=True, exist_ok=True)
    events_file = open(events_path, "w", newline="")
    events_csv = csv.DictWriter(events_file, fieldnames=["frame_idx", "timestamp", "track_id", "line", "direction",
                                                         "class_id", "class_name"])
    events_csv.writeheader()

    frame_idx, reconnects_left, fps, t_start = 0, args.reconnects, None, time.time()
    flash: dict[str, int] = {}
    crossing_boxes: dict[int, int] = {}  # track id -> frames its box stays visible
    box_frames = max(1, round(CROSSING_BOX_SECONDS * src_fps))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if live and reconnects_left > 0:
                    reconnects_left -= 1
                    print(f"stream dropped, reconnecting ({reconnects_left} attempts left)")
                    cap.release()
                    time.sleep(1.0)
                    cap = open_capture(args.source)
                    tracker.reset()
                    continue
                break

            t0 = time.perf_counter()
            tracks = tracker(frame)
            timestamp = time.time() if live else frame_idx / src_fps
            events = counter.update(frame_idx, tracks.ids, tracks.boxes, tracks.class_ids, tracks.confs, timestamp)
            dt = time.perf_counter() - t0
            fps = 1.0 / dt if fps is None else 0.9 * fps + 0.1 / max(dt, 1e-6)

            for ev in events:
                events_csv.writerow(asdict(ev))
                flash[ev.line] = FLASH_FRAMES
                crossing_boxes[ev.track_id] = box_frames
                print(f"[{frame_idx:>6}] #{ev.track_id:<5} {ev.class_name:<11} {ev.line} {ev.direction}")
            if events:
                events_file.flush()

            if writer is not None or args.show:
                draw_frame(frame, tracks, counter, [k for k, v in flash.items() if v > 0], fps,
                           box_ids=None if args.draw_all else set(crossing_boxes))
                flash = {k: v - 1 for k, v in flash.items() if v > 1}
                crossing_boxes = {k: v - 1 for k, v in crossing_boxes.items() if v > 1}
                if writer is not None:
                    writer.write(frame)
                if args.show:
                    cv2.imshow("vehicle-counter", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            frame_idx += 1
            if args.max_frames and frame_idx >= args.max_frames:
                break
    except KeyboardInterrupt:
        print(f"interrupted at frame {frame_idx}, finalizing outputs")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        events_file.close()
        if args.show:
            cv2.destroyAllWindows()

    summary = {
        "source": args.source,
        "frames": frame_idx,
        "wall_seconds": round(time.time() - t_start, 2),
        "counts": counter.summary(),
        "totals": counter.totals(),
    }
    summary_path = events_path.with_name(events_path.name.replace(".events.csv", "").replace(".csv", "")
                                         + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if writer is not None and args.h264:
        to_h264(Path(args.output))
    if args.output:
        print(f"video -> {args.output}")
    print(f"events -> {events_path}\nsummary -> {summary_path}")


if __name__ == "__main__":
    main()

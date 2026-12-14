"""Export the detector to a TensorRT engine for faster real-time inference.

  python export_trt.py --weights weights/yolo26m.pt --imgsz 640 --half
  python run.py --source traffic.mp4 --weights weights/yolo26m.engine

The engine is tied to the GPU, TensorRT version and imgsz it was built with.
"""

import argparse

from ultralytics import YOLO

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/yolo26m.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true", help="FP16 engine")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workspace", type=float, default=4, help="TensorRT builder workspace, GiB")
    args = ap.parse_args()
    path = YOLO(args.weights).export(format="engine", imgsz=args.imgsz, half=args.half, device=args.device,
                                     workspace=args.workspace, batch=1)
    print(f"engine -> {path}")

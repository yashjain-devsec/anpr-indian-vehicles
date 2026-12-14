"""Download pretrained YOLO26 weights into weights/ (skipped if already present).

  python scripts/download_weights.py              # weights/yolo26m.pt
  python scripts/download_weights.py yolo26s.pt   # any official Ultralytics asset name
"""

import argparse
import shutil
from pathlib import Path

from ultralytics.utils.downloads import attempt_download_asset

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="yolo26m.pt")
    ap.add_argument("--dir", default=str(WEIGHTS_DIR))
    args = ap.parse_args()
    target = Path(args.dir) / args.name
    if target.is_file():
        print(f"{target} already exists")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        got = Path(attempt_download_asset(str(target)))
        if got.resolve() != target.resolve():
            shutil.move(str(got), target)
        print(f"downloaded -> {target}")

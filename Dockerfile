# GPU image for YOLO26 + ByteTrack vehicle counting.
# Torch 2.8 / CUDA 12.6 matches the environment the code was developed and tested in.
FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# ffmpeg: H.264 re-encode (--h264) and RTSP/HTTP decoding; libgl1/libglib: OpenCV runtime libs
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY vehicle_counter/ vehicle_counter/
COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/
COPY run.py export_trt.py pytest.ini ./
# uses a local weights/yolo26m.pt if present, otherwise downloads the official one
COPY weights/ weights/
RUN python scripts/download_weights.py

# outputs go to /app/runs (mount a volume there); run as an unprivileged user
RUN mkdir -p runs && chmod 777 runs
USER 1000:1000

ENTRYPOINT ["python", "run.py"]
CMD ["--help"]

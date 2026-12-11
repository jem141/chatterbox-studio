FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    python3-pip \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir "setuptools<81" wheel pip
RUN python3 -m pip install --no-cache-dir \
    chatterbox-tts wyoming soundfile numpy aiohttp
RUN python3 -m pip install --no-cache-dir --force-reinstall \
    torch torchaudio --index-url https://download.pytorch.org/whl/cu128

WORKDIR /app
COPY wyoming_server.py /app/wyoming_server.py
COPY build_voices.py /app/build_voices.py

CMD ["python3", "/app/wyoming_server.py"]

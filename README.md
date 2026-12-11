# Chatterbox Studio

> **Disclaimer:** This project was created and built with the assistance of **Gemini AI**.

Local [Wyoming protocol](https://github.com/rhasspy/wyoming) TTS server and web-based **Voice Studio** for [Resemble AI's Chatterbox Turbo](https://github.com/resemble-ai/chatterbox), designed for Home Assistant and Music Assistant.

![Chatterbox Turbo Voice Studio](screenshot.png)

## Requirements
* **NVIDIA GPU (CUDA) Required:** This image is built specifically for **NVIDIA GPUs** (`device: cuda`). It does **not** support CPU-only, AMD ROCm, or Apple Silicon inference.
* **Host Setup:**
  * Linux host with up-to-date NVIDIA drivers
  * Docker & Docker Compose
  * [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) configured so containers can access `--gpus all` / `driver: nvidia`

## Features
* **Wyoming TTS Server (Port `10201`):** Low-latency local text-to-speech for Home Assistant Assist and `tts.speak`.
* **Web Voice Studio UI (Port `10202`):** Upload reference clips (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`), build & hot-load `.pt` voice profiles on GPU, preview with native tags (`[laugh]`, `[chuckle]`, `[cough]`), tune parameters, and switch the default voice without restarting.
* **Per-Voice Sidecar Configs (`.json`):** Automatically saves `exaggeration`, `norm_loudness`, `temperature`, `repetition_penalty`, and `speed` (`ffmpeg` pitch-preserving `atempo`) alongside each `.pt` voice.
* **Inline Parameter Overrides:** Prefix any TTS string with `[temp=0.9 rep=1.3 speed=1.1]` to override settings per utterance.

## Quick Start (Docker Compose)

1. Create a `docker-compose.yml` file:
   ```yaml
   services:
     chatterbox-studio:
       image: ghcr.io/jem141/chatterbox-studio:latest
       container_name: chatterbox-studio
       restart: unless-stopped
       ports:
         - "10201:10201" # Wyoming TTS protocol
         - "10202:10202" # Web Voice Studio UI
       volumes:
         - ./data:/data
       deploy:
         resources:
           reservations:
             devices:
               - driver: nvidia
                 count: 1
                 capabilities: [gpu]
   ```

2. Start the container:
   ```bash
   docker compose up -d
   ```
   *(On first startup, the Chatterbox Turbo model weights will automatically download into `/data/hub` if not already present.)*

3. Open the **Voice Studio UI** at `http://<your-server-ip>:10202` to upload a 6–20 second reference clip and build your first voice.

4. In **Home Assistant**, go to **Settings → Devices & Services → Add Integration → Wyoming Protocol**, and enter your server IP and port `10201`.

## Directory Structure (`/data`)
* `/data/samples` — Reference audio clips used to generate voice embeddings.
* `/data/voices` — Compiled `.pt` voice files, per-voice `.json` settings, and `_studio.json` (tracks the active default voice).
* `/data/hub` — Cached Hugging Face Chatterbox Turbo model weights.

## Building from Source (Optional)
If you want to modify `wyoming_server.py` or build the image locally instead of pulling from `ghcr.io`:
```bash
git clone [https://github.com/jem141/chatterbox-studio.git](https://github.com/jem141/chatterbox-studio.git)
cd chatterbox-studio
docker build -t chatterbox-studio:local .
```

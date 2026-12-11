# Chatterbox Studio

Local [Wyoming protocol](https://github.com/rhasspy/wyoming) TTS server and web-based **Voice Studio** for [Resemble AI's Chatterbox Turbo](https://github.com/resemble-ai/chatterbox), designed for Home Assistant and Music Assistant.

## Features
- **Wyoming TTS Server (Port `10201`):** Low-latency local text-to-speech for Home Assistant Assist and `tts.speak`.
- **Web Voice Studio UI (Port `10202`):** Upload reference clips (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`), build `.pt` voice profiles on GPU, preview with native tags (`[laugh]`, `[chuckle]`, `[cough]`), tune parameters, and set the default voice without restarting.
- **Per-Voice Sidecar Configs (`.json`):** Automatically saves `exaggeration`, `norm_loudness`, `temperature`, `repetition_penalty`, and `speed` (`ffmpeg` pitch-preserving `atempo`) alongside each `.pt` voice.
- **Inline Parameter Overrides:** Prefix any TTS string with `[temp=0.9 rep=1.3 speed=1.1]` to override settings per utterance.

## Quick Start

1. Clone the repository:
   git clone [https://github.com/jem141/chatterbox-studio.git](https://github.com/jem141/chatterbox-studio.git)
   cd chatterbox-studio
2. Build and start the container (requires an NVIDIA GPU with nvidia-container-toolkit):
   docker compose up -d --build
3. Open the Voice Studio UI at http://<your-server-ip>:10202 to upload a 6–20 second reference clip and build your first voice.
4. In Home Assistant, go to Settings → Devices & Services → Add Integration → Wyoming Protocol, enter your server IP and port 10201.

Directory Structure (/data):
- /data/samples - Reference audio clips used to generate voice embeddings.
- /data/voices — Compiled .pt voice files, per-voice .json settings, and _studio.json (tracks default voice).
- /data/hub — Cached Hugging Face Chatterbox Turbo model weights (downloaded automatically on first run if not already present).

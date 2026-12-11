import asyncio
import io
import json
import logging
import os
import re
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
from aiohttp import web
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncServer
from wyoming.tts import Synthesize

_LOGGER = logging.getLogger(__name__)

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
ALLOWED_PARAM_KEYS = {"temperature", "repetition_penalty", "top_p", "top_k", "speed"}
SIDECAR_KEYS = ALLOWED_PARAM_KEYS | {"exaggeration", "norm_loudness"}
STUDIO_META_FILE = "_studio.json"

_INLINE_OVERRIDE_RE = re.compile(
    r"^\s*\[((?:\s*(?:temp|temperature|rep|repetition_penalty|top_p|top_k|speed)\s*=\s*[0-9.]+)+)\s*\]\s*",
    re.IGNORECASE,
)
_KV_RE = re.compile(
    r"(temp|temperature|rep|repetition_penalty|top_p|top_k|speed)\s*=\s*([0-9.]+)",
    re.IGNORECASE,
)


def apply_dummy_watermarker() -> None:
    try:
        import perth

        class DummyWatermarker:
            def __init__(self, *args, **kwargs):
                pass

            def apply_watermark(self, wav, sample_rate=None, *args, **kwargs):
                return wav

        perth.PerthImplicitWatermarker = DummyWatermarker
    except Exception as exc:
        _LOGGER.warning("Could not patch perth watermarker: %s", exc)


def get_default_gen_kwargs() -> dict[str, Any]:
    return {
        "temperature": float(os.environ.get("TEMPERATURE", "0.8")),
        "repetition_penalty": float(os.environ.get("REPETITION_PENALTY", "1.2")),
        "top_p": float(os.environ.get("TOP_P", "0.95")),
        "top_k": int(os.environ.get("TOP_K", "1000")),
        "speed": float(os.environ.get("SPEED", "1.0")),
    }


def sanitize_stem(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip()).strip("_")
    return cleaned or "voice"


def parse_inline_overrides(
    text: str, base_params: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    params = dict(base_params)
    match = _INLINE_OVERRIDE_RE.match(text)
    if not match:
        return text, params

    raw_block = match.group(1)
    for key, val_str in _KV_RE.findall(raw_block):
        norm_key = key.lower()
        if norm_key == "temp":
            norm_key = "temperature"
        elif norm_key == "rep":
            norm_key = "repetition_penalty"

        if norm_key == "top_k":
            params[norm_key] = int(float(val_str))
        else:
            params[norm_key] = float(val_str)

    cleaned_text = text[match.end() :].strip()
    return cleaned_text, params


def wav_to_pcm16_bytes(
    wav_output, sample_rate: int, speed: float = 1.0
) -> tuple[bytes, int, int, int]:
    if isinstance(wav_output, torch.Tensor):
        arr = wav_output.detach().cpu().numpy()
    else:
        arr = np.asarray(wav_output)

    arr = np.squeeze(arr)
    if arr.ndim > 1:
        arr = arr[0]

    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    raw_bytes = pcm16.tobytes()

    if abs(speed - 1.0) > 1e-3:
        filters = []
        remaining = max(0.25, min(4.0, float(speed)))
        while remaining > 2.0:
            filters.append("atempo=2.0")
            remaining /= 2.0
        while remaining < 0.5:
            filters.append("atempo=0.5")
            remaining /= 0.5
        filters.append(f"atempo={remaining:.4f}")

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-filter:a",
            ",".join(filters),
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, input=raw_bytes, capture_output=True, check=True)
        raw_bytes = proc.stdout

    return raw_bytes, int(sample_rate), 2, 1


def pcm16_to_wav_bytes(pcm_bytes: bytes, rate: int, width: int, channels: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def resolve_model_dir(data_dir: Path) -> Path | None:
    # 1. Explicit env var override
    explicit = os.environ.get("MODEL_PATH", "").strip()
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            return p
        _LOGGER.warning("MODEL_PATH=%s not found; searching %s", explicit, data_dir)

    # 2. Search /data/snapshots/* or HF cache /data/hub/models--*/snapshots/*
    candidates: list[Path] = []
    for pattern in ("snapshots/*", "hub/models--*/snapshots/*"):
        for d in data_dir.glob(pattern):
            if d.is_dir() and (any(d.glob("*.safetensors")) or any(d.glob("*.pt"))):
                candidates.append(d)

    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    return None


class VoiceRuntime:
    def __init__(
        self,
        model,
        sample_rate: int,
        conds_cls,
        device: str,
        samples_dir: Path,
        voices_dir: Path,
        default_kwargs: dict[str, Any],
    ):
        self.model = model
        self.sample_rate = sample_rate
        self.conds_cls = conds_cls
        self.device = device
        self.samples_dir = samples_dir
        self.voices_dir = voices_dir
        self.default_kwargs = default_kwargs
        self.gpu_lock = asyncio.Lock()

        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.voices_dir.mkdir(parents=True, exist_ok=True)

        self.voices: dict[str, object] = {}
        self.voice_params: dict[str, dict[str, Any]] = {}
        self.default_voice: str | None = None
        self.reload_all_voices()

    @property
    def _meta_path(self) -> Path:
        return self.voices_dir / STUDIO_META_FILE

    def _read_default_voice_meta(self) -> str | None:
        if self._meta_path.is_file():
            try:
                data = json.loads(self._meta_path.read_text(encoding="utf-8"))
                val = data.get("default_voice")
                return str(val) if val else None
            except Exception as exc:
                _LOGGER.warning("Failed reading %s: %s", STUDIO_META_FILE, exc)
        return None

    def _write_default_voice_meta(self, voice_name: str | None) -> None:
        self._meta_path.write_text(
            json.dumps({"default_voice": voice_name}, indent=2) + "\n",
            encoding="utf-8",
        )

    def _apply_default_ordering(self) -> None:
        if not self.voices:
            self.default_voice = None
            return

        if self.default_voice not in self.voices:
            self.default_voice = next(iter(self.voices))
            self._write_default_voice_meta(self.default_voice)

        ordered_names = [self.default_voice] + [
            n for n in sorted(self.voices.keys()) if n != self.default_voice
        ]
        self.voices = {n: self.voices[n] for n in ordered_names}
        self.voice_params = {n: self.voice_params[n] for n in ordered_names}

    def set_default_voice(self, voice_name: str) -> str:
        if voice_name not in self.voices:
            raise KeyError(f"Unknown voice: {voice_name}")
        self.default_voice = voice_name
        self._write_default_voice_meta(voice_name)
        self._apply_default_ordering()
        _LOGGER.info("Default voice set to '%s'", voice_name)
        return voice_name

    def _extract_conds_exaggeration(self, conds) -> float:
        try:
            t3 = getattr(conds, "t3", None)
            adv = getattr(t3, "emotion_adv", None)
            if adv is not None:
                return round(float(adv.detach().cpu().reshape(-1)[0].item()), 4)
        except Exception:
            pass
        return 0.5

    def _parse_bool(self, val: Any) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        if isinstance(val, str):
            return val.strip().lower() in {"true", "1", "yes", "on"}
        return False

    def _read_sidecar(self, pt_path: Path, conds=None) -> dict[str, Any]:
        params = dict(self.default_kwargs)
        params["exaggeration"] = self._extract_conds_exaggeration(conds)
        params["norm_loudness"] = False
        sidecar_path = pt_path.with_suffix(".json")
        if sidecar_path.is_file():
            try:
                raw_cfg = json.loads(sidecar_path.read_text(encoding="utf-8"))
                for key, val in raw_cfg.items():
                    if key in SIDECAR_KEYS and val is not None:
                        if key == "norm_loudness":
                            params[key] = self._parse_bool(val)
                        elif key == "top_k":
                            params[key] = int(val)
                        else:
                            params[key] = float(val)
            except Exception as exc:
                _LOGGER.warning("Failed parsing sidecar %s: %s", sidecar_path.name, exc)
        return params

    def reload_all_voices(self) -> None:
        saved_default = self._read_default_voice_meta()
        new_voices: dict[str, object] = {}
        new_params: dict[str, dict[str, Any]] = {}
        for pt_path in sorted(self.voices_dir.glob("*.pt")):
            voice_name = pt_path.stem
            conds = self.conds_cls.load(str(pt_path), map_location=self.device)
            if hasattr(conds, "to"):
                conds = conds.to(self.device)
            new_voices[voice_name] = conds
            new_params[voice_name] = self._read_sidecar(pt_path, conds=conds)
            _LOGGER.info("Loaded voice '%s' (%s)", voice_name, new_params[voice_name])
        self.voices = new_voices
        self.voice_params = new_params
        self.default_voice = saved_default
        self._apply_default_ordering()

    def build_wyoming_info(self) -> Info:
        tts_voices = [
            TtsVoice(
                name=name,
                description=f"{name} (default)" if name == self.default_voice else name,
                attribution=Attribution(name="Chatterbox Turbo", url=""),
                installed=True,
                version="1.0",
                languages=["en"],
            )
            for name in self.voices
        ]
        return Info(
            tts=[
                TtsProgram(
                    name="chatterbox-turbo",
                    description="Chatterbox Turbo local TTS",
                    attribution=Attribution(name="ResembleAI", url=""),
                    installed=True,
                    version="1.0",
                    voices=tts_voices,
                )
            ]
        )

    async def synthesize_pcm(
        self,
        raw_text: str,
        requested_voice: str | None = None,
        override_params: dict[str, Any] | None = None,
    ) -> tuple[bytes, int, int, int]:
        if requested_voice and requested_voice in self.voices:
            voice_name = requested_voice
        elif self.default_voice and self.default_voice in self.voices:
            voice_name = self.default_voice
        elif self.voices:
            voice_name = next(iter(self.voices))
        else:
            voice_name = None

        stored = (
            self.voice_params.get(voice_name, self.default_kwargs)
            if voice_name is not None
            else self.default_kwargs
        )
        base_params = {k: v for k, v in stored.items() if k in ALLOWED_PARAM_KEYS}
        if override_params:
            for k, v in override_params.items():
                if k in ALLOWED_PARAM_KEYS and v is not None:
                    base_params[k] = int(v) if k == "top_k" else float(v)

        text, gen_kwargs = parse_inline_overrides(raw_text, base_params)
        if not text:
            return b"", self.sample_rate, 2, 1

        speed = float(gen_kwargs.pop("speed", 1.0))

        async with self.gpu_lock:
            if voice_name is not None:
                self.model.conds = self.voices[voice_name]
            wav = await asyncio.to_thread(lambda: self.model.generate(text, **gen_kwargs))

        return await asyncio.to_thread(wav_to_pcm16_bytes, wav, self.sample_rate, speed)

    async def build_voice(
        self,
        sample_filename: str,
        out_name: str,
        exaggeration: float = 0.5,
        norm_loudness: bool = False,
        gen_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sample_path = (self.samples_dir / sample_filename).resolve()
        if not sample_path.is_file() or sample_path.parent != self.samples_dir.resolve():
            raise FileNotFoundError(f"Sample file not found: {sample_filename}")

        voice_name = sanitize_stem(out_name)
        out_pt = self.voices_dir / f"{voice_name}.pt"
        out_json = self.voices_dir / f"{voice_name}.json"
        exag_val = float(exaggeration)
        norm_val = bool(norm_loudness)

        async with self.gpu_lock:
            def _run_build():
                self.model.prepare_conditionals(
                    str(sample_path),
                    exaggeration=exag_val,
                    norm_loudness=norm_val,
                )
                self.model.conds.save(out_pt)
                conds = self.conds_cls.load(str(out_pt), map_location=self.device)
                if hasattr(conds, "to"):
                    conds = conds.to(self.device)
                return conds

            conds = await asyncio.to_thread(_run_build)

        params = dict(self.default_kwargs)
        params["exaggeration"] = exag_val
        params["norm_loudness"] = norm_val
        if gen_params:
            for k, v in gen_params.items():
                if k in ALLOWED_PARAM_KEYS and v is not None:
                    params[k] = int(v) if k == "top_k" else float(v)

        out_json.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
        self.voices[voice_name] = conds
        self.voice_params[voice_name] = params
        self._apply_default_ordering()
        _LOGGER.info("Built and hot-loaded voice '%s' (%s)", voice_name, params)
        return {"name": voice_name, "params": params}

    def save_voice_config(self, voice_name: str, raw_cfg: dict[str, Any]) -> dict[str, Any]:
        if voice_name not in self.voices:
            raise KeyError(f"Unknown voice: {voice_name}")
        params = dict(self.voice_params.get(voice_name, self.default_kwargs))
        params.setdefault("exaggeration", self._extract_conds_exaggeration(self.voices[voice_name]))
        params.setdefault("norm_loudness", False)
        for k, v in raw_cfg.items():
            if k in ALLOWED_PARAM_KEYS and v is not None:
                params[k] = int(v) if k == "top_k" else float(v)
        out_json = self.voices_dir / f"{voice_name}.json"
        out_json.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
        self.voice_params[voice_name] = params
        return params

    def delete_voice(self, voice_name: str) -> None:
        safe = sanitize_stem(voice_name)
        pt_path = self.voices_dir / f"{safe}.pt"
        json_path = self.voices_dir / f"{safe}.json"
        if pt_path.exists():
            pt_path.unlink()
        if json_path.exists():
            json_path.unlink()
        self.voices.pop(safe, None)
        self.voice_params.pop(safe, None)
        self._apply_default_ordering()


class ChatterboxEventHandler(AsyncEventHandler):
    def __init__(self, runtime: VoiceRuntime, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.runtime = runtime

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.runtime.build_wyoming_info().event())
            return True

        if Synthesize.is_type(event.type):
            synth = Synthesize.from_event(event)
            raw_text = (synth.text or "").strip()
            if not raw_text:
                await self.write_event(AudioStop().event())
                return True

            requested_voice = synth.voice.name if synth.voice and synth.voice.name else None
            pcm_bytes, rate, width, channels = await self.runtime.synthesize_pcm(
                raw_text, requested_voice=requested_voice
            )
            if not pcm_bytes:
                await self.write_event(AudioStop().event())
                return True

            await self.write_event(AudioStart(rate=rate, width=width, channels=channels).event())
            chunk_size = 4096
            for i in range(0, len(pcm_bytes), chunk_size):
                await self.write_event(
                    AudioChunk(
                        audio=pcm_bytes[i : i + chunk_size],
                        rate=rate,
                        width=width,
                        channels=channels,
                    ).event()
                )
            await self.write_event(AudioStop().event())
            return True

        return True


STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chatterbox Turbo Voice Studio</title>
<style>
  :root {
    --bg: #0f1117; --card: #181c25; --border: #2a3040;
    --text: #e6eaf2; --muted: #94a0b8; --accent: #3b82f6;
    --accent-hover: #2563eb; --danger: #ef4444; --ok: #10b981;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px; font-family: system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }
  .wrap { max-width: 1080px; margin: 0 auto; display: grid; gap: 20px; }
  header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  h1 { margin: 0; font-size: 1.4rem; }
  .badge { background: #1e293b; border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; font-size: 0.82rem; color: var(--muted); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
  .card h2 { margin: 0 0 14px; font-size: 1.05rem; color: #fff; }
  label { display: flex; align-items: center; gap: 5px; font-size: 0.84rem; color: var(--muted); margin-bottom: 4px; }
  .tip {
    display: inline-flex; align-items: center; justify-content: center;
    width: 15px; height: 15px; border-radius: 50%; background: #262d3d;
    color: #cbd5e1; font-size: 0.72rem; font-weight: 700; cursor: help;
  }
  input[type="text"], input[type="number"], select, textarea {
    width: 100%; background: #10131a; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 0.92rem; margin-bottom: 12px;
  }
  input[type="file"] { margin-bottom: 12px; color: var(--muted); }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .row3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }
  .check { display: flex; align-items: center; gap: 8px; margin-bottom: 14px; font-size: 0.9rem; cursor: help; }
  button {
    background: var(--accent); color: #fff; border: none; border-radius: 8px;
    padding: 9px 14px; font-size: 0.9rem; font-weight: 600; cursor: pointer;
  }
  button:hover { background: var(--accent-hover); }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  button.sec { background: #262d3d; }
  button.sec:hover { background: #333c52; }
  button.sm { padding: 5px 10px; font-size: 0.8rem; }
  button.del { background: transparent; border: 1px solid #4b2329; color: #f87171; padding: 5px 10px; font-size: 0.8rem; }
  button.del:hover { background: #3b181d; }
  .def-pill {
    display: inline-block; background: rgba(16, 185, 129, 0.15); color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.35); border-radius: 999px;
    padding: 2px 8px; font-size: 0.75rem; font-weight: 600; margin-left: 6px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
  th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; }
  .actions { display: flex; gap: 6px; flex-wrap: wrap; }
  .status { font-size: 0.88rem; margin-top: 10px; min-height: 1.2em; color: var(--ok); }
  .status.err { color: #f87171; }
  audio { width: 100%; margin-top: 12px; }
  .hint { font-size: 0.8rem; color: var(--muted); margin-top: -6px; margin-bottom: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Chatterbox Turbo Voice Studio</h1>
    <span class="badge" id="deviceBadge">Loading...</span>
  </header>

  <div class="grid">
    <div class="card">
      <h2>1. Upload & Build Voice (.pt)</h2>
      <label title="Upload a clean 6-20 second reference audio clip of the target speaker. Supported formats: .wav, .mp3, .flac, .ogg, .m4a.">
        Upload New Reference Clip <span class="tip">?</span>
      </label>
      <input type="file" id="sampleFile" accept=".wav,.mp3,.flac,.ogg,.m4a" title="Choose an audio file from your computer to upload to /data/samples and extract voice embeddings.">

      <label title="Pick an audio file already stored in /data/samples.">
        Or Select Existing Clip in /data/samples <span class="tip">?</span>
      </label>
      <select id="existingSample" title="Select an existing audio clip from /data/samples if not uploading a new file."><option value="">-- Choose uploaded file above or existing sample --</option></select>

      <label title="Identifier used in Home Assistant dropdowns and tts.speak options (alphanumeric, underscores, hyphens).">
        Voice Name (used in Home Assistant) <span class="tip">?</span>
      </label>
      <input type="text" id="voiceName" placeholder="e.g. male_rickmorty" title="Name for the generated .pt voice profile (defaults to the audio filename stem if left blank).">

      <div class="row3">
        <div>
          <label title="Emotional intensity baked into the .pt speaker conditioning tensor and recorded in the voice JSON. Range: 0.0 to 2.0 (default: 0.5).">
            Exaggeration <span class="tip">?</span>
          </label>
          <input type="number" id="exaggeration" step="0.05" min="0" max="2" value="0.5" title="Exaggeration factor baked into .pt (Range: 0.0 - 2.0, Default: 0.5)">
        </div>
        <div>
          <label title="Sampling randomness / vocal expressiveness saved to this voice's JSON config. Lower (0.5-0.7) = steadier; higher (0.85-1.1) = livelier pitch swings. Range: 0.05 to 2.0 (default: 0.8).">
            Temperature <span class="tip">?</span>
          </label>
          <input type="number" id="buildTemp" step="0.05" min="0.05" max="2" value="0.8" title="Sampling temperature (Range: 0.05 - 2.0, Default: 0.8)">
        </div>
        <div>
          <label title="Penalizes repeated audio tokens to prevent syllable stuttering or looping on longer sentences. Range: 1.0 to 2.5 (default: 1.2).">
            Repetition Pen. <span class="tip">?</span>
          </label>
          <input type="number" id="buildRep" step="0.05" min="1.0" max="2.5" value="1.2" title="Repetition penalty (Range: 1.0 - 2.5, Default: 1.2)">
        </div>
      </div>
      <div class="row">
        <div>
          <label title="Pitch-preserving speaking rate multiplier via ffmpeg atempo. 1.0 = normal speed, 1.15 = 15% faster, 0.85 = 15% slower. Range: 0.5 to 2.0 (default: 1.0).">
            Speed (atempo) <span class="tip">?</span>
          </label>
          <input type="number" id="buildSpeed" step="0.05" min="0.5" max="2.0" value="1.0" title="Speaking speed multiplier (Range: 0.5 - 2.0, Default: 1.0)">
        </div>
        <div style="display:flex;align-items:center;padding-top:18px;">
          <label class="check" title="Normalizes the input reference clip's volume level before extracting speaker embeddings and records it in the voice JSON. Useful if the source clip is unusually quiet or loud (Default: unchecked).">
            <input type="checkbox" id="normLoudness"> Normalize loudness <span class="tip">?</span>
          </label>
        </div>
      </div>

      <div style="display:flex;gap:10px;flex-wrap:wrap;">
        <button id="buildBtn" onclick="buildVoice()">Build & Hot-Load Voice</button>
        <button class="sec" onclick="resetBuildDefaults()" title="Reset Exaggeration, Temperature, Repetition Penalty, Speed, and Normalize Loudness back to system defaults.">Reset Defaults</button>
      </div>
      <div class="status" id="buildStatus"></div>
    </div>

    <div class="card">
      <h2>2. Test & Tune Voice</h2>
      <label title="Select an active voice profile to preview or edit its saved runtime parameters.">
        Voice <span class="tip">?</span>
      </label>
      <select id="testVoice" onchange="syncSlidersToSelectedVoice()" title="Active voice profile to preview or configure."></select>

      <div class="row3">
        <div>
          <label title="Controls vocal expressiveness and pitch variation. Lower (0.5-0.7) = calmer/steadier; higher (0.85-1.1) = more animated. Range: 0.05 to 2.0 (default: 0.8).">
            Temperature <span class="tip">?</span>
          </label>
          <input type="number" id="tuneTemp" step="0.05" min="0.05" max="2" value="0.8" title="Sampling temperature (Range: 0.05 - 2.0, Default: 0.8)">
        </div>
        <div>
          <label title="Discourages repeated syllables or stuttering artifacts. Increase slightly (1.25-1.4) if long phrases repeat sounds. Range: 1.0 to 2.5 (default: 1.2).">
            Repetition Pen. <span class="tip">?</span>
          </label>
          <input type="number" id="tuneRep" step="0.05" min="1.0" max="2.5" value="1.2" title="Repetition penalty (Range: 1.0 - 2.5, Default: 1.2)">
        </div>
        <div>
          <label title="Pitch-preserving playback tempo via ffmpeg atempo. 1.0 = normal, >1.0 = faster, <1.0 = slower. Range: 0.5 to 2.0 (default: 1.0).">
            Speed <span class="tip">?</span>
          </label>
          <input type="number" id="tuneSpeed" step="0.05" min="0.5" max="2.0" value="1.0" title="Speaking speed multiplier (Range: 0.5 - 2.0, Default: 1.0)">
        </div>
      </div>

      <label title="Text to synthesize. Supports native Chatterbox tags like [laugh], [chuckle], and [cough].">
        Test Phrase <span class="tip">?</span>
      </label>
      <textarea id="testText" rows="3" title="Enter text to test with the selected voice and sliders.">Hey, look at that, [chuckle] the smart home T-T-S is online and ready for you to use! So, what do you think of my voice? [laugh]</textarea>
      <div class="hint">Supports native tags: [laugh], [chuckle], [cough]</div>

      <div style="display:flex;gap:10px;flex-wrap:wrap;">
        <button id="previewBtn" onclick="previewVoice()">Generate & Play</button>
        <button class="sec" onclick="saveVoiceConfig()" title="Persist these Temperature, Repetition Penalty, and Speed settings to this voice's .json sidecar file.">Save Parameters</button>
        <button class="sec" onclick="resetTuneDefaults()" title="Reset Temperature, Repetition Penalty, and Speed fields back to system defaults.">Reset Defaults</button>
      </div>
      <audio id="player" controls></audio>
      <div class="status" id="testStatus"></div>
    </div>
  </div>

  <div class="card">
    <h2>Active Voices (/data/voices)</h2>
    <table>
      <thead>
        <tr>
          <th>Voice Name</th>
          <th title="Exaggeration value baked into the .pt file at build time">Exaggeration</th>
          <th title="Whether input sample loudness was normalized when building the .pt file">Norm. Loudness</th>
          <th>Temperature</th>
          <th>Rep. Penalty</th>
          <th>Speed</th>
          <th>Actions</th>
        </tr>
      </thead>
      <tbody id="voicesTable"></tbody>
    </table>
    <div class="hint" style="margin-top:12px;margin-bottom:0;">
      Note: The <b>Default</b> voice is returned first over Wyoming (port 10201) and is used automatically when Home Assistant or Music Assistant speaks without specifying a voice option. Restart Home Assistant (or reload the Wyoming integration) after changing voices or the default.
    </div>
  </div>
</div>

<script>
let state = { voices: {}, samples: [], device: '', default_voice: null, defaults: { temperature: 0.8, repetition_penalty: 1.2, speed: 1.0 } };

function setStatus(id, msg, isErr = false) {
  const el = document.getElementById(id);
  el.textContent = msg;
  el.className = isErr ? 'status err' : 'status';
}

async function refreshState() {
  const res = await fetch('/api/state');
  state = await res.json();
  const names = Object.keys(state.voices);
  document.getElementById('deviceBadge').textContent =
    `Device: ${state.device} | ${names.length} voices | Default: ${state.default_voice || 'none'}`;

  const existingSel = document.getElementById('existingSample');
  const prevSample = existingSel.value;
  existingSel.innerHTML = '<option value="">-- Choose uploaded file above or existing sample --</option>';
  for (const s of state.samples) {
    const opt = document.createElement('option');
    opt.value = s; opt.textContent = s;
    existingSel.appendChild(opt);
  }
  if (state.samples.includes(prevSample)) existingSel.value = prevSample;

  const testSel = document.getElementById('testVoice');
  const prevVoice = testSel.value;
  testSel.innerHTML = '';
  for (const name of names) {
    const opt = document.createElement('option');
    opt.value = name;
    opt.textContent = name === state.default_voice ? `${name} (default)` : name;
    testSel.appendChild(opt);
  }
  if (names.includes(prevVoice)) testSel.value = prevVoice;
  syncSlidersToSelectedVoice();

  const tbody = document.getElementById('voicesTable');
  tbody.innerHTML = '';
  for (const name of names) {
    const p = state.voices[name];
    const isDef = name === state.default_voice;
    const exag = p.exaggeration !== undefined ? p.exaggeration : 0.5;
    const norm = p.norm_loudness ? 'Yes' : 'No';
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><b>${name}</b>${isDef ? '<span class="def-pill">Default</span>' : ''}</td>
      <td>${exag}</td>
      <td>${norm}</td>
      <td>${p.temperature}</td>
      <td>${p.repetition_penalty}</td>
      <td>${p.speed}x</td>
      <td>
        <div class="actions">
          <button class="sec sm" onclick="selectForTest('${name}')">Tune</button>
          ${isDef ? '' : `<button class="sec sm" onclick="setDefaultVoice('${name}')">Set Default</button>`}
          <button class="del" onclick="deleteVoice('${name}')">Delete</button>
        </div>
      </td>
    `;
    tbody.appendChild(tr);
  }
}

function selectForTest(name) {
  document.getElementById('testVoice').value = name;
  syncSlidersToSelectedVoice();
}

function syncSlidersToSelectedVoice() {
  const name = document.getElementById('testVoice').value;
  const p = state.voices[name];
  if (!p) return;
  document.getElementById('tuneTemp').value = p.temperature;
  document.getElementById('tuneRep').value = p.repetition_penalty;
  document.getElementById('tuneSpeed').value = p.speed;
}

function resetBuildDefaults() {
  const d = state.defaults || { temperature: 0.8, repetition_penalty: 1.2, speed: 1.0 };
  document.getElementById('exaggeration').value = 0.5;
  document.getElementById('buildTemp').value = d.temperature;
  document.getElementById('buildRep').value = d.repetition_penalty;
  document.getElementById('buildSpeed').value = d.speed;
  document.getElementById('normLoudness').checked = false;
  setStatus('buildStatus', 'Reset build fields to default values.');
}

function resetTuneDefaults() {
  const d = state.defaults || { temperature: 0.8, repetition_penalty: 1.2, speed: 1.0 };
  document.getElementById('tuneTemp').value = d.temperature;
  document.getElementById('tuneRep').value = d.repetition_penalty;
  document.getElementById('tuneSpeed').value = d.speed;
  setStatus('testStatus', 'Reset fields to default values (click Save Parameters to persist).');
}

async function setDefaultVoice(name) {
  try {
    const res = await fetch('/api/default-voice', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ voice: name }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Failed to set default');
    await refreshState();
    setStatus('testStatus', `Default voice set to '${name}'. Restart HA to refresh HA's cached default.`);
  } catch (err) {
    setStatus('testStatus', err.message, true);
  }
}

async function buildVoice() {
  const btn = document.getElementById('buildBtn');
  const fileInput = document.getElementById('sampleFile');
  const existingSample = document.getElementById('existingSample').value;
  let voiceName = document.getElementById('voiceName').value.trim();

  if (!fileInput.files.length && !existingSample) {
    setStatus('buildStatus', 'Select a file to upload or pick an existing sample.', true);
    return;
  }

  const fd = new FormData();
  if (fileInput.files.length) {
    fd.append('file', fileInput.files[0]);
    if (!voiceName) voiceName = fileInput.files[0].name.replace(/\.[^.]+$/, '');
  } else {
    fd.append('existing_sample', existingSample);
    if (!voiceName) voiceName = existingSample.replace(/\.[^.]+$/, '');
  }

  fd.append('voice_name', voiceName);
  fd.append('exaggeration', document.getElementById('exaggeration').value);
  fd.append('norm_loudness', document.getElementById('normLoudness').checked ? 'true' : 'false');
  fd.append('temperature', document.getElementById('buildTemp').value);
  fd.append('repetition_penalty', document.getElementById('buildRep').value);
  fd.append('speed', document.getElementById('buildSpeed').value);

  btn.disabled = true;
  setStatus('buildStatus', 'Building voice conditionals on GPU...');
  try {
    const res = await fetch('/api/build', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Build failed');
    fileInput.value = '';
    await refreshState();
    document.getElementById('testVoice').value = data.name;
    syncSlidersToSelectedVoice();
    setStatus('buildStatus', `Built & loaded '${data.name}'!`);
  } catch (err) {
    setStatus('buildStatus', err.message, true);
  } finally {
    btn.disabled = false;
  }
}

async function previewVoice() {
  const btn = document.getElementById('previewBtn');
  const voice = document.getElementById('testVoice').value;
  const text = document.getElementById('testText').value.trim();
  if (!voice || !text) return;

  btn.disabled = true;
  setStatus('testStatus', 'Synthesizing audio...');
  try {
    const res = await fetch('/api/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        voice,
        text,
        temperature: parseFloat(document.getElementById('tuneTemp').value),
        repetition_penalty: parseFloat(document.getElementById('tuneRep').value),
        speed: parseFloat(document.getElementById('tuneSpeed').value),
      }),
    });
    if (!res.ok) {
      const errData = await res.json();
      throw new Error(errData.error || 'Preview failed');
    }
    const blob = await res.blob();
    const player = document.getElementById('player');
    player.src = URL.createObjectURL(blob);
    await player.play();
    setStatus('testStatus', `Generated with ${voice}`);
  } catch (err) {
    setStatus('testStatus', err.message, true);
  } finally {
    btn.disabled = false;
  }
}

async function saveVoiceConfig() {
  const voice = document.getElementById('testVoice').value;
  if (!voice) return;
  try {
    const res = await fetch(`/api/voices/${encodeURIComponent(voice)}/config`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        temperature: parseFloat(document.getElementById('tuneTemp').value),
        repetition_penalty: parseFloat(document.getElementById('tuneRep').value),
        speed: parseFloat(document.getElementById('tuneSpeed').value),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Save failed');
    await refreshState();
    setStatus('testStatus', `Saved parameters to ${voice}.json`);
  } catch (err) {
    setStatus('testStatus', err.message, true);
  }
}

async function deleteVoice(name) {
  if (!confirm(`Delete voice '${name}' (.pt and .json)?`)) return;
  const res = await fetch(`/api/voices/${encodeURIComponent(name)}`, { method: 'DELETE' });
  if (res.ok) {
    await refreshState();
    setStatus('testStatus', `Deleted '${name}'`);
  }
}

refreshState();
</script>
</body>
</html>
"""


def create_web_app(runtime: VoiceRuntime) -> web.Application:
    app = web.Application(client_max_size=100 * 1024 * 1024)

    async def index(_request: web.Request) -> web.Response:
        return web.Response(text=STUDIO_HTML, content_type="text/html")

    async def get_state(_request: web.Request) -> web.Response:
        samples = sorted(
            p.name
            for p in runtime.samples_dir.iterdir()
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        return web.json_response(
            {
                "device": runtime.device,
                "default_voice": runtime.default_voice,
                "defaults": runtime.default_kwargs,
                "voices": runtime.voice_params,
                "samples": samples,
            }
        )

    async def api_default_voice(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            voice = (body.get("voice") or "").strip()
            chosen = runtime.set_default_voice(voice)
            return web.json_response({"default_voice": chosen})
        except KeyError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def api_build(request: web.Request) -> web.Response:
        try:
            reader = await request.multipart()
            fields: dict[str, str] = {}
            uploaded_filename: str | None = None

            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name == "file" and part.filename:
                    safe_name = Path(part.filename).name
                    ext = Path(safe_name).suffix.lower()
                    if ext not in AUDIO_EXTS:
                        return web.json_response(
                            {"error": f"Unsupported file type: {ext}"}, status=400
                        )
                    dest = runtime.samples_dir / safe_name
                    with dest.open("wb") as f:
                        while True:
                            chunk = await part.read_chunk()
                            if not chunk:
                                break
                            f.write(chunk)
                    uploaded_filename = safe_name
                else:
                    fields[part.name] = (await part.text()).strip()

            sample_filename = uploaded_filename or fields.get("existing_sample", "")
            if not sample_filename:
                return web.json_response({"error": "No sample file provided"}, status=400)

            voice_name = fields.get("voice_name") or Path(sample_filename).stem
            exaggeration = float(fields.get("exaggeration", "0.5"))
            norm_loudness = fields.get("norm_loudness", "false").lower() == "true"
            gen_params = {
                "temperature": float(fields.get("temperature", "0.8")),
                "repetition_penalty": float(fields.get("repetition_penalty", "1.2")),
                "speed": float(fields.get("speed", "1.0")),
            }

            result = await runtime.build_voice(
                sample_filename=sample_filename,
                out_name=voice_name,
                exaggeration=exaggeration,
                norm_loudness=norm_loudness,
                gen_params=gen_params,
            )
            return web.json_response(result)
        except Exception as exc:
            _LOGGER.exception("Voice build error")
            return web.json_response({"error": str(exc)}, status=500)

    async def api_preview(request: web.Request) -> web.Response:
        try:
            body = await request.json()
            text = (body.get("text") or "").strip()
            voice = body.get("voice")
            if not text:
                return web.json_response({"error": "Text is required"}, status=400)

            overrides = {
                k: body[k]
                for k in ALLOWED_PARAM_KEYS
                if k in body and body[k] is not None
            }
            pcm_bytes, rate, width, channels = await runtime.synthesize_pcm(
                text, requested_voice=voice, override_params=overrides
            )
            wav_bytes = pcm16_to_wav_bytes(pcm_bytes, rate, width, channels)
            return web.Response(body=wav_bytes, content_type="audio/wav")
        except Exception as exc:
            _LOGGER.exception("Preview synthesis error")
            return web.json_response({"error": str(exc)}, status=500)

    async def api_save_config(request: web.Request) -> web.Response:
        try:
            voice_name = request.match_info["name"]
            body = await request.json()
            params = runtime.save_voice_config(voice_name, body)
            return web.json_response({"name": voice_name, "params": params})
        except KeyError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def api_delete_voice(request: web.Request) -> web.Response:
        voice_name = request.match_info["name"]
        runtime.delete_voice(voice_name)
        return web.json_response({"deleted": voice_name})

    app.router.add_get("/", index)
    app.router.add_get("/api/state", get_state)
    app.router.add_post("/api/default-voice", api_default_voice)
    app.router.add_post("/api/build", api_build)
    app.router.add_post("/api/preview", api_preview)
    app.router.add_post("/api/voices/{name}/config", api_save_config)
    app.router.add_delete("/api/voices/{name}", api_delete_voice)
    return app


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    apply_dummy_watermarker()

    uri = os.environ.get("WYOMING_URI", "tcp://0.0.0.0:10201")
    web_host = os.environ.get("WEB_HOST", "0.0.0.0")
    web_port = int(os.environ.get("WEB_PORT", "10202"))
    data_dir = Path(os.environ.get("DATA_DIR", "/data"))
    samples_dir = Path(os.environ.get("SAMPLES_DIR", str(data_dir / "samples")))
    voices_dir = Path(os.environ.get("VOICES_DIR", str(data_dir / "voices")))
    os.environ.setdefault("HF_HOME", str(data_dir))
    default_kwargs = get_default_gen_kwargs()

    from chatterbox.tts_turbo import ChatterboxTurboTTS

    try:
        from chatterbox.tts_turbo import Conditionals as TurboConditionals
        default_conds_cls = TurboConditionals
    except ImportError:
        from chatterbox.models.t3.modules.cond_enc import T3Cond
        default_conds_cls = T3Cond

    device = "cuda" if torch.cuda.is_available() else "cpu"
    local_model_dir = resolve_model_dir(data_dir)
    if local_model_dir is not None:
        _LOGGER.info("Loading Chatterbox Turbo from local cache %s on %s", local_model_dir, device)
        model = ChatterboxTurboTTS.from_local(str(local_model_dir), device=device)
    else:
        _LOGGER.info(
            "No local model found in %s; downloading pretrained model into %s on %s",
            data_dir,
            os.environ["HF_HOME"],
            device,
        )
        model = ChatterboxTurboTTS.from_pretrained(device=device)

    sample_rate = getattr(model, "sr", None) or getattr(getattr(model, "s3gen", None), "sr", 24000)
    conds_cls = getattr(model.conds, "__class__", None) or default_conds_cls

    runtime = VoiceRuntime(
        model=model,
        sample_rate=sample_rate,
        conds_cls=conds_cls,
        device=device,
        samples_dir=samples_dir,
        voices_dir=voices_dir,
        default_kwargs=default_kwargs,
    )

    web_app = create_web_app(runtime)
    runner = web.AppRunner(web_app)
    await runner.setup()
    site = web.TCPSite(runner, web_host, web_port)
    await site.start()
    _LOGGER.info("Voice Studio UI listening on http://%s:%s", web_host, web_port)

    server = AsyncServer.from_uri(uri)
    _LOGGER.info(
        "Starting Wyoming server on %s with voices (default first): %s",
        uri,
        list(runtime.voices.keys()),
    )
    await server.run(lambda *a, **kw: ChatterboxEventHandler(runtime, *a, **kw))


if __name__ == "__main__":
    asyncio.run(main())

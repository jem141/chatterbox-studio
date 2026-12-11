import argparse
import logging
from pathlib import Path

import torch

_LOGGER = logging.getLogger(__name__)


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate .pt conditional files from sample audio.")
    parser.add_argument(
        "--model-path",
        default="/data/snapshots/749d1c1a46eb10492095d68fbcf55691ccf137cd",
    )
    parser.add_argument("--samples-dir", default="/data/samples")
    parser.add_argument("--voices-dir", default="/data/voices")
    parser.add_argument("--file", default=None, help="Specific sample filename in samples-dir to process.")
    parser.add_argument("--out-name", default=None, help="Custom output stem (without .pt) when using --file.")
    parser.add_argument("--exaggeration", type=float, default=0.5, help="Exaggeration factor (default: 0.5).")
    parser.add_argument(
        "--norm-loudness",
        action="store_true",
        help="Normalize reference audio loudness before extracting conditionals (default: False).",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    apply_dummy_watermarker()

    from chatterbox.tts_turbo import ChatterboxTurboTTS

    samples_dir = Path(args.samples_dir)
    voices_dir = Path(args.voices_dir)
    voices_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _LOGGER.info("Loading Chatterbox Turbo from %s on %s", args.model_path, device)
    model = ChatterboxTurboTTS.from_local(args.model_path, device=device)

    audio_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    if args.file:
        target = samples_dir / args.file
        if not target.is_file():
            raise FileNotFoundError(f"Sample file not found: {target}")
        sample_files = [target]
    else:
        sample_files = sorted(
            p for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in audio_exts
        )

    if not sample_files:
        _LOGGER.warning("No audio sample files found in %s", samples_dir)
        return

    for sample_path in sample_files:
        stem = args.out_name if (args.file and args.out_name) else sample_path.stem
        out_path = voices_dir / f"{stem}.pt"
        if out_path.exists() and not args.overwrite:
            _LOGGER.info("Skipping %s (%s already exists)", sample_path.name, out_path.name)
            continue

        _LOGGER.info(
            "Preparing conditionals from %s (exaggeration=%s, norm_loudness=%s) -> %s",
            sample_path.name,
            args.exaggeration,
            args.norm_loudness,
            out_path.name,
        )
        model.prepare_conditionals(
            str(sample_path),
            exaggeration=args.exaggeration,
            norm_loudness=args.norm_loudness,
        )
        model.conds.save(out_path)
        _LOGGER.info("Saved %s", out_path)


if __name__ == "__main__":
    main()

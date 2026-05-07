"""Generate a fused haptic PWM envelope from separated music stems.

Pipeline:
1. Separate a full-mix audio file into stems with Demucs, or read an existing
   stems directory.
2. Run the HapticGen mapping on each available stem.
3. Convert each stem haptic WAV into a continuous PWM envelope.
4. Normalize and weight stem envelopes, then save one fused CSV.
5. Save a visualization showing the original audio, stem envelopes, weights,
   and fused PWM envelope.

The output CSV keeps the project format:
- time_s
- pwm_duty
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from HapticGen import process_file as hapticgen_process_file
from utils.WavToPWMCSV_Continuous import (
    clamp_pwm,
    frame_rms,
    load_audio,
    minmax_normalize,
    moving_average,
    peak_normalize,
)


STEM_ALIASES = {
    "bass": ("bass",),
    "drums": ("drums", "drum"),
    "music": ("music", "other", "accompaniment"),
    "vocals": ("vocals", "vocal", "voice"),
}


@dataclass
class StemFusionConfig:
    control_rate: int = 10
    rms_window_ms: float = 50.0
    smooth_window: int = 5
    compression_gamma: float = 0.85
    output_min_pwm: int = 0
    output_max_pwm: int = 255
    bass_weight: float = 0.45
    drums_weight: float = 0.35
    music_weight: float = 0.15
    vocals_weight: float = 0.05


def safe_stem_name(path: Path) -> str:
    return path.stem.replace("/", "_").replace(":", "_")


def read_audio_mono(path: str) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(path, always_2d=True)
    audio = audio.mean(axis=1).astype(np.float32)
    return audio, sr


def find_demucs_executable() -> List[str] | None:
    exe = shutil.which("demucs")
    if exe:
        return [exe]

    try:
        import demucs  # noqa: F401
    except Exception:
        return None
    return [sys.executable, "-m", "demucs"]


def run_demucs(input_audio: Path, separated_root: Path, model: str) -> Path:
    command_base = find_demucs_executable()
    if command_base is None:
        raise RuntimeError(
            "Demucs is not installed, so automatic stem separation cannot run. "
            "Install Demucs, or pass --stems_dir with existing bass/drums/music/vocals files."
        )

    separated_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        *command_base,
        "-n",
        model,
        "-o",
        str(separated_root),
        str(input_audio),
    ]
    print("Running stem separation with Demucs...")
    env = os.environ.copy()
    cache_dir = separated_root.parent / "torch_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env.setdefault("TORCH_HOME", str(cache_dir))
    env.setdefault("XDG_CACHE_HOME", str(cache_dir))
    subprocess.run(cmd, check=True, env=env)

    expected = separated_root / model / input_audio.stem
    if expected.exists():
        return expected

    matches = sorted(separated_root.glob(f"*/{input_audio.stem}"))
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Could not locate Demucs output for {input_audio}")


def locate_stems(stems_dir: Path) -> Dict[str, Path]:
    if not stems_dir.exists():
        raise FileNotFoundError(f"Stems directory does not exist: {stems_dir}")

    audio_files = [
        path for path in stems_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
    ]

    def score_match(path: Path, aliases: Tuple[str, ...]) -> int:
        name = path.stem.lower().replace(" ", "_").replace("-", "_")
        tokens = [token for token in name.split("_") if token]
        best = 0
        for alias in aliases:
            alias_tokens = alias.split("_")
            if name == alias:
                best = max(best, 100)
            if tokens and tokens[-1] == alias:
                best = max(best, 90)
            if alias in tokens:
                best = max(best, 80)
            if name.endswith(f"_{alias}"):
                best = max(best, 70)
            if alias in name:
                best = max(best, 30)
            if all(token in tokens for token in alias_tokens):
                best = max(best, 60)
        return best

    found: Dict[str, Path] = {}
    for canonical, aliases in STEM_ALIASES.items():
        candidates = [
            (score_match(path, aliases), path)
            for path in sorted(audio_files)
        ]
        candidates = [(score, path) for score, path in candidates if score > 0]
        if candidates:
            candidates.sort(key=lambda item: (-item[0], len(item[1].name), str(item[1])))
            found[canonical] = candidates[0][1]

    if not found:
        raise FileNotFoundError(
            f"No recognizable stems found in {stems_dir}. Expected names like bass.wav, drums.wav, other.wav, vocals.wav."
        )

    return found


def envelope_from_haptic_wav(
    haptic_wav: Path,
    cfg: StemFusionConfig,
) -> np.ndarray:
    audio, sr = load_audio(str(haptic_wav))
    audio = peak_normalize(audio)

    frame_size = max(1, int(sr * cfg.rms_window_ms / 1000.0))
    hop_size = max(1, int(sr / cfg.control_rate))
    envelope = frame_rms(audio, frame_size=frame_size, hop_size=hop_size)
    envelope = moving_average(envelope, cfg.smooth_window)
    envelope = minmax_normalize(envelope)
    envelope = np.clip(envelope, 0.0, 1.0)

    if cfg.compression_gamma > 0:
        envelope = envelope ** cfg.compression_gamma

    return envelope.astype(np.float32)


def resample_envelope(envelope: np.ndarray, target_len: int) -> np.ndarray:
    if target_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if envelope.size == 0:
        return np.zeros(target_len, dtype=np.float32)
    if envelope.size == target_len:
        return envelope.astype(np.float32)
    if envelope.size == 1:
        return np.full(target_len, float(envelope[0]), dtype=np.float32)

    src = np.linspace(0.0, 1.0, envelope.size, dtype=np.float32)
    dst = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    return np.interp(dst, src, envelope).astype(np.float32)


def ordered_stem_names(stems: Dict[str, Path]) -> List[str]:
    preferred = ["bass", "drums", "music", "vocals"]
    ordered = [stem for stem in preferred if stem in stems]
    ordered.extend(sorted(stem for stem in stems if stem not in ordered))
    return ordered


def audio_energy_envelope(audio_path: Path, cfg: StemFusionConfig) -> np.ndarray:
    audio, sr = read_audio_mono(str(audio_path))
    audio = peak_normalize(audio)

    frame_size = max(1, int(sr * 0.100))
    hop_size = max(1, int(sr / cfg.control_rate))
    envelope = frame_rms(audio, frame_size=frame_size, hop_size=hop_size)
    envelope = moving_average(envelope, max(3, cfg.smooth_window * 3))
    envelope = minmax_normalize(envelope)
    return np.clip(envelope, 0.0, 1.0).astype(np.float32)


def normalized_weights(stems: Dict[str, Path], cfg: StemFusionConfig) -> Dict[str, float]:
    raw = {
        "bass": cfg.bass_weight,
        "drums": cfg.drums_weight,
        "music": cfg.music_weight,
        "vocals": cfg.vocals_weight,
    }
    available = {stem: max(0.0, raw.get(stem, 0.0)) for stem in stems}
    total = sum(available.values())
    if total <= 0:
        equal = 1.0 / float(len(available))
        return {stem: equal for stem in available}
    return {stem: value / total for stem, value in available.items()}


def fuse_envelopes(
    stem_envelopes: Dict[str, np.ndarray],
    weights: Dict[str, float],
) -> np.ndarray:
    if not stem_envelopes:
        raise ValueError("No stem envelopes available for fusion.")

    target_len = max(len(envelope) for envelope in stem_envelopes.values())
    fused = np.zeros(target_len, dtype=np.float32)

    for stem, envelope in stem_envelopes.items():
        aligned = resample_envelope(envelope, target_len)
        fused += float(weights.get(stem, 0.0)) * aligned

    fused = minmax_normalize(fused)
    return np.clip(fused, 0.0, 1.0).astype(np.float32)


def save_fused_csv(output_csv: Path, fused: np.ndarray, cfg: StemFusionConfig) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    duty = clamp_pwm(fused * 255.0)
    times = np.arange(len(duty), dtype=np.float32) / float(cfg.control_rate)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "pwm_duty"])
        for t, d in zip(times, duty):
            writer.writerow([f"{float(t):.6f}", int(d)])


def save_visualization(
    input_audio: Path,
    output_image: Path,
    stems: Dict[str, Path],
    stem_envelopes: Dict[str, np.ndarray],
    weights: Dict[str, float],
    fused: np.ndarray,
    cfg: StemFusionConfig,
) -> None:
    output_image.parent.mkdir(parents=True, exist_ok=True)

    audio, sr = read_audio_mono(str(input_audio))
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio = audio / peak
    audio_t = np.arange(audio.size, dtype=np.float32) / float(sr)

    fused_t = np.arange(fused.size, dtype=np.float32) / float(cfg.control_rate)
    target_len = fused.size
    stem_order = ordered_stem_names(stems)

    colors = {
        "full mix": "#111827",
        "bass": "#7c3aed",
        "drums": "#dc2626",
        "music": "#059669",
        "vocals": "#d97706",
    }

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(14, 12),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.15, 0.85, 1.35, 1.1]},
    )
    axes[0].plot(audio_t, audio, color=colors["full mix"], linewidth=0.8, alpha=0.80, label="full mix")
    axes[0].set_title("Full Mix Audio Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].grid(True, alpha=0.25)

    energy_rows = []
    energy_labels = []
    for stem in stem_order:
        stem_path = stems[stem]
        try:
            energy = audio_energy_envelope(stem_path, cfg)
        except Exception as exc:
            print(f"Warning: could not read stem audio energy for visualization: {stem_path}: {exc}")
            continue
        energy_rows.append(resample_envelope(energy, target_len))
        energy_labels.append(stem)

    if energy_rows:
        heatmap = np.vstack(energy_rows)
        duration = float(fused_t[-1]) if fused_t.size else 0.0
        axes[1].imshow(
            heatmap,
            aspect="auto",
            interpolation="nearest",
            cmap="magma",
            extent=[0.0, duration, len(energy_rows) - 0.5, -0.5],
            vmin=0.0,
            vmax=1.0,
        )
        axes[1].set_yticks(np.arange(len(energy_labels)))
        axes[1].set_yticklabels(energy_labels)
    axes[1].set_title("Stem Audio Energy")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Stem")

    row_positions = []
    row_labels = []
    for index, stem in enumerate(stem_order):
        if stem not in stem_envelopes:
            continue
        baseline = float(len(stem_order) - index - 1)
        envelope = stem_envelopes[stem]
        aligned = resample_envelope(envelope, target_len)
        label = f"{stem} ({weights.get(stem, 0.0):.2f})"
        y = baseline + aligned * 0.78
        axes[2].fill_between(fused_t, baseline, y, color=colors.get(stem), alpha=0.18, step="post")
        axes[2].step(fused_t, y, where="post", color=colors.get(stem), linewidth=1.0)
        row_positions.append(baseline + 0.39)
        row_labels.append(label)

    axes[2].set_title("Per-Stem Haptic PWM Envelopes from HapticGen")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Stem (weight)")
    axes[2].set_yticks(row_positions)
    axes[2].set_yticklabels(row_labels)
    axes[2].set_ylim(-0.08, max(1.0, len(stem_order) - 0.15))
    axes[2].grid(True, axis="x", alpha=0.25)

    fused_pwm = fused * 255.0
    trend_window = max(3, int(round(cfg.control_rate * 1.2)))
    fused_trend = moving_average(fused_pwm, trend_window)
    axes[3].step(fused_t, fused_pwm, where="post", color="#111827", linewidth=0.9, alpha=0.42, label="fused PWM")
    axes[3].plot(fused_t, fused_trend, color="#2563eb", linewidth=2.0, label="smoothed trend")
    axes[3].set_title("Final Weighted Fused Haptic PWM Envelope")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("PWM Duty")
    axes[3].set_ylim(0, 255)
    axes[3].legend(loc="upper right")
    axes[3].grid(True, alpha=0.25)

    fig.savefig(output_image, dpi=200)
    plt.close(fig)


def process_stems(
    input_audio: Path,
    stems: Dict[str, Path],
    output_dir: Path,
    output_csv: Path,
    output_image: Path,
    cfg: StemFusionConfig,
) -> None:
    haptic_dir = output_dir / "haptic_wavs"
    haptic_dir.mkdir(parents=True, exist_ok=True)

    stem_envelopes: Dict[str, np.ndarray] = {}
    for stem, stem_audio in stems.items():
        haptic_wav = haptic_dir / f"{input_audio.stem}-{stem}-hapticgen.wav"
        print(f"[{stem}] HapticGen: {stem_audio} -> {haptic_wav}")
        hapticgen_process_file(str(stem_audio), str(haptic_wav))
        stem_envelopes[stem] = envelope_from_haptic_wav(haptic_wav, cfg)

    weights = normalized_weights(stems, cfg)
    fused = fuse_envelopes(stem_envelopes, weights)

    save_fused_csv(output_csv, fused, cfg)
    save_visualization(input_audio, output_image, stems, stem_envelopes, weights, fused, cfg)

    print(f"Saved fused CSV to: {output_csv}")
    print(f"Saved visualization to: {output_image}")
    print("Weights:", ", ".join(f"{stem}={weight:.3f}" for stem, weight in sorted(weights.items())))
    print(f"Control points: {len(fused)}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Separate music stems, map each stem with HapticGen, and fuse haptic PWM envelopes."
    )
    parser.add_argument("input_audio", type=str, help="Input full-mix MP3/WAV file")
    parser.add_argument("output_csv", type=str, help="Output fused CSV path")
    parser.add_argument(
        "--output_image",
        type=str,
        default=None,
        help="Output visualization image. Defaults to output_csv with .png suffix.",
    )
    parser.add_argument(
        "--work_dir",
        type=str,
        default=None,
        help="Working directory for separated stems and intermediate haptic WAVs.",
    )
    parser.add_argument(
        "--stems_dir",
        type=str,
        default=None,
        help="Existing stems directory. If omitted, the script runs Demucs.",
    )
    parser.add_argument("--demucs_model", type=str, default="htdemucs")
    parser.add_argument("--control_rate", type=int, default=StemFusionConfig.control_rate)
    parser.add_argument("--rms_window_ms", type=float, default=StemFusionConfig.rms_window_ms)
    parser.add_argument("--smooth_window", type=int, default=StemFusionConfig.smooth_window)
    parser.add_argument("--compression_gamma", type=float, default=StemFusionConfig.compression_gamma)
    parser.add_argument("--bass_weight", type=float, default=StemFusionConfig.bass_weight)
    parser.add_argument("--drums_weight", type=float, default=StemFusionConfig.drums_weight)
    parser.add_argument("--music_weight", type=float, default=StemFusionConfig.music_weight)
    parser.add_argument("--vocals_weight", type=float, default=StemFusionConfig.vocals_weight)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    input_audio = Path(args.input_audio)
    if not input_audio.exists():
        raise FileNotFoundError(f"Input audio does not exist: {input_audio}")

    output_csv = Path(args.output_csv)
    output_image = Path(args.output_image) if args.output_image else output_csv.with_suffix(".png")
    work_dir = Path(args.work_dir) if args.work_dir else Path("audio/stem_fusion") / safe_stem_name(input_audio)
    work_dir.mkdir(parents=True, exist_ok=True)

    cfg = StemFusionConfig(
        control_rate=args.control_rate,
        rms_window_ms=args.rms_window_ms,
        smooth_window=args.smooth_window,
        compression_gamma=args.compression_gamma,
        bass_weight=args.bass_weight,
        drums_weight=args.drums_weight,
        music_weight=args.music_weight,
        vocals_weight=args.vocals_weight,
    )

    if args.stems_dir:
        stems_dir = Path(args.stems_dir)
    else:
        stems_dir = run_demucs(input_audio, work_dir / "separated", args.demucs_model)

    stems = locate_stems(stems_dir)
    print("Found stems:", ", ".join(f"{stem}={path.name}" for stem, path in sorted(stems.items())))
    process_stems(input_audio, stems, work_dir, output_csv, output_image, cfg)


if __name__ == "__main__":
    main()

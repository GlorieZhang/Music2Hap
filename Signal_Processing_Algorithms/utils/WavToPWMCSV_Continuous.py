"""Convert continuous-style haptic WAV files into PWM CSV control signals.

This script is designed for continuous music / long-form sound inputs where the
motor should receive a smooth, low-frequency control envelope rather than a
point-wise waveform.

Output CSV format:
- time_s: timestamp in seconds
- pwm_duty: integer duty cycle in [0, 255]
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

try:
    import torchaudio
except Exception:  # pragma: no cover - optional dependency fallback
    torchaudio = None


def load_audio(path: str, target_sr: int | None = None) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(path, always_2d=True)
    audio = audio.mean(axis=1)  # convert to mono

    if target_sr is not None and sr != target_sr:
        if torchaudio is None:
            raise RuntimeError(
                "torchaudio is required for resampling, but it is not available."
            )
        import torch

        wav = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0)
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        wav = resampler(wav).squeeze(0)
        audio = wav.numpy()
        sr = target_sr

    return audio.astype(np.float32), sr


def peak_normalize(audio: np.ndarray) -> np.ndarray:
    max_abs = float(np.max(np.abs(audio))) if audio.size else 0.0
    if max_abs > 0:
        audio = audio / max_abs
    return audio


def frame_rms(audio: np.ndarray, frame_size: int, hop_size: int) -> np.ndarray:
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)

    if len(audio) < frame_size:
        padded = np.pad(audio, (0, frame_size - len(audio)))
        return np.array([math.sqrt(float(np.mean(padded**2)))], dtype=np.float32)

    values = []
    for start in range(0, len(audio) - frame_size + 1, hop_size):
        frame = audio[start : start + frame_size]
        values.append(math.sqrt(float(np.mean(frame**2))))

    if not values:
        values = [math.sqrt(float(np.mean(audio**2)))]

    return np.asarray(values, dtype=np.float32)


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or x.size == 0:
        return x.astype(np.float32)
    window = min(window, x.size)
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(x, kernel, mode="same").astype(np.float32)


def minmax_normalize(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if abs(x_max - x_min) < 1e-12:
        return np.zeros_like(x)
    return (x - x_min) / (x_max - x_min)


def clamp_pwm(values: np.ndarray) -> np.ndarray:
    values = np.rint(values).astype(np.int32)
    return np.clip(values, 0, 255).astype(np.uint8)


def save_visualization(
    input_audio: np.ndarray,
    sr: int,
    duty: np.ndarray,
    control_rate: int,
    output_image: str,
) -> None:
    audio_time = np.arange(len(input_audio), dtype=np.float32) / float(sr)
    duty_time = np.arange(len(duty), dtype=np.float32) / float(control_rate)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), constrained_layout=True)

    axes[0].plot(audio_time, input_audio, color="#1f77b4", linewidth=0.8)
    axes[0].set_title("Original Audio Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.25)

    axes[1].step(duty_time, duty, where="post", color="#2ca02c", linewidth=1.5)
    axes[1].set_title("CSV PWM Waveform")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("PWM Duty (0-255)")
    axes[1].set_ylim(0, 255)
    axes[1].grid(True, alpha=0.25)

    output_path = Path(output_image)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Saved visualization to: {output_image}")


def generate_pwm_csv(
    input_wav: str,
    output_csv: str,
    control_rate: int = 10,
    rms_window_ms: float = 50.0,
    smooth_window: int = 5,
    gain: float = 1.0,
    bias: float = 0.0,
    invert: bool = False,
    output_image: str | None = None,
) -> None:
    audio, sr = load_audio(input_wav)
    audio = peak_normalize(audio)

    frame_size = max(1, int(sr * rms_window_ms / 1000.0))
    hop_size = max(1, int(sr / control_rate))

    envelope = frame_rms(audio, frame_size=frame_size, hop_size=hop_size)
    envelope = moving_average(envelope, smooth_window)
    envelope = minmax_normalize(envelope)

    if invert:
        envelope = 1.0 - envelope

    duty_float = np.clip(envelope * gain + bias, 0.0, 1.0)
    duty = clamp_pwm(duty_float * 255.0)

    time_step = 1.0 / float(control_rate)
    times = np.arange(len(duty), dtype=np.float32) * time_step

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "pwm_duty"])
        for t, d in zip(times, duty):
            writer.writerow([f"{t:.6f}", int(d)])

    if output_image:
        save_visualization(audio, sr, duty, control_rate, output_image)

    print(f"Saved {len(duty)} control points to: {output_csv}")
    print(f"Input sample rate: {sr} Hz")
    print(f"Control rate: {control_rate} Hz")
    print(f"RMS window: {rms_window_ms} ms")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert continuous music WAV into PWM CSV for an eccentric motor."
    )
    parser.add_argument("input_wav", type=str, help="Input WAV file path")
    parser.add_argument("output_csv", type=str, help="Output CSV file path")
    parser.add_argument(
        "--control_rate",
        type=int,
        default=10,
        help="Control update rate in Hz (default: 10)",
    )
    parser.add_argument(
        "--rms_window_ms",
        type=float,
        default=50.0,
        help="RMS analysis window size in milliseconds (default: 50)",
    )
    parser.add_argument(
        "--smooth_window",
        type=int,
        default=5,
        help="Moving average smoothing window in control frames (default: 5)",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=1.0,
        help="Linear gain applied after normalization (default: 1.0)",
    )
    parser.add_argument(
        "--bias",
        type=float,
        default=0.0,
        help="Linear bias applied after normalization (default: 0.0)",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert the normalized envelope before mapping to PWM",
    )
    parser.add_argument(
        "--output_image",
        type=str,
        default=None,
        help="Optional path to save the 2-panel visualization image",
    )
    return parser


if __name__ == "__main__":
    args = build_argparser().parse_args()
    if args.output_image is None:
        args.output_image = str(Path(args.output_csv).with_suffix(".png"))
    generate_pwm_csv(
        input_wav=args.input_wav,
        output_csv=args.output_csv,
        control_rate=args.control_rate,
        rms_window_ms=args.rms_window_ms,
        smooth_window=args.smooth_window,
        gain=args.gain,
        bias=args.bias,
        invert=args.invert,
        output_image=args.output_image,
    )

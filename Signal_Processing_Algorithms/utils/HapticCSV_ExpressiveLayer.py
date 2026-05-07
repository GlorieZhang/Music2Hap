"""Expressive haptic modulation for CSV-based tactile envelopes.

This script takes a haptic envelope CSV with columns:
- time_s
- pwm_duty

It produces a new CSV with an expressive modulation layer designed to:
1) Add slow breathing-like low-frequency oscillation to flatter segments.
2) Create pre-peak attenuation before strong tactile bursts, so the following
   peak feels more pronounced.
3) Preserve the large-scale timing of the original haptic envelope.
4) Export a comparison figure showing:
   - original audio waveform
   - direct mapped haptic waveform
   - redesigned haptic waveform

The script is intentionally adaptive and works from local statistics so it can be
used across different audio clips and tactile envelopes.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


@dataclass
class ExpressiveConfig:
    cycle_sec: float = 3.0
    flat_window_sec: float = 1.20
    flat_change_threshold: float = 0.020
    breathing_freq_hz: float = 0.030
    breathing_depth: float = 0.09
    breathing_mix: float = 0.24
    prepeak_window_sec: float = 0.80
    prepeak_z_threshold: float = 1.05
    prepeak_attenuation: float = 0.82
    prepeak_ramp_sec: float = 0.28
    global_peak_cap: float = 0.995
    progressive_start_scale: float = 0.94
    progressive_end_scale: float = 1.00
    smooth_after_sec: float = 0.015
    max_step_per_sample: float = 0.045


def load_pwm_csv(path: str) -> Tuple[np.ndarray, np.ndarray]:
    def _norm(s: str) -> str:
        return s.strip().lstrip("\ufeff").lower().replace(" ", "_")

    times: List[float] = []
    duty: List[float] = []
    last_error: Exception | None = None

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with Path(path).open("r", newline="", encoding=encoding) as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames:
                    raise ValueError("Input CSV is missing a header row.")

                header_map = {_norm(name): name for name in reader.fieldnames}
                time_key = header_map.get("time_s") or header_map.get("time") or header_map.get("timestamp")
                duty_key = header_map.get("pwm_duty") or header_map.get("pwm") or header_map.get("duty")
                if time_key is None or duty_key is None:
                    raise ValueError(
                        f"Input CSV must contain time and duty columns. Found: {reader.fieldnames}"
                    )

                for row in reader:
                    time_value = row.get(time_key, "")
                    duty_value = row.get(duty_key, "")
                    if time_value is None or duty_value is None:
                        continue
                    time_value = str(time_value).strip()
                    duty_value = str(duty_value).strip()
                    if not time_value or not duty_value:
                        continue
                    times.append(float(time_value))
                    duty.append(float(duty_value))
            break
        except UnicodeDecodeError as exc:
            last_error = exc
            times.clear()
            duty.clear()
            continue
        except ValueError:
            raise

    if last_error is not None and not times and not duty:
        raise UnicodeDecodeError(
            last_error.encoding,
            last_error.object,
            last_error.start,
            last_error.end,
            f"Unable to decode CSV file {path}. Please convert it to UTF-8 or UTF-8-SIG.",
        ) from last_error

    if not times:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    return np.asarray(times, dtype=np.float32), np.asarray(duty, dtype=np.float32)


def save_pwm_csv(path: str, times: np.ndarray, duty_u8: np.ndarray) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "pwm_duty"])
        for t, d in zip(times, duty_u8):
            writer.writerow([f"{float(t):.6f}", int(d)])


def read_audio(path: str) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(path, always_2d=True)
    audio = audio.mean(axis=1).astype(np.float32)
    return audio, sr


def infer_control_rate(times: np.ndarray) -> float:
    if times.size < 2:
        return 10.0
    diffs = np.diff(times)
    diffs = diffs[diffs > 1e-9]
    if diffs.size == 0:
        return 10.0
    return float(1.0 / np.median(diffs))


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if x.size == 0 or window <= 1:
        return x.astype(np.float32)
    window = min(window, x.size)
    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(x.astype(np.float32), (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def normalize01(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x.astype(np.float32)
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    if abs(xmax - xmin) < 1e-12:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - xmin) / (xmax - xmin)).astype(np.float32)


def clamp_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def robust_zscore(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x.astype(np.float32)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad if mad > 1e-12 else float(np.std(x))
    if scale < 1e-12:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - med) / scale).astype(np.float32)


def detect_flat_segments(duty01: np.ndarray, control_rate: float, flat_window_sec: float, threshold: float) -> List[Tuple[int, int]]:
    if duty01.size == 0:
        return []
    window = max(2, int(round(flat_window_sec * control_rate)))
    if window >= duty01.size:
        return [(0, duty01.size)]

    diffs = np.abs(np.diff(duty01, prepend=duty01[:1]))
    mask = np.zeros(duty01.size, dtype=bool)
    for i in range(0, duty01.size - window + 1):
        if float(np.max(diffs[i : i + window])) <= threshold:
            mask[i : i + window] = True

    segments: List[Tuple[int, int]] = []
    start = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            segments.append((start, i))
            start = None
    if start is not None:
        segments.append((start, duty01.size))

    min_len = max(2, int(round(flat_window_sec * control_rate * 0.70)))
    return [(s, e) for s, e in segments if (e - s) >= min_len]


def apply_breathing(segment: np.ndarray, control_rate: float, freq_hz: float, depth: float, mix: float) -> np.ndarray:
    if segment.size == 0:
        return segment.astype(np.float32)
    t = np.arange(segment.size, dtype=np.float32) / float(control_rate)
    breath = 0.5 + 0.5 * np.sin(2.0 * np.pi * freq_hz * t)
    breath = moving_average(breath, max(2, int(round(control_rate * 0.18))))
    base = normalize01(segment)
    amplitude = 1.0 + depth * (2.0 * breath - 1.0)
    mod = np.clip(base * amplitude, 0.0, 1.0)
    out = (1.0 - mix) * base + mix * mod
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_prepeak_attenuation(duty01: np.ndarray, control_rate: float, cfg: ExpressiveConfig) -> np.ndarray:
    if duty01.size == 0:
        return duty01.astype(np.float32)

    z = robust_zscore(duty01)
    peak_mask = z >= cfg.prepeak_z_threshold
    if not np.any(peak_mask):
        return duty01.astype(np.float32)

    window = max(2, int(round(cfg.prepeak_window_sec * control_rate)))
    ramp = max(1, int(round(cfg.prepeak_ramp_sec * control_rate)))
    out = duty01.astype(np.float32).copy()

    peak_indices = np.flatnonzero(peak_mask)
    splits = np.where(np.diff(peak_indices) > 1)[0] + 1
    groups = np.split(peak_indices, splits)

    for group in groups:
        if group.size == 0:
            continue
        start = int(group[0])
        end = int(group[-1]) + 1
        pre_start = max(0, start - window)
        pre_end = start
        if pre_end <= pre_start:
            continue

        pre_len = pre_end - pre_start
        hold_len = max(0, pre_len - ramp)
        if hold_len > 0:
            out[pre_start : pre_start + hold_len] *= cfg.prepeak_attenuation

        if ramp > 0:
            fade_start = pre_start + hold_len
            fade_end = pre_end
            fade = np.linspace(1.0, cfg.prepeak_attenuation, fade_end - fade_start, dtype=np.float32)
            out[fade_start:fade_end] *= fade

        peak_end = min(out.size, end + ramp)
        if peak_end > end:
            attack = np.linspace(0.96, 1.0, peak_end - end, dtype=np.float32)
            out[end:peak_end] *= attack

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def cycle_smooth(x: np.ndarray, control_rate: float, cycle_sec: float) -> np.ndarray:
    if x.size == 0 or cycle_sec <= 0:
        return x.astype(np.float32)
    window = max(2, int(round(cycle_sec * control_rate)))
    if window <= 2:
        return x.astype(np.float32)
    hop = max(1, window // 3)
    out = np.zeros_like(x, dtype=np.float32)
    weight = np.zeros_like(x, dtype=np.float32)
    for start in range(0, x.size, hop):
        end = min(x.size, start + window)
        segment = x[start:end].astype(np.float32)
        if segment.size == 0:
            continue
        idx = np.arange(start, end, dtype=np.int32)
        pos = np.linspace(0.0, 1.0, segment.size, dtype=np.float32)
        blend = 0.35 + 0.65 * np.sin(np.pi * pos)
        out[idx] += segment * blend
        weight[idx] += blend
    valid = weight > 1e-12
    out[valid] /= weight[valid]
    out[~valid] = x[~valid]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def derivative_limit(x: np.ndarray, max_step: float) -> np.ndarray:
    if x.size == 0 or max_step <= 0:
        return x.astype(np.float32)
    out = x.astype(np.float32).copy()
    for i in range(1, out.size):
        delta = out[i] - out[i - 1]
        if delta > max_step:
            out[i] = out[i - 1] + max_step
        elif delta < -max_step:
            out[i] = out[i - 1] - max_step
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def redesign_haptic_csv(times: np.ndarray, duty: np.ndarray, cfg: ExpressiveConfig) -> Tuple[np.ndarray, np.ndarray]:
    if duty.size == 0:
        empty = duty.astype(np.uint8)
        return empty, empty

    control_rate = infer_control_rate(times)
    duty = np.clip(duty, 0.0, 255.0).astype(np.float32)
    duty01 = normalize01(duty)

    macro_window = max(3, int(round(control_rate * cfg.cycle_sec * 0.20)))
    macro = moving_average(duty01, macro_window)

    redesigned = macro.copy()
    flat_segments = detect_flat_segments(
        macro,
        control_rate=control_rate,
        flat_window_sec=cfg.flat_window_sec,
        threshold=cfg.flat_change_threshold,
    )

    for s, e in flat_segments:
        redesigned[s:e] = apply_breathing(
            redesigned[s:e],
            control_rate=control_rate,
            freq_hz=cfg.breathing_freq_hz,
            depth=cfg.breathing_depth,
            mix=cfg.breathing_mix,
        )

    redesigned = apply_prepeak_attenuation(redesigned, control_rate, cfg)

    smooth_after = max(1, int(round(control_rate * cfg.smooth_after_sec)))
    redesigned = moving_average(redesigned, smooth_after)
    redesigned = cycle_smooth(redesigned, control_rate, cfg.cycle_sec)
    redesigned = derivative_limit(redesigned, cfg.max_step_per_sample)

    times_norm = normalize01(times)
    progressive_scale = cfg.progressive_start_scale + (cfg.progressive_end_scale - cfg.progressive_start_scale) * times_norm
    redesigned = np.clip(redesigned * progressive_scale, 0.0, 1.0)
    redesigned = derivative_limit(redesigned, cfg.max_step_per_sample * 0.6)
    redesigned = np.minimum(redesigned, cfg.global_peak_cap)

    redesigned_u8 = clamp_u8(redesigned * 255.0)
    direct_u8 = clamp_u8(duty01 * 255.0)
    return direct_u8, redesigned_u8


def save_comparison_figure(
    output_image: str,
    original_audio: np.ndarray,
    audio_sr: int,
    times: np.ndarray,
    direct_duty: np.ndarray,
    redesigned_duty: np.ndarray,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), constrained_layout=True)

    audio_time = np.arange(len(original_audio), dtype=np.float32) / float(audio_sr)
    axes[0].plot(audio_time, original_audio, color="#1f77b4", linewidth=0.8)
    axes[0].set_title("Original Audio Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.25)

    axes[1].step(times, direct_duty, where="post", color="#ff7f0e", linewidth=1.3)
    axes[1].set_title("Direct Haptic Waveform")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("PWM Duty (0-255)")
    axes[1].set_ylim(0, 255)
    axes[1].grid(True, alpha=0.25)

    axes[2].step(times, redesigned_duty, where="post", color="#2ca02c", linewidth=1.3)
    axes[2].set_title("Expressive Redesigned Haptic Waveform")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("PWM Duty (0-255)")
    axes[2].set_ylim(0, 255)
    axes[2].grid(True, alpha=0.25)

    output_path = Path(output_image)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    print(f"Saved comparison figure to: {output_image}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apply expressive modulation to a haptic CSV and generate a comparison visualization.")
    parser.add_argument("input_csv", type=str, help="Input CSV path (time_s, pwm_duty)")
    parser.add_argument("output_csv", type=str, help="Output redesigned CSV path")
    parser.add_argument("--audio", type=str, default=None, help="Optional original audio path for visualization")
    parser.add_argument("--output_image", type=str, default=None, help="Optional output path for comparison figure")
    parser.add_argument("--audio_encoding", type=str, default="auto", help="CSV encoding hint is automatic; kept for compatibility")
    parser.add_argument("--cycle_sec", type=float, default=5.0, help="Cycle length in seconds for smoothing and envelope shaping")
    parser.add_argument("--flat_window_sec", type=float, default=1.20, help="Window used to detect flat segments in seconds")
    parser.add_argument("--flat_change_threshold", type=float, default=0.020, help="Threshold for flat-segment detection in normalized units")
    parser.add_argument("--breathing_freq_hz", type=float, default=0.025, help="Slow breathing-like modulation frequency")
    parser.add_argument("--breathing_depth", type=float, default=0.11, help="Depth of breathing modulation")
    parser.add_argument("--breathing_mix", type=float, default=0.32, help="Blend between the base segment and breathing modulation")
    parser.add_argument("--prepeak_window_sec", type=float, default=1.20, help="Lookback window before strong peaks")
    parser.add_argument("--prepeak_z_threshold", type=float, default=1.05, help="Robust z-score threshold for strong peaks")
    parser.add_argument("--prepeak_attenuation", type=float, default=0.72, help="How much to attenuate before peaks")
    parser.add_argument("--prepeak_ramp_sec", type=float, default=0.45, help="Ramp time for peak attack/recovery")
    parser.add_argument("--global_peak_cap", type=float, default=0.97, help="Global upper cap for redesigned normalized duty")
    parser.add_argument("--progressive_start_scale", type=float, default=0.82, help="Start-of-track scale factor")
    parser.add_argument("--progressive_end_scale", type=float, default=0.98, help="End-of-track scale factor")
    parser.add_argument("--smooth_after_sec", type=float, default=0.12, help="Final smoothing window in seconds")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    times, duty = load_pwm_csv(args.input_csv)
    cfg = ExpressiveConfig(
        cycle_sec=args.cycle_sec,
        flat_window_sec=args.flat_window_sec,
        flat_change_threshold=args.flat_change_threshold,
        breathing_freq_hz=args.breathing_freq_hz,
        breathing_depth=args.breathing_depth,
        breathing_mix=args.breathing_mix,
        prepeak_window_sec=args.prepeak_window_sec,
        prepeak_z_threshold=args.prepeak_z_threshold,
        prepeak_attenuation=args.prepeak_attenuation,
        prepeak_ramp_sec=args.prepeak_ramp_sec,
        global_peak_cap=args.global_peak_cap,
        progressive_start_scale=args.progressive_start_scale,
        progressive_end_scale=args.progressive_end_scale,
        smooth_after_sec=args.smooth_after_sec,
    )

    direct_duty, redesigned_duty = redesign_haptic_csv(times, duty, cfg)
    save_pwm_csv(args.output_csv, times, redesigned_duty)

    if args.output_image is not None:
        if args.audio is None:
            raise ValueError("--audio is required when --output_image is provided.")
        audio, audio_sr = read_audio(args.audio)
        save_comparison_figure(
            output_image=args.output_image,
            original_audio=audio,
            audio_sr=audio_sr,
            times=times,
            direct_duty=direct_duty,
            redesigned_duty=redesigned_duty,
        )

    print(f"Saved redesigned CSV to: {args.output_csv}")
    print(f"Input points: {len(duty)}")
    print(f"Detected control rate: {infer_control_rate(times):.2f} Hz")
    print(f"Cycle sec: {cfg.cycle_sec:.2f}")
    print(f"Flat threshold: {cfg.flat_change_threshold:.4f}")
    print(f"Breathing freq: {cfg.breathing_freq_hz:.3f} Hz")
    print(f"Pre-peak attenuation: {cfg.prepeak_attenuation:.2f}")


if __name__ == "__main__":
    main()

"""Redesign an existing haptic PWM CSV to increase perceptual presence and richness.

This script can either:
1) redesign an existing haptic CSV (time_s, pwm_duty), or
2) additionally pair it with the original audio waveform to generate a 3-panel
   comparison visualization:
   - original audio waveform
   - direct haptic waveform from the input CSV
   - redesigned haptic waveform after second-pass optimization

Core ideas:
1. Preserve the original macro-structure so musical timing remains recognizable.
2. Enhance flat / low-variation regions with slow sinusoidal modulation.
3. Insert intentional gaps (leave-space) to increase onset/offset contrast.
4. Optionally boost duty range so active sections feel more present.

Input CSV format:
- time_s: timestamp in seconds
- pwm_duty: integer duty cycle in [0, 255]

Output CSV format:
- time_s: timestamp in seconds
- pwm_duty: integer duty cycle in [0, 255]
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


@dataclass
class RedesignConfig:
    macro_smooth_sec: float = 0.90
    flat_window_sec: float = 0.85
    flat_change_threshold: float = 8.0
    modulation_freq_hz: float = 0.08
    modulation_gain: float = 0.10
    modulation_mix: float = 0.28
    silence_gap_sec: float = 0.18
    silence_gap_interval_sec: float = 5.8
    silence_gap_strength: float = 0.20
    active_boost: float = 1.04
    active_bias: float = 0.0
    progressive_start_scale: float = 0.56
    progressive_end_scale: float = 0.92
    global_peak_cap: int = 230
    preserve_min_pwm: int = 0
    preserve_max_pwm: int = 255
    output_min_pwm: int = 0
    output_max_pwm: int = 255
    window_sec: float = 10.0
    window_peak_exponent: float = 2.1
    window_low_floor: float = 0.0
    window_peak_keep_ratio: float = 1.0


def load_pwm_csv(path: str) -> Tuple[np.ndarray, np.ndarray]:
    times = []
    duty = []
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "time_s" not in reader.fieldnames or "pwm_duty" not in reader.fieldnames:
            raise ValueError("Input CSV must contain 'time_s' and 'pwm_duty' columns.")
        for row in reader:
            times.append(float(row["time_s"]))
            duty.append(float(row["pwm_duty"]))
    if not times:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    return np.asarray(times, dtype=np.float32), np.asarray(duty, dtype=np.float32)


def save_pwm_csv(path: str, times: np.ndarray, duty: np.ndarray) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "pwm_duty"])
        for t, d in zip(times, duty):
            writer.writerow([f"{float(t):.6f}", int(d)])


def infer_control_rate(times: np.ndarray) -> float:
    if len(times) < 2:
        return 10.0
    diffs = np.diff(times)
    diffs = diffs[diffs > 1e-9]
    if diffs.size == 0:
        return 10.0
    return float(1.0 / np.median(diffs))


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or x.size == 0:
        return x.astype(np.float32)
    window = min(window, x.size)
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(x, kernel, mode="same").astype(np.float32)


def clamp_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def normalize01(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x.astype(np.float32)
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if abs(x_max - x_min) < 1e-12:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - x_min) / (x_max - x_min)).astype(np.float32)


def read_audio(input_audio_path: str) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(input_audio_path, always_2d=True)
    audio = audio.mean(axis=1).astype(np.float32)
    return audio, sr


def resample_to_match(x: np.ndarray, src_times: np.ndarray, dst_times: np.ndarray) -> np.ndarray:
    if x.size == 0 or src_times.size == 0 or dst_times.size == 0:
        return np.zeros_like(dst_times, dtype=np.float32)
    if x.size == 1:
        return np.full_like(dst_times, float(x[0]), dtype=np.float32)
    return np.interp(dst_times, src_times, x).astype(np.float32)


def find_flat_segments(duty: np.ndarray, control_rate: float, flat_window_sec: float, threshold: float):
    """Find flat segments using a sliding max absolute difference test."""
    if duty.size == 0:
        return []

    window = max(2, int(round(flat_window_sec * control_rate)))
    if window >= duty.size:
        return [(0, duty.size)]

    diffs = np.abs(np.diff(duty, prepend=duty[:1]))
    flat_mask = np.zeros(duty.size, dtype=bool)
    for i in range(0, duty.size - window + 1):
        if float(np.max(diffs[i : i + window])) <= threshold:
            flat_mask[i : i + window] = True

    segments = []
    start = None
    for i, flag in enumerate(flat_mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            segments.append((start, i))
            start = None
    if start is not None:
        segments.append((start, duty.size))

    min_len = max(2, int(round(flat_window_sec * control_rate * 0.75)))
    return [(s, e) for s, e in segments if (e - s) >= min_len]


def add_slow_modulation(segment: np.ndarray, control_rate: float, freq_hz: float, gain: float, mix: float) -> np.ndarray:
    if segment.size == 0:
        return segment.astype(np.float32)
    t = np.arange(segment.size, dtype=np.float32) / float(control_rate)
    wave = 0.5 + 0.5 * np.sin(2.0 * np.pi * freq_hz * t)
    wave = moving_average(wave, max(2, int(round(control_rate * 0.45))))
    wave = moving_average(wave, max(2, int(round(control_rate * 0.25))))
    base = normalize01(segment)
    enhanced = np.clip(base + gain * (wave - 0.5), 0.0, 1.0)
    modulated = (1.0 - mix) * base + mix * enhanced
    return np.clip(modulated, 0.0, 1.0).astype(np.float32)


def apply_leave_space(
    duty01: np.ndarray,
    control_rate: float,
    silence_gap_sec: float,
    silence_gap_interval_sec: float,
    silence_gap_strength: float,
) -> np.ndarray:
    if duty01.size == 0 or silence_gap_sec <= 0:
        return duty01

    # Gentle, sparse gates to avoid overly frequent cuts.
    gap_len = max(1, int(round(silence_gap_sec * control_rate)))
    interval = max(gap_len + 1, int(round(silence_gap_interval_sec * control_rate)))
    out = duty01.copy()

    for start in range(interval, out.size, interval):
        end = min(out.size, start + gap_len)
        if end <= start:
            continue
        n = end - start
        fade_in_len = max(1, int(round(n * 0.35)))
        fade_out_len = max(1, int(round(n * 0.35)))
        body_len = max(0, n - fade_in_len - fade_out_len)

        fade_in = np.linspace(1.0, 1.0 - silence_gap_strength * 0.6, fade_in_len, dtype=np.float32)
        body = np.full(body_len, 1.0 - silence_gap_strength, dtype=np.float32)
        fade_out = np.linspace(1.0 - silence_gap_strength * 0.6, 1.0, fade_out_len, dtype=np.float32)
        gap_shape = np.concatenate([fade_in, body, fade_out])
        if gap_shape.size != n:
            gap_shape = np.interp(
                np.linspace(0.0, 1.0, n, dtype=np.float32),
                np.linspace(0.0, 1.0, gap_shape.size, dtype=np.float32),
                gap_shape,
            ).astype(np.float32)
        out[start:end] *= gap_shape

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_window_peak_preserve(
    duty01: np.ndarray,
    control_rate: float,
    window_sec: float,
    peak_exponent: float,
    low_floor: float,
    peak_keep_ratio: float,
) -> np.ndarray:
    if duty01.size == 0 or window_sec <= 0:
        return duty01.astype(np.float32)

    window = max(2, int(round(window_sec * control_rate)))
    out = duty01.astype(np.float32).copy()
    for start in range(0, out.size, window):
        end = min(out.size, start + window)
        segment = out[start:end]
        if segment.size == 0:
            continue

        seg_min = float(np.min(segment))
        seg_max = float(np.max(segment))
        if abs(seg_max - seg_min) < 1e-12:
            out[start:end] = np.clip(segment * peak_keep_ratio, 0.0, 1.0)
            continue

        seg01 = np.clip((segment - seg_min) / (seg_max - seg_min), 0.0, 1.0)
        compressed = np.power(seg01, max(1.0, float(peak_exponent))).astype(np.float32)
        compressed = low_floor + (1.0 - low_floor) * compressed
        remapped = seg_min + (seg_max - seg_min) * compressed
        remapped = np.minimum(remapped, seg_max * peak_keep_ratio)
        out[start:end] = np.clip(remapped, 0.0, 1.0)

    return out.astype(np.float32)


def redesign_pwm_csv(times: np.ndarray, duty: np.ndarray, cfg: RedesignConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if duty.size == 0:
        empty = duty.astype(np.uint8)
        return empty, empty, empty

    control_rate = infer_control_rate(times)
    duty = np.clip(duty, cfg.preserve_min_pwm, cfg.preserve_max_pwm).astype(np.float32)
    direct_duty = clamp_u8(duty)

    duty01 = normalize01(duty)
    duty01 = np.clip(duty01 * cfg.active_boost + cfg.active_bias, 0.0, 1.0)

    # Step 1: build a macro envelope to preserve the large-scale shape
    macro_window = max(3, int(round(control_rate * cfg.macro_smooth_sec)))
    macro_envelope = moving_average(duty01, macro_window)

    # Step 2: detect genuinely flat sections on the macro envelope only
    flat_segments = find_flat_segments(
        macro_envelope,
        control_rate=control_rate,
        flat_window_sec=cfg.flat_window_sec,
        threshold=cfg.flat_change_threshold / 255.0,
    )

    enhanced = macro_envelope.copy()
    for s, e in flat_segments:
        enhanced[s:e] = add_slow_modulation(
            enhanced[s:e],
            control_rate=control_rate,
            freq_hz=cfg.modulation_freq_hz,
            gain=cfg.modulation_gain,
            mix=cfg.modulation_mix,
        )

    # Step 3: use sparse, gentle gaps only at larger-scale boundaries
    enhanced = apply_leave_space(
        enhanced,
        control_rate=control_rate,
        silence_gap_sec=cfg.silence_gap_sec,
        silence_gap_interval_sec=cfg.silence_gap_interval_sec,
        silence_gap_strength=cfg.silence_gap_strength,
    )

    # Step 4: built-in window-based peak-preserve compression
    window_sec = max(1e-6, cfg.window_sec)
    enhanced = apply_window_peak_preserve(
        enhanced,
        control_rate=control_rate,
        window_sec=window_sec,
        peak_exponent=cfg.window_peak_exponent,
        low_floor=cfg.window_low_floor,
        peak_keep_ratio=cfg.window_peak_keep_ratio,
    )

    # Step 5: gentle smoothing after redesign for natural transitions
    smooth_window = max(1, int(round(control_rate * 0.30)))
    enhanced = moving_average(enhanced, smooth_window)

    # Step 6: progressive amplitude remapping to preserve low-before-high structure
    times_norm = normalize01(times)
    progressive_scale = cfg.progressive_start_scale + (cfg.progressive_end_scale - cfg.progressive_start_scale) * times_norm
    enhanced = np.clip(enhanced * progressive_scale, 0.0, 1.0)
    enhanced = np.minimum(enhanced, cfg.global_peak_cap / 255.0)

    pwm_redesign = cfg.output_min_pwm + enhanced * float(cfg.output_max_pwm - cfg.output_min_pwm)
    return direct_duty, clamp_u8(duty01 * 255.0), clamp_u8(pwm_redesign)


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

    axes[1].step(times, direct_duty, where="post", color="#ff7f0e", linewidth=1.4)
    axes[1].set_title("Direct Haptic Waveform (Original CSV)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("PWM Duty (0-255)")
    axes[1].set_ylim(0, 255)
    axes[1].grid(True, alpha=0.25)

    axes[2].step(times, redesigned_duty, where="post", color="#2ca02c", linewidth=1.4)
    axes[2].set_title("Redesigned Haptic Waveform")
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
    parser = argparse.ArgumentParser(
        description="Redesign an existing haptic PWM CSV and generate comparison visualization."
    )
    parser.add_argument("input_csv", type=str, help="Input CSV path (time_s, pwm_duty)")
    parser.add_argument("output_csv", type=str, help="Output redesigned CSV path")
    parser.add_argument("--audio", type=str, default=None, help="Optional original audio path for visualization")
    parser.add_argument("--output_image", type=str, default=None, help="Optional path for 3-panel comparison figure")
    parser.add_argument("--macro_smooth_sec", type=float, default=0.90, help="Macro-envelope smoothing window in seconds (default: 0.90)")
    parser.add_argument("--flat_window_sec", type=float, default=0.85, help="Window used to detect flat segments (default: 0.85)")
    parser.add_argument("--flat_change_threshold", type=float, default=8.0, help="Max duty change (0-255 scale) considered flat (default: 8.0)")
    parser.add_argument("--modulation_freq_hz", type=float, default=0.08, help="Slow modulation frequency in Hz (default: 0.08)")
    parser.add_argument("--modulation_gain", type=float, default=0.10, help="Amplitude of slow modulation in normalized units (default: 0.10)")
    parser.add_argument("--modulation_mix", type=float, default=0.28, help="Blend between base curve and modulated curve (default: 0.28)")
    parser.add_argument("--silence_gap_sec", type=float, default=0.18, help="Duration of intentional gaps in seconds (default: 0.18)")
    parser.add_argument("--silence_gap_interval_sec", type=float, default=5.8, help="Interval between gaps in seconds (default: 5.8)")
    parser.add_argument("--silence_gap_strength", type=float, default=0.20, help="How much to attenuate during gaps (default: 0.20)")
    parser.add_argument("--active_boost", type=float, default=1.04, help="Global active-region boost before redesign (default: 1.04)")
    parser.add_argument("--progressive_start_scale", type=float, default=0.56, help="Start-of-track scale factor (default: 0.56)")
    parser.add_argument("--progressive_end_scale", type=float, default=0.92, help="End-of-track scale factor (default: 0.92)")
    parser.add_argument("--global_peak_cap", type=int, default=230, help="Global upper bound for redesigned PWM (default: 230)")
    parser.add_argument("--output_min_pwm", type=int, default=0, help="Output minimum PWM (default: 0)")
    parser.add_argument("--output_max_pwm", type=int, default=255, help="Output maximum PWM (default: 255)")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    times, duty = load_pwm_csv(args.input_csv)
    cfg = RedesignConfig(
        macro_smooth_sec=args.macro_smooth_sec,
        flat_window_sec=args.flat_window_sec,
        flat_change_threshold=args.flat_change_threshold,
        modulation_freq_hz=args.modulation_freq_hz,
        modulation_gain=args.modulation_gain,
        modulation_mix=args.modulation_mix,
        silence_gap_sec=args.silence_gap_sec,
        silence_gap_interval_sec=args.silence_gap_interval_sec,
        silence_gap_strength=args.silence_gap_strength,
        active_boost=args.active_boost,
        progressive_start_scale=args.progressive_start_scale,
        progressive_end_scale=args.progressive_end_scale,
        global_peak_cap=args.global_peak_cap,
        output_min_pwm=args.output_min_pwm,
        output_max_pwm=args.output_max_pwm,
    )

    _, normalized_duty, redesigned_duty = redesign_pwm_csv(times, duty, cfg)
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
            direct_duty=normalized_duty,
            redesigned_duty=redesigned_duty,
        )

    print(f"Saved redesigned CSV to: {args.output_csv}")
    print(f"Input points: {len(duty)}")
    print(f"Detected control rate: {infer_control_rate(times):.2f} Hz")
    print(f"Flat windows: {cfg.flat_window_sec:.2f}s, threshold: {cfg.flat_change_threshold:.2f}")
    print(f"Slow modulation: {cfg.modulation_freq_hz:.2f} Hz, gain: {cfg.modulation_gain:.2f}")
    print(f"Leave-space gap: {cfg.silence_gap_sec:.2f}s every {cfg.silence_gap_interval_sec:.2f}s")
    print(f"Window peak-preserve: {cfg.window_sec:.2f}s, exponent: {cfg.window_peak_exponent:.2f}")


if __name__ == "__main__":
    main()

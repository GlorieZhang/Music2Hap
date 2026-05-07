"""General-purpose haptic CSV redesign script.

This script reads an original haptic CSV (time_s, pwm_duty), redesigns the
waveform using adaptive local rules, saves a new CSV, and optionally generates a
3-panel comparison image:

1) original audio waveform
2) original haptic waveform from CSV
3) redesigned haptic waveform

Design goals:
- Preserve the macro timing structure of the original waveform
- Add gentle slow modulation only in flat regions
- Keep strong peaks prominent while reducing over-detailed low-level noise
- Add soft "leave-space" behavior only when useful
- Remain adaptive so it works across different audio clips

Input CSV columns:
- time_s
- pwm_duty

Output CSV columns:
- time_s
- pwm_duty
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
class RedesignConfig:
    macro_smooth_sec: float = 0.75
    flat_window_sec: float = 0.70
    flat_change_threshold: float = 0.028
    modulation_freq_hz: float = 0.07
    modulation_gain: float = 0.16
    modulation_mix: float = 0.40
    gap_sec: float = 0.14
    gap_interval_sec: float = 5.5
    gap_strength: float = 0.24
    gap_trigger_ratio: float = 0.50
    window_sec: float = 10.0
    window_peak_exponent: float = 2.2
    peak_keep_ratio: float = 1.0
    low_floor: float = 0.0
    global_peak_cap: float = 0.96
    progressive_start_scale: float = 0.68
    progressive_end_scale: float = 1.00
    peak_z_threshold: float = 0.95
    peak_density_threshold: float = 0.50
    peak_boost: float = 1.08
    smooth_after_sec: float = 0.08
    edge_keep_sec: float = 5.0
    transition_band_sec: float = 3.0


def load_pwm_csv(path: str) -> Tuple[np.ndarray, np.ndarray]:
    times: List[float] = []
    duty: List[float] = []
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


def save_pwm_csv(path: str, times: np.ndarray, duty_u8: np.ndarray) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "pwm_duty"])
        for t, d in zip(times, duty_u8):
            writer.writerow([f"{float(t):.6f}", int(d)])


def read_audio(input_audio_path: str) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(input_audio_path, always_2d=True)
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
    for idx, flag in enumerate(mask):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            segments.append((start, idx))
            start = None
    if start is not None:
        segments.append((start, duty01.size))

    min_len = max(2, int(round(flat_window_sec * control_rate * 0.70)))
    return [(s, e) for s, e in segments if (e - s) >= min_len]


def add_slow_modulation(segment: np.ndarray, control_rate: float, freq_hz: float, gain: float, mix: float) -> np.ndarray:
    if segment.size == 0:
        return segment.astype(np.float32)
    t = np.arange(segment.size, dtype=np.float32) / float(control_rate)
    wave = 0.5 + 0.5 * np.sin(2.0 * np.pi * freq_hz * t)
    wave = moving_average(wave, max(2, int(round(control_rate * 0.4))))
    base = normalize01(segment)
    enhanced = np.clip(base + gain * (wave - 0.5), 0.0, 1.0)
    blended = (1.0 - mix) * base + mix * enhanced
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


def apply_soft_gaps(
    duty01: np.ndarray,
    control_rate: float,
    gap_sec: float,
    gap_interval_sec: float,
    gap_strength: float,
    gap_trigger_ratio: float,
) -> np.ndarray:
    if duty01.size == 0 or gap_sec <= 0:
        return duty01.astype(np.float32)

    gap_len = max(1, int(round(gap_sec * control_rate)))
    interval = max(gap_len + 1, int(round(gap_interval_sec * control_rate)))
    out = duty01.astype(np.float32).copy()
    block_starts = list(range(0, out.size, interval))
    if len(block_starts) < 2:
        return out

    for prev_start, start in zip(block_starts[:-1], block_starts[1:]):
        prev_end = min(out.size, prev_start + interval)
        curr_end = min(out.size, start + interval)
        prev_block = out[prev_start:prev_end]
        curr_block = out[start:curr_end]
        if prev_block.size == 0 or curr_block.size == 0:
            continue

        prev_level = float(np.mean(prev_block))
        curr_level = float(np.mean(curr_block))
        denom = max(prev_level, curr_level, 1e-12)
        drop_ratio = abs(curr_level - prev_level) / denom
        if drop_ratio < gap_trigger_ratio:
            continue

        end = min(out.size, start + gap_len)
        if end <= start:
            continue
        n = end - start
        fade = max(1, int(round(n * 0.30)))
        body = max(0, n - 2 * fade)

        fade_in = np.linspace(1.0, 1.0 - gap_strength * 0.45, fade, dtype=np.float32)
        mid = np.full(body, 1.0 - gap_strength * 0.75, dtype=np.float32)
        fade_out = np.linspace(1.0 - gap_strength * 0.45, 1.0, fade, dtype=np.float32)
        shape = np.concatenate([fade_in, mid, fade_out])
        if shape.size != n:
            shape = np.interp(
                np.linspace(0.0, 1.0, n, dtype=np.float32),
                np.linspace(0.0, 1.0, shape.size, dtype=np.float32),
                shape,
            ).astype(np.float32)
        out[start:end] *= shape

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_window_compression(
    duty01: np.ndarray,
    control_rate: float,
    window_sec: float,
    exponent: float,
    peak_keep_ratio: float,
    low_floor: float,
) -> np.ndarray:
    if duty01.size == 0 or window_sec <= 0:
        return duty01.astype(np.float32)

    window = max(2, int(round(window_sec * control_rate)))
    hop = max(1, window // 2)
    out = np.zeros_like(duty01, dtype=np.float32)
    weight = np.zeros_like(duty01, dtype=np.float32)

    for start in range(0, duty01.size, hop):
        end = min(duty01.size, start + window)
        segment = duty01[start:end].astype(np.float32)
        if segment.size == 0:
            continue

        seg_min = float(np.min(segment))
        seg_max = float(np.max(segment))
        if abs(seg_max - seg_min) < 1e-12:
            processed = np.clip(segment * peak_keep_ratio, 0.0, 1.0)
        else:
            seg01 = np.clip((segment - seg_min) / (seg_max - seg_min), 0.0, 1.0)
            compressed = np.power(seg01, max(1.0, float(exponent))).astype(np.float32)
            compressed = low_floor + (1.0 - low_floor) * compressed
            remapped = seg_min + (seg_max - seg_min) * compressed
            processed = np.minimum(remapped, seg_max * peak_keep_ratio)
            processed = np.clip(processed, 0.0, 1.0)

        idx = np.arange(start, end, dtype=np.int32)
        pos = np.linspace(0.0, 1.0, processed.size, dtype=np.float32)
        fade_in = np.clip(pos / 0.25, 0.0, 1.0)
        fade_out = np.clip((1.0 - pos) / 0.25, 0.0, 1.0)
        blend = np.minimum(fade_in, fade_out)
        blend = np.maximum(blend, 0.15)

        out[idx] += processed * blend
        weight[idx] += blend

    valid = weight > 1e-12
    out[valid] /= weight[valid]
    out[~valid] = duty01[~valid]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def smoothstep01(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def apply_peak_shaping(duty01: np.ndarray, cfg: RedesignConfig) -> np.ndarray:
    if duty01.size == 0:
        return duty01.astype(np.float32)

    z = robust_zscore(duty01)
    peak_mask = (z >= cfg.peak_z_threshold).astype(np.float32)
    if peak_mask.size == 0:
        return duty01.astype(np.float32)

    smooth_mask = moving_average(peak_mask, max(2, int(round(cfg.window_sec * 0.35))))
    density = np.clip(smooth_mask, 0.0, 1.0)

    shaped = duty01.copy()
    emphasis = 1.0 + (cfg.peak_boost - 1.0) * np.clip(density / max(cfg.peak_density_threshold, 1e-6), 0.0, 1.0)
    shaped = np.where(density >= cfg.peak_density_threshold, np.minimum(duty01 * emphasis, 1.0), shaped)
    shaped = np.minimum(shaped, cfg.global_peak_cap)
    return np.clip(shaped, 0.0, 1.0).astype(np.float32)


def redesign_haptic_waveform(times: np.ndarray, duty: np.ndarray, cfg: RedesignConfig) -> Tuple[np.ndarray, np.ndarray]:
    if duty.size == 0:
        empty = duty.astype(np.uint8)
        return empty, empty

    control_rate = infer_control_rate(times)
    duty = np.clip(duty, 0.0, 255.0).astype(np.float32)
    duty01 = normalize01(duty)
    direct_duty = clamp_u8(duty)

    if times.size == 0:
        return direct_duty, direct_duty

    total_duration = float(times[-1] - times[0]) if times.size > 1 else 0.0
    edge_keep_sec = min(cfg.edge_keep_sec, max(0.0, total_duration * 0.5))
    transition_band_sec = min(cfg.transition_band_sec, max(0.0, total_duration * 0.5 - edge_keep_sec))

    left_keep_end = times[0] + edge_keep_sec
    left_transition_end = min(times[-1], left_keep_end + transition_band_sec)
    right_keep_start = times[-1] - edge_keep_sec
    right_transition_start = max(times[0], right_keep_start - transition_band_sec)

    if right_transition_start <= left_transition_end:
        left_transition_end = min(left_transition_end, right_transition_start)

    macro_window = max(3, int(round(control_rate * cfg.macro_smooth_sec)))
    macro = moving_average(duty01, macro_window)

    redesigned = duty01.copy()
    middle_mask = (times >= left_transition_end) & (times <= right_transition_start)

    if np.any(middle_mask):
        middle_times = times[middle_mask]
        middle_macro = macro[middle_mask]

        flat_segments = detect_flat_segments(
            middle_macro,
            control_rate=control_rate,
            flat_window_sec=cfg.flat_window_sec,
            threshold=cfg.flat_change_threshold,
        )

        middle_redesigned = middle_macro.copy()
        for s, e in flat_segments:
            middle_redesigned[s:e] = add_slow_modulation(
                middle_redesigned[s:e],
                control_rate=control_rate,
                freq_hz=cfg.modulation_freq_hz,
                gain=cfg.modulation_gain,
                mix=cfg.modulation_mix,
            )

        middle_redesigned = apply_soft_gaps(
            middle_redesigned,
            control_rate=control_rate,
            gap_sec=cfg.gap_sec,
            gap_interval_sec=cfg.gap_interval_sec,
            gap_strength=cfg.gap_strength,
            gap_trigger_ratio=cfg.gap_trigger_ratio,
        )

        middle_redesigned = apply_window_compression(
            middle_redesigned,
            control_rate=control_rate,
            window_sec=cfg.window_sec,
            exponent=cfg.window_peak_exponent,
            peak_keep_ratio=cfg.peak_keep_ratio,
            low_floor=cfg.low_floor,
        )

        middle_redesigned = apply_peak_shaping(middle_redesigned, cfg)
        smooth_after = max(1, int(round(control_rate * cfg.smooth_after_sec)))
        middle_redesigned = moving_average(middle_redesigned, smooth_after)

        middle_times_norm = normalize01(middle_times)
        progressive_scale = cfg.progressive_start_scale + (cfg.progressive_end_scale - cfg.progressive_start_scale) * middle_times_norm
        middle_redesigned = np.clip(middle_redesigned * progressive_scale, 0.0, 1.0)
        middle_redesigned = np.minimum(middle_redesigned, cfg.global_peak_cap)

        redesigned[middle_mask] = middle_redesigned

    left_transition_mask = (times > left_keep_end) & (times < left_transition_end)
    if np.any(left_transition_mask):
        alpha = smoothstep01((times[left_transition_mask] - left_keep_end) / max(transition_band_sec, 1e-6))
        redesigned[left_transition_mask] = (1.0 - alpha) * duty01[left_transition_mask] + alpha * redesigned[left_transition_mask]

    right_transition_mask = (times > right_transition_start) & (times < right_keep_start)
    if np.any(right_transition_mask):
        alpha = smoothstep01((right_keep_start - times[right_transition_mask]) / max(transition_band_sec, 1e-6))
        redesigned[right_transition_mask] = (1.0 - alpha) * duty01[right_transition_mask] + alpha * redesigned[right_transition_mask]

    flat_segments = detect_flat_segments(
        middle_macro,
        control_rate=control_rate,
        flat_window_sec=cfg.flat_window_sec,
        threshold=cfg.flat_change_threshold,
    )

    middle_redesigned = middle_macro.copy()
    for s, e in flat_segments:
        middle_redesigned[s:e] = add_slow_modulation(
            middle_redesigned[s:e],
            control_rate=control_rate,
            freq_hz=cfg.modulation_freq_hz,
            gain=cfg.modulation_gain,
            mix=cfg.modulation_mix,
        )

    middle_redesigned = apply_soft_gaps(
        middle_redesigned,
        control_rate=control_rate,
        gap_sec=cfg.gap_sec,
        gap_interval_sec=cfg.gap_interval_sec,
        gap_strength=cfg.gap_strength,
        gap_trigger_ratio=cfg.gap_trigger_ratio,
    )

    middle_redesigned = apply_window_compression(
        middle_redesigned,
        control_rate=control_rate,
        window_sec=cfg.window_sec,
        exponent=cfg.window_peak_exponent,
        peak_keep_ratio=cfg.peak_keep_ratio,
        low_floor=cfg.low_floor,
    )

    middle_redesigned = apply_peak_shaping(middle_redesigned, cfg)
    smooth_after = max(1, int(round(control_rate * cfg.smooth_after_sec)))
    middle_redesigned = moving_average(middle_redesigned, smooth_after)

    middle_times_norm = normalize01(middle_times)
    progressive_scale = cfg.progressive_start_scale + (cfg.progressive_end_scale - cfg.progressive_start_scale) * middle_times_norm
    middle_redesigned = np.clip(middle_redesigned * progressive_scale, 0.0, 1.0)
    middle_redesigned = np.minimum(middle_redesigned, cfg.global_peak_cap)

    redesigned[middle_mask] = middle_redesigned
    redesigned_u8 = clamp_u8(redesigned * 255.0)
    return direct_duty, redesigned_u8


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
    axes[1].set_title("Original Haptic Waveform")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("PWM Duty (0-255)")
    axes[1].set_ylim(0, 255)
    axes[1].grid(True, alpha=0.25)

    axes[2].step(times, redesigned_duty, where="post", color="#2ca02c", linewidth=1.3)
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
        description="Redesign a haptic PWM CSV and generate a comparison visualization."
    )
    parser.add_argument("input_csv", type=str, help="Input CSV path (time_s, pwm_duty)")
    parser.add_argument("output_csv", type=str, help="Output redesigned CSV path")
    parser.add_argument("--audio", type=str, default=None, help="Optional original audio path for visualization")
    parser.add_argument("--output_image", type=str, default=None, help="Optional path for 3-panel comparison figure")
    parser.add_argument("--macro_smooth_sec", type=float, default=0.75, help="Macro-envelope smoothing window in seconds")
    parser.add_argument("--flat_window_sec", type=float, default=0.70, help="Flat-segment detection window in seconds")
    parser.add_argument("--flat_change_threshold", type=float, default=0.028, help="Normalized change threshold for flat detection")
    parser.add_argument("--modulation_freq_hz", type=float, default=0.07, help="Slow modulation frequency in Hz")
    parser.add_argument("--modulation_gain", type=float, default=0.16, help="Slow modulation gain in normalized units")
    parser.add_argument("--modulation_mix", type=float, default=0.40, help="Blend between base and modulated curve")
    parser.add_argument("--gap_sec", type=float, default=0.14, help="Duration of soft gaps in seconds")
    parser.add_argument("--gap_interval_sec", type=float, default=5.5, help="Interval between soft gaps in seconds")
    parser.add_argument("--gap_strength", type=float, default=0.24, help="Strength of soft gaps")
    parser.add_argument("--gap_trigger_ratio", type=float, default=0.50, help="Only insert gaps when adjacent block change ratio exceeds this value")
    parser.add_argument("--window_sec", type=float, default=10.0, help="Window length in seconds for local compression")
    parser.add_argument("--window_peak_exponent", type=float, default=2.2, help="Exponent for local compression")
    parser.add_argument("--peak_keep_ratio", type=float, default=1.0, help="Upper bound ratio for local peak preservation")
    parser.add_argument("--low_floor", type=float, default=0.0, help="Minimum normalized floor after local compression")
    parser.add_argument("--global_peak_cap", type=float, default=0.96, help="Global upper bound in normalized units")
    parser.add_argument("--progressive_start_scale", type=float, default=0.68, help="Start-of-track scale factor")
    parser.add_argument("--progressive_end_scale", type=float, default=1.00, help="End-of-track scale factor")
    parser.add_argument("--peak_z_threshold", type=float, default=0.95, help="Robust z-score threshold for peak emphasis")
    parser.add_argument("--peak_density_threshold", type=float, default=0.50, help="Peak density threshold for emphasis")
    parser.add_argument("--peak_boost", type=float, default=1.08, help="Small boost for strong peak regions")
    parser.add_argument("--smooth_after_sec", type=float, default=0.08, help="Final smoothing window in seconds")
    parser.add_argument("--edge_keep_sec", type=float, default=5.0, help="Keep the first and last N seconds unchanged")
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
        gap_sec=args.gap_sec,
        gap_interval_sec=args.gap_interval_sec,
        gap_strength=args.gap_strength,
        gap_trigger_ratio=args.gap_trigger_ratio,
        window_sec=args.window_sec,
        window_peak_exponent=args.window_peak_exponent,
        peak_keep_ratio=args.peak_keep_ratio,
        low_floor=args.low_floor,
        global_peak_cap=args.global_peak_cap,
        progressive_start_scale=args.progressive_start_scale,
        progressive_end_scale=args.progressive_end_scale,
        peak_z_threshold=args.peak_z_threshold,
        peak_density_threshold=args.peak_density_threshold,
        peak_boost=args.peak_boost,
        smooth_after_sec=args.smooth_after_sec,
        edge_keep_sec=args.edge_keep_sec,
    )

    direct_duty, redesigned_duty = redesign_haptic_waveform(times, duty, cfg)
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
    print(f"Window sec: {cfg.window_sec:.2f}")
    print(f"Flat threshold: {cfg.flat_change_threshold:.4f}")
    print(f"Gap trigger ratio: {cfg.gap_trigger_ratio:.2f}")
    print(f"Edge keep sec: {cfg.edge_keep_sec:.2f}")
    print(f"Peak threshold (robust z): {cfg.peak_z_threshold:.2f}")


if __name__ == "__main__":
    main()

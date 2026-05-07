"""Apply expressive modulation to a single-channel haptic PWM envelope.

The script reads an existing haptic CSV with two columns:
- time_s
- pwm_duty

It writes a redesigned CSV with the same two columns and optionally creates a
three-panel visualization:
1. original audio waveform
2. direct haptic PWM envelope
3. expressive haptic PWM envelope

The modulation is intended for low-bandwidth bed vibration motors controlled by
PWM duty cycle. It preserves the original macro energy contour while adding:
- slow breathing modulation in flat, active sections
- gentle pre-peak attenuation before high-intensity tactile moments
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


@dataclass
class ExpressiveEnvelopeConfig:
    trend_window_sec: float = 1.50
    gesture_smooth_sec: float = 0.80
    anchor_min_distance_sec: float = 2.00
    anchor_prominence: float = 0.06
    detail_mix: float = 0.15
    modulation_strength: float = 0.75
    gesture_peak_boost: float = 1.02
    gesture_valley_scale: float = 0.55
    gesture_min_active_pwm: int = 35
    blank_rise_relative_threshold: float = 0.50
    blank_rise_absolute_pwm: int = 90
    blank_target_pwm: int = 35
    blank_multiplier_target: float = 0.18
    blank_search_sec: float = 4.00
    blank_min_duration_sec: float = 1.50
    flat_window_sec: float = 1.20
    flat_range_threshold: float = 0.10
    active_floor: float = 0.05
    breathing_freq_hz: float = 0.07
    breathing_depth: float = 0.28
    breathing_mix: float = 0.75
    peak_window_sec: float = 1.20
    peak_z_threshold: float = 0.75
    peak_min_level: float = 0.45
    pre_blank_sec: float = 0.90
    pre_blank_attenuation: float = 0.68
    min_peak_distance_sec: float = 1.00
    rise_blank_detect_sec: float = 1.20
    rise_blank_sec: float = 1.10
    rise_blank_target_pwm: int = 35
    rise_blank_hold_ratio: float = 0.25
    rise_blank_relative_threshold: float = 0.50
    rise_blank_absolute_threshold: float = 0.25
    rise_blank_min_before: float = 0.22
    rise_blank_min_after: float = 0.62
    rise_blank_min_distance_sec: float = 4.00
    max_delta_from_original: float = 0.28
    smooth_after_sec: float = 0.00
    max_step_per_sample: float = 0.000
    output_min_pwm: int = 0
    output_max_pwm: int = 255


def _normalize_header(name: str) -> str:
    return name.strip().lstrip("\ufeff").lower().replace(" ", "_")


def load_pwm_csv(path: str) -> Tuple[np.ndarray, np.ndarray]:
    times: List[float] = []
    duty: List[float] = []

    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("Input CSV is missing a header row.")

        header_map = {_normalize_header(name): name for name in reader.fieldnames}
        time_key = header_map.get("time_s") or header_map.get("time") or header_map.get("timestamp")
        duty_key = header_map.get("pwm_duty") or header_map.get("pwm") or header_map.get("duty")

        if time_key is None or duty_key is None:
            raise ValueError(
                f"Input CSV must contain time_s and pwm_duty columns. Found: {reader.fieldnames}"
            )

        for row in reader:
            time_value = str(row.get(time_key, "")).strip()
            duty_value = str(row.get(duty_key, "")).strip()
            if not time_value or not duty_value:
                continue
            times.append(float(time_value))
            duty.append(float(duty_value))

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


def duty_to_unit(duty: np.ndarray) -> np.ndarray:
    if duty.size == 0:
        return duty.astype(np.float32)
    if float(np.nanmax(duty)) <= 1.0 and float(np.nanmin(duty)) >= 0.0:
        return np.clip(duty, 0.0, 1.0).astype(np.float32)
    return np.clip(duty / 255.0, 0.0, 1.0).astype(np.float32)


def clamp_pwm(x: np.ndarray, min_pwm: int, max_pwm: int) -> np.ndarray:
    y = np.clip(x, 0.0, 1.0) * float(max_pwm - min_pwm) + float(min_pwm)
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if x.size == 0 or window <= 1:
        return x.astype(np.float32)
    window = min(window, x.size)
    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(x.astype(np.float32), (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def smoothstep01(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return (x * x * (3.0 - 2.0 * x)).astype(np.float32)


def interpolate_anchors(num_samples: int, anchors: List[Tuple[int, float]]) -> np.ndarray:
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if not anchors:
        return np.zeros(num_samples, dtype=np.float32)

    anchors = sorted((max(0, min(num_samples - 1, int(i))), float(v)) for i, v in anchors)
    deduped: List[Tuple[int, float]] = []
    for idx, value in anchors:
        if deduped and idx == deduped[-1][0]:
            deduped[-1] = (idx, value)
        else:
            deduped.append((idx, value))
    anchors = deduped

    out = np.zeros(num_samples, dtype=np.float32)
    first_idx, first_value = anchors[0]
    out[: first_idx + 1] = first_value

    for (start_idx, start_value), (end_idx, end_value) in zip(anchors[:-1], anchors[1:]):
        if end_idx <= start_idx:
            continue
        n = end_idx - start_idx + 1
        u = smoothstep01(np.linspace(0.0, 1.0, n, dtype=np.float32))
        out[start_idx : end_idx + 1] = start_value + (end_value - start_value) * u

    last_idx, last_value = anchors[-1]
    out[last_idx:] = last_value
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def find_major_extrema(
    trend: np.ndarray,
    control_rate: float,
    cfg: ExpressiveEnvelopeConfig,
) -> List[Tuple[int, str, float]]:
    if trend.size < 3:
        return []

    min_distance = max(1, int(round(cfg.anchor_min_distance_sec * control_rate)))
    window = max(2, min_distance)
    candidates: List[Tuple[int, str, float]] = []

    peak_indices = np.where((trend[1:-1] >= trend[:-2]) & (trend[1:-1] >= trend[2:]))[0] + 1
    valley_indices = np.where((trend[1:-1] <= trend[:-2]) & (trend[1:-1] <= trend[2:]))[0] + 1

    for idx in peak_indices:
        left = trend[max(0, idx - window) : idx + 1]
        right = trend[idx : min(trend.size, idx + window + 1)]
        local_floor = max(float(np.min(left)), float(np.min(right)))
        score = float(trend[idx]) - local_floor
        if score >= cfg.anchor_prominence:
            candidates.append((int(idx), "peak", score))

    for idx in valley_indices:
        left = trend[max(0, idx - window) : idx + 1]
        right = trend[idx : min(trend.size, idx + window + 1)]
        local_ceiling = min(float(np.max(left)), float(np.max(right)))
        score = local_ceiling - float(trend[idx])
        if score >= cfg.anchor_prominence:
            candidates.append((int(idx), "valley", score))

    selected: List[Tuple[int, str, float]] = []
    for idx, kind, score in sorted(candidates, key=lambda item: item[2], reverse=True):
        if all(abs(idx - kept_idx) >= min_distance for kept_idx, _kept_kind, _kept_score in selected):
            selected.append((idx, kind, score))

    selected = sorted(selected, key=lambda item: item[0])
    collapsed: List[Tuple[int, str, float]] = []
    for item in selected:
        idx, kind, score = item
        if not collapsed or collapsed[-1][1] != kind:
            collapsed.append(item)
            continue

        prev_idx, prev_kind, prev_score = collapsed[-1]
        if kind == "peak" and trend[idx] > trend[prev_idx]:
            collapsed[-1] = item
        elif kind == "valley" and trend[idx] < trend[prev_idx]:
            collapsed[-1] = item
        elif score > prev_score:
            collapsed[-1] = item

    return collapsed


def insert_blank_valley_anchors(
    anchors: List[Tuple[int, str, float]],
    trend: np.ndarray,
    control_rate: float,
    cfg: ExpressiveEnvelopeConfig,
) -> List[Tuple[int, str, float]]:
    if not anchors:
        return anchors

    out = anchors[:]
    min_duration = max(1, int(round(cfg.blank_min_duration_sec * control_rate)))
    search_len = max(min_duration, int(round(cfg.blank_search_sec * control_rate)))
    target = float(np.clip(cfg.blank_target_pwm / 255.0, 0.0, 1.0))
    absolute_threshold = float(cfg.blank_rise_absolute_pwm / 255.0)

    extra: List[Tuple[int, str, float]] = []
    for idx, kind, _score in anchors:
        if kind != "peak":
            continue
        search_start = max(0, idx - search_len)
        search_end = max(search_start + 1, idx - min_duration)
        if search_end <= search_start:
            continue

        local = trend[search_start:search_end]
        if local.size == 0:
            continue
        valley_idx = search_start + int(np.argmin(local))
        valley_value = float(trend[valley_idx])
        peak_value = float(trend[idx])
        absolute_gain = peak_value - valley_value
        relative_gain = absolute_gain / max(valley_value, 1e-6)

        if peak_value < cfg.rise_blank_min_after:
            continue
        if absolute_gain < absolute_threshold:
            continue
        if relative_gain < cfg.blank_rise_relative_threshold:
            continue
        extra.append((valley_idx, "blank", peak_value - target))

    if extra:
        out.extend(extra)
    return sorted(out, key=lambda item: item[0])


def build_adaptive_gesture_layer(
    duty01: np.ndarray,
    control_rate: float,
    cfg: ExpressiveEnvelopeConfig,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    if duty01.size == 0:
        return (
            duty01.astype(np.float32),
            duty01.astype(np.float32),
            {"anchor_count": 0, "blank_anchor_count": 0, "blank_anchor_indices": []},
        )

    smooth_window = max(1, int(round(cfg.gesture_smooth_sec * control_rate)))
    trend = moving_average(duty01, smooth_window)

    active_indices = np.flatnonzero(duty01 > 1e-6)
    if active_indices.size == 0:
        return (
            duty01.astype(np.float32),
            trend.astype(np.float32),
            {"anchor_count": 0, "blank_anchor_count": 0, "blank_anchor_indices": []},
        )

    active_start = int(active_indices[0])
    active_end = int(active_indices[-1])
    extrema = find_major_extrema(trend, control_rate, cfg)
    extrema = [
        item for item in extrema
        if active_start < item[0] < active_end
    ]
    extrema = insert_blank_valley_anchors(extrema, trend, control_rate, cfg)

    min_active = float(np.clip(cfg.gesture_min_active_pwm / 255.0, 0.0, 1.0))
    blank_target = float(np.clip(cfg.blank_target_pwm / 255.0, 0.0, 1.0))
    anchors: List[Tuple[int, float]] = [(0, 0.0), (active_start, float(duty01[active_start]))]
    blank_anchor_count = 0
    blank_anchor_indices: List[int] = []

    for idx, kind, _score in extrema:
        if kind == "peak":
            value = min(1.0, max(float(trend[idx]), float(duty01[idx])) * cfg.gesture_peak_boost)
        elif kind == "blank":
            value = blank_target
            blank_anchor_count += 1
            blank_anchor_indices.append(idx)
        else:
            if trend[idx] < cfg.active_floor:
                value = float(trend[idx])
            else:
                value = max(min_active, float(trend[idx]) * cfg.gesture_valley_scale)
        anchors.append((idx, value))

    anchors.append((active_end, float(duty01[active_end])))
    anchors.append((duty01.size - 1, 0.0))

    gesture = interpolate_anchors(duty01.size, anchors)
    macro = trend.astype(np.float32)
    gesture[:active_start] = 0.0
    gesture[active_end + 1:] = 0.0
    macro[:active_start] = 0.0
    macro[active_end + 1:] = 0.0

    return np.clip(gesture, 0.0, 1.0).astype(np.float32), np.clip(macro, 0.0, 1.0).astype(np.float32), {
        "anchor_count": len(anchors),
        "blank_anchor_count": blank_anchor_count,
        "blank_anchor_indices": blank_anchor_indices,
    }


def robust_zscore(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x.astype(np.float32)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad if mad > 1e-12 else float(np.std(x))
    if scale < 1e-12:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - med) / scale).astype(np.float32)


def detect_flat_active_mask(
    duty01: np.ndarray,
    control_rate: float,
    window_sec: float,
    range_threshold: float,
    active_floor: float,
) -> np.ndarray:
    if duty01.size == 0:
        return np.zeros(0, dtype=bool)

    trend_window = max(1, int(round(0.50 * control_rate)))
    trend = moving_average(duty01, trend_window)
    window = max(2, int(round(window_sec * control_rate)))
    if window >= duty01.size:
        is_flat = (float(np.max(trend) - np.min(trend)) <= range_threshold)
        return np.full(duty01.size, is_flat and float(np.mean(trend)) >= active_floor, dtype=bool)

    mask = np.zeros(duty01.size, dtype=bool)
    half = window // 2
    for center in range(duty01.size):
        start = max(0, center - half)
        end = min(duty01.size, start + window)
        start = max(0, end - window)
        segment = trend[start:end]
        if float(np.max(segment) - np.min(segment)) <= range_threshold:
            if float(np.mean(segment)) >= active_floor:
                mask[center] = True
    return mask


def apply_breathing_modulation(
    duty01: np.ndarray,
    trend: np.ndarray,
    times: np.ndarray,
    active_floor: float,
    active_ceiling: float,
    freq_hz: float,
    depth: float,
    mix: float,
) -> np.ndarray:
    if duty01.size == 0:
        return duty01.astype(np.float32)

    active_span = max(1e-6, active_ceiling - active_floor)
    active_weight = np.clip((trend - active_floor) / active_span, 0.0, 1.0)
    active_weight = active_weight * active_weight * (3.0 - 2.0 * active_weight)

    active_indices = np.flatnonzero(active_weight > 0.0)
    phase_origin = float(times[active_indices[0]]) if active_indices.size else float(times[0])
    sine = np.sin(2.0 * np.pi * freq_hz * (times - phase_origin))
    breathing_layer = trend * active_weight * depth * sine
    modulated = np.clip(duty01 + breathing_layer, 0.0, 1.0)

    out = (1.0 - mix) * duty01 + mix * modulated
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def local_maxima(x: np.ndarray) -> np.ndarray:
    if x.size < 3:
        return np.arange(x.size, dtype=np.int32)
    return np.where((x[1:-1] >= x[:-2]) & (x[1:-1] >= x[2:]))[0].astype(np.int32) + 1


def select_pre_blank_peaks(duty01: np.ndarray, control_rate: float, cfg: ExpressiveEnvelopeConfig) -> np.ndarray:
    if duty01.size == 0:
        return np.zeros(0, dtype=np.int32)

    smooth_window = max(1, int(round(cfg.peak_window_sec * control_rate)))
    smoothed = moving_average(duty01, smooth_window)
    z = robust_zscore(smoothed)
    candidates = local_maxima(smoothed)
    candidates = candidates[
        (z[candidates] >= cfg.peak_z_threshold) & (smoothed[candidates] >= cfg.peak_min_level)
    ]

    if candidates.size == 0:
        return candidates.astype(np.int32)

    min_distance = max(1, int(round(cfg.min_peak_distance_sec * control_rate)))
    ordered = sorted(candidates.tolist(), key=lambda idx: float(smoothed[idx]), reverse=True)
    selected: List[int] = []

    for idx in ordered:
        if all(abs(idx - chosen) >= min_distance for chosen in selected):
            selected.append(idx)

    return np.asarray(sorted(selected), dtype=np.int32)


def apply_pre_peak_blanks(
    duty01: np.ndarray,
    control_rate: float,
    cfg: ExpressiveEnvelopeConfig,
) -> np.ndarray:
    if duty01.size == 0:
        return duty01.astype(np.float32)

    peaks = select_pre_blank_peaks(duty01, control_rate, cfg)
    if peaks.size == 0:
        return duty01.astype(np.float32)

    out = duty01.astype(np.float32).copy()
    pre_len = max(1, int(round(cfg.pre_blank_sec * control_rate)))

    for peak in peaks:
        start = max(0, int(peak) - pre_len)
        end = int(peak)
        if end <= start:
            continue

        n = end - start
        valley = float(np.clip(cfg.pre_blank_attenuation, 0.0, 1.0))
        fade_down = np.linspace(1.0, valley, max(1, n // 2), dtype=np.float32)
        fade_up = np.linspace(valley, 1.0, n - fade_down.size, dtype=np.float32)
        shape = np.concatenate([fade_down, fade_up])
        if shape.size != n:
            shape = np.interp(
                np.linspace(0.0, 1.0, n, dtype=np.float32),
                np.linspace(0.0, 1.0, shape.size, dtype=np.float32),
                shape,
            ).astype(np.float32)

        out[start:end] *= shape

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def select_sharp_rise_events(
    duty01: np.ndarray,
    control_rate: float,
    cfg: ExpressiveEnvelopeConfig,
) -> np.ndarray:
    if duty01.size == 0:
        return np.zeros(0, dtype=np.int32)

    smooth_window = max(1, int(round(0.50 * control_rate)))
    trend = moving_average(duty01, smooth_window)
    look = max(1, int(round(cfg.rise_blank_detect_sec * control_rate)))

    candidates: List[Tuple[int, float]] = []
    for idx in range(look, max(look, trend.size - look)):
        before = float(np.mean(trend[idx - look : idx]))
        after = float(np.max(trend[idx : idx + look]))
        absolute_gain = after - before
        relative_gain = absolute_gain / max(before, 1e-6)
        if before < cfg.rise_blank_min_before or after < cfg.rise_blank_min_after:
            continue
        if absolute_gain < cfg.rise_blank_absolute_threshold:
            continue
        if relative_gain < cfg.rise_blank_relative_threshold:
            continue
        candidates.append((idx, absolute_gain + 0.25 * relative_gain))

    if not candidates:
        return np.zeros(0, dtype=np.int32)

    min_distance = max(1, int(round(cfg.rise_blank_min_distance_sec * control_rate)))
    selected: List[int] = []
    for idx, _score in sorted(candidates, key=lambda item: item[1], reverse=True):
        if all(abs(idx - chosen) >= min_distance for chosen in selected):
            selected.append(idx)

    return np.asarray(sorted(selected), dtype=np.int32)


def apply_sharp_rise_blanks(
    duty01: np.ndarray,
    control_rate: float,
    cfg: ExpressiveEnvelopeConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    if duty01.size == 0:
        return duty01.astype(np.float32), np.zeros(0, dtype=np.int32)

    events = select_sharp_rise_events(duty01, control_rate, cfg)
    if events.size == 0:
        return duty01.astype(np.float32), events

    out = duty01.astype(np.float32).copy()
    blank_len = max(1, int(round(cfg.rise_blank_sec * control_rate)))
    target = float(np.clip(cfg.rise_blank_target_pwm / 255.0, 0.0, 1.0))

    for event in events:
        end = int(event)
        start = max(0, end - blank_len)
        if end <= start:
            continue

        n = end - start
        hold_len = min(n, max(1, int(round(n * cfg.rise_blank_hold_ratio))))
        fade_total = max(0, n - hold_len)
        fade_down_len = max(1, fade_total // 2)
        fade_up_len = max(1, n - hold_len - fade_down_len)

        start_level = float(out[start])
        end_level = float(out[end - 1])

        down_t = np.linspace(0.0, 1.0, fade_down_len, dtype=np.float32)
        down_t = down_t * down_t * (3.0 - 2.0 * down_t)
        fade_down = start_level + (target - start_level) * down_t

        hold = np.full(hold_len, target, dtype=np.float32)

        up_t = np.linspace(0.0, 1.0, fade_up_len, dtype=np.float32)
        up_t = up_t * up_t * (3.0 - 2.0 * up_t)
        fade_up = target + (end_level - target) * up_t

        cap = np.concatenate([fade_down, hold, fade_up])
        if cap.size != n:
            cap = np.interp(
                np.linspace(0.0, 1.0, n, dtype=np.float32),
                np.linspace(0.0, 1.0, cap.size, dtype=np.float32),
                cap,
            ).astype(np.float32)

        out[start:end] = np.minimum(out[start:end], cap)

    return np.clip(out, 0.0, 1.0).astype(np.float32), events


def apply_blank_multiplier(
    duty01: np.ndarray,
    blank_indices: List[int],
    control_rate: float,
    cfg: ExpressiveEnvelopeConfig,
) -> np.ndarray:
    if duty01.size == 0 or not blank_indices:
        return duty01.astype(np.float32)

    out = duty01.astype(np.float32).copy()
    blank_len = max(3, int(round(cfg.blank_min_duration_sec * control_rate)))
    hold_len = min(blank_len, max(1, int(round(blank_len * 0.25))))
    fade_total = max(0, blank_len - hold_len)
    fade_down_len = max(1, fade_total // 2)
    fade_up_len = max(1, blank_len - hold_len - fade_down_len)
    target = float(np.clip(cfg.blank_multiplier_target, 0.0, 1.0))

    down_t = smoothstep01(np.linspace(0.0, 1.0, fade_down_len, dtype=np.float32))
    fade_down = 1.0 + (target - 1.0) * down_t
    hold = np.full(hold_len, target, dtype=np.float32)
    up_t = smoothstep01(np.linspace(0.0, 1.0, fade_up_len, dtype=np.float32))
    fade_up = target + (1.0 - target) * up_t
    shape = np.concatenate([fade_down, hold, fade_up]).astype(np.float32)

    for blank_idx in blank_indices:
        center = int(blank_idx)
        start = max(0, center - blank_len // 2)
        end = min(out.size, start + blank_len)
        start = max(0, end - blank_len)
        if end <= start:
            continue
        local_shape = shape
        if local_shape.size != end - start:
            local_shape = np.interp(
                np.linspace(0.0, 1.0, end - start, dtype=np.float32),
                np.linspace(0.0, 1.0, shape.size, dtype=np.float32),
                shape,
            ).astype(np.float32)
        out[start:end] *= local_shape

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def limit_step(x: np.ndarray, max_step: float) -> np.ndarray:
    if x.size <= 1 or max_step <= 0:
        return x.astype(np.float32)

    out = x.astype(np.float32).copy()
    for i in range(1, out.size):
        delta = float(out[i] - out[i - 1])
        if delta > max_step:
            out[i] = out[i - 1] + max_step
        elif delta < -max_step:
            out[i] = out[i - 1] - max_step
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def constrain_delta_from_original(
    redesigned: np.ndarray,
    original: np.ndarray,
    max_delta: float,
) -> np.ndarray:
    if redesigned.size == 0 or max_delta <= 0:
        return redesigned.astype(np.float32)
    lower = np.clip(original - max_delta, 0.0, 1.0)
    upper = np.clip(original + max_delta, 0.0, 1.0)
    return np.clip(redesigned, lower, upper).astype(np.float32)


def redesign_envelope(
    duty: np.ndarray,
    times: np.ndarray,
    cfg: ExpressiveEnvelopeConfig,
) -> Tuple[np.ndarray, dict]:
    control_rate = infer_control_rate(times)
    duty01 = duty_to_unit(duty)

    trend_window = max(1, int(round(cfg.trend_window_sec * control_rate)))
    trend = moving_average(duty01, trend_window)
    gesture, macro, gesture_info = build_adaptive_gesture_layer(duty01, control_rate, cfg)
    modulation = gesture - macro
    modulated = duty01 + cfg.modulation_strength * modulation
    active_indices = np.flatnonzero(duty01 > 1e-6)
    if active_indices.size:
        active_start = int(active_indices[0])
        active_end = int(active_indices[-1])
        modulated[:active_start] = 0.0
        modulated[active_end + 1:] = 0.0

    blanked = apply_blank_multiplier(
        np.clip(modulated, 0.0, 1.0),
        blank_indices=gesture_info["blank_anchor_indices"],
        control_rate=control_rate,
        cfg=cfg,
    )

    smooth_window = max(1, int(round(cfg.smooth_after_sec * control_rate)))
    smoothed = moving_average(blanked, smooth_window)
    final = limit_step(smoothed, cfg.max_step_per_sample)

    active_ratio = float(np.mean(trend >= cfg.active_floor)) if trend.size else 0.0
    info = {
        "control_rate": control_rate,
        "active_ratio": active_ratio,
        "anchor_count": int(gesture_info["anchor_count"]),
        "blank_anchor_count": int(gesture_info["blank_anchor_count"]),
        "modulation_curve": gesture,
    }
    return final, info


def save_visualization(
    audio_path: str,
    times: np.ndarray,
    direct_duty: np.ndarray,
    modulation_duty: np.ndarray,
    redesigned_duty: np.ndarray,
    output_image: str,
) -> None:
    audio, sr = read_audio(audio_path)
    audio_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if audio_peak > 0:
        audio = audio / audio_peak

    audio_time = np.arange(audio.size, dtype=np.float32) / float(sr)
    direct01 = duty_to_unit(direct_duty)
    modulation01 = duty_to_unit(modulation_duty)
    redesigned01 = duty_to_unit(redesigned_duty)

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=False, constrained_layout=True)

    axes[0].plot(audio_time, audio, color="#2563eb", linewidth=0.75)
    axes[0].set_title("Original Audio Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].grid(True, alpha=0.25)

    axes[1].step(times, direct01 * 255.0, where="post", color="#64748b", linewidth=1.35)
    axes[1].set_title("Direct Haptic PWM Envelope")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("PWM Duty")
    axes[1].set_ylim(0, 255)
    axes[1].grid(True, alpha=0.25)

    axes[2].step(times, modulation01 * 255.0, where="post", color="#7c3aed", linewidth=1.35)
    axes[2].set_title("Adaptive Low-Frequency Modulation Envelope")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("PWM Duty")
    axes[2].set_ylim(0, 255)
    axes[2].grid(True, alpha=0.25)

    axes[3].step(times, redesigned01 * 255.0, where="post", color="#dc2626", linewidth=1.35)
    axes[3].set_title("Final Expressive Haptic PWM Envelope")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("PWM Duty")
    axes[3].set_ylim(0, 255)
    axes[3].grid(True, alpha=0.25)

    image_path = Path(output_image)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image_path, dpi=200)
    plt.close(fig)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Add expressive breathing and pre-peak contrast to a haptic PWM CSV."
    )
    parser.add_argument("input_audio", type=str, help="Original audio file used for visualization")
    parser.add_argument("input_csv", type=str, help="Input haptic CSV with time_s,pwm_duty")
    parser.add_argument("output_csv", type=str, help="Output redesigned haptic CSV")
    parser.add_argument(
        "--output_image",
        type=str,
        default=None,
        help="Output visualization image path. Defaults to output_csv with .png suffix.",
    )
    parser.add_argument("--trend_window_sec", type=float, default=ExpressiveEnvelopeConfig.trend_window_sec)
    parser.add_argument("--gesture_smooth_sec", type=float, default=ExpressiveEnvelopeConfig.gesture_smooth_sec)
    parser.add_argument("--anchor_min_distance_sec", type=float, default=ExpressiveEnvelopeConfig.anchor_min_distance_sec)
    parser.add_argument("--anchor_prominence", type=float, default=ExpressiveEnvelopeConfig.anchor_prominence)
    parser.add_argument("--detail_mix", type=float, default=ExpressiveEnvelopeConfig.detail_mix)
    parser.add_argument("--modulation_strength", type=float, default=ExpressiveEnvelopeConfig.modulation_strength)
    parser.add_argument("--gesture_peak_boost", type=float, default=ExpressiveEnvelopeConfig.gesture_peak_boost)
    parser.add_argument("--gesture_valley_scale", type=float, default=ExpressiveEnvelopeConfig.gesture_valley_scale)
    parser.add_argument("--gesture_min_active_pwm", type=int, default=ExpressiveEnvelopeConfig.gesture_min_active_pwm)
    parser.add_argument(
        "--blank_rise_relative_threshold",
        type=float,
        default=ExpressiveEnvelopeConfig.blank_rise_relative_threshold,
    )
    parser.add_argument("--blank_rise_absolute_pwm", type=int, default=ExpressiveEnvelopeConfig.blank_rise_absolute_pwm)
    parser.add_argument("--blank_target_pwm", type=int, default=ExpressiveEnvelopeConfig.blank_target_pwm)
    parser.add_argument("--blank_multiplier_target", type=float, default=ExpressiveEnvelopeConfig.blank_multiplier_target)
    parser.add_argument("--blank_search_sec", type=float, default=ExpressiveEnvelopeConfig.blank_search_sec)
    parser.add_argument("--blank_min_duration_sec", type=float, default=ExpressiveEnvelopeConfig.blank_min_duration_sec)
    parser.add_argument("--flat_window_sec", type=float, default=ExpressiveEnvelopeConfig.flat_window_sec)
    parser.add_argument("--flat_range_threshold", type=float, default=ExpressiveEnvelopeConfig.flat_range_threshold)
    parser.add_argument("--active_floor", type=float, default=ExpressiveEnvelopeConfig.active_floor)
    parser.add_argument("--breathing_freq_hz", type=float, default=ExpressiveEnvelopeConfig.breathing_freq_hz)
    parser.add_argument("--breathing_depth", type=float, default=ExpressiveEnvelopeConfig.breathing_depth)
    parser.add_argument("--breathing_mix", type=float, default=ExpressiveEnvelopeConfig.breathing_mix)
    parser.add_argument("--peak_z_threshold", type=float, default=ExpressiveEnvelopeConfig.peak_z_threshold)
    parser.add_argument("--peak_min_level", type=float, default=ExpressiveEnvelopeConfig.peak_min_level)
    parser.add_argument("--pre_blank_sec", type=float, default=ExpressiveEnvelopeConfig.pre_blank_sec)
    parser.add_argument("--pre_blank_attenuation", type=float, default=ExpressiveEnvelopeConfig.pre_blank_attenuation)
    parser.add_argument("--rise_blank_detect_sec", type=float, default=ExpressiveEnvelopeConfig.rise_blank_detect_sec)
    parser.add_argument("--rise_blank_sec", type=float, default=ExpressiveEnvelopeConfig.rise_blank_sec)
    parser.add_argument("--rise_blank_target_pwm", type=int, default=ExpressiveEnvelopeConfig.rise_blank_target_pwm)
    parser.add_argument("--rise_blank_hold_ratio", type=float, default=ExpressiveEnvelopeConfig.rise_blank_hold_ratio)
    parser.add_argument(
        "--rise_blank_relative_threshold",
        type=float,
        default=ExpressiveEnvelopeConfig.rise_blank_relative_threshold,
    )
    parser.add_argument(
        "--rise_blank_absolute_threshold",
        type=float,
        default=ExpressiveEnvelopeConfig.rise_blank_absolute_threshold,
    )
    parser.add_argument("--rise_blank_min_before", type=float, default=ExpressiveEnvelopeConfig.rise_blank_min_before)
    parser.add_argument("--rise_blank_min_after", type=float, default=ExpressiveEnvelopeConfig.rise_blank_min_after)
    parser.add_argument(
        "--rise_blank_min_distance_sec",
        type=float,
        default=ExpressiveEnvelopeConfig.rise_blank_min_distance_sec,
    )
    parser.add_argument("--max_delta_from_original", type=float, default=ExpressiveEnvelopeConfig.max_delta_from_original)
    parser.add_argument("--smooth_after_sec", type=float, default=ExpressiveEnvelopeConfig.smooth_after_sec)
    parser.add_argument("--max_step_per_sample", type=float, default=ExpressiveEnvelopeConfig.max_step_per_sample)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    output_image = args.output_image or str(Path(args.output_csv).with_suffix(".png"))

    cfg = ExpressiveEnvelopeConfig(
        trend_window_sec=args.trend_window_sec,
        gesture_smooth_sec=args.gesture_smooth_sec,
        anchor_min_distance_sec=args.anchor_min_distance_sec,
        anchor_prominence=args.anchor_prominence,
        detail_mix=args.detail_mix,
        modulation_strength=args.modulation_strength,
        gesture_peak_boost=args.gesture_peak_boost,
        gesture_valley_scale=args.gesture_valley_scale,
        gesture_min_active_pwm=args.gesture_min_active_pwm,
        blank_rise_relative_threshold=args.blank_rise_relative_threshold,
        blank_rise_absolute_pwm=args.blank_rise_absolute_pwm,
        blank_target_pwm=args.blank_target_pwm,
        blank_multiplier_target=args.blank_multiplier_target,
        blank_search_sec=args.blank_search_sec,
        blank_min_duration_sec=args.blank_min_duration_sec,
        flat_window_sec=args.flat_window_sec,
        flat_range_threshold=args.flat_range_threshold,
        active_floor=args.active_floor,
        breathing_freq_hz=args.breathing_freq_hz,
        breathing_depth=args.breathing_depth,
        breathing_mix=args.breathing_mix,
        peak_z_threshold=args.peak_z_threshold,
        peak_min_level=args.peak_min_level,
        pre_blank_sec=args.pre_blank_sec,
        pre_blank_attenuation=args.pre_blank_attenuation,
        rise_blank_detect_sec=args.rise_blank_detect_sec,
        rise_blank_sec=args.rise_blank_sec,
        rise_blank_target_pwm=args.rise_blank_target_pwm,
        rise_blank_hold_ratio=args.rise_blank_hold_ratio,
        rise_blank_relative_threshold=args.rise_blank_relative_threshold,
        rise_blank_absolute_threshold=args.rise_blank_absolute_threshold,
        rise_blank_min_before=args.rise_blank_min_before,
        rise_blank_min_after=args.rise_blank_min_after,
        rise_blank_min_distance_sec=args.rise_blank_min_distance_sec,
        max_delta_from_original=args.max_delta_from_original,
        smooth_after_sec=args.smooth_after_sec,
        max_step_per_sample=args.max_step_per_sample,
    )

    times, duty = load_pwm_csv(args.input_csv)
    if times.size == 0:
        raise ValueError(f"No haptic samples found in {args.input_csv}")

    redesigned01, info = redesign_envelope(duty, times, cfg)
    redesigned_pwm = clamp_pwm(redesigned01, cfg.output_min_pwm, cfg.output_max_pwm)
    modulation_curve = info.get("modulation_curve", redesigned01)

    save_pwm_csv(args.output_csv, times, redesigned_pwm)
    save_visualization(args.input_audio, times, duty, modulation_curve, redesigned_pwm, output_image)

    print(f"Saved redesigned CSV to: {args.output_csv}")
    print(f"Saved visualization to: {output_image}")
    print(f"Control rate: {info['control_rate']:.2f} Hz")
    print(f"Breathing active ratio: {info['active_ratio']:.2%}")
    print(f"Gesture anchor count: {info['anchor_count']}")
    print(f"Blank anchor count: {info['blank_anchor_count']}")


if __name__ == "__main__":
    main()

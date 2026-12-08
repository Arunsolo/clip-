"""OpenCV active-subject smart reframing & smooth crop trajectory builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _detect_subject_center_x(
    frame_bgr: np.ndarray,
    prev_gray: np.ndarray | None,
) -> tuple[float, np.ndarray]:
    """
    Estimate normalized horizontal subject center [0..1] using:
    1) Motion energy between frames (weighted toward upper/mid thirds)
    2) Skin-tone chrominance saliency (YCrCb)
    3) Subtle center prior so static shots stay composed.
    """
    small = cv2.resize(frame_bgr, (240, 135))
    h, w = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Upper-body vertical weight (rows 12%..78%)
    y_weights = np.linspace(0.7, 1.0, h, dtype=np.float32)[:, None]
    y_weights[: int(h * 0.1)] = 0.25
    y_weights[int(h * 0.8) :] = 0.35

    # 1. Skin-tone mask in YCrCb
    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, (30, 133, 77), (245, 173, 127)).astype(np.float32) / 255.0

    # 2. Motion energy
    if prev_gray is not None:
        motion = np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)) / 255.0
        motion = np.clip((motion - 0.04) * 4.0, 0.0, 1.0)
    else:
        motion = np.zeros_like(skin_mask)

    # 3. Edge/detail saliency (helps on slides/animations/non-skin subjects)
    edges = cv2.Canny(gray, 50, 140).astype(np.float32) / 255.0

    sal = (motion * 2.2 + skin_mask * 1.4 + edges * 0.4) * y_weights
    col_energy = np.sum(sal, axis=0)

    # Smooth column energy horizontally
    kernel = np.ones(15, dtype=np.float32) / 15.0
    col_smooth = np.convolve(col_energy, kernel, mode="same")

    total = float(np.sum(col_smooth))
    if total < 2.5:
        return 0.5, gray

    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    centroid = float(np.sum(col_smooth * xs) / total)
    # Blend slightly with center prior (15%) to avoid extreme edge drift
    blended = 0.85 * centroid + 0.15 * 0.5
    return float(np.clip(blended, 0.15, 0.85)), gray


def compute_reframe_track(
    video_path: Path,
    start: float,
    end: float,
    sample_interval: float = 0.75,
) -> list[dict[str, float]]:
    """
    Compute smoothed horizontal focus keyframes [{t, cx}] relative to clip start.
    cx is normalized [0..1] where 0.5 is horizontal center.
    """
    dur = max(0.5, end - start)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [{"t": 0.0, "cx": 0.5}, {"t": round(dur, 2), "cx": 0.5}]

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        raw_pts: list[tuple[float, float]] = []
        prev_gray = None
        t_rel = 0.0
        step = max(0.4, min(sample_interval, dur / 4.0 if dur > 2.0 else 0.5))

        while t_rel <= dur + 0.01:
            abs_t = start + min(t_rel, dur)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(abs_t * fps))
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            cx, prev_gray = _detect_subject_center_x(frame, prev_gray)
            raw_pts.append((round(t_rel, 2), cx))
            t_rel += step

        if not raw_pts:
            return [{"t": 0.0, "cx": 0.5}, {"t": round(dur, 2), "cx": 0.5}]

        # Exponential moving average + deadzone smoothing to eliminate jitter
        smoothed: list[dict[str, float]] = []
        ema = raw_pts[0][1]
        for t_val, cx_val in raw_pts:
            if abs(cx_val - ema) > 0.04:  # deadzone
                ema = 0.28 * cx_val + 0.72 * ema
            smoothed.append({"t": t_val, "cx": round(float(ema), 4)})

        # Reduce keyframes to <= 24 points for clean ffmpeg filter expression
        if len(smoothed) > 24:
            stride = max(1, len(smoothed) // 20)
            reduced = smoothed[::stride]
            if reduced[-1] != smoothed[-1]:
                reduced.append(smoothed[-1])
            smoothed = reduced

        return smoothed
    finally:
        cap.release()


def build_ffmpeg_crop_x_expr(
    keyframes: list[dict[str, float]],
    src_w: int,
    crop_w: int,
) -> str:
    """
    Build a piecewise-linear ffmpeg expression for horizontal crop offset x(t).
    """
    max_x = max(0, src_w - crop_w)
    if max_x == 0:
        return "0"
    if not keyframes:
        return str(max_x // 2)

    xs = [int(round(max(0.0, min(1.0, kf["cx"])) * src_w - crop_w / 2.0)) for kf in keyframes]
    xs = [max(0, min(max_x, x)) for x in xs]

    if max(xs) - min(xs) <= max(12, int(src_w * 0.02)):
        return str(int(round(sum(xs) / len(xs))))

    # Build nested piecewise linear interpolation in ffmpeg expression syntax
    pts = list(zip([kf["t"] for kf in keyframes], xs))
    expr = str(pts[-1][1])
    for i in range(len(pts) - 2, -1, -1):
        t0, x0 = pts[i]
        t1, x1 = pts[i + 1]
        dt = max(0.05, t1 - t0)
        seg = f"({x0}+({x1}-{x0})*(t-{t0:.2f})/{dt:.2f})"
        expr = f"if(lt(t,{t1:.2f}),{seg},{expr})"
    return expr

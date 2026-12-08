"""FFmpeg clip renderer combining trim, smart reframe, and burned-in animated captions."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .captions import generate_ass_subtitles
from .reframe import build_ffmpeg_crop_x_expr, compute_reframe_track

ASPECT_TARGETS: dict[str, tuple[int, int]] = {
    "9:16_track": (1080, 1920),
    "9:16_center": (1080, 1920),
    "9:16_blur": (1080, 1920),
    "1:1_track": (1080, 1080),
    "16:9": (1920, 1080),
}


def render_clip_mp4(
    source_video: Path,
    media_info: dict[str, Any],
    words: list[dict[str, Any]],
    clip: dict[str, Any],
    export_dir: Path,
    aspect: str = "9:16_track",
    caption_preset: str = "opus_pop",
    caption_position: str = "lower",
    font_scale: float = 1.0,
) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    clip_id = clip["id"]
    start = float(clip["start"])
    end = float(clip["end"])
    dur = max(0.5, end - start)

    src_w = int(media_info.get("width", 1280))
    src_h = int(media_info.get("height", 720))
    has_audio = bool(media_info.get("has_audio", True))

    out_w, out_h = ASPECT_TARGETS.get(aspect, (1080, 1920))
    # For 16:9 original, preserve source aspect if <=1080p
    if aspect == "16:9":
        out_w = src_w if src_w % 2 == 0 else src_w - 1
        out_h = src_h if src_h % 2 == 0 else src_h - 1

    # Generate ASS subtitles inside export_dir so ffmpeg can use relative filename
    ass_filename = f"{clip_id}.ass"
    ass_path = export_dir / ass_filename
    has_subs = generate_ass_subtitles(
        words=words,
        clip_start=start,
        clip_end=end,
        out_path=ass_path,
        preset_id=caption_preset,
        res_w=out_w,
        res_h=out_h,
        # position=caption_position,
        font_scale=font_scale,
    )

    out_filename = f"{clip_id}_{aspect.replace(':', 'x')}_{caption_preset}.mp4"
    out_path = export_dir / out_filename

    # Build video filtergraph
    if aspect == "9:16_blur":
        fg_parts = [
            f"[0:v]split=2[bg][fg]",
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h},boxblur=24:6,eq=brightness=-0.16[bg_blur]",
            f"[fg]scale={out_w}:-2:force_original_aspect_ratio=decrease[fg_scaled]",
            f"[bg_blur][fg_scaled]overlay=(W-w)/2:(H-h)/2[base]",
        ]
        if has_subs:
            fg_parts.append(f"[base]ass={ass_filename}[vout]")
        else:
            fg_parts.append(f"[base]copy[vout]")
        filter_arg = ";".join(fg_parts)
        map_v = "[vout]"
        use_complex = True
    else:
        vf_chain: list[str] = []
        if aspect in {"9:16_track", "9:16_center", "1:1_track"}:
            target_ratio = out_w / out_h
            src_ratio = src_w / max(1, src_h)
            if src_ratio > target_ratio + 0.01:
                crop_h = src_h if src_h % 2 == 0 else src_h - 1
                crop_w = int(round(crop_h * target_ratio))
                if crop_w % 2 != 0:
                    crop_w -= 1
                crop_w = min(crop_w, src_w)
                if aspect in {"9:16_track", "1:1_track"}:
                    keyframes = clip.get("reframe_track")
                    if not keyframes:
                        keyframes = compute_reframe_track(source_video, start, end)
                        clip["reframe_track"] = keyframes
                    x_expr = build_ffmpeg_crop_x_expr(keyframes, src_w, crop_w)
                else:
                    x_expr = str(max(0, (src_w - crop_w) // 2))
                vf_chain.append(f"crop={crop_w}:{crop_h}:'{x_expr}':0")
                vf_chain.append(f"scale={out_w}:{out_h}")
            else:
                vf_chain.append(f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h}")

        if has_subs:
            vf_chain.append(f"ass={ass_filename}")
        filter_arg = ",".join(vf_chain) if vf_chain else "null"
        map_v = None
        use_complex = False

    cmd: list[str] = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-t", f"{dur:.3f}",
        "-i", str(source_video),
    ]
    if use_complex:
        cmd.extend(["-filter_complex", filter_arg, "-map", map_v])
        if has_audio:
            cmd.extend(["-map", "0:a"])
    else:
        cmd.extend(["-vf", filter_arg])

    cmd.extend([
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ])
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.extend(["-an"])
    cmd.append(out_filename)

    res = subprocess.run(
        cmd,
        cwd=str(export_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    if res.returncode != 0 or not out_path.exists():
        raise RuntimeError(f"FFmpeg export failed: {res.stderr.strip()[-600:]}")
    return out_path

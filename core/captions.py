"""Dynamic word-by-word animated ASS subtitle generator (OpusClip / Hormozi styles)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# ASS colors are &HAABBGGRR (alpha=00 opaque)
CAPTION_PRESETS: dict[str, dict[str, Any]] = {
    "opus_pop": {
        "name": "Opus Pop",
        "font": "Arial",
        "uppercase": True,
        "base_color": "&H00FFFFFF",
        "active_color": "&H0066FF22",  # Neon mint-green
        "outline_color": "&H00000000",
        "back_color": "&H90000000",
        "border_style": 1,
        "outline": 5,
        "shadow": 3,
        "words_per_line": 3,
        "pop_scale": 114,
    },
    "hormozi_gold": {
        "name": "Hormozi Gold",
        "font": "Impact",
        "uppercase": True,
        "base_color": "&H00FFFFFF",
        "active_color": "&H0000D7FF",  # Rich Gold/Yellow
        "outline_color": "&H00000000",
        "back_color": "&HB0000000",
        "border_style": 1,
        "outline": 6,
        "shadow": 4,
        "words_per_line": 3,
        "pop_scale": 116,
    },
    "clean_minimal": {
        "name": "Clean Pill",
        "font": "Segoe UI",
        "uppercase": False,
        "base_color": "&H00F4F4F5",
        "active_color": "&H00F8BD38",  # Sky cyan
        "outline_color": "&H00121216",
        "back_color": "&HA810121A",
        "border_style": 3,
        "outline": 10,
        "shadow": 0,
        "words_per_line": 4,
        "pop_scale": 106,
    },
    "karaoke_neon": {
        "name": "Neon Pulse",
        "font": "Arial",
        "uppercase": True,
        "base_color": "&H00E2E8F0",
        "active_color": "&H00EE22D3",  # Electric magenta/violet
        "outline_color": "&H001A0826",
        "back_color": "&H80000000",
        "border_style": 1,
        "outline": 5,
        "shadow": 3,
        "words_per_line": 3,
        "pop_scale": 112,
    },
    "none": {
        "name": "No Captions",
    },
}


def _fmt_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h = cs_total // 360_000
    m = (cs_total % 360_000) // 6000
    s = (cs_total % 6000) // 100
    cs = cs_total % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def generate_ass_subtitles(
    words: list[dict[str, Any]],
    clip_start: float,
    clip_end: float,
    out_path: Path,
    preset_id: str = "opus_pop",
    res_w: int = 1080,
    res_h: int = 1920,
    position: str = "lower",  # lower | center | top
    font_scale: float = 1.0,
) -> bool:
    """Write a word-highlighted .ass file for the clip. Returns False if preset is none or no words."""
    if preset_id == "none":
        return False
    preset = CAPTION_PRESETS.get(preset_id, CAPTION_PRESETS["opus_pop"])

    clip_words = [
        {
            "word": w["word"],
            "start": max(0.0, w["start"] - clip_start),
            "end": max(0.05, min(clip_end - clip_start, w["end"] - clip_start)),
        }
        for w in words
        if w["end"] > clip_start and w["start"] < clip_end
    ]
    if not clip_words:
        return False

    max_w = int(preset.get("words_per_line", 3))
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for w in clip_words:
        if cur:
            gap = w["start"] - cur[-1]["end"]
            punct = cur[-1]["word"].endswith((".", "?", "!"))
            if len(cur) >= max_w or gap > 0.48 or (punct and len(cur) >= 2):
                chunks.append(cur)
                cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)

    # Font size & alignment scaled to target resolution
    base_font = int(round((res_h * 0.044 if res_h > res_w else res_h * 0.062) * font_scale))
    if position == "top":
        alignment = 8
        margin_v = int(res_h * 0.12)
    elif position == "center":
        alignment = 5
        margin_v = 20
    else:
        alignment = 2
        margin_v = int(res_h * 0.16 if res_h > res_w else res_h * 0.09)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {res_w}
PlayResY: {res_h}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{preset['font']},{base_font},{preset['base_color']},{preset['active_color']},{preset['outline_color']},{preset['back_color']},-1,0,0,0,100,100,0,0,{preset['border_style']},{preset['outline']},{preset['shadow']},{alignment},48,48,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    uppercase = bool(preset.get("uppercase", True))
    active_col = preset["active_color"]
    base_col = preset["base_color"]
    pop = int(preset.get("pop_scale", 112))

    for chunk in chunks:
        chunk_end = chunk[-1]["end"]
        for idx, active_w in enumerate(chunk):
            ev_start = active_w["start"]
            ev_end = chunk[idx + 1]["start"] if idx + 1 < len(chunk) else chunk_end
            if ev_end <= ev_start:
                ev_end = ev_start + 0.08

            parts: list[str] = []
            for j, token in enumerate(chunk):
                txt = _escape_ass(token["word"].upper() if uppercase else token["word"])
                if j == idx:
                    parts.append(
                        f"{{\\c{active_col}\\fscx{pop}\\fscy{pop}}}{txt}{{\\c{base_col}\\fscx100\\fscy100}}"
                    )
                else:
                    parts.append(txt)
            line_text = " ".join(parts)
            events.append(
                f"Dialogue: 0,{_fmt_ass_time(ev_start)},{_fmt_ass_time(ev_end)},Default,,0,0,0,,{line_text}"
            )

    out_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return True

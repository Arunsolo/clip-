"""Word-level transcription using faster-whisper plus SRT/VTT formatters."""

from __future__ import annotations

import threading
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np
from faster_whisper import WhisperModel

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, WhisperModel] = {}


def get_whisper_model(model_size: str = "base") -> WhisperModel:
    allowed = {"tiny", "base", "small", "medium"}
    size = model_size if model_size in allowed else "base"
    with _MODEL_LOCK:
        if size not in _MODEL_CACHE:
            _MODEL_CACHE[size] = WhisperModel(
                size,
                device="cpu",
                compute_type="int8",
            )
        return _MODEL_CACHE[size]


def transcribe_audio(
    audio_path: Path,
    model_size: str = "base",
    language: str | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Transcribe audio with word-level timestamps."""
    if progress_cb:
        progress_cb(25, f"Loading Whisper ({model_size}) model...")

    model = get_whisper_model(model_size)

    if progress_cb:
        progress_cb(32, "Transcribing speech & extracting word timestamps...")

    # Decode 16kHz mono PCM WAV directly to float32 numpy array to avoid PyAV version mismatches
    with wave.open(str(audio_path), "rb") as wf:
        raw_pcm = wf.readframes(wf.getnframes())
    audio_np = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0

    kwargs: dict[str, Any] = {
        "word_timestamps": True,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 400},
    }
    if language and language != "auto":
        kwargs["language"] = language

    segments_iter, info = model.transcribe(audio_np, **kwargs)

    segments: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    word_idx = 0
    total_dur = max(float(getattr(info, "duration", 0.0) or 0.0), 1.0)

    for seg in segments_iter:
        seg_words: list[dict[str, Any]] = []
        for w in (seg.words or []):
            text = (w.word or "").strip()
            if not text:
                continue
            w_item = {
                "id": word_idx,
                "word": text,
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "prob": round(float(getattr(w, "probability", 1.0)), 3),
            }
            words.append(w_item)
            seg_words.append(w_item)
            word_idx += 1

        seg_text = (seg.text or "").strip()
        if seg_text:
            segments.append({
                "id": len(segments),
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": seg_text,
                "words": seg_words,
            })

        if progress_cb:
            pct = 32 + int(min(1.0, float(seg.end) / total_dur) * 26)
            progress_cb(pct, f"Transcribing... {int(min(100, (float(seg.end) / total_dur) * 100))}%")

    return {
        "language": getattr(info, "language", "en"),
        "language_probability": round(float(getattr(info, "language_probability", 1.0)), 3),
        "duration": round(total_dur, 3),
        "text": " ".join(s["text"] for s in segments),
        "segments": segments,
        "words": words,
    }


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3_600_000
    m = (ms_total % 3_600_000) // 60_000
    s = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_vtt_time(seconds: float) -> str:
    return _fmt_srt_time(seconds).replace(",", ".")


def words_to_subtitle_chunks(
    words: list[dict[str, Any]],
    start_offset: float = 0.0,
    end_limit: float | None = None,
    max_words_per_cue: int = 6,
) -> list[dict[str, Any]]:
    filtered = [
        w for w in words
        if w["end"] > start_offset and (end_limit is None or w["start"] < end_limit)
    ]
    cues: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []
    for w in filtered:
        if buf:
            gap = w["start"] - buf[-1]["end"]
            prev_punct = buf[-1]["word"].endswith((".", "?", "!", ","))
            if len(buf) >= max_words_per_cue or gap > 0.55 or (prev_punct and len(buf) >= 3):
                cues.append({
                    "start": max(0.0, buf[0]["start"] - start_offset),
                    "end": max(0.05, buf[-1]["end"] - start_offset),
                    "text": " ".join(x["word"] for x in buf),
                })
                buf = []
        buf.append(w)
    if buf:
        cues.append({
            "start": max(0.0, buf[0]["start"] - start_offset),
            "end": max(0.05, buf[-1]["end"] - start_offset),
            "text": " ".join(x["word"] for x in buf),
        })
    return cues


def export_srt(
    words: list[dict[str, Any]],
    start_offset: float = 0.0,
    end_limit: float | None = None,
) -> str:
    cues = words_to_subtitle_chunks(words, start_offset, end_limit)
    lines: list[str] = []
    for idx, cue in enumerate(cues, 1):
        lines.append(str(idx))
        lines.append(f"{_fmt_srt_time(cue['start'])} --> {_fmt_srt_time(cue['end'])}")
        lines.append(cue["text"])
        lines.append("")
    return "\n".join(lines)


def export_vtt(
    words: list[dict[str, Any]],
    start_offset: float = 0.0,
    end_limit: float | None = None,
) -> str:
    cues = words_to_subtitle_chunks(words, start_offset, end_limit)
    lines: list[str] = ["WEBVTT", ""]
    for cue in cues:
        lines.append(f"{_fmt_vtt_time(cue['start'])} --> {_fmt_vtt_time(cue['end'])}")
        lines.append(cue["text"])
        lines.append("")
    return "\n".join(lines)

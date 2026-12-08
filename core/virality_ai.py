"""Hybrid Multimodal Virality AI (Local Audio/Visual/NLP + Optional Cloud/Local LLM)."""

from __future__ import annotations

import json
import math
import re
import uuid
import wave
from pathlib import Path
from typing import Any, Callable

import cv2
import httpx
import numpy as np

# Linguistic signals for local virality scoring
HOOK_PATTERNS = [
    r"\b(here'?s why|the truth is|nobody talks about|most people|stop doing|never do|biggest mistake)\b",
    r"\b(secret|hack|framework|rule|lesson|story|crazy|insane|unpopular opinion|listen)\b",
    r"\b(how to|why you|what if|did you know|imagine if|three things|five things|number one)\b",
    r"\b(actually|literally|honestly|Wait|look at|watch this)\b",
]
VALUE_WORDS = {
    "because", "therefore", "framework", "strategy", "system", "method", "result",
    "reason", "step", "steps", "example", "learned", "mistake", "build", "grow",
    "growth", "revenue", "money", "audience", "retention", "hook", "algorithm",
    "science", "data", "proof", "works", "instead", "difference", "important",
    "focus", "problem", "solution", "process", "principle", "secret", "truth",
}
EMOTION_WORDS = {
    "insane", "crazy", "massive", "impossible", "brutal", "amazing", "shocking",
    "obsessed", "terrifying", "love", "hate", "worst", "best", "never", "always",
    "instantly", "literally", "zero", "millions", "viral", "unbelievable", "huge",
    "fail", "failed", "win", "winning", "dead", "alive", "magic", "power",
}
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "so", "is", "are", "was",
    "were", "be", "been", "being", "to", "of", "in", "on", "at", "for", "with",
    "by", "from", "up", "about", "into", "over", "after", "this", "that", "these",
    "those", "it", "its", "i", "you", "we", "they", "he", "she", "my", "your",
    "our", "their", "just", "very", "really", "like", "know", "think", "going",
    "have", "has", "had", "do", "does", "did", "can", "could", "will", "would",
}


def compute_audio_energy(wav_path: Path, bin_sec: float = 0.5) -> list[float]:
    """Return normalized [0..1] RMS audio energy per bin_sec interval."""
    if not wav_path.exists():
        return []
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return []
        step = max(1, int(sr * bin_sec))
        n_bins = max(1, len(samples) // step)
        trimmed = samples[: n_bins * step].reshape(n_bins, step)
        rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
        p95 = float(np.percentile(rms, 95)) if rms.size > 0 else 1.0
        denom = max(p95, 1e-5)
        norm = np.clip(rms / denom, 0.0, 1.0)
        return [round(float(x), 3) for x in norm]
    except Exception:
        return []


def compute_visual_dynamics(video_path: Path, bin_sec: float = 1.0) -> list[float]:
    """Sample frames at ~1/bin_sec fps and compute normalized motion/scene energy."""
    if not video_path.exists():
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, int(round(fps * bin_sec)))
        scores: list[float] = []
        prev_gray = None
        frame_idx = 0
        while frame_idx < total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            small = cv2.resize(frame, (160, 90))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                scores.append(diff)
            else:
                scores.append(0.0)
            prev_gray = gray
            frame_idx += stride
        if not scores:
            return []
        arr = np.array(scores, dtype=np.float32)
        p95 = float(np.percentile(arr, 95)) if arr.size > 0 else 1.0
        denom = max(p95, 1e-5)
        norm = np.clip(arr / denom, 0.0, 1.0)
        return [round(float(x), 3) for x in norm]
    finally:
        cap.release()


def _avg_bin(series: list[float], start: float, end: float, bin_sec: float) -> float:
    if not series or end <= start:
        return 0.45
    i0 = max(0, int(start / bin_sec))
    i1 = min(len(series), max(i0 + 1, int(math.ceil(end / bin_sec))))
    chunk = series[i0:i1]
    return float(sum(chunk) / len(chunk)) if chunk else 0.45


def _build_sentences(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group word timestamps into natural sentence/breath clauses."""
    if not words:
        return []
    sentences: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    for i, w in enumerate(words):
        cur.append(w)
        text = w["word"]
        next_gap = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else 1.0
        ends_sentence = text.endswith((".", "?", "!"))
        long_pause = next_gap >= 0.45 and len(cur) >= 5
        too_long = len(cur) >= 26
        if ends_sentence or long_pause or too_long or i == len(words) - 1:
            sentences.append({
                "start": cur[0]["start"],
                "end": cur[-1]["end"],
                "text": " ".join(x["word"] for x in cur),
                "words": list(cur),
            })
            cur = []
    return sentences


def _extract_keywords(text: str, limit: int = 4) -> list[str]:
    tokens = re.findall(r"[a-zA-Z]{4,}", text.lower())
    freq: dict[str, int] = {}
    for t in tokens:
        if t in STOPWORDS:
            continue
        freq[t] = freq.get(t, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return [k for k, _ in ranked[:limit]]


def _synthesize_title_and_reason(
    text: str,
    hook_score: int,
    flow_score: int,
    value_score: int,
    engage_score: int,
    topic_prompt: str,
) -> tuple[str, str, list[str]]:
    first_sentence = re.split(r"[.!?]", text.strip())[0].strip()
    words = first_sentence.split()
    if len(words) >= 4:
        snippet = " ".join(words[:9])
        if len(words) > 9:
            snippet += "..."
        title = snippet[0].upper() + snippet[1:]
    else:
        kws = _extract_keywords(text, 3)
        title = " ".join(k.capitalize() for k in kws) if kws else "High-Impact Highlight"

    reasons: list[str] = []
    if hook_score >= 78:
        reasons.append("Strong opening pattern-interrupt hook")
    if value_score >= 75:
        reasons.append("High actionable insight & takeaway density")
    if engage_score >= 75:
        reasons.append("Dynamic vocal energy & emotional contrast")
    if flow_score >= 78:
        reasons.append("Tight pacing with clean beginning and payoff")
    if topic_prompt.strip():
        reasons.append(f"Matches focus prompt: '{topic_prompt.strip()[:32]}'")
    if not reasons:
        reasons.append("Cohesive standalone story segment with steady pacing")

    kws = _extract_keywords(text, 4)
    hashtags = ["#shorts", "#viral"] + [f"#{k}" for k in kws[:3]]
    return title, " · ".join(reasons[:3]) + ".", hashtags


def analyze_local_virality(
    transcript: dict[str, Any],
    audio_energy: list[float],
    visual_energy: list[float],
    min_duration: float = 15.0,
    max_duration: float = 55.0,
    max_clips: int = 6,
    topic_prompt: str = "",
) -> list[dict[str, Any]]:
    """Pure-local multimodal AI clip ranker (zero external API required)."""
    words = transcript.get("words") or []
    duration = float(transcript.get("duration") or 0.0)
    if not words:
        # Fallback to uniform segments if video has no speech
        if duration <= 3:
            return []
        span = min(max_duration, max(min_duration, duration / max(1, min(max_clips, 3))))
        clips = []
        t = 0.0
        idx = 1
        while t + 5.0 < duration and len(clips) < max_clips:
            e = min(duration, t + span)
            ae = _avg_bin(audio_energy, t, e, 0.5)
            ve = _avg_bin(visual_energy, t, e, 1.0)
            score = int(round(62 + 18 * ae + 15 * ve))
            clips.append({
                "id": uuid.uuid4().hex[:8],
                "title": f"Visual Highlight #{idx}",
                "hook_line": "High-motion visual moment",
                "start": round(t, 2),
                "end": round(e, 2),
                "score": min(96, score),
                "subscores": {
                    "hook": int(65 + 20 * ve),
                    "flow": 72,
                    "value": 64,
                    "engagement": int(65 + 25 * ae),
                },
                "reason": "Selected via audio & visual motion peak analysis (no speech detected).",
                "hashtags": ["#shorts", "#highlights", "#clips"],
                "source": "local_multimodal_ai",
            })
            t += span * 0.9
            idx += 1
        return clips

    sentences = _build_sentences(words)
    if not sentences:
        return []

    prompt_terms = set(re.findall(r"[a-zA-Z0-9]{3,}", topic_prompt.lower())) - STOPWORDS

    candidates: list[dict[str, Any]] = []
    n = len(sentences)
    effective_min = min(min_duration, max(6.0, duration * 0.65))

    for i in range(n):
        start_t = sentences[i]["start"]
        acc_sentences: list[dict[str, Any]] = []
        for j in range(i, n):
            acc_sentences.append(sentences[j])
            end_t = sentences[j]["end"]
            dur = end_t - start_t
            if dur < effective_min and j < n - 1:
                continue
            if dur > max_duration and len(acc_sentences) > 1:
                break

            full_text = " ".join(s["text"] for s in acc_sentences)
            lower_text = full_text.lower()
            total_words = sum(len(s["words"]) for s in acc_sentences)
            wps = total_words / max(dur, 1.0)

            # 1. Hook score (first ~2 sentences / opening 6s)
            opening = " ".join(s["text"] for s in acc_sentences[:2]).lower()
            hook = 58.0
            if "?" in opening:
                hook += 16.0
            if any(re.search(pat, opening) for pat in HOOK_PATTERNS):
                hook += 15.0
            if re.search(r"\b\d+\b", opening):
                hook += 7.0
            if re.search(r"\b(you|your|you're)\b", opening):
                hook += 6.0
            opening_energy = _avg_bin(audio_energy, start_t, min(end_t, start_t + 4.0), 0.5)
            hook += opening_energy * 12.0

            # 2. Flow & Pacing score
            flow = 62.0
            if 2.1 <= wps <= 3.9:
                flow += 16.0
            elif 1.6 <= wps <= 4.4:
                flow += 9.0
            if acc_sentences[-1]["text"].endswith((".", "?", "!")):
                flow += 10.0
            # Sweet spot duration 22-45s
            target_mid = (effective_min + max_duration) * 0.5
            dur_fit = max(0.0, 1.0 - abs(dur - target_mid) / max(target_mid, 1.0))
            flow += dur_fit * 10.0

            # 3. Value / Insight density
            toks = set(re.findall(r"[a-zA-Z]+", lower_text))
            val_hits = len(toks & VALUE_WORDS)
            value = 56.0 + min(26.0, val_hits * 4.5)
            if re.search(r"\b\d+%|\$\d+|\b(first|second|third|finally)\b", lower_text):
                value += 10.0

            # 4. Engagement & Audio/Visual Energy
            emo_hits = len(toks & EMOTION_WORDS)
            ae = _avg_bin(audio_energy, start_t, end_t, 0.5)
            ve = _avg_bin(visual_energy, start_t, end_t, 1.0)
            engage = 52.0 + min(18.0, emo_hits * 4.5) + ae * 16.0 + ve * 12.0

            # Topic prompt boost
            topic_boost = 0.0
            if prompt_terms:
                matches = sum(1 for t in prompt_terms if t in lower_text)
                if matches > 0:
                    topic_boost = min(18.0, 7.0 + matches * 4.0)
                else:
                    topic_boost = -8.0

            hook_i = int(max(45, min(99, round(hook))))
            flow_i = int(max(45, min(99, round(flow))))
            value_i = int(max(45, min(99, round(value))))
            engage_i = int(max(45, min(99, round(engage))))

            overall = int(max(45, min(99, round(
                0.30 * hook_i + 0.22 * flow_i + 0.25 * value_i + 0.23 * engage_i + topic_boost
            ))))

            title, reason, hashtags = _synthesize_title_and_reason(
                full_text, hook_i, flow_i, value_i, engage_i, topic_prompt
            )
            candidates.append({
                "start": round(max(0.0, start_t - 0.15), 2),
                "end": round(min(duration or end_t, end_t + 0.25), 2),
                "score": overall,
                "subscores": {
                    "hook": hook_i,
                    "flow": flow_i,
                    "value": value_i,
                    "engagement": engage_i,
                },
                "title": title,
                "hook_line": acc_sentences[0]["text"],
                "reason": reason,
                "hashtags": hashtags,
                "text": full_text,
                "source": "local_multimodal_ai",
            })

    # Greedy non-overlapping NMS selection
    candidates.sort(key=lambda c: c["score"], reverse=True)
    selected: list[dict[str, Any]] = []
    for cand in candidates:
        overlaps = False
        for picked in selected:
            inter = max(0.0, min(cand["end"], picked["end"]) - max(cand["start"], picked["start"]))
            min_len = min(cand["end"] - cand["start"], picked["end"] - picked["start"])
            if min_len > 0 and (inter / min_len) > 0.25:
                overlaps = True
                break
        if not overlaps:
            cand["id"] = uuid.uuid4().hex[:8]
            selected.append(cand)
        if len(selected) >= max_clips:
            break

    return selected


def _snap_to_words(words: list[dict[str, Any]], start: float, end: float, duration: float) -> tuple[float, float]:
    if not words:
        return round(max(0.0, start), 2), round(min(duration, end), 2)
    s_word = min(words, key=lambda w: abs(w["start"] - start))
    e_word = min(words, key=lambda w: abs(w["end"] - end))
    snapped_s = max(0.0, s_word["start"] - 0.15)
    snapped_e = min(duration or e_word["end"] + 0.25, e_word["end"] + 0.25)
    if snapped_e - snapped_s < 4.0:
        snapped_e = min(duration or snapped_s + 15.0, snapped_s + 15.0)
    return round(snapped_s, 2), round(snapped_e, 2)


def _extract_json_array(raw: str) -> list[dict[str, Any]]:
    cleaned = raw.strip()
    if "```" in cleaned:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
        if m:
            cleaned = m.group(1).strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    obj = json.loads(cleaned)
    if isinstance(obj, dict) and "clips" in obj:
        return obj["clips"]
    raise ValueError("LLM response did not contain a JSON array of clips.")


def analyze_with_llm(
    transcript: dict[str, Any],
    settings: dict[str, Any],
    audio_energy: list[float],
    visual_energy: list[float],
    min_duration: float = 15.0,
    max_duration: float = 55.0,
    max_clips: int = 6,
    topic_prompt: str = "",
) -> tuple[list[dict[str, Any]], str, str | None]:
    """
    Use configured LLM provider (Gemini / OpenAI / Groq / Anthropic / OpenAI-compatible)
    for deep semantic viral moment detection, with graceful fallback to local AI.
    Returns (clips, provider_used, warning_message).
    """
    provider = (settings.get("llm_provider") or "local").lower()
    api_key = (settings.get("llm_api_key") or "").strip()
    model = (settings.get("llm_model") or "").strip()
    base_url = (settings.get("llm_base_url") or "").strip()

    if provider == "local" or (provider != "openai_compat" and not api_key):
        clips = analyze_local_virality(
            transcript, audio_energy, visual_energy,
            min_duration, max_duration, max_clips, topic_prompt,
        )
        return clips, "local_multimodal_ai", None

    segments = transcript.get("segments") or []
    words = transcript.get("words") or []
    duration = float(transcript.get("duration") or 0.0)
    if not segments:
        clips = analyze_local_virality(
            transcript, audio_energy, visual_energy,
            min_duration, max_duration, max_clips, topic_prompt,
        )
        return clips, "local_multimodal_ai", "No speech segments found for LLM; used visual/audio AI."

    # Compact timestamped transcript for LLM context
    lines = []
    for seg in segments:
        ae = _avg_bin(audio_energy, seg["start"], seg["end"], 0.5)
        peak_tag = " [HIGH ENERGY]" if ae >= 0.72 else ""
        lines.append(f"[{seg['start']:.2f}-{seg['end']:.2f}]{peak_tag} {seg['text']}")
    transcript_block = "\n".join(lines)[:45000]

    focus_instruction = f"\nUSER FOCUS PROMPT: {topic_prompt.strip()}" if topic_prompt.strip() else ""
    prompt = f"""You are an elite short-form viral video editor (like OpusClip's Virality AI).
Analyze the timestamped video transcript below (total duration: {duration:.1f}s) and extract up to {max_clips} of the strongest standalone viral clips for TikTok / YouTube Shorts / Instagram Reels.

RULES:
- Each clip MUST be between {min_duration:.0f}s and {max_duration:.0f}s long (unless total video is shorter).
- Start on a strong hook and end on a complete, satisfying thought or punchline.
- Do NOT overlap clips significantly.
- Return ONLY a valid JSON array (no markdown outside JSON) where each item has:
  - "title": catchy 4-8 word viral title
  - "start": float start time in seconds
  - "end": float end time in seconds
  - "hook_line": exact opening hook phrase
  - "score": integer 0-99 overall virality score
  - "subscores": {{"hook": 0-99, "flow": 0-99, "value": 0-99, "engagement": 0-99}}
  - "reason": 1-2 crisp sentences explaining why this clip will perform well
  - "hashtags": array of 3-5 hashtags like ["#shorts", "#creator"]
{focus_instruction}

TRANSCRIPT:
{transcript_block}
"""

    try:
        raw_text = ""
        with httpx.Client(timeout=60.0) as client:
            if provider == "gemini":
                m = model or "gemini-2.5-flash"
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
                resp = client.post(url, json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"},
                })
                resp.raise_for_status()
                raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            elif provider == "anthropic":
                m = model or "claude-3-5-sonnet-latest"
                resp = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": m,
                        "max_tokens": 2500,
                        "temperature": 0.3,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                resp.raise_for_status()
                raw_text = resp.json()["content"][0]["text"]
            else:
                # OpenAI, Groq, or OpenAI-compatible (e.g. Ollama / LM Studio)
                if provider == "groq":
                    endpoint = "https://api.groq.com/openai/v1/chat/completions"
                    m = model or "llama-3.3-70b-versatile"
                elif provider == "openai_compat":
                    endpoint = (base_url.rstrip("/") or "http://localhost:11434/v1") + "/chat/completions"
                    m = model or "llama3.1"
                else:
                    endpoint = "https://api.openai.com/v1/chat/completions"
                    m = model or "gpt-4o-mini"
                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                resp = client.post(
                    endpoint,
                    headers=headers,
                    json={
                        "model": m,
                        "temperature": 0.3,
                        "messages": [
                            {"role": "system", "content": "Return only valid JSON."},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                raw_text = resp.json()["choices"][0]["message"]["content"]

        parsed = _extract_json_array(raw_text)
        clips: list[dict[str, Any]] = []
        for item in parsed[:max_clips]:
            s_raw = float(item.get("start", 0.0))
            e_raw = float(item.get("end", s_raw + 20.0))
            s, e = _snap_to_words(words, s_raw, e_raw, duration)
            if e <= s:
                continue
            sub = item.get("subscores") or {}
            clip_words = [w["word"] for w in words if w["end"] > s and w["start"] < e]
            clips.append({
                "id": uuid.uuid4().hex[:8],
                "title": str(item.get("title") or "Viral Highlight")[:90],
                "hook_line": str(item.get("hook_line") or " ".join(clip_words[:10])),
                "start": s,
                "end": e,
                "score": int(max(1, min(99, int(item.get("score", 85))))),
                "subscores": {
                    "hook": int(sub.get("hook", 84)),
                    "flow": int(sub.get("flow", 82)),
                    "value": int(sub.get("value", 85)),
                    "engagement": int(sub.get("engagement", 83)),
                },
                "reason": str(item.get("reason") or "High-impact moment identified by LLM."),
                "hashtags": list(item.get("hashtags") or ["#shorts", "#viral"]),
                "text": " ".join(clip_words),
                "source": f"llm:{provider}",
            })
        if clips:
            clips.sort(key=lambda c: c["score"], reverse=True)
            return clips, f"llm:{provider}", None
        raise ValueError("LLM returned 0 usable clips.")
    except Exception as exc:
        fallback = analyze_local_virality(
            transcript, audio_energy, visual_energy,
            min_duration, max_duration, max_clips, topic_prompt,
        )
        return fallback, "local_multimodal_ai", f"LLM call failed ({exc}); fell back to Local Multimodal AI."


def run_ai_analysis(
    video_path: Path,
    wav_path: Path,
    transcript: dict[str, Any],
    settings: dict[str, Any],
    min_duration: float = 15.0,
    max_duration: float = 55.0,
    max_clips: int = 6,
    topic_prompt: str = "",
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    if progress_cb:
        progress_cb(65, "Analyzing vocal energy & pacing...")
    audio_energy = compute_audio_energy(wav_path)

    if progress_cb:
        progress_cb(74, "Scanning visual motion & scene dynamics...")
    visual_energy = compute_visual_dynamics(video_path)

    if progress_cb:
        prov = settings.get("llm_provider") or "local"
        progress_cb(84, f"Scoring viral hooks & moments ({prov} AI)...")

    clips, provider_used, warning = analyze_with_llm(
        transcript=transcript,
        settings=settings,
        audio_energy=audio_energy,
        visual_energy=visual_energy,
        min_duration=min_duration,
        max_duration=max_duration,
        max_clips=max_clips,
        topic_prompt=topic_prompt,
    )
    return {
        "clips": clips,
        "audio_energy": audio_energy,
        "visual_energy": visual_energy,
        "provider_used": provider_used,
        "warning": warning,
    }

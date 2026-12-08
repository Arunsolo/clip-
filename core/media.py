"""Media inspection, downloading, audio extraction, and demo generation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable


def run_cmd(cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def probe_media(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = run_cmd(cmd, timeout=30)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    fmt = data.get("format", {})
    streams = data.get("streams", [])
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not vstream:
        raise RuntimeError("No video stream found in file.")

    fps = 30.0
    rate_str = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "30/1"
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        if float(den) > 0:
            fps = round(float(num) / float(den), 3)
    else:
        fps = float(rate_str)

    duration = float(fmt.get("duration") or vstream.get("duration") or 0.0)
    return {
        "duration": round(duration, 3),
        "width": int(vstream.get("width", 1280)),
        "height": int(vstream.get("height", 720)),
        "fps": fps,
        "video_codec": vstream.get("codec_name", ""),
        "has_audio": astream is not None,
        "audio_codec": astream.get("codec_name", "") if astream else None,
        "size_bytes": int(fmt.get("size") or video_path.stat().st_size),
    }


def extract_audio_wav(video_path: Path, wav_path: Path) -> bool:
    """Extract 16kHz mono PCM WAV for Whisper and RMS audio energy analysis."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    res = run_cmd(cmd, timeout=300)
    return res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 44


def extract_thumbnail(video_path: Path, thumb_path: Path, timestamp: float = 2.0) -> bool:
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{max(0.0, timestamp):.2f}",
        "-i", str(video_path),
        "-vframes", "1",
        "-vf", "scale=640:-2",
        "-q:v", "3",
        str(thumb_path),
    ]
    res = run_cmd(cmd, timeout=30)
    if not thumb_path.exists():
        # Retry at 0.0s for very short videos
        cmd[3] = "0.00"
        res = run_cmd(cmd, timeout=30)
    return res.returncode == 0 and thumb_path.exists()


def download_video_url(
    url: str,
    dest_dir: Path,
    progress_cb: Callable[[int, str], None] | None = None,
) -> tuple[Path, str]:
    """Download video via yt-dlp into dest_dir and return (video_path, title)."""
    if progress_cb:
        progress_cb(5, "Fetching video metadata...")

    info_cmd = [
        "yt-dlp",
        "--no-playlist",
        "--dump-single-json",
        "--no-warnings",
        url,
    ]
    info_res = run_cmd(info_cmd, timeout=60)
    title = "Imported Video"
    if info_res.returncode == 0 and info_res.stdout.strip():
        try:
            meta = json.loads(info_res.stdout)
            title = meta.get("title") or title
        except Exception:
            pass

    if progress_cb:
        progress_cb(12, f"Downloading: {title[:50]}...")

    out_template = str(dest_dir / "source.%(ext)s")
    dl_cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*+ba/b",
        "--merge-output-format", "mp4",
        "-o", out_template,
        "--no-warnings",
        url,
    ]
    res = run_cmd(dl_cmd, timeout=600)
    if res.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {res.stderr.strip() or res.stdout.strip()}")

    candidates = [
        p for p in dest_dir.glob("source.*")
        if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}
    ]
    if not candidates:
        raise RuntimeError("Download finished but no video file was produced.")
    video_path = candidates[0]
    if video_path.suffix.lower() != ".mp4":
        mp4_path = dest_dir / "source.mp4"
        conv = run_cmd([
            "ffmpeg", "-y", "-i", str(video_path),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k",
            str(mp4_path),
        ], timeout=300)
        if conv.returncode == 0 and mp4_path.exists():
            video_path.unlink(missing_ok=True)
            video_path = mp4_path

    return video_path, title


def generate_demo_video(dest_dir: Path) -> tuple[Path, str]:
    """Generate a realistic 55-second spoken-word podcast/creator demo MP4 locally."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    narration_wav = dest_dir / "demo_voice.wav"
    video_path = dest_dir / "source.mp4"

    script = (
        "Most creators spend ten hours editing a single podcast, and that is the biggest mistake they make. "
        "Here is the three step framework that actually gets millions of views on short form video. "
        "First, your opening three seconds must break a pattern or ask a bold question. "
        "Never start with hey guys welcome back to my channel. People scroll away instantly! "
        "Second, keep your pacing tight with dynamic captions and visual movement so retention stays above seventy percent. "
        "Look at why top channels win: they turn one long conversation into six punchy standalone stories. "
        "Finally, end with a clear payoff or contrarian takeaway that makes viewers share the clip with a friend. "
        "Stop guessing what goes viral and let AI find the highest energy moments in your footage."
    )

    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$synth.Rate = 1; "
        f"$synth.SetOutputToWaveFile('{str(narration_wav).replace(chr(39), chr(39)*2)}'); "
        f"$synth.Speak('{script.replace(chr(39), chr(39)*2)}'); "
        "$synth.Dispose()"
    )
    tts_res = run_cmd(["powershell", "-NoProfile", "-Command", ps_script], timeout=60)
    if tts_res.returncode != 0 or not narration_wav.exists() or narration_wav.stat().st_size < 1000:
        # Fallback if Windows Speech TTS is unavailable in restricted environments
        fallback_audio = run_cmd([
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", "aevalsrc=0.25*sin(2*PI*220*t)*sin(2*PI*2*t)+0.15*sin(2*PI*330*t):d=36:s=16000",
            "-ac", "1", "-ar", "16000",
            str(narration_wav),
        ], timeout=60)
        if fallback_audio.returncode != 0 or not narration_wav.exists():
            raise RuntimeError(f"Could not synthesize demo audio: {tts_res.stderr}")

    # Create a dynamic 1280x720 video with animated gradient/waveform + moving speaker card
    filter_complex = (
        "[0:a]showwaves=s=1280x180:mode=cline:rate=30:colors=0x22d3ee|0xa855f7[waves];"
        "color=c=0x0b1020:s=1280x720:r=30[bg];"
        "[bg]drawbox=x=140:y=110:w=1000:h=420:color=0x161f38@0.9:t=fill,"
        "drawbox=x=140:y=110:w=1000:h=420:color=0x38bdf8@0.35:t=2,"
        "drawbox=x='540+180*sin(t*0.7)':y=200:w=180:h=180:color=0x6366f1@0.85:t=fill,"
        "drawbox=x='575+180*sin(t*0.7)':y=245:w=110:h=110:color=0x22d3ee@0.95:t=fill[stage];"
        "[stage][waves]overlay=0:540:shortest=1[v]"
    )
    cmd = [
        "ffmpeg", "-y",
        "-i", str(narration_wav),
        "-filter_complex", filter_complex,
        "-map", "[v]",
        "-map", "0:a",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest",
        str(video_path),
    ]
    vid_res = run_cmd(cmd, timeout=120)
    narration_wav.unlink(missing_ok=True)
    if vid_res.returncode != 0 or not video_path.exists():
        raise RuntimeError(f"Failed to render demo video: {vid_res.stderr}")

    return video_path, "Creator Growth Playbook (AI Demo)"

"""ClipForge AI — Starlette + Uvicorn backend server."""

from __future__ import annotations

import shutil
import threading
import traceback
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from core.captions import CAPTION_PRESETS
from core.exporter import render_clip_mp4
from core.media import (
    download_video_url,
    extract_audio_wav,
    extract_thumbnail,
    generate_demo_video,
    probe_media,
)
from core.reframe import compute_reframe_track
from core.storage import (
    BASE_DIR,
    delete_project,
    ensure_dirs,
    list_projects,
    load_project,
    load_settings,
    mask_settings,
    new_project_id,
    project_dir,
    save_project,
    save_settings,
    slugify,
    utc_now_iso,
)
from core.transcriber import export_srt, export_vtt, transcribe_audio
from core.virality_ai import analyze_with_llm, run_ai_analysis

STATIC_DIR = BASE_DIR / "static"


def _update_job(pid: str, **fields: Any) -> dict[str, Any] | None:
    proj = load_project(pid)
    if not proj:
        return None
    proj.update(fields)
    return save_project(proj)


def _run_pipeline(pid: str, source_mode: str, source_payload: str | Path, options: dict[str, Any]) -> None:
    pdir = project_dir(pid)
    try:
        def progress(pct: int, stage: str) -> None:
            _update_job(pid, progress=pct, stage=stage, status="processing")

        # 1. Obtain source.mp4
        video_path = pdir / "source.mp4"
        if source_mode == "url":
            downloaded, title = download_video_url(str(source_payload), pdir, progress_cb=progress)
            video_path = downloaded
            _update_job(pid, title=title)
        elif source_mode == "demo":
            progress(10, "Synthesizing AI demo video & voiceover...")
            video_path, title = generate_demo_video(pdir)
            _update_job(pid, title=title)
        else:
            progress(10, "Inspecting uploaded video...")

        # 2. Probe media + thumbnail + audio wav
        progress(18, "Probing video streams & generating thumbnail...")
        media_info = probe_media(video_path)
        extract_thumbnail(video_path, pdir / "thumb.jpg", timestamp=min(2.5, media_info["duration"] * 0.25))
        wav_path = pdir / "audio.wav"
        has_wav = extract_audio_wav(video_path, wav_path) if media_info["has_audio"] else False
        _update_job(pid, media=media_info)

        # 3. Transcribe with faster-whisper
        settings = load_settings()
        whisper_model = options.get("whisper_model") or settings.get("whisper_model") or "base"
        language = options.get("language") or "auto"
        if has_wav:
            transcript = transcribe_audio(
                wav_path,
                model_size=whisper_model,
                language=language,
                progress_cb=progress,
            )
        else:
            transcript = {
                "language": "none",
                "language_probability": 1.0,
                "duration": media_info["duration"],
                "text": "",
                "segments": [],
                "words": [],
            }

        # 4. Run Virality AI
        min_dur = float(options.get("min_duration") or settings.get("default_min_duration") or 15)
        max_dur = float(options.get("max_duration") or settings.get("default_max_duration") or 55)
        max_clips = int(options.get("max_clips") or settings.get("default_max_clips") or 6)
        topic_prompt = str(options.get("topic_prompt") or "")

        ai_res = run_ai_analysis(
            video_path=video_path,
            wav_path=wav_path,
            transcript=transcript,
            settings=settings,
            min_duration=min_dur,
            max_duration=max_dur,
            max_clips=max_clips,
            topic_prompt=topic_prompt,
            progress_cb=progress,
        )

        # 5. Compute smart face/subject reframe track for top clips
        clips = ai_res["clips"]
        for idx, clip in enumerate(clips):
            pct = 90 + int(((idx + 1) / max(1, len(clips))) * 8)
            progress(pct, f"Computing smart reframe track ({idx + 1}/{len(clips)})...")
            clip["reframe_track"] = compute_reframe_track(video_path, clip["start"], clip["end"])

        _update_job(
            pid,
            status="ready",
            progress=100,
            stage="Analysis complete",
            error=None,
            warning=ai_res.get("warning"),
            ai_provider_used=ai_res["provider_used"],
            transcript=transcript,
            audio_energy=ai_res["audio_energy"],
            visual_energy=ai_res["visual_energy"],
            clips=clips,
            analysis_options={
                "min_duration": min_dur,
                "max_duration": max_dur,
                "max_clips": max_clips,
                "topic_prompt": topic_prompt,
                "whisper_model": whisper_model,
            },
        )
    except Exception as exc:
        traceback.print_exc()
        _update_job(
            pid,
            status="error",
            stage="Failed",
            error=str(exc),
        )


def _start_thread(fn, *args) -> None:
    t = threading.Thread(target=fn, args=args, daemon=True)
    t.start()


async def api_health(request: Request) -> JSONResponse:
    return JSONResponse({
        "ok": True,
        "app": "ClipForge AI",
        "caption_presets": {k: v["name"] for k, v in CAPTION_PRESETS.items()},
    })


async def api_get_settings(request: Request) -> JSONResponse:
    return JSONResponse(mask_settings(load_settings()))


async def api_save_settings(request: Request) -> JSONResponse:
    body = await request.json()
    saved = save_settings(body)
    return JSONResponse(mask_settings(saved))


async def api_list_projects(request: Request) -> JSONResponse:
    return JSONResponse({"projects": list_projects()})


async def api_get_project(request: Request) -> JSONResponse:
    pid = request.path_params["pid"]
    proj = load_project(pid)
    if not proj:
        return JSONResponse({"error": "Project not found"}, status_code=404)
    return JSONResponse(proj)


async def api_delete_project(request: Request) -> JSONResponse:
    pid = request.path_params["pid"]
    ok = delete_project(pid)
    if not ok:
        return JSONResponse({"error": "Project not found"}, status_code=404)
    return JSONResponse({"deleted": pid})


async def api_upload_project(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "file"):
        return JSONResponse({"error": "Missing video file"}, status_code=400)

    pid = new_project_id()
    pdir = project_dir(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "exports").mkdir(exist_ok=True)

    raw_name = getattr(upload, "filename", None) or "upload.mp4"
    suffix = Path(raw_name).suffix.lower() or ".mp4"
    dest_path = pdir / f"raw{suffix}"
    with dest_path.open("wb") as f:
        shutil.copyfileobj(upload.file, f)

    final_mp4 = pdir / "source.mp4"
    if suffix == ".mp4":
        dest_path.replace(final_mp4)
    else:
        # Remux/transcode non-mp4 upload to clean mp4
        from core.media import run_cmd
        res = run_cmd([
            "ffmpeg", "-y", "-i", str(dest_path),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k",
            str(final_mp4),
        ], timeout=600)
        dest_path.unlink(missing_ok=True)
        if res.returncode != 0 or not final_mp4.exists():
            shutil.rmtree(pdir, ignore_errors=True)
            return JSONResponse({"error": f"Failed to process uploaded format: {res.stderr[-300:]}"}, status_code=400)

    options = {
        "min_duration": form.get("min_duration") or 15,
        "max_duration": form.get("max_duration") or 55,
        "max_clips": form.get("max_clips") or 6,
        "topic_prompt": form.get("topic_prompt") or "",
        "whisper_model": form.get("whisper_model") or "base",
        "language": form.get("language") or "auto",
    }

    title = Path(raw_name).stem.replace("_", " ").replace("-", " ").strip() or "Uploaded Video"
    project = {
        "id": pid,
        "title": title,
        "source_type": "upload",
        "status": "processing",
        "progress": 5,
        "stage": "Queued for AI processing...",
        "created_at": utc_now_iso(),
        "media": {},
        "clips": [],
        "exports": {},
    }
    save_project(project)
    _start_thread(_run_pipeline, pid, "upload", final_mp4, options)
    return JSONResponse(project, status_code=201)


async def api_url_project(request: Request) -> JSONResponse:
    body = await request.json()
    url = (body.get("url") or "").strip()
    if not url or not url.startswith(("http://", "https://")):
        return JSONResponse({"error": "Please enter a valid http/https video URL."}, status_code=400)

    pid = new_project_id()
    pdir = project_dir(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "exports").mkdir(exist_ok=True)

    options = {
        "min_duration": body.get("min_duration", 15),
        "max_duration": body.get("max_duration", 55),
        "max_clips": body.get("max_clips", 6),
        "topic_prompt": body.get("topic_prompt", ""),
        "whisper_model": body.get("whisper_model", "base"),
        "language": body.get("language", "auto"),
    }
    project = {
        "id": pid,
        "title": "Downloading video...",
        "source_type": "url",
        "source_url": url,
        "status": "processing",
        "progress": 3,
        "stage": "Connecting to video source...",
        "created_at": utc_now_iso(),
        "media": {},
        "clips": [],
        "exports": {},
    }
    save_project(project)
    _start_thread(_run_pipeline, pid, "url", url, options)
    return JSONResponse(project, status_code=201)


async def api_demo_project(request: Request) -> JSONResponse:
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    pid = new_project_id()
    pdir = project_dir(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "exports").mkdir(exist_ok=True)

    options = {
        "min_duration": body.get("min_duration", 12),
        "max_duration": body.get("max_duration", 32),
        "max_clips": body.get("max_clips", 4),
        "topic_prompt": body.get("topic_prompt", ""),
        "whisper_model": body.get("whisper_model", "base"),
    }
    project = {
        "id": pid,
        "title": "Creator Growth Playbook (AI Demo)",
        "source_type": "demo",
        "status": "processing",
        "progress": 4,
        "stage": "Generating AI demo footage...",
        "created_at": utc_now_iso(),
        "media": {},
        "clips": [],
        "exports": {},
    }
    save_project(project)
    _start_thread(_run_pipeline, pid, "demo", "", options)
    return JSONResponse(project, status_code=201)


async def api_reanalyze(request: Request) -> JSONResponse:
    pid = request.path_params["pid"]
    proj = load_project(pid)
    if not proj:
        return JSONResponse({"error": "Project not found"}, status_code=404)
    if not proj.get("transcript"):
        return JSONResponse({"error": "Project has no transcript yet"}, status_code=400)

    body = await request.json()
    settings = load_settings()
    min_dur = float(body.get("min_duration", proj.get("analysis_options", {}).get("min_duration", 15)))
    max_dur = float(body.get("max_duration", proj.get("analysis_options", {}).get("max_duration", 55)))
    max_clips = int(body.get("max_clips", proj.get("analysis_options", {}).get("max_clips", 6)))
    topic_prompt = str(body.get("topic_prompt", ""))

    pdir = project_dir(pid)
    video_path = pdir / "source.mp4"
    clips, provider_used, warning = analyze_with_llm(
        transcript=proj["transcript"],
        settings=settings,
        audio_energy=proj.get("audio_energy") or [],
        visual_energy=proj.get("visual_energy") or [],
        min_duration=min_dur,
        max_duration=max_dur,
        max_clips=max_clips,
        topic_prompt=topic_prompt,
    )
    for clip in clips:
        clip["reframe_track"] = compute_reframe_track(video_path, clip["start"], clip["end"])

    proj["clips"] = clips
    proj["ai_provider_used"] = provider_used
    proj["warning"] = warning
    proj["analysis_options"] = {
        **(proj.get("analysis_options") or {}),
        "min_duration": min_dur,
        "max_duration": max_dur,
        "max_clips": max_clips,
        "topic_prompt": topic_prompt,
    }
    save_project(proj)
    return JSONResponse(proj)


async def api_create_clip(request: Request) -> JSONResponse:
    pid = request.path_params["pid"]
    proj = load_project(pid)
    if not proj:
        return JSONResponse({"error": "Project not found"}, status_code=404)
    body = await request.json()
    duration = float(proj.get("media", {}).get("duration", 0))
    start = max(0.0, float(body.get("start", 0)))
    end = min(duration or 99999, float(body.get("end", start + 20)))
    if end - start < 2.0:
        return JSONResponse({"error": "Clip must be at least 2 seconds long."}, status_code=400)

    words = proj.get("transcript", {}).get("words", [])
    clip_words = [w["word"] for w in words if w["end"] > start and w["start"] < end]
    pdir = project_dir(pid)
    track = compute_reframe_track(pdir / "source.mp4", start, end)
    new_clip = {
        "id": uuid.uuid4().hex[:8],
        "title": (body.get("title") or "Custom Highlight").strip()[:90],
        "hook_line": " ".join(clip_words[:10]) if clip_words else "Custom selection",
        "start": round(start, 2),
        "end": round(end, 2),
        "score": 88,
        "subscores": {"hook": 86, "flow": 88, "value": 87, "engagement": 89},
        "reason": "Manually curated clip from transcript timeline.",
        "hashtags": ["#shorts", "#highlight"],
        "text": " ".join(clip_words),
        "source": "manual",
        "reframe_track": track,
    }
    proj.setdefault("clips", []).insert(0, new_clip)
    save_project(proj)
    return JSONResponse(new_clip, status_code=201)


async def api_update_clip(request: Request) -> JSONResponse:
    pid = request.path_params["pid"]
    cid = request.path_params["cid"]
    proj = load_project(pid)
    if not proj:
        return JSONResponse({"error": "Project not found"}, status_code=404)
    clip = next((c for c in proj.get("clips", []) if c["id"] == cid), None)
    if not clip:
        return JSONResponse({"error": "Clip not found"}, status_code=404)

    body = await request.json()
    duration = float(proj.get("media", {}).get("duration", 0))
    timing_changed = False
    if "start" in body:
        clip["start"] = round(max(0.0, float(body["start"])), 2)
        timing_changed = True
    if "end" in body:
        clip["end"] = round(min(duration or 99999, float(body["end"])), 2)
        timing_changed = True
    if clip["end"] <= clip["start"] + 1.0:
        clip["end"] = round(clip["start"] + 2.0, 2)
    if "title" in body:
        clip["title"] = str(body["title"]).strip()[:100]
    if "hashtags" in body and isinstance(body["hashtags"], list):
        clip["hashtags"] = [str(h) for h in body["hashtags"][:8]]

    if timing_changed:
        words = proj.get("transcript", {}).get("words", [])
        clip_words = [w["word"] for w in words if w["end"] > clip["start"] and w["start"] < clip["end"]]
        clip["text"] = " ".join(clip_words)
        clip["reframe_track"] = compute_reframe_track(project_dir(pid) / "source.mp4", clip["start"], clip["end"])

    save_project(proj)
    return JSONResponse(clip)


async def api_delete_clip(request: Request) -> JSONResponse:
    pid = request.path_params["pid"]
    cid = request.path_params["cid"]
    proj = load_project(pid)
    if not proj:
        return JSONResponse({"error": "Project not found"}, status_code=404)
    before = len(proj.get("clips", []))
    proj["clips"] = [c for c in proj.get("clips", []) if c["id"] != cid]
    if len(proj["clips"]) == before:
        return JSONResponse({"error": "Clip not found"}, status_code=404)
    save_project(proj)
    return JSONResponse({"deleted": cid})


async def api_edit_word(request: Request) -> JSONResponse:
    pid = request.path_params["pid"]
    proj = load_project(pid)
    if not proj:
        return JSONResponse({"error": "Project not found"}, status_code=404)
    body = await request.json()
    word_id = int(body.get("id", -1))
    new_word = str(body.get("word", "")).strip()
    if not new_word:
        return JSONResponse({"error": "Word cannot be empty"}, status_code=400)

    words = proj.get("transcript", {}).get("words", [])
    target = next((w for w in words if w["id"] == word_id), None)
    if not target:
        return JSONResponse({"error": "Word not found"}, status_code=404)
    target["word"] = new_word
    proj["transcript"]["text"] = " ".join(w["word"] for w in words)
    save_project(proj)
    return JSONResponse(target)


async def api_export_clip(request: Request) -> JSONResponse:
    pid = request.path_params["pid"]
    cid = request.path_params["cid"]
    proj = load_project(pid)
    if not proj:
        return JSONResponse({"error": "Project not found"}, status_code=404)
    clip = next((c for c in proj.get("clips", []) if c["id"] == cid), None)
    if not clip:
        return JSONResponse({"error": "Clip not found"}, status_code=404)

    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    aspect = body.get("aspect", "9:16_track")
    caption_preset = body.get("caption_preset", "opus_pop")
    caption_position = body.get("caption_position", "lower")
    font_scale = float(body.get("font_scale", 1.0))

    pdir = project_dir(pid)
    out_path = render_clip_mp4(
        source_video=pdir / "source.mp4",
        media_info=proj.get("media", {}),
        words=proj.get("transcript", {}).get("words", []),
        clip=clip,
        export_dir=pdir / "exports",
        aspect=aspect,
        caption_preset=caption_preset,
        caption_position=caption_position,
        font_scale=font_scale,
    )
    export_meta = {
        "filename": out_path.name,
        "url": f"/api/projects/{pid}/exports/{out_path.name}",
        "download_name": f"{slugify(clip.get('title', 'clip'))}_{aspect.replace(':', 'x')}.mp4",
        "aspect": aspect,
        "caption_preset": caption_preset,
        "size_bytes": out_path.stat().st_size,
        "created_at": utc_now_iso(),
    }
    clip["last_export"] = export_meta
    proj.setdefault("exports", {})[out_path.name] = export_meta
    save_project(proj)
    return JSONResponse(export_meta)


async def api_media(request: Request) -> Response:
    pid = request.path_params["pid"]
    p = project_dir(pid) / "source.mp4"
    if not p.exists():
        return JSONResponse({"error": "Video not found"}, status_code=404)
    return FileResponse(p, media_type="video/mp4")


async def api_thumb(request: Request) -> Response:
    pid = request.path_params["pid"]
    p = project_dir(pid) / "thumb.jpg"
    if not p.exists():
        return JSONResponse({"error": "Thumbnail not found"}, status_code=404)
    return FileResponse(p, media_type="image/jpeg")


async def api_download_export(request: Request) -> Response:
    pid = request.path_params["pid"]
    filename = Path(request.path_params["filename"]).name
    p = project_dir(pid) / "exports" / filename
    if not p.exists():
        return JSONResponse({"error": "Export not found"}, status_code=404)
    dl = request.query_params.get("download")
    headers = {}
    if dl:
        headers["Content-Disposition"] = f'attachment; filename="{dl}"'
    return FileResponse(p, media_type="video/mp4", headers=headers)


async def api_subtitles(request: Request) -> Response:
    pid = request.path_params["pid"]
    cid = request.path_params["cid"]
    fmt = request.query_params.get("format", "srt").lower()
    proj = load_project(pid)
    if not proj:
        return JSONResponse({"error": "Project not found"}, status_code=404)
    words = proj.get("transcript", {}).get("words", [])
    if cid == "full":
        start, end = 0.0, None
        fname = slugify(proj.get("title", "transcript"))
    else:
        clip = next((c for c in proj.get("clips", []) if c["id"] == cid), None)
        if not clip:
            return JSONResponse({"error": "Clip not found"}, status_code=404)
        start, end = float(clip["start"]), float(clip["end"])
        fname = slugify(clip.get("title", "clip"))

    if fmt == "vtt":
        content = export_vtt(words, start, end)
        return PlainTextResponse(
            content,
            media_type="text/vtt",
            headers={"Content-Disposition": f'attachment; filename="{fname}.vtt"'},
        )
    content = export_srt(words, start, end)
    return PlainTextResponse(
        content,
        media_type="application/x-subrip",
        headers={"Content-Disposition": f'attachment; filename="{fname}.srt"'},
    )


async def index_page(request: Request) -> Response:
    return FileResponse(STATIC_DIR / "index.html")


ensure_dirs()

routes = [
    Route("/", index_page),
    Route("/api/health", api_health),
    Route("/api/settings", api_get_settings, methods=["GET"]),
    Route("/api/settings", api_save_settings, methods=["POST"]),
    Route("/api/projects", api_list_projects, methods=["GET"]),
    Route("/api/projects/upload", api_upload_project, methods=["POST"]),
    Route("/api/projects/url", api_url_project, methods=["POST"]),
    Route("/api/projects/demo", api_demo_project, methods=["POST"]),
    Route("/api/projects/{pid}", api_get_project, methods=["GET"]),
    Route("/api/projects/{pid}", api_delete_project, methods=["DELETE"]),
    Route("/api/projects/{pid}/reanalyze", api_reanalyze, methods=["POST"]),
    Route("/api/projects/{pid}/clips", api_create_clip, methods=["POST"]),
    Route("/api/projects/{pid}/clips/{cid}", api_update_clip, methods=["PATCH"]),
    Route("/api/projects/{pid}/clips/{cid}", api_delete_clip, methods=["DELETE"]),
    Route("/api/projects/{pid}/clips/{cid}/export", api_export_clip, methods=["POST"]),
    Route("/api/projects/{pid}/transcript/word", api_edit_word, methods=["PATCH"]),
    Route("/api/projects/{pid}/media", api_media, methods=["GET"]),
    Route("/api/projects/{pid}/thumb", api_thumb, methods=["GET"]),
    Route("/api/projects/{pid}/exports/{filename}", api_download_export, methods=["GET"]),
    Route("/api/projects/{pid}/subtitles/{cid}", api_subtitles, methods=["GET"]),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")

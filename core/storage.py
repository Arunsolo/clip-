"""Project storage, settings persistence, and path helpers for ClipForge AI."""

from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROJECTS_DIR = DATA_DIR / "projects"
MODELS_DIR = DATA_DIR / "models"
SETTINGS_FILE = DATA_DIR / "settings.json"

_LOCK = threading.RLock()

DEFAULT_SETTINGS: dict[str, Any] = {
    "llm_provider": "local",  # local | gemini | openai | groq | anthropic | openai_compat
    "llm_model": "",
    "llm_api_key": "",
    "llm_base_url": "",
    "whisper_model": "base",
    "default_aspect": "9:16_track",
    "default_caption_preset": "opus_pop",
    "default_min_duration": 15,
    "default_max_duration": 55,
    "default_max_clips": 6,
}


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def slugify(text: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", text.strip()).strip("-_")
    return (cleaned[:max_len] or "clip").lower()


def new_project_id() -> str:
    return uuid.uuid4().hex[:12]


def project_dir(project_id: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", project_id):
        raise ValueError("Invalid project id")
    return PROJECTS_DIR / project_id


def load_settings() -> dict[str, Any]:
    ensure_dirs()
    with _LOCK:
        if not SETTINGS_FILE.exists():
            return dict(DEFAULT_SETTINGS)
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            merged = dict(DEFAULT_SETTINGS)
            merged.update(data)
            return merged
        except Exception:
            return dict(DEFAULT_SETTINGS)


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    ensure_dirs()
    with _LOCK:
        current = load_settings()
        for k, v in updates.items():
            if k in DEFAULT_SETTINGS:
                # Keep existing API key if masked placeholder was sent back
                if k == "llm_api_key" and isinstance(v, str) and v.startswith("••••"):
                    continue
                current[k] = v
        SETTINGS_FILE.write_text(json.dumps(current, indent=2), encoding="utf-8")
        return current


def mask_settings(settings: dict[str, Any]) -> dict[str, Any]:
    masked = dict(settings)
    key = masked.get("llm_api_key") or ""
    if key:
        masked["has_api_key"] = True
        masked["llm_api_key"] = "••••" + key[-4:] if len(key) > 4 else "••••"
    else:
        masked["has_api_key"] = False
    return masked


def save_project(project: dict[str, Any]) -> dict[str, Any]:
    ensure_dirs()
    pid = project["id"]
    pdir = project_dir(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "exports").mkdir(exist_ok=True)
    project["updated_at"] = utc_now_iso()
    with _LOCK:
        target = pdir / "project.json"
        tmp = pdir / "project.json.tmp"
        tmp.write_text(json.dumps(project, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
    return project


def load_project(project_id: str) -> dict[str, Any] | None:
    pdir = project_dir(project_id)
    target = pdir / "project.json"
    if not target.exists():
        return None
    with _LOCK:
        return json.loads(target.read_text(encoding="utf-8"))


def list_projects() -> list[dict[str, Any]]:
    ensure_dirs()
    items: list[dict[str, Any]] = []
    for sub in PROJECTS_DIR.iterdir():
        if not sub.is_dir():
            continue
        pfile = sub / "project.json"
        if not pfile.exists():
            continue
        try:
            data = json.loads(pfile.read_text(encoding="utf-8"))
            items.append({
                "id": data["id"],
                "title": data.get("title", "Untitled Project"),
                "source_type": data.get("source_type", "upload"),
                "status": data.get("status", "ready"),
                "progress": data.get("progress", 100),
                "stage": data.get("stage", ""),
                "duration": data.get("media", {}).get("duration", 0),
                "clip_count": len(data.get("clips", [])),
                "has_thumbnail": (sub / "thumb.jpg").exists(),
                "created_at": data.get("created_at"),
                "updated_at": data.get("updated_at"),
                "ai_provider_used": data.get("ai_provider_used", "local"),
            })
        except Exception:
            continue
    items.sort(key=lambda x: x.get("updated_at") or "", reverse=True)
    return items


def delete_project(project_id: str) -> bool:
    pdir = project_dir(project_id)
    if not pdir.exists():
        return False
    with _LOCK:
        shutil.rmtree(pdir, ignore_errors=True)
    return True

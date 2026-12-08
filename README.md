# ClipForge AI — Viral Video Clipping Studio

An OpusClip-style AI video clipping studio built with **Starlette**, **faster-whisper**, **OpenCV**, **FFmpeg**, and **yt-dlp**.

## Features
- **3 Ways to Import**: Drag & drop video upload, YouTube/video URL import (`yt-dlp`), or 1-click synthetic AI demo generator.
- **Word-Level AI Transcription**: Local `faster-whisper` (`tiny` / `base` / `small`) with exact word timestamps, clickable seek, inline typo editing, and `.srt` / `.vtt` export.
- **Hybrid Virality AI**:
  - **Local Multimodal AI (Offline, Zero API Key)**: Combines audio RMS vocal energy, OpenCV visual motion/scene dynamics, linguistic hook/value/emotion scoring, and custom topic prompts.
  - **Optional LLM Boost**: Connect **Gemini**, **OpenAI**, **Groq**, **Anthropic**, or **Ollama** in Settings (`⚙ AI & Model Settings`).
- **Smart Subject Reframe**: OpenCV motion + foreground saliency tracking smoothly pans 16:9 videos into **9:16 Vertical**, **9:16 Blur BG**, or **1:1 Square**.
- **Word-by-Word Animated Captions**: Real-time studio preview + FFmpeg burned-in `.ass` styles (`Opus Pop`, `Hormozi Gold`, `Clean Pill`, `Neon Pulse`).

## Run
```powershell
cd d:\Antigravity\clipforge
python server.py
```
Then open **http://127.0.0.1:8765**.

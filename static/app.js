(() => {
  const state = {
    projects: [],
    currentProject: null,
    selectedClipId: null,
    pollTimer: null,
    pendingFile: null,
    loopClip: true,
    rafId: null,
    rangeStart: null,
    rangeEnd: null,
    settings: null,
  };

  const $ = (id) => document.getElementById(id);

  function toast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove("show"), 3000);
  }

  function fmtTime(sec) {
    const s = Math.max(0, Number(sec || 0));
    const m = Math.floor(s / 60);
    const rem = Math.floor(s % 60);
    return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function switchView(viewId) {
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    $(viewId).classList.add("active");
    if (viewId !== "studioView") {
      pauseVideo();
    }
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  // ---------- Settings ----------
  async function loadSettings() {
    state.settings = await api("/api/settings");
    const provLabels = {
      local: "Local Multimodal AI",
      gemini: "Gemini AI + Local Audio/CV",
      openai: "OpenAI + Local Audio/CV",
      groq: "Groq + Local Audio/CV",
      anthropic: "Claude + Local Audio/CV",
      openai_compat: "Custom LLM + Local Audio/CV",
    };
    $("aiStatusText").textContent = provLabels[state.settings.llm_provider] || "Local Multimodal AI";
    $("optWhisper").value = state.settings.whisper_model || "base";
  }

  function syncSettingsModalFields() {
    const p = $("setProvider").value;
    $("setKeyRow").style.display = p === "local" ? "none" : "flex";
    $("setModelRow").style.display = p === "local" ? "none" : "flex";
    $("setBaseUrlRow").style.display = p === "openai_compat" ? "flex" : "none";
  }

  function openSettingsModal() {
    if (!state.settings) return;
    $("setProvider").value = state.settings.llm_provider || "local";
    $("setApiKey").value = state.settings.llm_api_key || "";
    $("setModel").value = state.settings.llm_model || "";
    $("setBaseUrl").value = state.settings.llm_base_url || "";
    $("setWhisper").value = state.settings.whisper_model || "base";
    syncSettingsModalFields();
    $("settingsModal").style.display = "grid";
  }

  // ---------- Project List ----------
  async function refreshProjects() {
    const data = await api("/api/projects");
    state.projects = data.projects || [];
    const list = $("projectList");
    list.innerHTML = "";
    if (state.projects.length === 0) {
      list.innerHTML = `<div class="hint-text" style="padding:8px;">No projects yet. Upload a video or try the 1-Click Demo!</div>`;
      return;
    }
    for (const p of state.projects) {
      const item = document.createElement("div");
      item.className = `project-item ${state.currentProject?.id === p.id ? "active" : ""}`;
      const thumbSrc = p.has_thumbnail ? `/api/projects/${p.id}/thumb` : "";
      const metaText =
        p.status === "processing"
          ? `${p.progress}% · processing`
          : p.status === "error"
          ? "Error"
          : `${p.clip_count} clips · ${fmtTime(p.duration)}`;
      item.innerHTML = `
        ${thumbSrc ? `<img class="project-thumb" src="${thumbSrc}" alt="" />` : `<div class="project-thumb"></div>`}
        <div class="project-info">
          <div class="project-title">${escapeHtml(p.title)}</div>
          <div class="project-meta"><span>${metaText}</span></div>
        </div>
        <button class="project-del" title="Delete project">✕</button>
      `;
      item.addEventListener("click", (e) => {
        if (e.target.closest(".project-del")) return;
        openProject(p.id);
      });
      item.querySelector(".project-del").addEventListener("click", async (e) => {
        e.stopPropagation();
        await api(`/api/projects/${p.id}`, { method: "DELETE" });
        if (state.currentProject?.id === p.id) {
          state.currentProject = null;
          switchView("ingestView");
        }
        refreshProjects();
        toast("Project deleted");
      });
      list.appendChild(item);
    }
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---------- Open & Poll Project ----------
  async function openProject(pid) {
    clearTimeout(state.pollTimer);
    const proj = await api(`/api/projects/${pid}`);
    state.currentProject = proj;
    refreshProjects();

    if (proj.status === "processing" || proj.status === "error") {
      renderProcessingView(proj);
      switchView("processingView");
      if (proj.status === "processing") {
        state.pollTimer = setTimeout(() => pollProject(pid), 1100);
      }
      return;
    }

    renderStudioView(proj);
    switchView("studioView");
  }

  async function pollProject(pid) {
    try {
      const proj = await api(`/api/projects/${pid}`);
      state.currentProject = proj;
      if (proj.status === "processing") {
        renderProcessingView(proj);
        state.pollTimer = setTimeout(() => pollProject(pid), 1100);
      } else if (proj.status === "error") {
        renderProcessingView(proj);
        refreshProjects();
      } else {
        refreshProjects();
        renderStudioView(proj);
        switchView("studioView");
        toast(`Ready! Found ${proj.clips?.length || 0} viral clips.`);
      }
    } catch (err) {
      state.pollTimer = setTimeout(() => pollProject(pid), 2000);
    }
  }

  function renderProcessingView(proj) {
    $("procTitle").textContent = proj.title || "Processing Video...";
    $("procStage").textContent = proj.stage || "Working...";
    const pct = Math.max(3, Math.min(100, Number(proj.progress || 0)));
    $("procBar").style.width = `${pct}%`;
    $("procPct").textContent = `${pct}%`;

    const steps = [$("ps-1"), $("ps-2"), $("ps-3"), $("ps-4")];
    steps.forEach((s) => s.classList.remove("active", "done"));
    if (pct >= 22) steps[0].classList.add("done"); else steps[0].classList.add("active");
    if (pct >= 62) steps[1].classList.add("done"); else if (pct >= 22) steps[1].classList.add("active");
    if (pct >= 88) steps[2].classList.add("done"); else if (pct >= 62) steps[2].classList.add("active");
    if (pct >= 100) steps[3].classList.add("done"); else if (pct >= 88) steps[3].classList.add("active");

    if (proj.status === "error") {
      $("procError").style.display = "block";
      $("procError").textContent = `Error: ${proj.error || "Unknown pipeline error"}`;
    } else {
      $("procError").style.display = "none";
    }
  }

  // ---------- Ingestion Actions ----------
  function getIngestOptions() {
    const [minD, maxD] = $("optDuration").value.split("-").map(Number);
    return {
      min_duration: minD,
      max_duration: maxD,
      max_clips: Number($("optMaxClips").value),
      whisper_model: $("optWhisper").value,
      topic_prompt: $("optPrompt").value.trim(),
    };
  }

  async function submitUpload() {
    if (!state.pendingFile) return;
    const opts = getIngestOptions();
    const fd = new FormData();
    fd.append("file", state.pendingFile);
    fd.append("min_duration", opts.min_duration);
    fd.append("max_duration", opts.max_duration);
    fd.append("max_clips", opts.max_clips);
    fd.append("whisper_model", opts.whisper_model);
    fd.append("topic_prompt", opts.topic_prompt);

    $("startUploadBtn").disabled = true;
    try {
      const proj = await api("/api/projects/upload", { method: "POST", body: fd });
      state.pendingFile = null;
      $("uploadActionRow").style.display = "none";
      $("dropzoneTitle").textContent = "Drag & drop a video file here, or click to browse";
      openProject(proj.id);
    } catch (err) {
      toast(err.message);
    } finally {
      $("startUploadBtn").disabled = false;
    }
  }

  async function submitUrl() {
    const url = $("videoUrlInput").value.trim();
    if (!url) return toast("Please paste a video URL first.");
    const opts = getIngestOptions();
    $("startUrlBtn").disabled = true;
    try {
      const proj = await api("/api/projects/url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url, ...opts }),
      });
      $("videoUrlInput").value = "";
      openProject(proj.id);
    } catch (err) {
      toast(err.message);
    } finally {
      $("startUrlBtn").disabled = false;
    }
  }

  async function submitDemo() {
    const opts = getIngestOptions();
    $("startDemoBtn").disabled = true;
    try {
      const proj = await api("/api/projects/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(opts),
      });
      openProject(proj.id);
    } catch (err) {
      toast(err.message);
    } finally {
      $("startDemoBtn").disabled = false;
    }
  }

  // ---------- Studio Workspace ----------
  function currentClip() {
    const clips = state.currentProject?.clips || [];
    return clips.find((c) => c.id === state.selectedClipId) || clips[0] || null;
  }

  function renderStudioView(proj) {
    $("studioProjectTitle").textContent = proj.title || "Untitled";
    const dur = fmtTime(proj.media?.duration || 0);
    const lang = (proj.transcript?.language || "en").toUpperCase();
    const prov = proj.ai_provider_used || "local_multimodal_ai";
    $("studioProjectMeta").textContent = `${dur} · Language: ${lang} · AI: ${prov}`;
    $("downloadFullSrtBtn").href = `/api/projects/${proj.id}/subtitles/full?format=srt`;
    $("reanalyzePrompt").value = proj.analysis_options?.topic_prompt || "";

    if (proj.warning) {
      $("studioWarning").style.display = "block";
      $("studioWarning").textContent = `⚠ ${proj.warning}`;
    } else {
      $("studioWarning").style.display = "none";
    }

    const clips = proj.clips || [];
    if (!clips.find((c) => c.id === state.selectedClipId)) {
      state.selectedClipId = clips[0]?.id || null;
    }

    // Load video stream
    const mediaUrl = `/api/projects/${proj.id}/media`;
    const mainVid = $("mainVideo");
    const blurVid = $("bgBlurVideo");
    if (mainVid.getAttribute("data-src") !== mediaUrl) {
      mainVid.src = mediaUrl;
      mainVid.setAttribute("data-src", mediaUrl);
      blurVid.src = mediaUrl;
    }

    renderClipsList();
    renderTranscript();
    selectClip(state.selectedClipId, false);
  }

  function renderClipsList() {
    const clips = state.currentProject?.clips || [];
    $("clipCountBadge").textContent = clips.length;
    const container = $("clipsList");
    container.innerHTML = "";
    if (!clips.length) {
      container.innerHTML = `<div class="hint-text" style="padding:10px;">No clips found. Use "+ Custom Clip" or re-score with a broader prompt.</div>`;
      return;
    }
    for (const c of clips) {
      const card = document.createElement("div");
      card.className = `clip-card ${c.id === state.selectedClipId ? "active" : ""}`;
      const sub = c.subscores || { hook: 80, flow: 80, value: 80, engagement: 80 };
      const scoreClass = c.score >= 80 ? "" : "mid";
      card.innerHTML = `
        <div class="clip-card-top">
          <div class="clip-card-title">${escapeHtml(c.title)}</div>
          <div class="score-pill ${scoreClass}">${c.score}</div>
        </div>
        <div class="clip-card-time">${fmtTime(c.start)} → ${fmtTime(c.end)} (${(c.end - c.start).toFixed(1)}s)</div>
        <div class="clip-card-hook">"${escapeHtml(c.hook_line || c.text || "")}"</div>
        <div class="mini-bars" title="Hook / Flow / Value / Energy">
          <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${sub.hook}%"></div></div>
          <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${sub.flow}%"></div></div>
          <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${sub.value}%"></div></div>
          <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${sub.engagement}%"></div></div>
        </div>
      `;
      card.addEventListener("click", () => selectClip(c.id, true));
      container.appendChild(card);
    }
  }

  function selectClip(cid, autoplay = true) {
    state.selectedClipId = cid;
    document.querySelectorAll(".clip-card").forEach((el, idx) => {
      const clip = state.currentProject?.clips?.[idx];
      el.classList.toggle("active", clip?.id === cid);
    });

    const clip = currentClip();
    if (!clip) return;

    $("trimStartInput").value = clip.start.toFixed(1);
    $("trimEndInput").value = clip.end.toFixed(1);
    $("clipScrubber").min = clip.start;
    $("clipScrubber").max = clip.end;
    $("clipScrubber").value = clip.start;

    // Inspector
    $("inspScore").textContent = clip.score;
    $("inspTitleInput").value = clip.title || "";
    $("inspReason").textContent = clip.reason || "";
    const sub = clip.subscores || { hook: 80, flow: 80, value: 80, engagement: 80 };
    const subLabels = [
      ["Hook Strength", sub.hook],
      ["Story Flow & Pacing", sub.flow],
      ["Value & Insight", sub.value],
      ["Vocal & Visual Energy", sub.engagement],
    ];
    $("inspSubscores").innerHTML = subLabels
      .map(
        ([label, val]) => `
      <div class="subscore-row">
        <div class="subscore-head"><span>${label}</span><strong>${val}/99</strong></div>
        <div class="subscore-track"><div class="subscore-fill" style="width:${val}%"></div></div>
      </div>`
      )
      .join("");

    $("inspHashtags").innerHTML = (clip.hashtags || [])
      .map((h) => `<span class="tag-chip">${escapeHtml(h)}</span>`)
      .join("");

    $("downloadClipSrtBtn").href = `/api/projects/${state.currentProject.id}/subtitles/${clip.id}?format=srt`;
    if (clip.last_export?.url) {
      $("downloadExportBtn").style.display = "inline-flex";
      $("downloadExportBtn").href = `${clip.last_export.url}?download=${encodeURIComponent(clip.last_export.download_name)}`;
      $("exportStatus").textContent = `Last export: ${clip.last_export.aspect} (${(clip.last_export.size_bytes / 1048576).toFixed(1)} MB)`;
    } else {
      $("downloadExportBtn").style.display = "none";
      $("exportStatus").textContent = "";
    }

    drawEnergyWaveform(clip);
    highlightClipWordsInTranscript(clip);

    const v = $("mainVideo");
    const bv = $("bgBlurVideo");
    v.currentTime = clip.start;
    bv.currentTime = clip.start;
    if (autoplay) {
      playVideo();
    } else {
      updateStageFrame(clip.start);
    }
  }

  function drawEnergyWaveform(clip) {
    const canvas = $("energyCanvas");
    const ctx = canvas.getContext("2d");
    const w = (canvas.width = canvas.clientWidth || 300);
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const energy = state.currentProject?.audio_energy || [];
    if (!energy.length) return;
    const i0 = Math.max(0, Math.floor(clip.start / 0.5));
    const i1 = Math.min(energy.length, Math.ceil(clip.end / 0.5));
    const slice = energy.slice(i0, i1);
    if (!slice.length) return;

    const barW = w / slice.length;
    ctx.fillStyle = "#22d3ee";
    slice.forEach((val, idx) => {
      const bh = Math.max(3, val * h);
      ctx.fillRect(idx * barW, (h - bh) / 2, Math.max(1.5, barW - 1), bh);
    });
  }

  // ---------- Real-Time Stage Reframe + Animated Captions Loop ----------
  function applyStageStyling() {
    const frame = $("videoStageFrame");
    const aspect = $("aspectSelect").value;
    frame.classList.remove("aspect-9-16", "aspect-1-1", "aspect-16-9", "blur-mode");
    if (aspect.startsWith("9:16")) frame.classList.add("aspect-9-16");
    else if (aspect.startsWith("1:1")) frame.classList.add("aspect-1-1");
    else frame.classList.add("aspect-16-9");
    if (aspect === "9:16_blur") frame.classList.add("blur-mode");

    const overlay = $("captionOverlay");
    const preset = $("captionPresetSelect").value;
    const pos = $("captionPosSelect").value;
    overlay.className = `caption-overlay pos-${pos} style-${preset}`;
    overlay.style.display = preset === "none" ? "none" : "flex";
  }

  function interpolateReframeCx(track, relT) {
    if (!track || !track.length) return 0.5;
    if (relT <= track[0].t) return track[0].cx;
    if (relT >= track[track.length - 1].t) return track[track.length - 1].cx;
    for (let i = 0; i < track.length - 1; i++) {
      const a = track[i];
      const b = track[i + 1];
      if (relT >= a.t && relT <= b.t) {
        const u = (relT - a.t) / Math.max(0.01, b.t - a.t);
        return a.cx + (b.cx - a.cx) * u;
      }
    }
    return 0.5;
  }

  function updateStageFrame(t) {
    const clip = currentClip();
    if (!clip) return;

    const rel = Math.max(0, t - clip.start);
    const total = Math.max(0.1, clip.end - clip.start);
    $("clipTimecode").textContent = `${fmtTime(rel)} / ${fmtTime(total)}`;
    $("clipScrubber").value = t;

    // Smart crop preview pan
    const aspect = $("aspectSelect").value;
    const mainVid = $("mainVideo");
    if (aspect === "9:16_track" || aspect === "1:1_track") {
      const cx = interpolateReframeCx(clip.reframe_track, rel);
      mainVid.style.objectPosition = `${(cx * 100).toFixed(1)}% 50%`;
    } else {
      mainVid.style.objectPosition = "50% 50%";
    }

    // Live animated word-by-word captions
    const preset = $("captionPresetSelect").value;
    const overlay = $("captionOverlay");
    if (preset !== "none") {
      const words = state.currentProject?.transcript?.words || [];
      const clipWords = words.filter((w) => w.end > clip.start && w.start < clip.end);
      const maxPerChunk = preset === "clean_minimal" ? 4 : 3;

      // Chunk words identically to backend ASS exporter
      const chunks = [];
      let cur = [];
      for (const w of clipWords) {
        if (cur.length) {
          const gap = w.start - cur[cur.length - 1].end;
          const punct = /[.?!]$/.test(cur[cur.length - 1].word);
          if (cur.length >= maxPerChunk || gap > 0.48 || (punct && cur.length >= 2)) {
            chunks.push(cur);
            cur = [];
          }
        }
        cur.push(w);
      }
      if (cur.length) chunks.push(cur);

      const activeChunk = chunks.find((ch) => t >= ch[0].start - 0.05 && t <= ch[ch.length - 1].end + 0.12);
      if (activeChunk) {
        const html = activeChunk
          .map((w) => {
            const isAct = t >= w.start - 0.03 && t <= w.end + 0.06;
            return `<span class="cap-word ${isAct ? "active" : ""}">${escapeHtml(w.word)}</span>`;
          })
          .join("");
        if (overlay._lastHtml !== html) {
          overlay.innerHTML = html;
          overlay._lastHtml = html;
        }
      } else if (overlay._lastHtml !== "") {
        overlay.innerHTML = "";
        overlay._lastHtml = "";
      }
    }

    // Active word highlight in Transcript tab
    document.querySelectorAll(".t-word.active").forEach((el) => el.classList.remove("active"));
    const curWordEl = document.querySelector(`.t-word[data-active-at]`);
    const words = state.currentProject?.transcript?.words || [];
    const activeW = words.find((w) => t >= w.start && t <= w.end);
    if (activeW) {
      const el = document.querySelector(`.t-word[data-wid="${activeW.id}"]`);
      if (el) el.classList.add("active");
    }
  }

  function startRafLoop() {
    cancelAnimationFrame(state.rafId);
    const tick = () => {
      const v = $("mainVideo");
      const bv = $("bgBlurVideo");
      const clip = currentClip();
      if (clip && !v.paused) {
        if (Math.abs(bv.currentTime - v.currentTime) > 0.15) {
          bv.currentTime = v.currentTime;
        }
        if (v.currentTime >= clip.end) {
          if (state.loopClip) {
            v.currentTime = clip.start;
            bv.currentTime = clip.start;
          } else {
            pauseVideo();
          }
        }
        updateStageFrame(v.currentTime);
      }
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
  }

  function playVideo() {
    const v = $("mainVideo");
    const bv = $("bgBlurVideo");
    const clip = currentClip();
    if (clip && (v.currentTime < clip.start || v.currentTime >= clip.end)) {
      v.currentTime = clip.start;
    }
    bv.currentTime = v.currentTime;
    v.play().catch(() => {});
    bv.play().catch(() => {});
    $("videoStageFrame").classList.remove("paused");
    $("playPauseBtn").textContent = "⏸";
    startRafLoop();
  }

  function pauseVideo() {
    $("mainVideo").pause();
    $("bgBlurVideo").pause();
    $("videoStageFrame").classList.add("paused");
    $("playPauseBtn").textContent = "▶";
  }

  // ---------- Transcript ----------
  function renderTranscript() {
    const words = state.currentProject?.transcript?.words || [];
    const wrap = $("transcriptWords");
    if (!words.length) {
      wrap.innerHTML = `<div class="hint-text">No speech words detected in this video.</div>`;
      return;
    }
    wrap.innerHTML = words
      .map(
        (w) =>
          `<span class="t-word" data-wid="${w.id}" data-start="${w.start}" data-end="${w.end}">${escapeHtml(w.word)}</span>`
      )
      .join(" ");

    wrap.querySelectorAll(".t-word").forEach((el) => {
      el.addEventListener("click", () => {
        const s = parseFloat(el.dataset.start);
        $("mainVideo").currentTime = s;
        $("bgBlurVideo").currentTime = s;
        updateStageFrame(s);
      });
      el.addEventListener("dblclick", async () => {
        const wid = Number(el.dataset.wid);
        const updated = prompt("Edit transcript word (updates captions too):", el.textContent);
        if (!updated || !updated.trim()) return;
        try {
          await api(`/api/projects/${state.currentProject.id}/transcript/word`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id: wid, word: updated.trim() }),
          });
          const wObj = state.currentProject.transcript.words.find((x) => x.id === wid);
          if (wObj) wObj.word = updated.trim();
          el.textContent = updated.trim();
          toast("Caption word updated");
        } catch (err) {
          toast(err.message);
        }
      });
    });
  }

  function highlightClipWordsInTranscript(clip) {
    document.querySelectorAll(".t-word").forEach((el) => {
      const s = parseFloat(el.dataset.start);
      const e = parseFloat(el.dataset.end);
      el.classList.toggle("in-clip", e > clip.start && s < clip.end);
    });
  }

  // ---------- Wire Events ----------
  function init() {
    loadSettings();
    refreshProjects();
    applyStageStyling();

    $("newProjectBtn").addEventListener("click", () => switchView("ingestView"));
    $("brandHomeBtn").addEventListener("click", () => switchView("ingestView"));

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $(`tab-${btn.dataset.tab}`).classList.add("active");
      });
    });

    // Dropzone
    const dz = $("dropzone");
    const fi = $("fileInput");
    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      const file = e.dataTransfer.files?.[0];
      if (file) {
        state.pendingFile = file;
        $("dropzoneTitle").textContent = `Selected: ${file.name} (${(file.size / 1048576).toFixed(1)} MB)`;
        $("uploadActionRow").style.display = "flex";
      }
    });
    fi.addEventListener("change", () => {
      const file = fi.files?.[0];
      if (file) {
        state.pendingFile = file;
        $("dropzoneTitle").textContent = `Selected: ${file.name} (${(file.size / 1048576).toFixed(1)} MB)`;
        $("uploadActionRow").style.display = "flex";
      }
    });

    $("startUploadBtn").addEventListener("click", submitUpload);
    $("startUrlBtn").addEventListener("click", submitUrl);
    $("startDemoBtn").addEventListener("click", submitDemo);

    // Settings Modal
    $("openSettingsBtn").addEventListener("click", openSettingsModal);
    $("closeSettingsBtn").addEventListener("click", () => ($("settingsModal").style.display = "none"));
    $("cancelSettingsBtn").addEventListener("click", () => ($("settingsModal").style.display = "none"));
    $("setProvider").addEventListener("change", syncSettingsModalFields);
    $("saveSettingsBtn").addEventListener("click", async () => {
      const payload = {
        llm_provider: $("setProvider").value,
        llm_api_key: $("setApiKey").value.trim(),
        llm_model: $("setModel").value.trim(),
        llm_base_url: $("setBaseUrl").value.trim(),
        whisper_model: $("setWhisper").value,
      };
      await api("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      await loadSettings();
      $("settingsModal").style.display = "none";
      toast("AI settings saved");
    });

    // Studio Controls
    $("aspectSelect").addEventListener("change", applyStageStyling);
    $("captionPresetSelect").addEventListener("change", () => {
      applyStageStyling();
      updateStageFrame($("mainVideo").currentTime);
    });
    $("captionPosSelect").addEventListener("change", applyStageStyling);

    $("videoStageFrame").addEventListener("click", () => {
      if ($("mainVideo").paused) playVideo(); else pauseVideo();
    });
    $("playPauseBtn").addEventListener("click", () => {
      if ($("mainVideo").paused) playVideo(); else pauseVideo();
    });
    $("loopToggleBtn").addEventListener("click", () => {
      state.loopClip = !state.loopClip;
      $("loopToggleBtn").textContent = `🔁 Loop: ${state.loopClip ? "On" : "Off"}`;
    });
    $("clipScrubber").addEventListener("input", (e) => {
      const t = parseFloat(e.target.value);
      $("mainVideo").currentTime = t;
      $("bgBlurVideo").currentTime = t;
      updateStageFrame(t);
    });

    // Trim nudges & save
    document.querySelectorAll("[data-nudge]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [field, deltaStr] = btn.dataset.nudge.split(":");
        const delta = parseFloat(deltaStr);
        const inp = field === "start" ? $("trimStartInput") : $("trimEndInput");
        inp.value = Math.max(0, parseFloat(inp.value || "0") + delta).toFixed(1);
      });
    });

    $("saveTrimBtn").addEventListener("click", async () => {
      const clip = currentClip();
      if (!clip) return;
      const start = parseFloat($("trimStartInput").value);
      const end = parseFloat($("trimEndInput").value);
      const updated = await api(`/api/projects/${state.currentProject.id}/clips/${clip.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ start, end }),
      });
      Object.assign(clip, updated);
      renderClipsList();
      selectClip(clip.id, true);
      toast("Clip trim updated & reframe recalculated");
    });

    // Title edit
    $("inspTitleInput").addEventListener("change", async () => {
      const clip = currentClip();
      if (!clip) return;
      const updated = await api(`/api/projects/${state.currentProject.id}/clips/${clip.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: $("inspTitleInput").value }),
      });
      Object.assign(clip, updated);
      renderClipsList();
      toast("Title saved");
    });

    // Export MP4
    $("exportClipBtn").addEventListener("click", async () => {
      const clip = currentClip();
      if (!clip) return;
      $("exportClipBtn").disabled = true;
      $("exportStatus").textContent = "Rendering MP4 with smart reframe & captions...";
      try {
        const res = await api(`/api/projects/${state.currentProject.id}/clips/${clip.id}/export`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            aspect: $("aspectSelect").value,
            caption_preset: $("captionPresetSelect").value,
            caption_position: $("captionPosSelect").value,
          }),
        });
        clip.last_export = res;
        $("downloadExportBtn").style.display = "inline-flex";
        $("downloadExportBtn").href = `${res.url}?download=${encodeURIComponent(res.download_name)}`;
        $("exportStatus").textContent = `Rendered (${(res.size_bytes / 1048576).toFixed(1)} MB)`;
        toast("MP4 clip exported & ready to download!");
      } catch (err) {
        $("exportStatus").textContent = "";
        toast(`Export failed: ${err.message}`);
      } finally {
        $("exportClipBtn").disabled = false;
      }
    });

    // Reanalyze
    $("reanalyzeBtn").addEventListener("click", async () => {
      if (!state.currentProject) return;
      $("reanalyzeBtn").disabled = true;
      $("reanalyzeBtn").textContent = "Scoring...";
      try {
        const proj = await api(`/api/projects/${state.currentProject.id}/reanalyze`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ topic_prompt: $("reanalyzePrompt").value }),
        });
        state.currentProject = proj;
        state.selectedClipId = proj.clips?.[0]?.id || null;
        renderStudioView(proj);
        toast("AI re-scored viral clips!");
      } catch (err) {
        toast(err.message);
      } finally {
        $("reanalyzeBtn").disabled = false;
        $("reanalyzeBtn").textContent = "✨ Re-score Clips";
      }
    });

    // Delete Clip
    $("deleteClipBtn").addEventListener("click", async () => {
      const clip = currentClip();
      if (!clip) return;
      await api(`/api/projects/${state.currentProject.id}/clips/${clip.id}`, { method: "DELETE" });
      state.currentProject.clips = state.currentProject.clips.filter((c) => c.id !== clip.id);
      state.selectedClipId = state.currentProject.clips[0]?.id || null;
      renderClipsList();
      selectClip(state.selectedClipId, false);
      toast("Clip deleted");
    });

    // Copy Social
    $("copySocialBtn").addEventListener("click", () => {
      const clip = currentClip();
      if (!clip) return;
      const txt = `${clip.title}\n\n${(clip.hashtags || []).join(" ")}`;
      navigator.clipboard?.writeText(txt);
      toast("Copied title & hashtags!");
    });

    // Inspector Tabs
    document.querySelectorAll(".itab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".itab").forEach((t) => t.classList.remove("active"));
        document.querySelectorAll(".itab-panel").forEach((p) => p.classList.remove("active"));
        tab.classList.add("active");
        $(`itab-${tab.dataset.itab}`).classList.add("active");
      });
    });

    // Transcript Search & Custom Clip Creation
    $("transcriptSearch").addEventListener("input", (e) => {
      const q = e.target.value.trim().toLowerCase();
      document.querySelectorAll(".t-word").forEach((el) => {
        el.classList.toggle("dim", Boolean(q) && !el.textContent.toLowerCase().includes(q));
      });
    });

    $("markRangeStartBtn").addEventListener("click", () => {
      state.rangeStart = $("mainVideo").currentTime;
      toast(`Custom start marked at ${fmtTime(state.rangeStart)}`);
      if (state.rangeEnd !== null && state.rangeEnd > state.rangeStart + 2) {
        $("createFromRangeBtn").style.display = "inline-flex";
      }
    });
    $("markRangeEndBtn").addEventListener("click", () => {
      state.rangeEnd = $("mainVideo").currentTime;
      toast(`Custom end marked at ${fmtTime(state.rangeEnd)}`);
      if (state.rangeStart !== null && state.rangeEnd > state.rangeStart + 2) {
        $("createFromRangeBtn").style.display = "inline-flex";
      }
    });

    async function createCustomClip(start, end) {
      const title = prompt("Name your custom clip:", "Custom Viral Moment");
      if (!title) return;
      const clip = await api(`/api/projects/${state.currentProject.id}/clips`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ start, end, title }),
      });
      state.currentProject.clips.unshift(clip);
      state.rangeStart = null;
      state.rangeEnd = null;
      $("createFromRangeBtn").style.display = "none";
      renderClipsList();
      selectClip(clip.id, true);
      toast("Custom clip created!");
    }

    $("createFromRangeBtn").addEventListener("click", () => {
      if (state.rangeStart !== null && state.rangeEnd !== null) {
        createCustomClip(state.rangeStart, state.rangeEnd);
      }
    });
    $("newCustomClipBtn").addEventListener("click", () => {
      const cur = $("mainVideo").currentTime || 0;
      const dur = state.currentProject?.media?.duration || 30;
      createCustomClip(cur, Math.min(dur, cur + 20));
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();

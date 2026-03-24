/* ============================================================
   Shoplifting Detection — Frontend Logic
   ============================================================ */

(function () {
  "use strict";

  // ---- State ----
  let currentJobId = null;
  let pollTimer = null;
  let selectedFile = null;
  let showProngScores = false;

  // ---- DOM references ----
  const uploadZone     = document.getElementById("uploadZone");
  const fileInput      = document.getElementById("fileInput");
  const uploadTitle    = document.getElementById("uploadTitle");
  const uploadFilename = document.getElementById("uploadFilename");
  const analyzeBtn     = document.getElementById("analyzeBtn");
  const sensitivitySlider = document.getElementById("sensitivitySlider");
  const sensitivityVal    = document.getElementById("sensitivityVal");
  const sensitivityLabel  = document.getElementById("sensitivityLabel");
  const checkpointInput   = document.getElementById("checkpointInput");
  const toggleOverlay     = document.getElementById("toggleOverlay");
  const toggleScores      = document.getElementById("toggleScores");

  // Progress
  const progressSection = document.getElementById("progressSection");
  const progressFill    = document.getElementById("progressFill");
  const progressPct     = document.getElementById("progressPct");
  const progressMsg     = document.getElementById("progressMsg");

  // Results
  const resultsSection = document.getElementById("resultsSection");
  const metricsRow     = document.getElementById("metricsRow");
  const videoSection   = document.getElementById("videoSection");
  const annotatedVideo = document.getElementById("annotatedVideo");
  const eventList      = document.getElementById("eventList");
  const timelineCount  = document.getElementById("timelineCount");
  const errorBox       = document.getElementById("errorBox");

  // Stream tab
  const streamUrlInput  = document.getElementById("streamUrlInput");
  const startStreamBtn  = document.getElementById("startStreamBtn");
  const streamInfo      = document.getElementById("streamInfo");
  const streamCmd       = document.getElementById("streamCmd");

  // ---- Tab switching ----
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });

  // ---- Sensitivity slider ----
  const SENSITIVITY_LEVELS = [
    { max: 20,  cls: "blue",   text: "Very Conservative" },
    { max: 40,  cls: "green",  text: "Conservative" },
    { max: 60,  cls: "yellow", text: "Balanced" },
    { max: 80,  cls: "yellow", text: "Aggressive" },
    { max: 100, cls: "red",    text: "Very Aggressive" },
  ];

  function updateSensitivityLabel(val) {
    const level = SENSITIVITY_LEVELS.find(l => val <= l.max) || SENSITIVITY_LEVELS.at(-1);
    sensitivityLabel.className = `sensitivity-label ${level.cls}`;
    sensitivityLabel.querySelector(".sensitivity-text").textContent = level.text;
    sensitivityVal.textContent = val;
    // Tint the range track
    const pct = (val / 100) * 100;
    sensitivitySlider.style.background =
      `linear-gradient(to right, var(--accent) ${pct}%, var(--border) ${pct}%)`;
  }

  sensitivitySlider.addEventListener("input", () => {
    updateSensitivityLabel(parseInt(sensitivitySlider.value));
  });

  updateSensitivityLabel(parseInt(sensitivitySlider.value));

  // ---- Toggle prong scores ----
  toggleScores.addEventListener("change", () => {
    showProngScores = toggleScores.checked;
  });

  // ---- File upload ----
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) setFile(fileInput.files[0]);
  });

  uploadZone.addEventListener("dragover", e => {
    e.preventDefault();
    uploadZone.classList.add("drag-over");
  });

  uploadZone.addEventListener("dragleave", () => {
    uploadZone.classList.remove("drag-over");
  });

  uploadZone.addEventListener("drop", e => {
    e.preventDefault();
    uploadZone.classList.remove("drag-over");
    const files = e.dataTransfer.files;
    if (files.length > 0) setFile(files[0]);
  });

  function setFile(file) {
    const allowed = ["mp4", "avi", "mov", "mkv"];
    const ext = file.name.split(".").pop().toLowerCase();
    if (!allowed.includes(ext)) {
      showError(`Unsupported format ".${ext}". Please upload MP4, AVI, MOV, or MKV.`);
      return;
    }
    selectedFile = file;
    uploadZone.classList.add("has-file");
    uploadTitle.textContent = "File selected";
    uploadFilename.textContent = file.name;
    analyzeBtn.disabled = false;
    hideError();
  }

  // ---- Analyze ----
  analyzeBtn.addEventListener("click", startAnalysis);

  function startAnalysis() {
    if (!selectedFile) return;

    const formData = new FormData();
    formData.append("video", selectedFile);
    formData.append("sensitivity", sensitivitySlider.value);
    formData.append("checkpoint", checkpointInput.value.trim());
    formData.append("show_behavior_overlay", toggleOverlay.checked ? "true" : "false");

    // Reset UI
    hideError();
    hideResults();
    showProgress(0, "Uploading…");
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing…";

    fetch("/api/analyze", { method: "POST", body: formData })
      .then(r => r.json())
      .then(data => {
        if (data.error) { showError(data.error); resetBtn(); return; }
        currentJobId = data.job_id;
        pollStatus();
      })
      .catch(err => {
        showError("Upload failed: " + err.message);
        resetBtn();
      });
  }

  // ---- Polling ----
  function pollStatus() {
    if (!currentJobId) return;

    fetch(`/api/status/${currentJobId}`)
      .then(r => r.json())
      .then(job => {
        showProgress(job.progress, job.message);

        if (job.status === "done") {
          stopPolling();
          showProgress(100, "Analysis complete.");
          setTimeout(() => {
            progressSection.classList.add("hidden");
            renderResults(job.result);
            resetBtn();
          }, 800);
        } else if (job.status === "error") {
          stopPolling();
          showError(job.error || "An unknown error occurred.");
          progressSection.classList.add("hidden");
          resetBtn();
        } else {
          pollTimer = setTimeout(pollStatus, 900);
        }
      })
      .catch(() => {
        pollTimer = setTimeout(pollStatus, 2000);
      });
  }

  function stopPolling() {
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
  }

  // ---- Render results ----
  function renderResults(result) {
    // Metrics
    metricsRow.innerHTML = `
      ${metricCard("Avg FPS", result.avg_fps, "")}
      ${metricCard("VideoMAE Latency", result.video_model_latency_ms, "ms")}
      ${metricCard("Tracker Latency", result.tracker_latency_ms, "ms")}
      ${metricCard("Persons Tracked", result.total_persons, "")}
    `;

    // Annotated video
    if (result.annotated_video) {
      annotatedVideo.src = `/api/video/${result.annotated_video}`;
      videoSection.classList.remove("hidden");
    } else {
      videoSection.classList.add("hidden");
    }

    // Event timeline
    const events = result.events || [];
    timelineCount.textContent = `${events.length} event${events.length !== 1 ? "s" : ""}`;

    if (events.length === 0) {
      eventList.innerHTML = `
        <div class="clear-banner">
          <div class="clear-icon"></div>
          No suspicious events detected. All clear.
        </div>`;
    } else {
      eventList.innerHTML = events.map(e => renderEvent(e)).join("");
    }

    resultsSection.classList.add("visible");

    // Scroll smoothly to results
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function metricCard(label, value, unit) {
    return `
      <div class="metric-card">
        <div class="metric-label">${label}</div>
        <div class="metric-value">${value}<span class="metric-unit">${unit}</span></div>
      </div>`;
  }

  function renderEvent(e) {
    const label  = e.label.toUpperCase();
    const cls    = label === "SHOPLIFTING" ? "critical" : label === "SUSPICIOUS" ? "warning" : "normal";

    const scoresHtml = showProngScores
      ? `<div class="event-scores">
           Video&nbsp;${e.video_score.toFixed(3)} &nbsp;&middot;&nbsp;
           Behavior&nbsp;${e.behavior_score.toFixed(3)} &nbsp;&middot;&nbsp;
           Combined&nbsp;${e.final_score.toFixed(3)}
         </div>`
      : "";

    return `
      <div class="event-card ${cls}">
        <div class="event-label-tag">${label}</div>
        <div class="event-meta">${e.timestamp} &nbsp;&middot;&nbsp; Person #${e.person_id}</div>
        ${scoresHtml}
        <div class="event-explanation">${e.explanation}</div>
      </div>`;
  }

  // ---- Stream tab ----
  startStreamBtn.addEventListener("click", () => {
    const url = streamUrlInput.value.trim();
    if (!url) { return; }
    const sens = sensitivitySlider.value;
    const cmd  = url.match(/^\d+$/)
      ? `python main.py --webcam --sensitivity ${sens}`
      : `python main.py --stream ${url} --sensitivity ${sens}`;
    streamCmd.textContent = cmd;
    streamInfo.style.display = "block";
  });

  // ---- UI helpers ----
  function showProgress(pct, msg) {
    progressSection.classList.remove("hidden");
    progressFill.style.width = pct + "%";
    progressPct.textContent  = pct + "%";
    progressMsg.textContent  = msg || "";
  }

  function hideResults() {
    resultsSection.classList.remove("visible");
  }

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.remove("hidden");
  }

  function hideError() {
    errorBox.classList.add("hidden");
  }

  function resetBtn() {
    analyzeBtn.disabled = !selectedFile;
    analyzeBtn.textContent = "Analyze Video";
  }
})();

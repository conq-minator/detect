// =============================================================================
// FogVision ADAS — Frontend Controller (app.js)
// =============================================================================
// Points to your local FastAPI backend (or AWS Lambda Function URL via config.js / ?api=...)
const _urlParamApi = new URLSearchParams(window.location.search).get("api");
if (_urlParamApi) localStorage.setItem("fogvision_api_url", _urlParamApi);
const _sameOrigin = window.location.protocol.startsWith("http") && window.location.port === "8000" ? window.location.origin : "";
const API_BASE_URL = (
  window.FOGVISION_API_URL ||
  _urlParamApi ||
  localStorage.getItem("fogvision_api_url") ||
  _sameOrigin ||
  "http://127.0.0.1:8000"
).replace(/\/+$/, "");

// Yellow / Green / Blue glowing palette for the 6 IDDAW classes + pothole
const CLASS_META = [
  { key: "drivable_road", label: "drivable_road", color: "#00d2ff" },      // Glowing Blue
  { key: "four_wheeler_heavy", label: "four_wheeler_heavy", color: "#38bdf8" }, // Sky Blue
  { key: "person", label: "person", color: "#facc15" },                    // Glowing Yellow
  { key: "roadside_obstacle", label: "roadside_obstacle", color: "#f59e0b" }, // Amber Yellow
  { key: "two_wheeler", label: "two_wheeler", color: "#00f5a0" },          // Glowing Green
  { key: "animal", label: "animal", color: "#34d399" },                    // Emerald Green
  { key: "pothole", label: "pothole", color: "#fb7185" }                   // Rose Alert
];

// DOM References
const apiStatusDot = document.getElementById("apiStatusDot");
const apiStatusText = document.getElementById("apiStatusText");

const tabUpload = document.getElementById("tabUpload");
const tabUrl = document.getElementById("tabUrl");
const panelUpload = document.getElementById("panelUpload");
const panelUrl = document.getElementById("panelUrl");

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const selectedFileName = document.getElementById("selectedFileName");

const datasetUrlInput = document.getElementById("datasetUrlInput");
const fetchUrlBtn = document.getElementById("fetchUrlBtn");

const optPreprocess = document.getElementById("optPreprocess");
const optTtc = document.getElementById("optTtc");
const optRoadSeg = document.getElementById("optRoadSeg");

const runPredictBtn = document.getElementById("runPredictBtn");
const liveCameraBtn = document.getElementById("liveCameraBtn");
const liveCameraBtnText = document.getElementById("liveCameraBtnText");
const liveFeedBadge = document.getElementById("liveFeedBadge");

const previewStatusBadge = document.getElementById("previewStatusBadge");
const inputEmpty = document.getElementById("inputEmpty");
const inputImage = document.getElementById("inputImage");
const inputVideo = document.getElementById("inputVideo");
const inputVisibilityPill = document.getElementById("inputVisibilityPill");

const outputEmpty = document.getElementById("outputEmpty");
const outputImage = document.getElementById("outputImage");
const outputVideo = document.getElementById("outputVideo");
const outputVisibilityPill = document.getElementById("outputVisibilityPill");
const collisionOverlay = document.getElementById("collisionOverlay");
const loaderOverlay = document.getElementById("loaderOverlay");
const loaderBlurBg = document.getElementById("loaderBlurBg");
const loaderStatusText = document.getElementById("loaderStatusText");

const fogLevelText = document.getElementById("fogLevelText");
const fogSeveritySub = document.getElementById("fogSeveritySub");
const enhanceChip = document.getElementById("enhanceChip");
const visibilityEstimate = document.getElementById("visibilityEstimate");
const hazardLevelText = document.getElementById("hazardLevelText");
const alertStatusText = document.getElementById("alertStatusText");

const confidenceList = document.getElementById("confidenceList");
const metricInference = document.getElementById("metricInference");
const metricRoundtrip = document.getElementById("metricRoundtrip");
const metricResolution = document.getElementById("metricResolution");
const assessmentText = document.getElementById("assessmentText");

// State
let currentFile = null;
let currentObjectUrl = null;
let liveStream = null;
let liveTimer = null;
let videoDetectTimer = null;
let liveInFlight = false;
let backendOnline = false;
const liveCaptureCanvas = document.createElement("canvas");
const liveCaptureCtx = liveCaptureCanvas.getContext("2d");

// Initialize page
function init() {
  renderConfidenceRows([]);
  checkApiHealth();
  setupTabs();
  setupDropzone();
  setupActions();
}

async function checkApiHealth() {
  const isLocalHost =
    window.location.hostname === "127.0.0.1" ||
    window.location.hostname === "localhost";
  const hasExplicitApi = Boolean(
    window.FOGVISION_API_URL || _urlParamApi || localStorage.getItem("fogvision_api_url")
  );

  if (isLocalHost || hasExplicitApi) {
    try {
      const res = await fetch(`${API_BASE_URL}/health`, { method: "GET" });
      if (res.ok) {
        backendOnline = true;
        apiStatusDot.classList.add("connected");
        apiStatusText.textContent = "Connected (Live Model)";
        return;
      }
    } catch { }
  }

  backendOnline = false;
  if (window.FogVisionBrowser) {
    apiStatusDot.classList.remove("connected");
    apiStatusText.textContent = "Preloading ONNX Models...";
    window.FogVisionBrowser.ensureSessions((msg) => {
      if (!backendOnline) apiStatusText.textContent = msg;
    })
      .then(() => {
        if (!backendOnline) {
          apiStatusDot.classList.add("connected");
          apiStatusText.textContent = window.location.hostname.endsWith(".github.io")
            ? "Models Ready (HF ONNX)"
            : "Models Ready (ONNX)";
        }
      })
      .catch((err) => {
        console.warn("Model preload deferred:", err);
        if (!backendOnline) {
          apiStatusDot.classList.add("connected");
          apiStatusText.textContent = "In-Browser ONNX (Ready)";
        }
      });
  } else {
    apiStatusDot.classList.remove("connected");
    apiStatusText.textContent = "Backend Offline";
  }
}

// Tabs switching
function setupTabs() {
  [tabUpload, tabUrl].forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.tab;
      tabUpload.classList.toggle("active", target === "upload");
      tabUrl.classList.toggle("active", target === "url");
      tabUpload.setAttribute("aria-selected", String(target === "upload"));
      tabUrl.setAttribute("aria-selected", String(target === "url"));

      panelUpload.classList.toggle("active", target === "upload");
      panelUrl.classList.toggle("active", target === "url");
    });
  });
}

// Drag-and-drop & file selection
function setupDropzone() {
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleSelectedFile(file);
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) handleSelectedFile(file);
  });
}

function handleSelectedFile(file) {
  if (liveStream) stopLiveCamera();
  stopVideoDetection();

  if (!file.type.startsWith("image/") && !file.type.startsWith("video/")) {
    alert("Please upload a valid image (JPG/PNG) or video (MP4/WebM) file.");
    return;
  }

  currentFile = file;
  selectedFileName.textContent = file.name;
  selectedFileName.classList.remove("hidden");
  runPredictBtn.disabled = false;

  if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
  currentObjectUrl = URL.createObjectURL(file);

  resetMediaViews();
  inputEmpty.classList.add("hidden");

  if (file.type.startsWith("video/")) {
    inputVideo.srcObject = null;
    inputVideo.src = currentObjectUrl;
    inputVideo.muted = true;
    inputVideo.controls = true;
    inputVideo.classList.remove("hidden");
  } else {
    inputImage.src = currentObjectUrl;
    inputImage.classList.remove("hidden");
  }

  previewStatusBadge.textContent = "Ready to detect";
}

function resetMediaViews() {
  [inputImage, inputVideo, outputImage, outputVideo].forEach((el) => {
    el.classList.add("hidden");
  });
  inputVisibilityPill.classList.add("hidden");
  outputVisibilityPill.classList.add("hidden");
  collisionOverlay.classList.add("hidden");
  liveFeedBadge.classList.add("hidden");
  outputEmpty.classList.remove("hidden");
}

// Button listeners
function setupActions() {
  runPredictBtn.addEventListener("click", () => {
    if (currentFile) runFilePrediction(currentFile);
  });

  fetchUrlBtn.addEventListener("click", () => {
    if (liveStream) stopLiveCamera();
    stopVideoDetection();
    const url = datasetUrlInput.value.trim();
    if (!url) {
      alert("Please paste a valid image, video, or S3 URL first.");
      return;
    }
    runUrlPrediction(url);
  });

  liveCameraBtn.addEventListener("click", () => {
    if (liveStream) {
      stopLiveCamera();
    } else {
      startLiveCamera();
    }
  });
}

// =============================================================================
// LIVE CAMERA — Continuous real-time frame capture & YOLO detection
// =============================================================================
async function startLiveCamera() {
  stopVideoDetection();

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert("Your browser does not support webcam access.");
    return;
  }

  try {
    liveStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "environment" },
      audio: false
    });
  } catch (err) {
    console.error("Camera error:", err);
    alert("Could not access camera. Please allow camera permission and try again.");
    return;
  }

  resetMediaViews();
  inputEmpty.classList.add("hidden");
  inputVideo.src = "";
  inputVideo.srcObject = liveStream;
  inputVideo.controls = false;
  inputVideo.muted = true;
  inputVideo.classList.remove("hidden");
  liveFeedBadge.textContent = "● LIVE";
  liveFeedBadge.classList.remove("hidden");

  await inputVideo.play();

  liveCameraBtn.classList.add("active");
  liveCameraBtnText.textContent = "Stop Live Camera";
  runPredictBtn.disabled = true;
  previewStatusBadge.textContent = "Live camera active";
  apiStatusDot.classList.add("connected");

  // Process frames continuously every ~800ms (never overlaps slow requests)
  captureAndSendLiveFrame();
  liveTimer = setInterval(captureAndSendLiveFrame, 800);
}

function stopLiveCamera() {
  if (liveTimer) {
    clearInterval(liveTimer);
    liveTimer = null;
  }
  if (liveStream) {
    liveStream.getTracks().forEach((track) => track.stop());
    liveStream = null;
  }
  liveInFlight = false;
  inputVideo.srcObject = null;
  liveFeedBadge.classList.add("hidden");

  liveCameraBtn.classList.remove("active");
  liveCameraBtnText.textContent = "Start Live Camera";
  runPredictBtn.disabled = !currentFile;
  previewStatusBadge.textContent = "Live camera stopped";
}

function stopVideoDetection() {
  if (videoDetectTimer) {
    clearInterval(videoDetectTimer);
    videoDetectTimer = null;
  }
  liveInFlight = false;
}

function captureAndSendLiveFrame() {
  if (!liveStream || liveInFlight || inputVideo.readyState < 2) return;

  if (!backendOnline && window.FogVisionBrowser) {
    liveInFlight = true;
    const t0 = performance.now();
    window.FogVisionBrowser.runBrowserInference(
      inputVideo,
      {
        preprocess_fog: optPreprocess.checked,
        enable_ttc: optTtc.checked,
        segment_road: optRoadSeg.checked
      },
      (msg) => {
        apiStatusText.textContent = msg;
      }
    )
      .then((data) => {
        if (liveStream) {
          applyPredictionResult(data, Math.round(performance.now() - t0), false);
          previewStatusBadge.textContent = "Live detecting (ONNX)...";
          apiStatusDot.classList.add("connected");
          apiStatusText.textContent = "In-Browser ONNX (Live)";
        }
      })
      .catch((err) => {
        console.error("Browser ONNX live error:", err);
      })
      .finally(() => {
        liveInFlight = false;
      });
    return;
  }

  const vw = inputVideo.videoWidth || 640;
  const vh = inputVideo.videoHeight || 480;
  liveCaptureCanvas.width = vw;
  liveCaptureCanvas.height = vh;
  liveCaptureCtx.drawImage(inputVideo, 0, 0, vw, vh);

  liveInFlight = true;
  liveCaptureCanvas.toBlob(
    async (blob) => {
      if (!blob || !liveStream) {
        liveInFlight = false;
        return;
      }

      const formData = new FormData();
      formData.append("file", blob, "live_frame.jpg");
      formData.append("preprocess_fog", String(optPreprocess.checked));
      formData.append("enable_ttc", String(optTtc.checked));
      formData.append("segment_road", String(optRoadSeg.checked));

      const t0 = performance.now();
      try {
        const res = await fetch(`${API_BASE_URL}/predict/image`, {
          method: "POST",
          body: formData
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const roundtripMs = Math.round(performance.now() - t0);
        if (liveStream) {
          applyPredictionResult(data, roundtripMs, false);
          previewStatusBadge.textContent = "Live detecting...";
          apiStatusDot.classList.add("connected");
          apiStatusText.textContent = "Connected (Live Model)";
        }
      } catch (err) {
        console.error("Live frame error:", err);
        apiStatusDot.classList.remove("connected");
        apiStatusText.textContent = "Backend Offline";
        previewStatusBadge.textContent = "Live API error";
        assessmentText.innerHTML =
          "<strong>Live Camera Error:</strong> Could not reach the FastAPI backend. Start uvicorn on port 8000 to process live camera frames.";
      } finally {
        liveInFlight = false;
      }
    },
    "image/jpeg",
    0.8
  );
}

// =============================================================================
// Single Image / Live Frame-by-Frame Video Prediction
// =============================================================================
async function runFilePrediction(file) {
  // For VIDEO files: play and run live frame-by-frame detection
  if (file.type.startsWith("video/")) {
    stopVideoDetection();
    inputVideo.currentTime = 0;
    inputVideo.muted = true;
    inputVideo.controls = true;
    await inputVideo.play();

    previewStatusBadge.textContent = "Live video detecting...";
    liveFeedBadge.textContent = "● VIDEO";
    liveFeedBadge.classList.remove("hidden");

    const sendVideoFrame = () => {
      if (inputVideo.paused || inputVideo.ended) {
        if (inputVideo.ended) {
          stopVideoDetection();
          liveFeedBadge.classList.add("hidden");
          previewStatusBadge.textContent = "Video detection complete";
        }
        return;
      }
      if (liveInFlight || inputVideo.readyState < 2) return;

      // In-Browser ONNX fallback for video when backend is offline
      if (!backendOnline && window.FogVisionBrowser) {
        liveInFlight = true;
        const t0 = performance.now();
        window.FogVisionBrowser.runBrowserInference(
          inputVideo,
          {
            preprocess_fog: optPreprocess.checked,
            enable_ttc: optTtc.checked,
            segment_road: optRoadSeg.checked
          },
          (msg) => {
            apiStatusText.textContent = msg;
          }
        )
          .then((data) => {
            if (!inputVideo.ended) {
              applyPredictionResult(data, Math.round(performance.now() - t0), false);
              previewStatusBadge.textContent = "Live video detecting (ONNX)...";
              apiStatusDot.classList.add("connected");
              apiStatusText.textContent = "In-Browser ONNX (Live)";
            }
          })
          .catch((err) => {
            console.error("Browser ONNX video error:", err);
          })
          .finally(() => {
            liveInFlight = false;
          });
        return;
      }

      const vw = inputVideo.videoWidth || 640;
      const vh = inputVideo.videoHeight || 360;
      // Scale down to 416px max width for lower RAM & faster free-tier inference
      const scale = Math.min(1, 416 / vw);
      liveCaptureCanvas.width = Math.round(vw * scale);
      liveCaptureCanvas.height = Math.round(vh * scale);
      liveCaptureCtx.drawImage(
        inputVideo,
        0,
        0,
        liveCaptureCanvas.width,
        liveCaptureCanvas.height
      );

      liveInFlight = true;
      liveCaptureCanvas.toBlob(
        async (blob) => {
          if (!blob) {
            liveInFlight = false;
            return;
          }
          const formData = new FormData();
          formData.append("file", blob, "video_frame.jpg");
          formData.append("preprocess_fog", String(optPreprocess.checked));
          formData.append("enable_ttc", String(optTtc.checked));
          formData.append("segment_road", String(optRoadSeg.checked));

          const t0 = performance.now();
          try {
            const res = await fetch(`${API_BASE_URL}/predict/image`, {
              method: "POST",
              body: formData
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            const roundtripMs = Math.round(performance.now() - t0);
            apiStatusDot.classList.add("connected");
            apiStatusText.textContent = "Connected (Live Model)";
            applyPredictionResult(data, roundtripMs, false);
          } catch (err) {
            console.error("Video frame error:", err);
            apiStatusDot.classList.remove("connected");
            apiStatusText.textContent = "Backend Offline";
          } finally {
            liveInFlight = false;
          }
        },
        "image/jpeg",
        0.65
      );
    };

    // Process frames continuously while the video plays
    sendVideoFrame();
    videoDetectTimer = setInterval(sendVideoFrame, 750);
    return;
  }

  // For IMAGE files: single prediction (use in-browser ONNX if backend is offline)
  if (!backendOnline && window.FogVisionBrowser) {
    setLoading(true, "Loading in-browser ONNX models...");
    const t0 = performance.now();
    try {
      const data = await window.FogVisionBrowser.runBrowserInference(
        inputImage,
        {
          preprocess_fog: optPreprocess.checked,
          enable_ttc: optTtc.checked,
          segment_road: optRoadSeg.checked
        },
        (msg) => setLoading(true, msg)
      );
      apiStatusDot.classList.add("connected");
      apiStatusText.textContent = "In-Browser ONNX (Ready)";
      applyPredictionResult(data, Math.round(performance.now() - t0), false);
    } catch (err) {
      console.error(err);
      previewStatusBadge.textContent = "ONNX Error";
      assessmentText.innerHTML = `<strong>Browser ONNX Error:</strong> ${err.message}`;
    } finally {
      setLoading(false);
    }
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("preprocess_fog", String(optPreprocess.checked));
  formData.append("enable_ttc", String(optTtc.checked));
  formData.append("segment_road", String(optRoadSeg.checked));

  setLoading(true, "Running FogVision detection...");
  const t0 = performance.now();

  try {
    const response = await fetch(`${API_BASE_URL}/predict/image`, {
      method: "POST",
      body: formData
    });
    if (!response.ok) throw new Error(`Server returned HTTP ${response.status}`);
    const data = await response.json();
    const roundtripMs = Math.round(performance.now() - t0);
    apiStatusDot.classList.add("connected");
    apiStatusText.textContent = "Connected (Live Model)";
    applyPredictionResult(data, roundtripMs, false);
  } catch (err) {
    console.error(err);
    apiStatusDot.classList.remove("connected");
    apiStatusText.textContent = "Backend Offline";
    previewStatusBadge.textContent = "API Error";
    assessmentText.innerHTML =
      "<strong>Connection Error:</strong> Could not reach <code>/predict/image</code>. Make sure your FastAPI server is running.";
  } finally {
    setLoading(false);
  }
}

// URL / S3 Link Prediction
async function runUrlPrediction(mediaUrl) {
  resetMediaViews();
  inputEmpty.classList.add("hidden");
  inputImage.src = mediaUrl;
  inputImage.classList.remove("hidden");

  setLoading(true, "Fetching link & detecting...");
  const t0 = performance.now();

  try {
    const response = await fetch(`${API_BASE_URL}/predict/url`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: mediaUrl,
        preprocess_fog: optPreprocess.checked,
        enable_ttc: optTtc.checked,
        segment_road: optRoadSeg.checked
      })
    });
    if (!response.ok) throw new Error(`Server returned HTTP ${response.status}`);
    const data = await response.json();
    const roundtripMs = Math.round(performance.now() - t0);
    applyPredictionResult(data, roundtripMs, false);
  } catch (err) {
    console.error(err);
    previewStatusBadge.textContent = "URL Fetch Error";
    assessmentText.innerHTML =
      "<strong>URL Error:</strong> Could not process the link. Make sure it points directly to a public image or S3 object.";
  } finally {
    setLoading(false);
  }
}

// Apply backend JSON response to all dashboard cards
function applyPredictionResult(data, roundtripMs, isVideo) {
  outputEmpty.classList.add("hidden");

  if (isVideo && data.annotated_video_url) {
    outputVideo.src = data.annotated_video_url;
    outputVideo.classList.remove("hidden");
  } else if (data.annotated_image) {
    outputImage.src = data.annotated_image;
    outputImage.classList.remove("hidden");
  }

  const severity = (data.fog_severity || "Moderate").toUpperCase();
  const visibilityPct = data.visibility_pct ?? 0;
  const visibilityText = data.visibility_range || "Low visibility";

  inputVisibilityPill.textContent = `Visibility: ${visibilityPct}% (${data.fog_severity || "Fog"})`;
  outputVisibilityPill.textContent = `Visibility: ${visibilityPct}% (${data.fog_severity || "Fog"})`;
  inputVisibilityPill.classList.remove("hidden");
  outputVisibilityPill.classList.remove("hidden");

  // Fog Analysis Card
  fogLevelText.textContent = severity;
  fogLevelText.className = "fog-level";
  if (severity.includes("DENSE")) fogLevelText.classList.add("dense");
  else if (severity.includes("MODERATE")) fogLevelText.classList.add("moderate");
  else if (severity.includes("LIGHT")) fogLevelText.classList.add("light");
  else fogLevelText.classList.add("clear");

  fogSeveritySub.textContent = `${data.severity_pct ?? 0}% Fog Severity Index`;
  enhanceChip.textContent = optPreprocess.checked ? "Contrast Enhanced" : "Raw Input";
  visibilityEstimate.textContent = visibilityText;
  hazardLevelText.textContent = data.hazard_level || "Elevated Risk";
  alertStatusText.textContent = data.alert_triggered
    ? "ACTIVE — Warning Triggered"
    : "Normal — No Immediate Hazard";

  if (data.alert_triggered && optTtc.checked) {
    collisionOverlay.textContent = data.alert_message || "Warning: Collision risk detected ahead";
    collisionOverlay.classList.remove("hidden");
  } else {
    collisionOverlay.classList.add("hidden");
  }

  // Confidence Bars & Metrics
  renderConfidenceRows(data.detections || []);
  metricInference.textContent = `${data.inference_ms ?? 0} ms`;
  metricRoundtrip.textContent = `${roundtripMs} ms`;
  metricResolution.textContent = data.resolution || "--";

  // Bottom Assessment Banner
  assessmentText.innerHTML = `<strong>Real-Time AI Assessment:</strong> ${data.analysis || "Detection completed successfully."
    }`;
  if (!liveStream && !videoDetectTimer) {
    previewStatusBadge.textContent = "Detection complete";
  }
}

// Render confidence score bars for all 6 IDDAW classes + pothole
function renderConfidenceRows(detections) {
  const map = new Map();
  detections.forEach((d) => map.set(d.class, d));

  confidenceList.innerHTML = CLASS_META.map((meta) => {
    const item = map.get(meta.key);
    const count = item ? item.count : 0;
    const pct = item ? Math.round(item.confidence * 100) : 0;
    const pctLabel = item ? `${pct}% Confidence` : "--";
    const countLabel = count === 1 ? "1 detected" : `${count} detected`;

    return `
      <div class="conf-row">
        <span class="conf-class" title="${meta.label}">${meta.label}</span>
        <span class="conf-count">${countLabel}</span>
        <div class="bar-track">
          <div class="bar-fill" style="width: ${pct}%; background: ${meta.color}; box-shadow: 0 0 8px ${meta.color};"></div>
        </div>
        <span class="conf-pct" style="color: ${item ? meta.color : "#64748b"};">${pctLabel}</span>
      </div>
    `;
  }).join("");
}

let loaderClearTimer = null;

function setLoading(isLoading, message = "Clearing fog & detecting hazards...") {
  if (loaderClearTimer) {
    clearTimeout(loaderClearTimer);
    loaderClearTimer = null;
  }

  if (isLoading) {
    if (loaderBlurBg) {
      if (!inputImage.classList.contains("hidden") && inputImage.src) {
        loaderBlurBg.src = inputImage.src;
        loaderBlurBg.classList.remove("hidden");
      } else {
        loaderBlurBg.removeAttribute("src");
        loaderBlurBg.classList.add("hidden");
      }
    }
    outputEmpty.classList.add("hidden");
    loaderOverlay.classList.remove("is-clearing");
    loaderOverlay.classList.remove("hidden");
    if (loaderStatusText) loaderStatusText.textContent = message;
    previewStatusBadge.textContent = "Processing...";
  } else {
    loaderOverlay.classList.add("is-clearing");
    loaderClearTimer = setTimeout(() => {
      loaderOverlay.classList.add("hidden");
      loaderOverlay.classList.remove("is-clearing");
      loaderClearTimer = null;
    }, 350);
  }
}

init();
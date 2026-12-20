// =============================================================================
// FogVision ADAS — In-Browser ONNX Runtime Web Inference (Static Space Mode)
// Runs iddaw_seg_best.onnx + pothole_best.onnx directly in WebAssembly
// =============================================================================
(function (global) {
  const SEG_CLASSES = [
    "drivable_road",
    "person",
    "animal",
    "two_wheeler",
    "four_wheeler_heavy",
    "roadside_obstacle",
  ];

  const V2_CLASSES = [
    "person",
    "two_wheeler",
    "four_wheeler_heavy",
    "animal",
    "roadside_obstacle",
  ];

  const RISK_HEX = {
    GREEN: "#50dc64",
    YELLOW: "#ffd700",
    RED: "#ff3c3c",
  };

  let segSession = null;
  let v2Session = null;
  let potSession = null;
  let loadingPromise = null;
  const statusListeners = new Set();

  function emitStatus(msg) {
    statusListeners.forEach((fn) => {
      try { fn(msg); } catch {}
    });
  }

  function resolveModelUrl(filename) {
    if (global.FOGVISION_MODEL_BASE) {
      return `${global.FOGVISION_MODEL_BASE.replace(/\/+$/, "")}/${filename}`;
    }
    // When hosted on GitHub Pages, stream ONNX weights from Hugging Face Space (CORS *)
    if (global.location && global.location.hostname.endsWith(".github.io")) {
      return `https://huggingface.co/spaces/antimony-sb/fogvision-adas/resolve/main/models/${filename}`;
    }
    // Works both on HF Static Space (./models/...) and local dev
    return `./models/${filename}`;
  }

  async function ensureSessions(onStatus) {
    if (segSession) return;
    if (onStatus) statusListeners.add(onStatus);
    if (loadingPromise) {
      try {
        return await loadingPromise;
      } finally {
        if (onStatus) statusListeners.delete(onStatus);
      }
    }

    loadingPromise = (async () => {
      if (!global.ort) {
        throw new Error("onnxruntime-web failed to load from CDN.");
      }
      global.ort.env.wasm.wasmPaths =
        "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

      emitStatus("Loading Road Seg ONNX (40 MB)...");
      segSession = await global.ort.InferenceSession.create(
        resolveModelUrl("iddaw_seg_best.onnx"),
        { executionProviders: ["wasm"] }
      );

      try {
        emitStatus("Loading v2 Fog Hazard ONNX (38 MB)...");
        v2Session = await global.ort.InferenceSession.create(
          resolveModelUrl("fog_det_v2_best.onnx"),
          { executionProviders: ["wasm"] }
        );
      } catch (e) {
        console.warn("v2 hazard ONNX optional load skipped:", e);
        v2Session = null;
      }

      try {
        emitStatus("Loading Pothole ONNX (10 MB)...");
        potSession = await global.ort.InferenceSession.create(
          resolveModelUrl("pothole_best.onnx"),
          { executionProviders: ["wasm"] }
        );
      } catch (e) {
        console.warn("Pothole ONNX optional load skipped:", e);
        potSession = null;
      }
    })();

    try {
      await loadingPromise;
    } finally {
      if (onStatus) statusListeners.delete(onStatus);
      loadingPromise = null;
    }
  }

  function iouXYXY(a, b) {
    const ix1 = Math.max(a[0], b[0]);
    const iy1 = Math.max(a[1], b[1]);
    const ix2 = Math.min(a[2], b[2]);
    const iy2 = Math.min(a[3], b[3]);
    const iw = Math.max(0, ix2 - ix1);
    const ih = Math.max(0, iy2 - iy1);
    const inter = iw * ih;
    const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
    const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
    return inter / Math.max(areaA + areaB - inter, 1e-6);
  }

  function nmsIndices(boxes, scores, iouThresh) {
    const order = scores
      .map((s, idx) => [s, idx])
      .sort((a, b) => b[0] - a[0])
      .map((x) => x[1]);
    const keep = [];
    while (order.length > 0) {
      const cur = order.shift();
      keep.push(cur);
      for (let i = order.length - 1; i >= 0; i--) {
        if (iouXYXY(boxes[cur], boxes[order[i]]) > iouThresh) {
          order.splice(i, 1);
        }
      }
    }
    return keep;
  }

  let prevTracks = [];
  let lastTrackTs = 0;

  function updateTracks(detections, origW, origH, nowMs) {
    const dt = (nowMs - lastTrackTs) / 1000.0;
    if (dt <= 0.02 || dt > 2.5) {
      prevTracks = [];
    }
    lastTrackTs = nowMs;

    const used = new Set();
    const newTracks = [];
    const motionMap = new Map();

    detections.forEach((det, idx) => {
      if (det.label === "drivable_road") return;
      const [x1, y1, x2, y2] = det.box;
      const cxNorm = (x1 + x2) / (2.0 * Math.max(origW, 1));
      const bhNorm = (y2 - y1) / Math.max(origH, 1);

      let bestIdx = -1;
      let bestIou = 0.25;
      if (dt > 0.02 && dt <= 2.5) {
        prevTracks.forEach((pt, pIdx) => {
          if (used.has(pIdx) || pt.label !== det.label) return;
          const iou = iouXYXY(det.box, pt.box);
          if (iou > bestIou) {
            bestIou = iou;
            bestIdx = pIdx;
          }
        });
      }

      let emaDh = 0;
      let emaDcx = 0;
      if (bestIdx >= 0) {
        used.add(bestIdx);
        const pt = prevTracks[bestIdx];
        emaDh = 0.55 * ((bhNorm - pt.bhNorm) / dt) + 0.45 * pt.emaDh;
        emaDcx = 0.55 * ((cxNorm - pt.cxNorm) / dt) + 0.45 * pt.emaDcx;
      }

      const ttc = emaDh > 0.015 ? Math.min(Math.max(bhNorm / emaDh, 0.2), 15.0) : null;
      const horizon = Math.min(ttc !== null ? ttc : 1.2, 1.2);
      const cxPred = cxNorm + emaDcx * horizon;
      const isPassing =
        Math.abs(cxPred - 0.5) > Math.abs(cxNorm - 0.5) + 0.04 &&
        Math.abs(cxPred - 0.5) > 0.24;

      newTracks.push({ label: det.label, box: det.box, cxNorm, bhNorm, emaDh, emaDcx });
      motionMap.set(idx, { ttc, cxPred, isPassing });
    });

    prevTracks = newTracks;
    return motionMap;
  }

  function assessRisk(label, box, roadMask160, origW, origH, motion) {
    const [x1, y1, x2, y2] = box;
    const cxNorm = (x1 + x2) / (2.0 * Math.max(origW, 1));
    const y2Norm = y2 / Math.max(origH, 1);
    const bhNorm = (y2 - y1) / Math.max(origH, 1);

    const footY = Math.min(origH - 1, Math.floor(y2 - 0.15 * (y2 - y1)));
    const footYNorm = footY / Math.max(origH, 1);
    let inEgo = false;
    if (footYNorm >= 0.50) {
      const t = (footYNorm - 0.50) / 0.50;
      const leftX = 0.43 - t * 0.19;
      const rightX = 0.57 + t * 0.19;
      inEgo = cxNorm >= leftX && cxNorm <= rightX;
    }

    let onRoad = false;
    if (roadMask160) {
      const mx = Math.min(159, Math.max(0, Math.round(cxNorm * 159)));
      const my = Math.min(159, Math.max(0, Math.round(footYNorm * 159)));
      onRoad = roadMask160[my * 160 + mx] > 0;
    }

    const inCenter = cxNorm >= 0.26 && cxNorm <= 0.74;
    const inPath = (inEgo || onRoad) && inCenter;
    const ttc = motion ? motion.ttc : null;
    const cxPred = motion ? motion.cxPred : cxNorm;
    const predCenter = cxPred >= 0.28 && cxPred <= 0.72;

    if (motion && motion.isPassing && bhNorm < 0.36) {
      return ["GREEN", "PASSING"];
    }

    if (label === "pothole") {
      if (inPath && y2Norm >= 0.78) return ["RED", "BRAKE"];
      if (inPath && y2Norm >= 0.60) return ["YELLOW", "CAUTION"];
      return ["GREEN", "SAFE"];
    }
    if (
      label === "person" ||
      label === "animal" ||
      label === "two_wheeler" ||
      label === "four_wheeler_heavy"
    ) {
      if (predCenter && ttc !== null && ttc < 2.2 && bhNorm >= 0.12) return ["RED", `TTC ${ttc.toFixed(1)}s`];
      if (inPath && ((y2Norm >= 0.80 && bhNorm >= 0.22) || bhNorm >= 0.34)) return ["RED", "BRAKE"];
      if (predCenter && ttc !== null && ttc < 4.5 && bhNorm >= 0.08) return ["YELLOW", `TTC ${ttc.toFixed(1)}s`];
      if (inPath && ((y2Norm >= 0.70 && bhNorm >= 0.11) || bhNorm >= 0.18)) return ["YELLOW", "CAUTION"];
      return ["GREEN", "SAFE"];
    }
    const strictCenter = cxNorm >= 0.34 && cxNorm <= 0.66;
    if (inEgo && strictCenter && ((ttc !== null && ttc < 2.5) || (y2Norm >= 0.82 && bhNorm >= 0.32))) {
      return ["RED", "HIT RISK"];
    }
    if (inEgo && strictCenter && y2Norm >= 0.72 && bhNorm >= 0.18) {
      return ["YELLOW", "CAUTION"];
    }
    return ["GREEN", "SAFE"];
  }

  async function runBrowserInference(sourceEl, opts = {}, onStatus = null) {
    const preprocessFog = opts.preprocess_fog !== false;
    const enableTtc = opts.enable_ttc !== false;
    const segmentRoad = opts.segment_road !== false;

    await ensureSessions(onStatus);
    const t0 = performance.now();

    const origW = sourceEl.videoWidth || sourceEl.naturalWidth || sourceEl.width || 640;
    const origH = sourceEl.videoHeight || sourceEl.naturalHeight || sourceEl.height || 480;

    // Draw original image onto output canvas
    const outCanvas = document.createElement("canvas");
    outCanvas.width = origW;
    outCanvas.height = origH;
    const outCtx = outCanvas.getContext("2d");
    outCtx.drawImage(sourceEl, 0, 0, origW, origH);

    // Prepare 640x640 canvas for contrast check + ONNX input
    const inpCanvas = document.createElement("canvas");
    inpCanvas.width = 640;
    inpCanvas.height = 640;
    const inpCtx = inpCanvas.getContext("2d");
    inpCtx.drawImage(sourceEl, 0, 0, 640, 640);
    const imgData = inpCtx.getImageData(0, 0, 640, 640);
    const px = imgData.data;

    // Compute grayscale std-dev for visibility estimation
    let sum = 0;
    let sumSq = 0;
    const nPx = 640 * 640;
    for (let i = 0; i < px.length; i += 4) {
      const g = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
      sum += g;
      sumSq += g * g;
    }
    const mean = sum / nPx;
    const std = Math.sqrt(Math.max(0, sumSq / nPx - mean * mean));
    const visibilityPct = Math.round(Math.min(95, Math.max(12, (std / 75.0) * 100)));
    const severityPct = 100 - visibilityPct;

    let fogSeverity = "Clear";
    let hazardLevel = "Safe — Clear Path";
    if (visibilityPct < 35) {
      fogSeverity = "Dense Fog";
      hazardLevel = "High Risk — Reduced Stopping Distance";
    } else if (visibilityPct < 60) {
      fogSeverity = "Moderate Fog";
      hazardLevel = "Elevated Risk — Drive Cautiously";
    } else if (visibilityPct < 80) {
      fogSeverity = "Light Fog";
      hazardLevel = "Low Risk — Normal Awareness";
    }

    // Fast contrast boost on output canvas + tensor if enabled
    if (preprocessFog && std > 1 && std < 68) {
      const gain = Math.min(2.2, 58.0 / std);
      outCtx.filter = `contrast(${Math.round(gain * 100)}%) brightness(104%)`;
      outCtx.drawImage(sourceEl, 0, 0, origW, origH);
      outCtx.filter = "none";

      inpCtx.filter = `contrast(${Math.round(gain * 100)}%) brightness(104%)`;
      inpCtx.drawImage(sourceEl, 0, 0, 640, 640);
      inpCtx.filter = "none";
    }

    const procPx = inpCtx.getImageData(0, 0, 640, 640).data;
    const tensorData = new Float32Array(3 * 640 * 640);
    const plane = 640 * 640;
    for (let i = 0; i < plane; i++) {
      const j = i * 4;
      tensorData[i] = procPx[j] / 255.0;
      tensorData[plane + i] = procPx[j + 1] / 255.0;
      tensorData[2 * plane + i] = procPx[j + 2] / 255.0;
    }
    const inputTensor = new global.ort.Tensor("float32", tensorData, [1, 3, 640, 640]);

    // 1. Run segmentation model
    const segFeeds = {};
    segFeeds[segSession.inputNames[0]] = inputTensor;
    const segOut = await segSession.run(segFeeds);
    const out0 = segOut[segSession.outputNames[0]].data; // (1, 42, 8400)
    const out1 = segOut[segSession.outputNames[1]].data; // (1, 32, 160, 160)

    const numAnchors = 8400;
    const sx = origW / 640.0;
    const sy = origH / 640.0;
    const confThresh = 0.35;

    const candByCls = Array.from({ length: 6 }, () => ({
      boxes: [],
      scores: [],
      indices: [],
    }));

    for (let a = 0; a < numAnchors; a++) {
      let bestCls = 0;
      let bestConf = out0[4 * numAnchors + a];
      for (let c = 1; c < 6; c++) {
        const sc = out0[(4 + c) * numAnchors + a];
        if (sc > bestConf) {
          bestConf = sc;
          bestCls = c;
        }
      }
      if (bestConf < confThresh) continue;
      const cx = out0[0 * numAnchors + a];
      const cy = out0[1 * numAnchors + a];
      const bw = out0[2 * numAnchors + a];
      const bh = out0[3 * numAnchors + a];
      candByCls[bestCls].boxes.push([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]);
      candByCls[bestCls].scores.push(bestConf);
      candByCls[bestCls].indices.push(a);
    }

    const detections = [];
    const roadMask160 = new Uint8Array(160 * 160);
    let hasRoadMask = false;

    const byLabel = {};
    const addCand = (lbl, box640, conf) => {
      if (!byLabel[lbl]) byLabel[lbl] = { boxes: [], scores: [] };
      byLabel[lbl].boxes.push(box640);
      byLabel[lbl].scores.push(conf);
    };

    for (let c = 0; c < 6; c++) {
      // Keep v1 for drivable_road, two_wheeler, roadside_obstacle, person, animal;
      // defer four_wheeler_heavy to v2 when loaded (far better in dense fog).
      if (v2Session && c === 4) continue;
      const bucket = candByCls[c];
      if (bucket.boxes.length === 0) continue;
      const kept = nmsIndices(bucket.boxes, bucket.scores, 0.50);
      for (const k of kept) {
        const b640 = bucket.boxes[k];
        const conf = bucket.scores[k];
        const anchorIdx = bucket.indices[k];

        if (c === 0) {
          if (segmentRoad) {
            hasRoadMask = true;
            const coeffs = new Float32Array(32);
            for (let m = 0; m < 32; m++) {
              coeffs[m] = out0[(10 + m) * numAnchors + anchorIdx];
            }
            const px1 = Math.max(0, Math.floor(b640[0] / 4));
            const py1 = Math.max(0, Math.floor(b640[1] / 4));
            const px2 = Math.min(160, Math.ceil(b640[2] / 4));
            const py2 = Math.min(160, Math.ceil(b640[3] / 4));
            for (let y = py1; y < py2; y++) {
              for (let x = px1; x < px2; x++) {
                let dot = 0;
                const pix = y * 160 + x;
                for (let m = 0; m < 32; m++) {
                  dot += coeffs[m] * out1[m * 25600 + pix];
                }
                if (1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, dot)))) > 0.5) {
                  roadMask160[pix] = 1;
                }
              }
            }
          }
          detections.push({
            label: "drivable_road",
            conf,
            box: [
              Math.max(0, Math.round(b640[0] * sx)),
              Math.max(0, Math.round(b640[1] * sy)),
              Math.min(origW, Math.round(b640[2] * sx)),
              Math.min(origH, Math.round(b640[3] * sy)),
            ],
          });
        } else {
          addCand(SEG_CLASSES[c], b640, conf);
        }
      }
    }

    // 1b. Run v2 dense-fog hazard detector and merge with v1 via per-label NMS
    if (v2Session) {
      const v2Feeds = {};
      v2Feeds[v2Session.inputNames[0]] = inputTensor;
      const v2Out = (await v2Session.run(v2Feeds))[v2Session.outputNames[0]].data;
      for (let a = 0; a < numAnchors; a++) {
        let bestC = 0;
        let bestS = v2Out[4 * numAnchors + a];
        for (let c = 1; c < 5; c++) {
          const s = v2Out[(4 + c) * numAnchors + a];
          if (s > bestS) {
            bestS = s;
            bestC = c;
          }
        }
        if (bestS < confThresh) continue;
        const cx = v2Out[0 * numAnchors + a];
        const cy = v2Out[1 * numAnchors + a];
        const bw = v2Out[2 * numAnchors + a];
        const bh = v2Out[3 * numAnchors + a];
        addCand(V2_CLASSES[bestC], [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], bestS);
      }
    }

    for (const [lbl, bucket] of Object.entries(byLabel)) {
      for (const k of nmsIndices(bucket.boxes, bucket.scores, 0.50)) {
        const b640 = bucket.boxes[k];
        detections.push({
          label: lbl,
          conf: bucket.scores[k],
          box: [
            Math.max(0, Math.round(b640[0] * sx)),
            Math.max(0, Math.round(b640[1] * sy)),
            Math.min(origW, Math.round(b640[2] * sx)),
            Math.min(origH, Math.round(b640[3] * sy)),
          ],
        });
      }
    }

    // 2. Run pothole model if loaded
    if (potSession) {
      const potFeeds = {};
      potFeeds[potSession.inputNames[0]] = inputTensor;
      const potOut = (await potSession.run(potFeeds))[potSession.outputNames[0]].data;
      const pBoxes = [];
      const pScores = [];
      for (let a = 0; a < numAnchors; a++) {
        const cf = potOut[4 * numAnchors + a];
        if (cf < 0.35) continue;
        const cx = potOut[0 * numAnchors + a];
        const cy = potOut[1 * numAnchors + a];
        const bw = potOut[2 * numAnchors + a];
        const bh = potOut[3 * numAnchors + a];
        pBoxes.push([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]);
        pScores.push(cf);
      }
      if (pBoxes.length > 0) {
        for (const k of nmsIndices(pBoxes, pScores, 0.50)) {
          const b640 = pBoxes[k];
          detections.push({
            label: "pothole",
            conf: pScores[k],
            box: [
              Math.max(0, Math.round(b640[0] * sx)),
              Math.max(0, Math.round(b640[1] * sy)),
              Math.min(origW, Math.round(b640[2] * sx)),
              Math.min(origH, Math.round(b640[3] * sy)),
            ],
          });
        }
      }
    }

    // Draw translucent drivable road mask
    if (segmentRoad && hasRoadMask) {
      const mCan = document.createElement("canvas");
      mCan.width = 160;
      mCan.height = 160;
      const mCtx = mCan.getContext("2d");
      const mImg = mCtx.createImageData(160, 160);
      for (let i = 0; i < 25600; i++) {
        if (roadMask160[i]) {
          mImg.data[i * 4] = 56;
          mImg.data[i * 4 + 1] = 189;
          mImg.data[i * 4 + 2] = 248;
          mImg.data[i * 4 + 3] = 75;
        }
      }
      mCtx.putImageData(mImg, 0, 0);
      outCtx.drawImage(mCan, 0, 0, origW, origH);
    }

    // Score & draw boxes
    const scoresByClass = {};
    const riskCounts = { RED: 0, YELLOW: 0, GREEN: 0 };
    const redLabels = new Set();
    const yellowLabels = new Set();

    const fontPx = Math.max(12, Math.min(18, Math.round(origW / 45)));
    outCtx.font = `600 ${fontPx}px Inter, sans-serif`;

    const motionMap = enableTtc ? updateTracks(detections, origW, origH, performance.now()) : new Map();

    for (let idx = 0; idx < detections.length; idx++) {
      const det = detections[idx];
      if (!scoresByClass[det.label]) scoresByClass[det.label] = [];
      scoresByClass[det.label].push(det.conf);
      if (det.label === "drivable_road") continue;

      const [risk, tag] = assessRisk(
        det.label,
        det.box,
        hasRoadMask ? roadMask160 : null,
        origW,
        origH,
        motionMap.get(idx)
      );
      riskCounts[risk]++;
      const cleanName = det.label.replace(/_/g, " ");
      if (risk === "RED") redLabels.add(cleanName);
      else if (risk === "YELLOW") yellowLabels.add(cleanName);

      const [x1, y1, x2, y2] = det.box;
      const color = RISK_HEX[risk];
      outCtx.strokeStyle = color;
      outCtx.lineWidth = risk === "RED" ? 3 : risk === "YELLOW" ? 2 : 1.5;
      outCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      const text = `${cleanName} [${tag}] ${Math.round(det.conf * 100)}%`;
      const tw = outCtx.measureText(text).width + 10;
      const th = fontPx + 6;
      const ly = Math.max(0, y1 - th);
      outCtx.fillStyle = color;
      outCtx.fillRect(x1, ly, tw, th);
      outCtx.fillStyle = risk === "RED" ? "#ffffff" : "#0b1120";
      outCtx.fillText(text, x1 + 5, ly + fontPx);
    }

    const detSummary = Object.entries(scoresByClass).map(([cls, arr]) => ({
      class: cls,
      count: arr.length,
      confidence: Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(2)),
    }));

    let alertTriggered = false;
    let alertMsg = "";
    if (riskCounts.RED > 0) {
      alertTriggered = enableTtc;
      alertMsg = `BRAKE NOW: ${[...redLabels].join(", ")} in crash zone!`;
      hazardLevel = "CRITICAL — Imminent Collision Risk";
    } else if (riskCounts.YELLOW > 0) {
      alertTriggered = enableTtc && (fogSeverity === "Dense Fog" || fogSeverity === "Moderate Fog");
      alertMsg = `CAUTION: ${[...yellowLabels].join(", ")} ahead in ${fogSeverity}`;
      hazardLevel = "Elevated Risk — Mid-Range Hazard in Path";
    }

    const visPen = fogSeverity === "Dense Fog" ? 15 : fogSeverity === "Moderate Fog" ? 8 : 0;
    const safetyScore = Math.max(0, Math.min(100, 100 - visPen - riskCounts.RED * 35 - riskCounts.YELLOW * 15));
    const summaryStr = detSummary.slice(0, 4).map((d) => `${d.count} ${d.class}`).join(", ");
    return {
      annotated_image: outCanvas.toDataURL("image/jpeg", 0.88),
      fog_severity: fogSeverity,
      severity_pct: severityPct,
      visibility_pct: visibilityPct,
      visibility_range: visibilityPct < 40 ? "Low visibility" : "Moderate visibility",
      hazard_level: hazardLevel,
      safety_score: safetyScore,
      alert_triggered: alertTriggered,
      alert_message: alertMsg,
      inference_ms: Math.round(performance.now() - t0),
      resolution: `${origW} x ${origH}`,
      detections: detSummary,
      analysis: `Safety Score: ${safetyScore}/100 | ${fogSeverity} (${visibilityPct}% visibility, Browser ONNX). Risk: ${riskCounts.RED} Red, ${riskCounts.YELLOW} Yellow, ${riskCounts.GREEN} Green. ${
        detSummary.length ? `Detected ${summaryStr}.` : "No hazards detected above 35% confidence."
      }`,
    };
  }

  global.FogVisionBrowser = {
    ensureSessions,
    runBrowserInference,
  };
})(window);

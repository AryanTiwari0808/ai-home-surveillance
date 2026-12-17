/*
 * AI Home Surveillance: in-browser person detection demo.
 *
 * Same idea as the Python demo (../demo/app.py), but runs on the visitor's device:
 *   1. ANALYSE: step through the first 15 s of the video and run YOLOv8n (ONNX Runtime Web)
 *      on 10 frames per second with WebGPU (graphics card), or 2 per second on the CPU fallback.
 *   2. PLAY:    play the video on a canvas and draw the most recent boxes on every frame
 *      (like the Python demo re-using the last boxes on skipped frames), while the
 *      browser records the canvas so the result can be downloaded.
 * Boxes are stored down to a low confidence, so moving the slider re-filters
 * instantly without re-running the model.
 */

// ── Settings (same limits as the Python demo) ───────────────────
const MAX_SECONDS     = 15;   // only the first 15 s are analysed
const FPS_WEBGPU      = 10;   // analysed frames per second on WebGPU (≈ every 3rd frame of a 30 fps video)
const FPS_CPU         = 2;    // ...and on the slower CPU (WebAssembly) fallback
const MAX_UPLOAD_MB   = 50;
const DISPLAY_MAX_W   = 640;  // canvas width
const INPUT_SIZE      = 640;  // YOLOv8n input is 640x640
const NUM_BOXES       = 8400; // candidate boxes YOLOv8n outputs at 640x640
const PERSON_ROW      = 4;    // output rows 0-3 = box, row 4 = "person" score (COCO class 0)
const MIN_STORED_CONF = 0.1;  // lowest value the slider can reach
const IOU_THRESHOLD   = 0.7;  // NMS overlap limit (Ultralytics' default)
const MAX_DETECTIONS  = 300;

const ORT_VERSION = "1.31.1";
const MODEL_URL   = "yolov8n.onnx";
const SAMPLES = [
  { file: "plaza_high_angle_853889_720p.mp4",       label: "Plaza (high angle, black & white)" },
  { file: "crosswalk_high_angle_37247586_720p.mp4", label: "Crosswalk (aerial view)" },
  { file: "park_overhead_10871054_720p.mp4",        label: "Park path (overhead, portrait)" },
];

// ── Page elements ───────────────────────────────────────────────
const $ = (id) => document.getElementById(id);
const video = $("video"), view = $("view"), ctx = view.getContext("2d");
const sampleSel = $("sample"), upload = $("upload"), conf = $("conf"), confValue = $("confValue");
const runBtn = $("run"), replayBtn = $("replay"), download = $("download");
const bar = $("bar"), statusEl = $("status"), summaryEl = $("summary");

// off-screen canvas used to build the 640x640 model input
const pre = document.createElement("canvas");
pre.width = pre.height = INPUT_SIZE;
const preCtx = pre.getContext("2d", { willReadFrequently: true });

let session = null;     // the loaded ONNX model
let backend = "";       // "WebGPU" or "WebAssembly (CPU)"
let analysisFps = FPS_CPU;
let currentSrc = null;  // URL of the selected video
let uploadUrl = null;   // object URL for an uploaded file (freed when replaced)
let results = null;     // { samples: [{t, ms, people}], duration, vw, vh, totalMs }
let busy = false;

const setStatus = (msg) => { statusEl.textContent = msg; };
const setProgress = (f) => { bar.style.width = `${Math.round(f * 100)}%`; };
const threshold = () => parseFloat(conf.value);

// ── 1. Load the model ───────────────────────────────────────────
async function loadModel() {
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  // Multi-threading needs special server headers; fall back to 1 thread when they're missing.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

  // Try the graphics card first (~10x faster). A test run catches GPUs that load but can't run it.
  if (navigator.gpu) {
    try {
      session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ["webgpu"] });
      const dummy = new ort.Tensor("float32", new Float32Array(3 * INPUT_SIZE * INPUT_SIZE), [1, 3, INPUT_SIZE, INPUT_SIZE]);
      await session.run({ [session.inputNames[0]]: dummy });
      backend = "WebGPU";
      analysisFps = FPS_WEBGPU;
      return;
    } catch (err) {
      console.warn("WebGPU unavailable, using CPU:", err);
    }
  }
  session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });
  backend = "WebAssembly (CPU)";
  analysisFps = FPS_CPU;
}

// ── 2. Video helpers ────────────────────────────────────────────
// Sample clips are downloaded fully into memory first. Seeking needs the server to support
// "range requests"; in-memory (blob) video always supports it, whatever the server does.
const blobCache = {};
async function toBlobUrl(src) {
  if (src.startsWith("blob:")) return src;  // uploads are already in memory
  if (!blobCache[src]) {
    const res = await fetch(src);
    if (!res.ok) throw new Error(`Couldn't download ${src} (${res.status})`);
    blobCache[src] = URL.createObjectURL(await res.blob());
  }
  return blobCache[src];
}

async function loadVideo(src) {
  const url = await toBlobUrl(src);
  if (video.src === url && video.readyState >= 2) return;  // already loaded
  return new Promise((resolve, reject) => {
    video.onloadeddata = () => resolve();
    video.onerror = () => reject(new Error("Couldn't open that video. Try an .mp4 file."));
    video.src = url;
    video.load();
  });
}

// Jump to time t. "seeked" fires once the new frame is ready to be copied.
function seek(t) {
  return new Promise((resolve) => {
    video.addEventListener("seeked", resolve, { once: true });
    video.currentTime = t;
  });
}

function sizeCanvas() {
  const scale = Math.min(1, DISPLAY_MAX_W / video.videoWidth);
  view.width  = Math.round(video.videoWidth * scale);
  view.height = Math.round(video.videoHeight * scale);
  return scale;
}

// ── 3. Detection (mirrors demo/detection.py) ────────────────────
// Letterbox the frame into 640x640 (scale to fit, grey padding), as Ultralytics does.
function frameToTensor() {
  const vw = video.videoWidth, vh = video.videoHeight;
  const r = Math.min(INPUT_SIZE / vw, INPUT_SIZE / vh);
  const nw = Math.round(vw * r), nh = Math.round(vh * r);
  const px = Math.floor((INPUT_SIZE - nw) / 2), py = Math.floor((INPUT_SIZE - nh) / 2);

  preCtx.fillStyle = "rgb(114,114,114)";
  preCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  preCtx.drawImage(video, px, py, nw, nh);
  const rgba = preCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;

  // RGBA pixels -> 3 colour planes (R, G, B) scaled to 0..1, shape [1, 3, 640, 640]
  const area = INPUT_SIZE * INPUT_SIZE;
  const data = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    data[i]            = rgba[i * 4]     / 255;
    data[i + area]     = rgba[i * 4 + 1] / 255;
    data[i + 2 * area] = rgba[i * 4 + 2] / 255;
  }
  return { tensor: new ort.Tensor("float32", data, [1, 3, INPUT_SIZE, INPUT_SIZE]), r, px, py };
}

// Overlap of two boxes: intersection area / union area (0 = apart, 1 = identical).
function iou(a, b) {
  const w = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const h = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = w * h;
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter + 1e-9);
}

// Returns people as {x1, y1, x2, y2, conf} in original video pixels.
async function detectPeople() {
  const { tensor, r, px, py } = frameToTensor();
  const out = await session.run({ [session.inputNames[0]]: tensor });
  const o = out[session.outputNames[0]].data;  // [1, 84, 8400], stored row by row
  const vw = video.videoWidth, vh = video.videoHeight;

  // 1. keep candidate boxes whose "person" score is high enough
  const candidates = [];
  for (let j = 0; j < NUM_BOXES; j++) {
    const score = o[PERSON_ROW * NUM_BOXES + j];
    if (score < MIN_STORED_CONF) continue;
    const cx = o[j], cy = o[NUM_BOXES + j], w = o[2 * NUM_BOXES + j], h = o[3 * NUM_BOXES + j];
    candidates.push({  // centre/size in 640x640 input -> corners in video pixels
      x1: Math.max(0, (cx - w / 2 - px) / r), y1: Math.max(0, (cy - h / 2 - py) / r),
      x2: Math.min(vw, (cx + w / 2 - px) / r), y2: Math.min(vh, (cy + h / 2 - py) / r),
      conf: score,
    });
  }

  // 2. non-max suppression: the model finds each person several times; keep the
  //    highest-scoring box and drop others that overlap it too much
  candidates.sort((a, b) => b.conf - a.conf);
  const people = [];
  for (const c of candidates) {
    if (people.every((p) => iou(c, p) <= IOU_THRESHOLD)) people.push(c);
    if (people.length >= MAX_DETECTIONS) break;
  }
  return people;
}

// Same look as detector.py: green boxes, "Person NN%", red border if anyone found.
function drawFrame(people, scale) {
  ctx.drawImage(video, 0, 0, view.width, view.height);
  const shown = people.filter((p) => p.conf >= threshold());
  ctx.lineWidth = 2;
  ctx.strokeStyle = ctx.fillStyle = "#00ff00";
  ctx.font = "600 15px system-ui, sans-serif";
  for (const p of shown) {
    const x = p.x1 * scale, y = p.y1 * scale;
    ctx.strokeRect(x, y, (p.x2 - p.x1) * scale, (p.y2 - p.y1) * scale);
    ctx.fillText(`Person ${Math.round(p.conf * 100)}%`, x, Math.max(y - 6, 14));
  }
  if (shown.length) {
    ctx.lineWidth = 4;
    ctx.strokeStyle = "#ff0000";
    ctx.strokeRect(2, 2, view.width - 4, view.height - 4);
  }
}

// The most recent analysed frame at time t (skipped frames re-use its boxes).
function peopleAt(t) {
  if (!results || !results.samples.length) return [];
  const i = Math.min(results.samples.length - 1, Math.max(0, Math.floor(t * results.fps + 1e-6)));
  return results.samples[i].people;
}

// ── 4. Pass 1: analyse ──────────────────────────────────────────
async function analyse() {
  busy = true;
  setButtons();
  download.classList.add("hidden");
  summaryEl.classList.add("hidden");
  setProgress(0);
  try {
    setStatus("Opening video…");
    await loadVideo(currentSrc);
    const duration = Math.min(isFinite(video.duration) ? video.duration : MAX_SECONDS, MAX_SECONDS);
    const fps = analysisFps;
    const n = Math.max(1, Math.floor(duration * fps));
    const scale = sizeCanvas();
    const samples = [];
    const start = performance.now();

    for (let i = 0; i < n; i++) {
      const t = i / fps;
      await seek(Math.min(t, video.duration - 0.001));
      const t0 = performance.now();
      const people = await detectPeople();
      samples.push({ t, ms: performance.now() - t0, people });
      drawFrame(people, scale);  // show progress live
      setProgress((i + 1) / n);
      setStatus(`Analysing frame ${i + 1} of ${n}…`);
    }
    results = { samples, duration, fps, vw: video.videoWidth, vh: video.videoHeight,
                totalMs: performance.now() - start };
    updateSummary();
    await play();
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${err.message}`);
    busy = false;
    setButtons();
  }
}

// ── 5. Pass 2: play with boxes and record ───────────────────────
async function play() {
  busy = true;
  setButtons();
  download.classList.add("hidden");
  const scale = sizeCanvas();
  await seek(0);

  // record the canvas so the visitor can download the annotated video
  const mime = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"]
    .find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported(m));
  let recorder = null;
  const chunks = [];
  if (mime) {
    recorder = new MediaRecorder(view.captureStream(30), { mimeType: mime });
    recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    recorder.onstop = () => {
      if (download.href.startsWith("blob:")) URL.revokeObjectURL(download.href);
      download.href = URL.createObjectURL(new Blob(chunks, { type: "video/webm" }));
      download.classList.remove("hidden");
    };
    recorder.start();
  }

  setStatus("Playing the annotated video…");
  let finished = false;
  const finish = () => {
    if (finished) return;
    finished = true;
    video.pause();
    if (recorder && recorder.state !== "inactive") recorder.stop();
    busy = false;
    setButtons();
    setProgress(1);
    setStatus("Done. Move the slider to change the threshold, or press Replay.");
  };
  video.onended = finish;

  const loop = () => {
    if (finished) return;
    const t = video.currentTime;
    drawFrame(peopleAt(t), scale);
    setProgress(t / results.duration);
    if (t >= results.duration) return finish();
    requestAnimationFrame(loop);
  };
  await video.play();
  requestAnimationFrame(loop);
}

// ── 6. Summary table (recomputed when the slider moves) ─────────
function updateSummary() {
  if (!results) return;
  const th = threshold();
  const counts = results.samples.map((s) => s.people.filter((p) => p.conf >= th).length);
  const avgMs = results.samples.reduce((a, s) => a + s.ms, 0) / results.samples.length;
  const rows = [
    ["Video analysed", `first ${results.duration.toFixed(1)} s (${results.vw}×${results.vh})`],
    ["Frames analysed by YOLO", `${results.samples.length} (${results.fps} per second)`],
    ["Analysed frames with a person", counts.filter((c) => c > 0).length],
    ["Most people in one frame", Math.max(0, ...counts)],
    ["Average YOLO time per frame", `${avgMs.toFixed(0)} ms (your device, ${backend})`],
    ["Total analysis time", `${(results.totalMs / 1000).toFixed(1)} s`],
    ["Confidence threshold", th.toFixed(2)],
  ];
  summaryEl.tBodies[0].innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
  summaryEl.classList.remove("hidden");
}

// ── 7. UI wiring ────────────────────────────────────────────────
function setButtons() {
  runBtn.disabled = busy || !session || !currentSrc;
  replayBtn.disabled = busy || !results;
  sampleSel.disabled = upload.disabled = busy;
  if (session) runBtn.textContent = busy ? "Working…" : "Detect people";
}

async function preview(src) {
  results = null;
  summaryEl.classList.add("hidden");
  download.classList.add("hidden");
  setProgress(0);
  try {
    await loadVideo(src);
    sizeCanvas();
    await seek(0);
    ctx.drawImage(video, 0, 0, view.width, view.height);
  } catch (err) {
    setStatus(`Error: ${err.message}`);
  }
  setButtons();
}

for (const s of SAMPLES) sampleSel.add(new Option(s.label, `samples/${s.file}`));
sampleSel.add(new Option("Your uploaded video", "upload"));
sampleSel.options[sampleSel.options.length - 1].hidden = true;

sampleSel.addEventListener("change", () => {
  if (sampleSel.value === "upload") return;
  upload.value = "";
  currentSrc = sampleSel.value;
  preview(currentSrc);
});

upload.addEventListener("change", () => {
  const file = upload.files[0];
  if (!file) return;
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
    setStatus(`That file is over ${MAX_UPLOAD_MB} MB. Please use a shorter clip.`);
    upload.value = "";
    return;
  }
  if (uploadUrl) URL.revokeObjectURL(uploadUrl);
  uploadUrl = URL.createObjectURL(file);  // stays on this device, nothing is uploaded
  currentSrc = uploadUrl;
  sampleSel.value = "upload";
  preview(currentSrc);
});

conf.addEventListener("input", () => {
  confValue.textContent = threshold().toFixed(2);
  if (!results) return;
  updateSummary();
  if (!busy) {
    drawFrame(peopleAt(video.currentTime), sizeCanvas());
    download.classList.add("hidden");  // old download no longer matches; Replay re-records
  }
});

runBtn.addEventListener("click", analyse);
replayBtn.addEventListener("click", play);

// start-up
currentSrc = sampleSel.value;
preview(currentSrc);
loadModel()
  .then(() => {
    setStatus(backend === "WebGPU"
      ? "Ready (using your graphics card). Pick a clip and press Detect people."
      : "Ready (CPU mode: no WebGPU in this browser, so fewer frames are analysed). Pick a clip and press Detect people.");
    setButtons();
  })
  .catch((err) => { console.error(err); setStatus(`Couldn't load the model: ${err.message}`); });

# AI Home Surveillance System: Project Report

**Author:** Aryan Tiwari
**Started:** June 2026 · **Last updated:** December 2026
**Live demo:** https://huggingface.co/spaces/AryanTiwari0808/ai-home-surveillance-demo
**Code:** https://github.com/AryanTiwari0808/ai-home-surveillance
**License:** AGPL-3.0

![YOLOv8n person detection on a sample clip](demo.gif)

---

## 1. Summary

A real-time person-detection system that turns an existing home CCTV setup into a smart
one, without new hardware. It reads live RTSP streams from a CP Plus DVR, runs
**YOLOv8-nano** on each camera, and sends a **Telegram** photo alert when a person
appears. A Telegram bot can also fetch recorded footage from the DVR on request.

A public demo runs the same detection model **in the visitor's browser**
(ONNX Runtime Web on WebGPU), so anyone can try it without access to my cameras,
and their video never leaves their device.

| | |
|---|---|
| Cameras | 3 (CP Plus DVR, RTSP) |
| Model | YOLOv8n (Ultralytics), person class only |
| Alerts | Telegram photo when someone arrives, per camera |
| Live view | 2×2 grid (3 cameras + status tile), 1280×720 |
| Public demo | Static Hugging Face Space, runs on the visitor's GPU |

---

## 2. Goal

Most home CCTV systems only record. Someone has to watch the footage to notice
anything. The goal was to:

1. Detect people automatically on **existing** cameras (no new hardware).
2. Notify my phone instantly with a snapshot.
3. Let me pull a recording from any camera and time **from Telegram**, without
   opening the DVR software.
4. Show the work publicly without exposing my cameras or credentials.

---

## 3. Features

- **Live multi-camera monitoring:** 3 RTSP streams processed at the same time.
- **Person detection:** YOLOv8n with a confidence threshold of 0.5. Green boxes
  with "Person NN%", and a red border on any camera with a confirmed person.
- **Telegram alerts:** an annotated snapshot sent to my phone when a person
  arrives, even if someone else is already in view. Someone who stays in view
  triggers only one alert, so I don't get spammed.
- **Telegram bot commands:**
  - `/fetch` asks for a date, camera and time, then downloads that recording
    from the DVR with FFmpeg and sends it to the chat.
  - `/status` shows whether the system is running.
  - `/cancel` stops a fetch.
- **Owner-only bot:** commands are accepted only from my own chat ID.
- **Secrets kept out of code:** all credentials live in a git-ignored `.env` file.
- **Two public demos:** one in the browser (WebGPU) and one Gradio app (Python).

---

## 4. Architecture (live system)

The live system uses **four kinds of threads**, each with one job, so slow work in
one place never freezes the others.

```mermaid
flowchart LR
    DVR[("CP Plus DVR<br/>3 RTSP streams")]
    subgraph Capture["Capture threads (x3)"]
        C1["capture-1"]
        C2["capture-2"]
        C3["capture-3"]
    end
    F[["latest raw frame<br/>per camera"]]
    I["Inference thread<br/>YOLOv8n detect()"]
    A[["annotated frames"]]
    Q[["alert queue<br/>max 10"]]
    AL["Alert thread"]
    M["Main thread<br/>2x2 grid + window"]
    TG(["Telegram"])

    DVR --> C1 & C2 & C3 --> F --> I
    I --> A --> M
    I -- person just arrived --> Q --> AL --> TG
```

| Thread | Job | Why it is separate |
|---|---|---|
| Capture (one per camera) | Reads frames nonstop and keeps only the **latest** one | Slow detection never builds a backlog of old frames |
| Inference (one) | Runs `detect()` on each camera's latest frame | The YOLO model and the per-camera last-seen times are used by one thread only, so no sharing problems |
| Alert (one) | Sends queued alerts to Telegram | An upload can take seconds; it must not freeze anything |
| Main | Builds the grid and shows the window | OpenCV windows must run on the main thread |

**Design details**
- Each camera's frame is protected by its own lock. The annotated frames share one lock.
- The alert queue is **bounded (10)**, so alerts can't pile up in memory.
- **Internet outages:** detection only needs the local network, so it keeps running. Alerts
  are saved to disk, and when Telegram is reachable again each camera sends one summary:
  how many people were detected, the first and last times, and up to 4 photos (first, two
  from the middle, last).
- A dropped camera waits **1 s** before reconnecting instead of retrying in a tight loop.
  A camera that is offline at startup is retried every **30 s**.
- The status tile shows a live **"AI: N frames/s"** counter.

### Telegram `/fetch` flow

```mermaid
sequenceDiagram
    actor Me
    participant Bot as Telegram bot
    participant Clip as clipper.py
    participant DVR
    Me->>Bot: /fetch
    Bot->>Me: Pick a date (Today / Yesterday / type one)
    Me->>Bot: date
    Bot->>Me: Pick a camera
    Me->>Bot: camera
    Bot->>Me: Type a time (HH:MM)
    Me->>Bot: 14:30
    Bot->>Clip: fetch_clip(channel, date, time) in a background thread
    Clip->>DVR: RTSP playback URL via FFmpeg
    DVR-->>Clip: video stream
    Clip-->>Bot: clips/clip_chN_....mp4
    Bot->>Me: video
```

---

## 5. How detection works

1. Each frame is resized to a **640×360** tile.
2. YOLOv8n (`yolov8n.pt`, ~6 MB) runs on the tile and returns boxes for 80 object types.
3. Only **person** boxes with confidence **≥ 0.5** are kept.
4. Each person gets a green box and a "Person NN%" label. The tile gets a red border once a person is confirmed.
5. A person counts as confirmed after appearing in **3** analysed frames in a row
   (`CONFIRM_FRAMES` in `config.py`), which filters out one-frame mistakes such as shadows.
6. If there are more confirmed people at once than in the last **4 s**
   (`ABSENCE_RESET` in `config.py`), someone has arrived and an alert is queued.

---

## 6. Security

The project handles camera credentials and a bot token, so security mattered:

| Area | What was done |
|---|---|
| Secrets in code | All credentials (Telegram token, chat ID, DVR IP/user/password) moved to a git-ignored `.env`. `config.py` reads them with `python-dotenv` and builds the RTSP URLs from them. `.env.example` documents the names with placeholders. |
| Git history | Credentials were removed from the code and the Git history was cleaned. The DVR password was changed. |
| Logs | Camera URLs (which contain the login) are never printed. FFmpeg errors and subprocess timeouts, which repeat the full URL, are **redacted** before printing. |
| Telegram bot | Commands are only accepted from the owner's chat ID. Other users are ignored. |
| Public demo | No cameras, RTSP, credentials or Telegram. Visitors' videos are processed on their own device. |
| Repo hygiene | `.gitignore` covers the virtual environment, recordings, model weights, logs, IDE files and `.env`. The 1.2 GB virtual environment and private recordings stay on my PC; only source code, demos and docs are in the repo. |

---

## 7. Performance

### Threading refactor (simulated test)
The pipeline originally ran detection and Telegram uploads inside the display loop.
It was tested with 3 sample videos standing in for cameras and a fake Telegram
upload that takes 5 seconds:

| | Before (single loop) | After (threads) |
|---|---|---|
| Display updates | 0.4 per second | **9.3 per second** |
| Longest display freeze | **6.09 s** | **0.18 s** |

*These numbers are from a simulated test on my laptop, not from the live cameras.*

### Browser demo (YOLOv8n, 640×640 input)

| Backend | Time per frame | 14-second clip |
|---|---|---|
| WebAssembly, 1 CPU thread | ~1.8 s | ~4 minutes |
| **WebGPU** (graphics card) | **~200 ms** | **~40 s** |

---

## 8. Public demos

### 8.1 Browser demo (live on Hugging Face): `demo-web/`
Hugging Face's free tier only hosts **static** pages for new Spaces (Gradio apps
need a paid plan), so the model runs in the visitor's browser.

```mermaid
flowchart LR
    V["Sample clip or<br/>your own video"] --> B["Loaded into memory<br/>(blob URL)"]
    B --> P1["Pass 1: analyse<br/>10 frames/s (WebGPU)<br/>2 frames/s (CPU)"]
    P1 --> Y["YOLOv8n ONNX<br/>ONNX Runtime Web"]
    Y --> N["Person filter + NMS<br/>(JavaScript)"]
    N --> S[("stored boxes")]
    S --> P2["Pass 2: play video,<br/>draw latest boxes"]
    P2 --> O["Annotated playback<br/>+ summary + .webm download"]
    S --> SL["Confidence slider<br/>re-filters instantly"]
```

- YOLOv8n is exported to **ONNX** (12 MB) with `export_model.py`.
- It runs on **WebGPU** when available and falls back to the CPU (WebAssembly).
- **Non-max suppression** (removing duplicate boxes) is written in JavaScript.
  On the sample clips its person counts closely match Ultralytics' own results.
- Boxes are stored down to 0.1 confidence, so the slider updates results without re-running the model.
- Limits: first 15 s of video, uploads up to 50 MB.

### 8.2 Gradio app (run locally): `demo/`
A Python version of the demo that reuses the detection logic from `detector.py`
without any config, RTSP or Telegram. It processes the first 15 s, runs YOLO on
every 3rd frame (frames in between reuse the last boxes), and writes
browser-playable H.264 video with `imageio-ffmpeg`.

---

## 9. Challenges and solutions

| Problem | Cause | Solution |
|---|---|---|
| Live view froze during alerts | Detection and Telegram uploads ran in the display loop | Split into capture, inference and alert threads with a bounded queue |
| Gradio Space refused (payment required) | Hugging Face now requires a paid plan for Gradio on free CPU | Built a static Space; the model runs in the browser |
| Browser demo took 1.8 s per frame | WebAssembly ran on a single CPU thread | Switched to WebGPU, about 9× faster |
| WebGPU crashed on the model | The NMS step built into the exported model used an operation WebGPU doesn't support | Exported the plain model and wrote NMS in JavaScript |
| Every analysed frame was the first frame | The local test server didn't support HTTP range requests, so seeking silently failed | Load clips fully into memory (blob URLs) before analysing |
| Slider values below 0.25 showed nothing extra | The exported model had a built-in 0.25 confidence cutoff | Re-exported with a 0.1 cutoff (later replaced by the plain model) |
| Demo output video wouldn't play in browsers | OpenCV's pip build can't write H.264 | Encoded with `imageio-ffmpeg`, which bundles FFmpeg |
| Possible crash on Hugging Face Linux | `ultralytics` installs full OpenCV, which needs extra system libraries | Added `packages.txt` with `libgl1` and `libglib2.0-0` |
| Credentials could appear in logs | Error messages repeated the RTSP URL | Never print URLs; redact errors and exceptions |

---

## 10. Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.12, JavaScript |
| Computer vision | YOLOv8n (Ultralytics), OpenCV, NumPy |
| Video | RTSP, FFmpeg, imageio-ffmpeg |
| Messaging | Telegram Bot API (`python-telegram-bot`, `requests`) |
| Concurrency | `threading`, `queue` |
| Browser ML | ONNX, ONNX Runtime Web (WebGPU / WebAssembly) |
| Demo / hosting | Gradio, Hugging Face Spaces (static) |
| Config / security | `python-dotenv`, `.env`, `.gitignore` |
| Tools | Git, GitHub CLI, Hugging Face CLI |

---

## 11. Repository structure

```
ai-surveillance/
├── main.py              # starts the Telegram bot thread and the camera pipeline
├── stream.py            # capture / inference / alert threads + display grid
├── detector.py          # YOLOv8n person detection + alerts on arrival
├── notifier.py          # Telegram alerts and the /fetch /status /cancel bot
├── clipper.py           # downloads DVR recordings with FFmpeg (credentials redacted in logs)
├── config.py            # reads settings and secrets from .env
├── .env.example         # names of the required secrets (placeholders only)
├── requirements.txt
├── demo/                # Gradio demo (run locally)
├── demo-web/            # browser demo (deployed to Hugging Face)
├── deploy/              # installs the auto-start service on a Raspberry Pi
├── docs/                # demo GIF and this report
└── LICENSE              # AGPL-3.0
```

---

## 12. How to run

**Live system**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then fill in your Telegram and DVR details
python main.py              # press Q in the window to quit
```
Needs FFmpeg installed for `/fetch`.

**Raspberry Pi (starts at boot, restarts after a crash):** `bash deploy/install_service.sh`

**Gradio demo:** `pip install -r demo\requirements.txt`, then `cd demo` and `python app.py`, and open http://127.0.0.1:7860

**Browser demo:** `cd demo-web`, then `python -m http.server 8000`, and open http://127.0.0.1:8000

---

## 13. Limitations and future work

- **No tracking:** the system counts people per frame, not unique people over time.
  Adding a tracker (for example ByteTrack) would allow "3 different people passed".
  It also means that if one person leaves and another arrives within 4 s, the count
  doesn't go up, so there is no new alert.
- **Clip length mismatch:** `/fetch` records 2 minutes (`-t 120` in `clipper.py`),
  while the bot message and `CLIP_DURATION` say 15 minutes. These should be unified.
- **The threaded pipeline** has been tested with sample videos, not yet with the live cameras.
- **The browser demo** was tested in Chrome. Firefox and Safari use the slower CPU fallback.
- **Raspberry Pi:** an earlier version ran on a Raspberry Pi 4 for about 3-4 months. It is currently offline because of problems with the Pi.
- **Ideas:** night-time sensitivity settings, detection zones per camera,
  a simple web dashboard, and automated tests.

---

## 14. License and credits

- **Code:** AGPL-3.0 (same license as Ultralytics YOLOv8).
- **Model:** YOLOv8n by Ultralytics.
- **Sample clips:** Pexels (Pexels License). Authors are listed in `demo/samples/CREDITS.md`.

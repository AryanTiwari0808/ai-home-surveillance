---
title: AI Home Surveillance Demo
emoji: 🎥
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app.py
pinned: false
license: agpl-3.0
short_description: YOLOv8-nano person detection on uploaded videos (CPU)
---

# AI Home Surveillance: Person Detection Demo

This is the detection part of my AI home surveillance system, as a public demo.
Upload a short video or pick a sample clip, and **YOLOv8-nano** draws a box
around every person it finds. It runs on a free CPU.

**Full project (live cameras, multithreading, Telegram alerts):**
https://github.com/AryanTiwari0808/ai-home-surveillance

## What the demo does
- Accepts an uploaded video (up to 50 MB) or a sample clip
- Processes the first **15 seconds**
- Runs YOLOv8n on **1 in every 3 frames**; frames in between reuse the last boxes, so playback stays smooth
- Confidence threshold slider (default 0.5, same as the live system)
- Returns the annotated video plus a summary: frames, detections, average ms per frame

## What is *not* in the demo
The real system reads live RTSP streams from a DVR and sends Telegram photo alerts.
Those need private cameras and credentials, so this demo only shows the detection step.

## Files
| File | Purpose |
|---|---|
| `app.py` | Gradio interface and video processing |
| `detection.py` | Person detection and drawing, adapted from the main project's `detector.py` |
| `requirements.txt` | Python packages (CPU PyTorch) |
| `packages.txt` | Linux system library needed by OpenCV |
| `samples/` | Sample clips. Sources and licenses are in `samples/CREDITS.md` |

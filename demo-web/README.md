---
title: AI Home Surveillance Demo
emoji: 🎥
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: agpl-3.0
short_description: YOLOv8n person detection running in your browser
---

# AI Home Surveillance: Person Detection Demo

This is the detection part of my AI home surveillance system, as a public demo.
Pick a sample clip or choose your own video, and **YOLOv8-nano** draws a box around every
person it finds.

**It runs entirely in your browser** with [ONNX Runtime Web](https://onnxruntime.ai/),
on your graphics card (WebGPU) when available, otherwise on the CPU (WebAssembly).
Your video is never uploaded.

**Full project (live cameras, multithreading, Telegram alerts):**
https://github.com/AryanTiwari0808/ai-home-surveillance

## How it works
1. **Analyse:** the page steps through the first 15 s of the video, 10 frames per second
   (2 per second in CPU mode). Each frame is letterboxed to 640×640 and passed to YOLOv8n.
   The JavaScript keeps only *person* boxes and removes duplicates (non-max suppression).
2. **Play:** the video plays on a canvas with the most recent boxes drawn on every frame
   (green boxes, "Person NN%", red border when someone is found, same as the live system).
   The canvas is recorded so you can download the result as `.webm`.
3. The **confidence slider** re-filters the stored boxes instantly, with no re-run needed.

## Files
| File | Purpose |
|---|---|
| `index.html`, `style.css` | The page |
| `app.js` | Video stepping, preprocessing, ONNX inference, NMS, drawing, summary |
| `yolov8n.onnx` | YOLOv8n exported to ONNX (`export_model.py`) |
| `export_model.py` | Recreates the ONNX file from Ultralytics' `yolov8n.pt` |
| `samples/` | Pexels sample clips. Credits are in `samples/CREDITS.md` |

Model: YOLOv8n by Ultralytics (AGPL-3.0).

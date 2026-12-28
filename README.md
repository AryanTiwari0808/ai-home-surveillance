# AI Home Surveillance System

Real-time AI surveillance system that turns any existing CCTV/DVR setup 
into an intelligent monitoring system using YOLOv8 object detection.

![YOLOv8n person detection on a sample clip](docs/demo.gif)

**▶ Live demo:** [huggingface.co/spaces/AryanTiwari0808/ai-home-surveillance-demo](https://huggingface.co/spaces/AryanTiwari0808/ai-home-surveillance-demo)
(runs in your browser; your video is never uploaded)

**📄 Full project report:** [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) (architecture, security, performance, challenges)

## Features
- Live RTSP stream processing from multiple cameras simultaneously
- YOLOv8 person detection with instant Telegram alerts
- Annotated snapshot delivery to your phone
- Multi-threaded architecture for smooth performance
- Telegram bot commands: /fetch for recordings, /status for system health
- Deployable on Raspberry Pi 4 for 24/7 low-power operation
- Works with existing DVR infrastructure — no hardware replacement needed

## Tech Stack
Python, OpenCV, YOLOv8 (Ultralytics), FFmpeg, python-telegram-bot, 
RTSP Protocol, Threading

## Setup
1. Clone this repository
2. Install dependencies: pip install -r requirements.txt
3. Copy `.env.example` to `.env`
4. Fill in your Telegram bot token, chat ID and DVR login in `.env`
   (`.env` is git-ignored, so secrets never reach GitHub; `config.py` reads them from there)
5. Run: python main.py

### Start automatically on a Raspberry Pi
This starts the program at boot and restarts it if it crashes. Run it once, after the setup
above, with the packages installed in a virtual environment named `venv`:
```bash
bash deploy/install_service.sh
```
Live log: `journalctl -u home-surveillance -f`. Stop: `sudo systemctl stop home-surveillance`.
Turn off auto-start: `sudo systemctl disable --now home-surveillance`.

## Try the detection without cameras
Two demos show only the person-detection part, with no cameras, RTSP or Telegram needed:

| Demo | Folder | Runs on |
|---|---|---|
| **Browser demo** (the live demo above) | [`demo-web/`](demo-web/) | the visitor's device: WebGPU, or CPU via WebAssembly ([ONNX Runtime Web](https://onnxruntime.ai/)) |
| **Gradio app** | [`demo/`](demo/) | your PC (Python, CPU) |

Run the Gradio app locally (Windows PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r demo\requirements.txt
cd demo
python app.py          # then open http://127.0.0.1:7860
```

Run the browser demo locally:
```powershell
cd demo-web
python -m http.server 8000   # then open http://127.0.0.1:8000
```

## Requirements
- Python 3.8+
- RTSP-capable CCTV/DVR system
- Telegram Bot Token

## License
Copyright (C) 2026 Aryan Tiwari. Licensed under the
[GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0).

This project uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is
also AGPL-3.0. Sample clips in `demo/samples` and `demo-web/samples` are from Pexels under the
[Pexels License](https://www.pexels.com/license/) (see `CREDITS.md` there), not AGPL.

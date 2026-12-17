# AI Home Surveillance System

Real-time AI surveillance system that turns any existing CCTV/DVR setup 
into an intelligent monitoring system using YOLOv8 object detection.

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
3. Copy config.example.py to config.py
4. Add your Telegram bot token and camera RTSP URLs to config.py
5. Run: python main.py

## Requirements
- Python 3.8+
- RTSP-capable CCTV/DVR system
- Telegram Bot Token

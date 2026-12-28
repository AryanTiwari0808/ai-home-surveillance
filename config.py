# config.py: safe to commit. Holds NO secrets.
# Secrets are read from environment variables, loaded from the .env file (gitignored).
# Setup: copy .env.example to .env and fill in your values.
import os
from urllib.parse import quote
from dotenv import load_dotenv

load_dotenv()  # reads .env in this folder into environment variables


def _require(name):
    """Get a required setting, or stop with a clear message if it's missing."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing {name}. Copy .env.example to .env and fill it in.")
    return value


# ── Secrets (from .env) ───────────────────────────────────────
TELEGRAM_BOT_TOKEN = _require("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID   = _require("TELEGRAM_CHAT_ID")
DVR_IP             = _require("DVR_IP")
DVR_USER           = _require("DVR_USER")
DVR_PASS           = _require("DVR_PASS")

# ── Detection settings ────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.5  # 0.0 to 1.0
ABSENCE_RESET        = 4    # seconds a person must be gone before their return counts as a new arrival
CONFIRM_FRAMES       = 3    # analysed frames in a row a person must appear in before we alert (use 2 if AI runs below ~3 fps per camera)

# ── DVR settings for recording fetch ─────────────────────────
DVR_CHANNELS = {
    1: "Front Door",
    2: "Gate",
    3: "Backyard"
}
CLIP_DURATION = 15  # minutes

# ── Live streams: built from the DVR login, one per channel ──
RTSP_URL_TEMPLATE = os.getenv(
    "RTSP_URL_TEMPLATE",
    "rtsp://{user}:{password}@{ip}:554/cam/realmonitor?channel={channel}&subtype=0",
)
RTSP_STREAMS = [
    RTSP_URL_TEMPLATE.format(
        user=quote(DVR_USER, safe=""), password=quote(DVR_PASS, safe=""),
        ip=DVR_IP, channel=ch,
    )
    for ch in DVR_CHANNELS
]

import subprocess
import os
import re
from datetime import datetime, timedelta
from config import DVR_IP, DVR_USER, DVR_PASS, CLIP_DURATION


def _redact(text):
    """Hide DVR credentials before printing. ffmpeg errors and subprocess timeouts
    repeat the full RTSP URL, which contains the username and password."""
    text = re.sub(r"rtsp://[^@\s/]+@", "rtsp://***:***@", str(text))
    return text.replace(DVR_PASS, "***") if DVR_PASS else text

def fetch_clip(channel, date_str, time_str):
    """
    Fetches a clip from CP Plus DVR via RTSP playback URL.
    channel  : int   e.g. 1
    date_str : str   e.g. "17/05/2026"
    time_str : str   e.g. "14:30"
    Returns  : path to .mp4 file or None if failed
    """
    try:
        # parse times
        start_dt = datetime.strptime(f"{date_str} {time_str}", "%d/%m/%Y %H:%M")
        end_dt   = start_dt + timedelta(minutes=CLIP_DURATION)

        print(f"[CLIPPER] Fetching CH{channel} | {start_dt} → {end_dt}")

        # CP Plus RTSP playback URL format (confirmed working)
        rtsp_url = (
            f"rtsp://{DVR_USER}:{DVR_PASS}@{DVR_IP}:554"
            f"/cam/playback?channel={channel}"
            f"&starttime={start_dt.strftime('%Y_%m_%d_%H_%M_%S')}"
            f"&endtime={end_dt.strftime('%Y_%m_%d_%H_%M_%S')}"
        )

        output_path = f"clips/clip_ch{channel}_{start_dt.strftime('%Y%m%d_%H%M')}.mp4"
        os.makedirs("clips", exist_ok=True)

        cmd = [
    "ffmpeg", "-y",
    "-rtsp_transport", "tcp",
    "-i", rtsp_url,
    "-t", "120",
    "-c:v", "copy",      # copy video stream as-is, no re-encode
    "-c:a", "aac",       # only audio gets re-encoded (tiny, fast)
    "-movflags", "+faststart",  # makes MP4 stream-friendly for Telegram
    output_path
]

        print(f"[CLIPPER] ⏳ Fetching and converting clip...")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)

        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            size_mb = os.path.getsize(output_path) / (1024 * 1024)
            print(f"[CLIPPER] ✅ Clip saved: {output_path} ({size_mb:.1f} MB)")
            return output_path
        else:
            print(f"[CLIPPER] ❌ FFmpeg failed:\n{_redact(result.stderr)[-400:]}")
            return None

    except Exception as e:
        print(f"[CLIPPER] ❌ Exception: {_redact(e)}")
        return None
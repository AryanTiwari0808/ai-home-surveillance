"""
AI Home Surveillance: public demo.

Upload a short video (or pick a sample) and YOLOv8-nano finds people in it,
running on CPU. This demo has no cameras, no RTSP, no Telegram and no credentials.
It shows only the detection part of the full system.

Run locally:  python app.py   (then open http://127.0.0.1:7860)
"""
import os
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import imageio_ffmpeg
from ultralytics import YOLO

from detection import detect_people, draw_detections

# ── Limits (keep the free CPU Space fast and fair for everyone) ──
MAX_SECONDS     = 15    # only the first 15 seconds of a video are processed
PROCESS_EVERY_N = 3     # run YOLO on every 3rd frame; frames in between reuse the last boxes
MAX_WIDTH       = 640   # frames are shrunk to this width (YOLOv8n works at 640 anyway)
MAX_UPLOAD_MB   = 50    # bigger uploads are rejected
DEFAULT_CONF    = 0.5   # same default as the live system

HERE        = Path(__file__).parent
SAMPLES_DIR = HERE / "samples"
VIDEO_EXTS  = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Load the model once at startup (ultralytics downloads yolov8n.pt, ~6 MB, on first run).
model = YOLO("yolov8n.pt")


def _output_size(width, height):
    """Shrink to MAX_WIDTH (keeping aspect ratio) and make both sides even (needed for H.264)."""
    if width > MAX_WIDTH:
        height = int(height * MAX_WIDTH / width)
        width = MAX_WIDTH
    return width - width % 2, height - height % 2


def process_video(video_path, conf_threshold, progress=gr.Progress()):
    if not video_path:
        raise gr.Error("Upload a video or pick a sample clip first.")
    if os.path.getsize(video_path) > MAX_UPLOAD_MB * 1024 * 1024:
        raise gr.Error(f"That file is over {MAX_UPLOAD_MB} MB. Please use a shorter clip.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise gr.Error("Couldn't open that video. Try an .mp4 file.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 120:
        fps = 25.0  # some files report a missing or nonsense frame rate
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames   = int(MAX_SECONDS * fps)
    to_read      = min(total_frames, max_frames) if total_frames > 0 else max_frames
    out_w, out_h = _output_size(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    # Write H.264 MP4 (plays in every browser). OpenCV's pip build can't write H.264,
    # so imageio-ffmpeg (which ships its own ffmpeg) does the encoding.
    out_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = imageio_ffmpeg.write_frames(
        out_path, (out_w, out_h), fps=fps, codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1,
        ffmpeg_log_level="error",
    )
    writer.send(None)  # start the encoder

    frames_read = frames_processed = frames_with_people = peak_people = 0
    inference_times = []
    last_people = []
    start = time.perf_counter()
    try:
        while frames_read < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (out_w, out_h))

            if frames_read % PROCESS_EVERY_N == 0:
                t0 = time.perf_counter()
                last_people = detect_people(model, frame, conf_threshold)
                inference_times.append(time.perf_counter() - t0)
                frames_processed += 1
                if last_people:
                    frames_with_people += 1
                peak_people = max(peak_people, len(last_people))

            draw_detections(frame, last_people)  # skipped frames reuse the last boxes
            writer.send(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames_read += 1
            progress(min(frames_read / max(to_read, 1), 1.0), desc="Detecting people...")
    finally:
        writer.close()
        cap.release()

    if frames_read == 0:
        raise gr.Error("Couldn't read any frames from that video.")

    total_time = time.perf_counter() - start
    avg_ms = 1000 * sum(inference_times) / len(inference_times)
    trimmed = total_frames > max_frames
    summary = (
        "### Summary\n"
        "| | |\n|---|---|\n"
        f"| Frames in output | {frames_read} ({frames_read / fps:.1f} s at {fps:.0f} fps) |\n"
        f"| Frames analysed by YOLO | {frames_processed} (1 in every {PROCESS_EVERY_N} frames) |\n"
        f"| Analysed frames with a person | {frames_with_people} |\n"
        f"| Most people in one frame | {peak_people} |\n"
        f"| Average YOLO time per frame | {avg_ms:.0f} ms (CPU) |\n"
        f"| Total processing time | {total_time:.1f} s |\n"
        f"| Confidence threshold | {conf_threshold:.2f} |\n"
    )
    if trimmed:
        summary += f"\n*Only the first {MAX_SECONDS} seconds were processed.*"
    return out_path, summary


def _sample_clips():
    if not SAMPLES_DIR.is_dir():
        return []
    return sorted(str(p) for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTS)


with gr.Blocks(title="AI Home Surveillance: Person Detection Demo",
               delete_cache=(3600, 3600)) as demo:  # temp files are cleared every hour
    gr.Markdown(
        "# 🎥 AI Home Surveillance: Person Detection Demo\n"
        "The detection part of my home surveillance system: **YOLOv8-nano** finds people "
        "in a video, running on CPU.\n\n"
        f"Upload a short clip (the first **{MAX_SECONDS} s** are used) or pick a sample, "
        "set the confidence threshold, and press **Detect people**. "
        "The real system runs this on live camera streams and sends Telegram alerts. "
        "Those parts are not in this demo."
    )
    with gr.Row():
        with gr.Column():
            video_in = gr.Video(label="Input video", sources=["upload"])
            conf = gr.Slider(0.1, 0.9, value=DEFAULT_CONF, step=0.05,
                             label="Confidence threshold",
                             info="Higher = fewer but surer detections. Lower = catches more, with more false alarms.")
            run_btn = gr.Button("Detect people", variant="primary")
            samples = _sample_clips()
            if samples:
                gr.Examples(examples=[[s] for s in samples], inputs=[video_in],
                            label="…or pick a sample clip")
        with gr.Column():
            video_out = gr.Video(label="Annotated video", interactive=False)
            summary_out = gr.Markdown()

    run_btn.click(process_video, inputs=[video_in, conf], outputs=[video_out, summary_out])
    gr.Markdown("Sample clip credits: see `samples/CREDITS.md`. "
                "Uploaded videos are only used to run detection and are deleted automatically.")


if __name__ == "__main__":
    # one video at a time, so a free CPU isn't overloaded
    demo.queue(default_concurrency_limit=1).launch(max_file_size=f"{MAX_UPLOAD_MB}mb")

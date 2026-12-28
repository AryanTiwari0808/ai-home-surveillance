"""
Live camera pipeline: four kinds of threads, each with one job.

  capture thread x N  -> keeps the latest raw frame of each camera
  inference thread    -> runs YOLO (detect) on the latest frames, keeps annotated frames,
                         and queues an alert when a person is found
  alert thread        -> sends queued alerts (Telegram upload can take seconds)
  main thread         -> only builds the grid and shows the window
                         (cv2.imshow must run on the main thread)

So a slow Telegram upload or a slow YOLO frame never freezes the display.
"""
import cv2
import os
import queue
import sys
import threading
import time
import numpy as np
from datetime import datetime
from config import RTSP_STREAMS
from detector import detect

CELL_SIZE        = (640, 360)  # each camera tile in the grid
RECONNECT_DELAY  = 1.0         # seconds to wait before reconnecting a dropped camera
STARTUP_RETRY    = 30.0        # seconds between tries for a camera that has never connected
                               # (slow on purpose: many DVRs lock the login after repeated failures)
ALERT_QUEUE_SIZE = 10          # if alerts can't be handled fast enough, extra ones are dropped, not piled up

# capture threads -> inference thread (one lock per camera)
frames = [None] * len(RTSP_STREAMS)
locks  = [threading.Lock() for _ in RTSP_STREAMS]

# inference thread -> main (display) thread
annotated      = [None] * len(RTSP_STREAMS)
annotated_lock = threading.Lock()

# inference thread -> alert thread
alert_queue = queue.Queue(maxsize=ALERT_QUEUE_SIZE)

# On Linux without a desktop (e.g. a Raspberry Pi service) there is no screen to open a window on
HAS_SCREEN = sys.platform != "linux" or bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))

stop_event = threading.Event()  # set when the user presses Q
ai_fps     = 0.0                # frames analysed per second (shown on the status tile)


def _label(labels, i):
    return labels[i] if i < len(labels) else f"CAM {i+1}"


# ── capture thread: one per camera ────────────────────────────
def capture_stream(index, url):
    cap = cv2.VideoCapture(url)
    ever_connected = False
    was_up         = True  # so each outage is printed once, not on every retry
    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            with locks[index]:
                frames[index] = None  # don't keep showing the last frame as if it were live
            delay = RECONNECT_DELAY if ever_connected else STARTUP_RETRY
            if was_up:
                # never print the URL: it contains the DVR username and password
                if ever_connected:
                    print(f"[CAM {index+1}] ⚠ Stream lost, retrying every {delay:.0f}s...")
                else:
                    print(f"[CAM {index+1}] ❌ Could not open stream, retrying every {delay:.0f}s "
                          "(check DVR_IP / DVR_USER / DVR_PASS in .env)")
            was_up = False
            if stop_event.wait(delay):  # don't spin a CPU core while the camera is down
                break
            cap.open(url)
            continue
        if not (ever_connected and was_up):
            print(f"[CAM {index+1}] ✅ Stream connected")
        ever_connected = was_up = True
        with locks[index]:
            frames[index] = frame
    cap.release()


# ── inference thread: the only place detect() runs ───────────
# (so the YOLO model and the last-seen times in detector.py are never shared between threads)
def inference_loop(labels):
    global ai_fps
    analysed = [None] * len(RTSP_STREAMS)  # last raw frame analysed, per camera
    while not stop_event.is_set():
        started   = time.perf_counter()
        processed = 0
        for i in range(len(RTSP_STREAMS)):
            with locks[i]:
                frame = frames[i]  # safe without a copy: each read() makes a new frame
            if frame is None:
                with annotated_lock:
                    annotated[i] = None  # camera is down: show "connecting..."
                continue
            # Only analyse new frames. Re-reading a frozen one would keep a person "in view"
            # while the camera is down, and hide whoever is there when it comes back.
            if frame is analysed[i]:
                continue
            analysed[i] = frame

            cell = cv2.resize(frame, CELL_SIZE)
            cell, person_detected, should_alert = detect(cell, i)
            with annotated_lock:
                annotated[i] = cell
            processed += 1

            if should_alert:
                try:
                    alert_queue.put_nowait((i, _label(labels, i), cell.copy()))
                except queue.Full:
                    print(f"[ALERT] ⚠ Alert queue full, dropped alert for CAM {i+1}")

        if processed == 0:
            time.sleep(0.005)  # no new frames yet
            continue
        ai_fps = processed / (time.perf_counter() - started)


# ── alert thread: sends alerts without blocking anything else ─
def alert_worker(on_alert):
    while not stop_event.is_set():
        try:
            camera_index, label, frame = alert_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            on_alert(camera_index, label, frame)
        except Exception as e:
            print(f"[ALERT] ❌ Alert failed: {e}")


# ── main thread: display only ─────────────────────────────────
def build_grid(labels):
    cells = []
    for i in range(len(RTSP_STREAMS)):
        with annotated_lock:
            frame = annotated[i].copy() if annotated[i] is not None else None
        if frame is None:
            cell = np.zeros((CELL_SIZE[1], CELL_SIZE[0], 3), dtype=np.uint8)
            cv2.putText(cell, f"CAM {i+1} - connecting...",
                        (180, 180), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (100, 100, 100), 2)
        else:
            cell = frame

        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(cell, f"CAM {i+1} | {_label(labels, i)}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)
        cv2.putText(cell, timestamp,
                    (10, 54), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (200, 200, 200), 1)
        cells.append(cell)

    status = np.zeros((CELL_SIZE[1], CELL_SIZE[0], 3), dtype=np.uint8)
    cv2.putText(status, "AI SURVEILLANCE",
                (160, 100), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 255), 2)
    cv2.putText(status, "System: ARMED",
                (220, 160), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2)
    cv2.putText(status, f"AI: {ai_fps:.1f} frames/s",
                (215, 210), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 200, 255), 1)
    cv2.putText(status, datetime.now().strftime("%d %b %Y"),
                (240, 255), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (150, 150, 150), 1)
    cv2.putText(status, "Press Q to quit",
                (230, 320), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (80, 80, 80), 1)
    cells.append(status)

    row1 = np.hstack(cells[0:2])
    row2 = np.hstack(cells[2:4])
    return np.vstack([row1, row2])


def start_streams(labels=None, on_alert=None):
    if labels is None:
        labels = [f"Camera {i+1}" for i in range(len(RTSP_STREAMS))]

    for i, url in enumerate(RTSP_STREAMS):
        threading.Thread(target=capture_stream, args=(i, url),
                         name=f"capture-{i+1}", daemon=True).start()
    inference = threading.Thread(target=inference_loop, args=(labels,),
                                 name="inference", daemon=True)
    inference.start()
    if on_alert:
        threading.Thread(target=alert_worker, args=(on_alert,),
                         name="alert", daemon=True).start()

    if HAS_SCREEN:
        print("\n[GRID] Opening display window — press Q to quit\n")
    else:
        print("\n[GRID] No screen found, running without a window — press Ctrl+C to quit\n")

    while True:
        # without detection the program is useless: exit with an error so systemd restarts it
        if not inference.is_alive():
            sys.exit("[AI] ❌ Detection stopped unexpectedly")
        if not HAS_SCREEN:
            time.sleep(1)
            continue

        grid    = build_grid(labels)
        display = cv2.resize(grid, (1280, 720))
        cv2.imshow("AI Surveillance", display)

        if cv2.waitKey(30) & 0xFF == ord('q'):  # ~30 fps is plenty for a monitor view
            break

    stop_event.set()  # tells all threads to finish
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_streams(labels=["Front Door", "Gate", "Backyard"])

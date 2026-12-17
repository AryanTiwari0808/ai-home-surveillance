import cv2
import threading
import numpy as np
from datetime import datetime
from config import RTSP_STREAMS
from detector import detect

frames = [None] * len(RTSP_STREAMS)
locks  = [threading.Lock() for _ in RTSP_STREAMS]

alert_callback = None  # will be set by main.py later

def capture_stream(index, url):
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        # never print the URL: it contains the DVR username and password
        print(f"[CAM {index+1}] ❌ Could not open stream (check DVR_IP / DVR_USER / DVR_PASS in .env)")
        return
    print(f"[CAM {index+1}] ✅ Stream connected")
    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"[CAM {index+1}] ⚠ Frame grab failed, retrying...")
            cap.open(url)
            continue
        with locks[index]:
            frames[index] = frame

def build_grid(frame_list, labels):
    cells = []
    for i, frame in enumerate(frame_list):
        if frame is None:
            cell = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(cell, f"CAM {i+1} - connecting...",
                        (180, 180), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (100, 100, 100), 2)
        else:
            cell = cv2.resize(frame, (640, 360))

            # run AI detection on this frame
            cell, person_detected, should_alert = detect(cell, i)

            # trigger alert callback if needed
            if should_alert and alert_callback:
                alert_callback(i, labels[i], cell.copy())

        label     = labels[i] if i < len(labels) else f"CAM {i+1}"
        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(cell, f"CAM {i+1} | {label}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)
        cv2.putText(cell, timestamp,
                    (10, 54), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (200, 200, 200), 1)
        cells.append(cell)

    status = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(status, "AI SURVEILLANCE",
                (160, 120), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 255), 2)
    cv2.putText(status, "System: ARMED",
                (220, 180), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2)
    cv2.putText(status, datetime.now().strftime("%d %b %Y"),
                (240, 240), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (150, 150, 150), 1)
    cv2.putText(status, "Press Q to quit",
                (230, 320), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (80, 80, 80), 1)
    cells.append(status)

    row1 = np.hstack(cells[0:2])
    row2 = np.hstack(cells[2:4])
    return np.vstack([row1, row2])

def start_streams(labels=None, on_alert=None):
    global alert_callback
    alert_callback = on_alert

    if labels is None:
        labels = [f"Camera {i+1}" for i in range(len(RTSP_STREAMS))]

    threads = []
    for i, url in enumerate(RTSP_STREAMS):
        t = threading.Thread(target=capture_stream, args=(i, url), daemon=True)
        t.start()
        threads.append(t)

    print("\n[GRID] Opening display window — press Q to quit\n")

    while True:
        current_frames = []
        for i in range(len(RTSP_STREAMS)):
            with locks[i]:
                f = frames[i].copy() if frames[i] is not None else None
            current_frames.append(f)

        grid  = build_grid(current_frames, labels)
        display = cv2.resize(grid, (1280, 720))
        cv2.imshow("AI Surveillance", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    start_streams(labels=["Front Door", "Gate", "Backyard"])
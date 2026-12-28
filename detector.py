import cv2
import time
from collections import deque
from ultralytics import YOLO
from config import CONFIDENCE_THRESHOLD, ABSENCE_RESET, CONFIRM_FRAMES

# loads YOLOv8 nano — smallest/fastest model, good for laptop CPU
model = YOLO("yolov8n.pt")  # auto downloads on first run (~6MB)

# (camera_index, n) -> last time that camera saw at least n confirmed people at once
last_seen = {}

# camera_index -> number of people in each of the last CONFIRM_FRAMES frames
recent_counts = {}

def detect(frame, camera_index):
    """
    Runs YOLOv8 on a single frame.
    Returns:
        annotated_frame  — frame with detection boxes drawn on it
        person_detected  — True if a confirmed person is in view (seen CONFIRM_FRAMES times in a row)
        should_alert     — True if there are more confirmed people than in the last ABSENCE_RESET seconds
    """
    results = model(frame, verbose=False)[0]

    person_count    = 0
    should_alert    = False

    for box in results.boxes:
        cls        = int(box.cls[0])
        confidence = float(box.conf[0])
        label      = model.names[cls]

        # only care about people
        if label == "person" and confidence >= CONFIDENCE_THRESHOLD:
            person_count += 1

            # draw green box around detected person
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame,
                        f"Person {confidence:.0%}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

    now     = time.time()
    history = recent_counts.setdefault(camera_index, deque(maxlen=CONFIRM_FRAMES))
    history.append(person_count)
    # people seen in every one of the last CONFIRM_FRAMES frames; filters out one-frame mistakes
    confirmed = min(history) if len(history) == CONFIRM_FRAMES else 0

    # alert when the confirmed number of people goes up (0 -> 1, 1 -> 2, ...)
    if confirmed and now - last_seen.get((camera_index, confirmed), 0) >= ABSENCE_RESET:
        should_alert = True

    # An unconfirmed sighting only extends an arrival we already alerted for, so a person
    # missed for a moment isn't a new arrival, and a brief mistake can't block a real alert
    for n in range(1, person_count + 1):
        if n <= confirmed or now - last_seen.get((camera_index, n), 0) < ABSENCE_RESET:
            last_seen[(camera_index, n)] = now

    person_detected = last_seen.get((camera_index, 1)) == now

    # red border on the whole cell once a person is confirmed
    if person_detected:
        cv2.rectangle(frame, (0, 0),
                      (frame.shape[1]-1, frame.shape[0]-1),
                      (0, 0, 255), 4)

    return frame, person_detected, should_alert
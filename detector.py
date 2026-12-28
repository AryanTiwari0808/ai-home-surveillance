import cv2
import time
from ultralytics import YOLO
from config import CONFIDENCE_THRESHOLD, ABSENCE_RESET

# loads YOLOv8 nano — smallest/fastest model, good for laptop CPU
model = YOLO("yolov8n.pt")  # auto downloads on first run (~6MB)

# (camera_index, n) -> last time that camera saw at least n people at once
last_seen = {}

def detect(frame, camera_index):
    """
    Runs YOLOv8 on a single frame.
    Returns:
        annotated_frame  — frame with detection boxes drawn on it
        person_detected  — True if a person was found with enough confidence
        should_alert     — True if there are more people than in the last ABSENCE_RESET seconds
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

    person_detected = person_count > 0

    # alert when the number of people goes up (0 -> 1, 1 -> 2, ...). People who stay keep
    # refreshing last_seen, and a person missed for a moment doesn't count as a new arrival
    if person_detected:
        now = time.time()
        gap = now - last_seen.get((camera_index, person_count), 0)
        for n in range(1, person_count + 1):
            last_seen[(camera_index, n)] = now
        if gap >= ABSENCE_RESET:
            should_alert = True

    # red border on the whole cell if person detected
    if person_detected:
        cv2.rectangle(frame, (0, 0),
                      (frame.shape[1]-1, frame.shape[0]-1),
                      (0, 0, 255), 4)

    return frame, person_detected, should_alert
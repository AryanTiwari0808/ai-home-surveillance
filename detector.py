import cv2
import time
from ultralytics import YOLO
from config import CONFIDENCE_THRESHOLD, ALERT_COOLDOWN

# loads YOLOv8 nano — smallest/fastest model, good for laptop CPU
model = YOLO("yolov8n.pt")  # auto downloads on first run (~6MB)

# tracks last alert time per camera so we don't spam notifications
last_alert_time = {}

def detect(frame, camera_index):
    """
    Runs YOLOv8 on a single frame.
    Returns:
        annotated_frame  — frame with detection boxes drawn on it
        person_detected  — True if a person was found with enough confidence
        should_alert     — True if cooldown has passed and we should notify
    """
    results = model(frame, verbose=False)[0]

    person_detected = False
    should_alert    = False

    for box in results.boxes:
        cls        = int(box.cls[0])
        confidence = float(box.conf[0])
        label      = model.names[cls]

        # only care about people
        if label == "person" and confidence >= CONFIDENCE_THRESHOLD:
            person_detected = True

            # draw green box around detected person
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame,
                        f"Person {confidence:.0%}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

            # check cooldown — don't alert more than once per interval
            now       = time.time()
            last_time = last_alert_time.get(camera_index, 0)
            if now - last_time >= ALERT_COOLDOWN:
                should_alert = True
                last_alert_time[camera_index] = now

    # red border on the whole cell if person detected
    if person_detected:
        cv2.rectangle(frame, (0, 0),
                      (frame.shape[1]-1, frame.shape[0]-1),
                      (0, 0, 255), 4)

    return frame, person_detected, should_alert
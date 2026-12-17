"""
Person detection for the public demo.

Adapted from ../detector.py (the live system), with everything private removed:
no config/.env import, no Telegram, no alert cooldown. The threshold is passed in
as a parameter instead of read from config, so this file works on any machine.

The logic is the same as detector.py:
  run YOLOv8 -> keep only "person" boxes above the confidence threshold
  -> draw green boxes with "Person NN%" -> red border if anyone was found.
It is split into two functions (detect, then draw) so the demo can skip frames
and re-draw the last boxes on the frames it skips.
"""
import cv2

PERSON_CLASS_ID = 0  # "person" is class 0 in the COCO dataset YOLOv8 was trained on


def detect_people(model, frame, conf_threshold):
    """
    Run YOLOv8 on one BGR frame and return the people it found.

    Returns a list of (x1, y1, x2, y2, confidence) tuples.
    """
    # classes=[0] asks YOLO for people only. Same result as detector.py's
    # "if label == 'person'" filter, but faster because other classes are skipped.
    results = model(frame, conf=conf_threshold, classes=[PERSON_CLASS_ID],
                    device="cpu", verbose=False)[0]

    people = []
    for box in results.boxes:
        confidence = float(box.conf[0])
        if confidence >= conf_threshold:  # same check as detector.py
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            people.append((x1, y1, x2, y2, confidence))
    return people


def draw_detections(frame, people):
    """Draw boxes exactly like detector.py does. Modifies and returns the frame."""
    for x1, y1, x2, y2, confidence in people:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Person {confidence:.0%}", (x1, max(y1 - 10, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # red border around the whole frame if anyone was detected
    if people:
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1),
                      (0, 0, 255), 4)
    return frame

"""
Converts YOLOv8-nano to ONNX so it can run inside a web browser (ONNX Runtime Web).

Run once from this folder:   python export_model.py
Needs:  pip install ultralytics onnx onnxslim
Output: yolov8n.onnx  (used by app.js)

Output shape [1, 84, 8400]: 8400 candidate boxes, each with
  rows 0-3  = box centre x, centre y, width, height (640x640 input pixels)
  rows 4-83 = a score for each of the 80 COCO classes (row 4 = "person")
Removing duplicate boxes (non-max suppression) is done in app.js.

Why NMS isn't built into the model: Ultralytics can embed it (nms=True), but one of
the operations it uses isn't supported by WebGPU in the browser, and WebGPU is
~10x faster than the CPU (WebAssembly) path.
"""
from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # downloads ~6 MB on first run
path = model.export(format="onnx", imgsz=640, simplify=True, opset=17)
print("Saved:", path)

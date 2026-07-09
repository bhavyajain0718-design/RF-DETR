import onnxruntime as ort
import numpy as np
import cv2
import time

# ── Settings ──────────────────────────────────────────────
MODEL_PATH = "C:/Users/Bhavya Jain/OneDrive/Desktop/detr_windows/output/rfdetr-nano.onnx"
THRESHOLD  = 0.5
IMG_SIZE   = 384   # confirmed from your model's input shape

# Full class list as trained (index 0 is a junk/placeholder class from Roboflow export)
ALL_CLASS_NAMES = ['YOLO-DETECTION-FRAMES', 'C-ARM', 'Chairs', 'Medical_Display', 'Monitor', 'O-ARM']
REAL_CLASS_START = 1        # your real classes start at index 1
NUM_REAL_CLASSES = 5        # C-ARM, Chairs, Medical_Display, Monitor, O-ARM

CLASS_NAMES = ALL_CLASS_NAMES[REAL_CLASS_START:REAL_CLASS_START + NUM_REAL_CLASSES]
# = ['C-ARM', 'Chairs', 'Medical_Display', 'Monitor', 'O-ARM']

COLORS = [
    (255, 0,   0),
    (0,   255, 0),
    (0,   0,   255),
    (255, 255, 0),
    (255, 0,   255),
]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ── Load Model ────────────────────────────────────────────
print("Loading RF-DETR ONNX model...")
session = ort.InferenceSession(
    MODEL_PATH,
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
print("✅ Model loaded!")
print(f"Running on: {session.get_providers()[0]}")

input_name   = session.get_inputs()[0].name
output_names = [o.name for o in session.get_outputs()]  # ['dets', 'labels']

# ── Helper Functions ──────────────────────────────────────
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def preprocess(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, axis=0)
    return img.astype(np.float32)

def postprocess(outputs, orig_shape, threshold=THRESHOLD):
    boxes  = outputs[0][0]   # (300, 4)
    all_logits = outputs[1][0]   # (300, 7) — index 0 = junk class, 1-5 = real classes, 6 = unused pad

    # Only look at the real class slice, indices 1 through 5
    logits = all_logits[:, REAL_CLASS_START:REAL_CLASS_START + NUM_REAL_CLASSES]  # (300, 5)

    scores      = sigmoid(logits)
    class_ids   = np.argmax(scores, axis=1)   # 0-4, maps directly into CLASS_NAMES now
    confidences = np.max(scores, axis=1)

    orig_h, orig_w = orig_shape[:2]

    detections = []
    for i in range(len(boxes)):
        confidence = confidences[i]
        if confidence < threshold:
            continue

        cx, cy, w, h = boxes[i]
        cx, cy, w, h = np.clip([cx, cy, w, h], 0, 1)

        x1 = (cx - w / 2) * orig_w
        y1 = (cy - h / 2) * orig_h
        x2 = (cx + w / 2) * orig_w
        y2 = (cy + h / 2) * orig_h

        x1 = int(max(0, min(x1, orig_w)))
        y1 = int(max(0, min(y1, orig_h)))
        x2 = int(max(0, min(x2, orig_w)))
        y2 = int(max(0, min(y2, orig_h)))

        class_id = int(class_ids[i])
        detections.append({
            'class_id':   class_id,
            'class_name': CLASS_NAMES[class_id],
            'confidence': float(confidence),
            'box':        [x1, y1, x2, y2]
        })

    return detections

def draw_detections(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = det['box']
        class_id = det['class_id']
        label    = f"{det['class_name']}: {det['confidence']:.0%}"
        color    = COLORS[class_id % len(COLORS)]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return frame

# ── Option A: Single image ─────────────────────────────────
def run_on_image(image_path):
    print(f"\nProcessing image: {image_path}")
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"❌ Could not load image: {image_path}")
        return

    orig_shape = frame.shape
    input_tensor = preprocess(frame)

    start = time.time()
    outputs = session.run(output_names, {input_name: input_tensor})
    inference_time = (time.time() - start) * 1000
    print(f"Inference time: {inference_time:.1f}ms")

    detections = postprocess(outputs, orig_shape)
    print(f"Detections found: {len(detections)}")
    for det in detections:
        print(f"  {det['class_name']}: {det['confidence']:.1%}")

    result = draw_detections(frame.copy(), detections)
    output_path = image_path.replace('.jpg', '_result.jpg')
    cv2.imwrite(output_path, result)
    print(f"✅ Result saved: {output_path}")

    cv2.imshow("RF-DETR Detection", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ── Option B: Live webcam ──────────────────────────────────
def run_on_webcam():
    print("\nStarting webcam...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Could not open webcam!")
        return

    print("✅ Webcam opened! Press 'q' to quit")

    fps_list = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start        = time.time()
        input_tensor = preprocess(frame)
        outputs      = session.run(output_names, {input_name: input_tensor})
        detections   = postprocess(outputs, frame.shape)
        result       = draw_detections(frame.copy(), detections)
        fps          = 1 / (time.time() - start)
        fps_list.append(fps)

        cv2.putText(result, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(result, f"Detections: {len(detections)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("RF-DETR Detection - Live", result)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    if fps_list:
        print(f"✅ Average FPS: {sum(fps_list) / len(fps_list):.1f}")

# ── RUN YOUR CHOICE ───────────────────────────────────────
if __name__ == "__main__":
    # run_on_image("path/to/test.jpg")
    run_on_webcam()
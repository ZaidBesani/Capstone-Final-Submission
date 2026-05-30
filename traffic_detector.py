import time
import cv2
import requests
from ultralytics import YOLO

API_COUNTS_URL = "http://127.0.0.1:5000/update_counts"
API_FRAME_URL = "http://127.0.0.1:5000/update_frame"

RTSP_URL = "rtsp://admin:admin@192.168.100.175:554/stream1"

model = YOLO("yolov8s.pt")
# model = YOLO("yolov8n.pt")  # faster if needed

vehicle_map = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

frame_count = 0
last_counts_post = 0
last_frame_post = 0


def send_counts(frame_counts, status):
    payload = {
        "car": frame_counts["car"],
        "motorcycle": frame_counts["motorcycle"],
        "bus": frame_counts["bus"],
        "truck": frame_counts["truck"],
        "total": sum(frame_counts.values()),
        "camera_status": status
    }

    try:
        requests.post(API_COUNTS_URL, json=payload, timeout=2)
    except Exception as e:
        print("Count update failed:", e)


def send_frame(frame):
    try:
        success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not success:
            return

        requests.post(
            API_FRAME_URL,
            files={"frame": ("frame.jpg", buffer.tobytes(), "image/jpeg")},
            timeout=2
        )
    except Exception as e:
        print("Frame update failed:", e)


cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

empty_counts = {
    "car": 0,
    "motorcycle": 0,
    "bus": 0,
    "truck": 0
}

if not cap.isOpened():
    print(" Camera not opened")
    send_counts(empty_counts, "offline")
    raise SystemExit

print(" Camera opened")

while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        print(" No frame received")
        send_counts(empty_counts, "offline")
        time.sleep(1)
        continue

    frame_count += 1

    # Skip frames for performance
    if frame_count % 2 != 0:
        continue

    frame = cv2.resize(frame, (640, 360))

    # Reset counts every frame
    frame_counts = {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0
    }

    results = model(frame, verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls not in vehicle_map:
                continue

            if conf < 0.45:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            w = x2 - x1
            h = y2 - y1

            if w < 35 or h < 35:
                continue

            vehicle_type = vehicle_map[cls]

            # Count visible vehicles
            frame_counts[vehicle_type] += 1

            # Draw green box only
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    #  COVER "camera name" TEXT
    cv2.rectangle(frame, (500, 315), (640, 360), (0, 0, 0), -1)

    #  ADD A LOGO
    cv2.putText(frame, "CamFlow", (535, 350),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)

    now = time.time()

    if now - last_counts_post >= 0.5:
        send_counts(frame_counts, "online")
        last_counts_post = now

    if now - last_frame_post >= 0.5:
        send_frame(frame)
        last_frame_post = now

    cv2.imshow("Traffic Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
from flask import Flask, render_template, jsonify, request, Response
import cv2
import numpy as np
import threading
import time

app = Flask(__name__)

counts = {
    "car": 0,
    "motorcycle": 0,
    "bus": 0,
    "truck": 0,
    "total": 0,
    "camera_status": "offline"
}

latest_frame = None
frame_lock = threading.Lock()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/counts")
def get_counts():
    return jsonify(counts)


@app.route("/update_counts", methods=["POST"])
def update_counts():
    data = request.get_json()

    if not data:
        return jsonify({"error": "No JSON received"}), 400

    counts["car"] = int(data.get("car", 0))
    counts["motorcycle"] = int(data.get("motorcycle", 0))
    counts["bus"] = int(data.get("bus", 0))
    counts["truck"] = int(data.get("truck", 0))
    counts["total"] = int(data.get("total", 0))
    counts["camera_status"] = data.get("camera_status", "offline")

    return jsonify({"message": "Counts updated"}), 200


@app.route("/update_frame", methods=["POST"])
def update_frame():
    global latest_frame

    file = request.files.get("frame")
    if file is None:
        return jsonify({"error": "No frame uploaded"}), 400

    image_bytes = file.read()
    np_arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({"error": "Invalid frame"}), 400

    with frame_lock:
        latest_frame = frame.copy()

    return jsonify({"message": "Frame received"}), 200


def create_offline_frame():
    frame = np.zeros((480, 800, 3), dtype=np.uint8)
    frame[:] = (20, 20, 20)

    cv2.putText(
        frame,
        "Camera Offline",
        (220, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 0, 255),
        3
    )
    return frame


def generate_frames():
    global latest_frame

    while True:
        with frame_lock:
            if latest_frame is None:
                frame = create_offline_frame()
            else:
                frame = latest_frame.copy()

        success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not success:
            time.sleep(0.05)
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )

        time.sleep(0.05)


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
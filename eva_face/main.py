"""
main.py — EVA real-time face recognition + neck servo tracking.

Pipeline per frame:
    detect (MTCNN) → align (similarity transform) → embed (FaceNet TRT)
    → match (cosine similarity) → liveness check → HUD overlay

Keyboard shortcuts:
    Q  — quit
    N  — enroll new person live (guided collection, no restart needed)
    R  — reload database from disk

ROS2:
    Publishes /neck_angle (std_msgs/UInt16, 45–135 deg) when a known face
    is recognised.  Falls back to 90° (centre) when no known face.
"""

import os
import sys
import time
from collections import deque

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from align    import align_face, preprocess_for_facenet
from database import FaceDatabase
from detector import FaceDetector
from embedder import Embedder

# ── ROS2 (optional) ───────────────────────────────────────────────────────────
try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import UInt16
    ROS2_OK = True
except ImportError:
    ROS2_OK = False
    print("[Main] rclpy not found — display-only mode.")

# ── Config ─────────────────────────────────────────────────────────────────────
MATCH_THRESHOLD  = 0.65     # cosine similarity required to accept a match
LIVENESS_FRAMES  = 5        # rolling buffer size for liveness check
LIVENESS_THRESH  = 3.0      # pixel variance below this → SPOOF
PROCESS_EVERY    = 2        # run inference every Nth frame
SMOOTHING        = 0.25     # exponential smoothing for servo angle

SERVO_CENTER     = 90       # degrees when face is centred
SERVO_MIN        = 45
SERVO_MAX        = 135
OFFSET_MIN       = -270     # pixel offset that maps to SERVO_MIN
OFFSET_MAX       = +270     # pixel offset that maps to SERVO_MAX

FRAME_W, FRAME_H = 640, 480
NECK_TOPIC       = "neck_angle"
# ──────────────────────────────────────────────────────────────────────────────

# Colours (BGR)
CLR_KNOWN   = (0,   255,   0)
CLR_UNKNOWN = (0,    60, 255)
CLR_SPOOF   = (0,   230, 255)
CLR_HUD     = (0,   220, 255)


def open_camera() -> cv2.VideoCapture:
    """Try CSI GStreamer pipeline first; verify it can actually read a frame,
    then fall back to USB index 4."""
    gst = (
        "nvarguscamerasrc ! "
        "video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! appsink"
    )
    cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
    if cap.isOpened():
        ret, _ = cap.read()
        if ret:
            print("[Main] CSI GStreamer pipeline opened.")
            return cap
        cap.release()   # pipeline opened but no frames — no physical CSI camera

    print("[Main] Falling back to USB camera index 4 …")
    cap = cv2.VideoCapture(4)
    if not cap.isOpened():
        raise RuntimeError("Cannot open any camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    return cap


def liveness_check(crop_gray: np.ndarray, buffer: deque) -> bool:
    """
    Maintain a rolling buffer of grayscale face crops.
    Returns False (SPOOF) when mean frame-to-frame variance < LIVENESS_THRESH.
    """
    buffer.append(crop_gray.copy())
    if len(buffer) < LIVENESS_FRAMES:
        return True     # not enough frames yet → assume live

    diffs = [
        np.mean(np.abs(buffer[i + 1].astype(np.float32) -
                        buffer[i].astype(np.float32)))
        for i in range(len(buffer) - 1)
    ]
    return np.mean(diffs) >= LIVENESS_THRESH


def offset_to_angle(offset_x: int) -> int:
    angle = np.interp(offset_x, [OFFSET_MIN, OFFSET_MAX], [SERVO_MAX, SERVO_MIN])
    return int(np.clip(round(angle), SERVO_MIN, SERVO_MAX))


class NeckPublisher:
    """Thin ROS2 publisher wrapper; no-op when ROS2 is unavailable."""

    def __init__(self):
        self._node = None
        self._pub  = None
        if ROS2_OK:
            rclpy.init()
            self._node = type("_N", (Node,), {})(  # anonymous inline Node
                "eva_face_track"
            ) if False else _make_node()
            self._pub = self._node.create_publisher(UInt16, NECK_TOPIC, 10)
            print(f"[Main] ROS2 publishing /{NECK_TOPIC}")

    def publish(self, angle: int):
        if self._pub:
            msg      = UInt16()
            msg.data = int(angle)
            self._pub.publish(msg)
            rclpy.spin_once(self._node, timeout_sec=0)

    def destroy(self):
        if self._node:
            self._node.destroy_node()
            rclpy.shutdown()


def _make_node():
    class _FaceNode(Node):
        def __init__(self):
            super().__init__("eva_face_track")
    return _FaceNode()


# ── Live enrollment inline ─────────────────────────────────────────────────────

def live_enroll(db: FaceDatabase):
    """Trigger guided collection and immediately update in-memory DB."""
    name = input("\n[Enroll] Enter person name: ").strip().replace(" ", "_")
    if not name:
        print("[Enroll] Empty name, cancelled.")
        return

    from collect_dataset import collect, generate_embeddings, FACES_DB_DIR
    person_dir = collect(name, camera_source=4)
    if person_dir:
        generate_embeddings(name, person_dir, db)
        print(f"[Enroll] '{name}' added to live DB. No restart needed.")


# ── Main loop ─────────────────────────────────────────────────────────────────

def run():
    cap      = open_camera()
    detector = FaceDetector()
    embedder = Embedder()
    db       = FaceDatabase()
    neck     = NeckPublisher()

    # Per-track liveness buffers keyed by face-box centre (rough identity)
    liveness_bufs: dict[tuple, deque] = {}

    smooth_angle = float(SERVO_CENTER)
    frame_count  = 0
    fps_counter  = 0
    fps_ts       = time.time()
    fps_display  = 0.0

    last_results: list[dict] = []   # cached inference results

    print("[Main] Starting. Press Q to quit, N to enroll, R to reload DB.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Main] Camera read failed.")
            break

        frame_count += 1
        fps_counter += 1

        # FPS counter (update every second)
        now = time.time()
        if now - fps_ts >= 1.0:
            fps_display = fps_counter / (now - fps_ts)
            fps_counter = 0
            fps_ts      = now

        # ── Inference (every Nth frame) ────────────────────────────────────────
        if frame_count % PROCESS_EVERY == 0:
            detections = detector.detect(frame)
            last_results = []

            for det in detections:
                x1, y1, x2, y2 = det["box"]
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                aligned = align_face(frame, det["landmarks"])
                if aligned is None:
                    last_results.append({
                        "box": det["box"], "name": "Unknown",
                        "score": 0.0, "live": True,
                    })
                    continue

                # Liveness
                gray_crop = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
                buf_key   = (cx // 30, cy // 30)    # coarse grid → stable key
                if buf_key not in liveness_bufs:
                    liveness_bufs[buf_key] = deque(maxlen=LIVENESS_FRAMES)
                live = liveness_check(gray_crop, liveness_bufs[buf_key])

                # Embed + match
                tensor     = preprocess_for_facenet(aligned)
                embedding  = embedder.embed(tensor)
                name, score = db.match(embedding, threshold=MATCH_THRESHOLD)

                last_results.append({
                    "box":   det["box"],
                    "name":  name,
                    "score": score,
                    "live":  live,
                })

        # ── Servo target ─────────────────────────────────────────────────────
        target_angle   = float(SERVO_CENTER)
        offset_x_disp  = 0

        for i, r in enumerate(last_results):
            x1, y1, x2, y2 = r["box"]
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            if not r["live"]:
                label = "SPOOF DETECTED"
                color = CLR_SPOOF
            elif r["name"] == "Unknown":
                label = "Unknown"
                color = CLR_UNKNOWN
            else:
                label = f"{r['name']}  {r['score']*100:.0f}%"
                color = CLR_KNOWN

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label,
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.drawMarker(frame, (cx, cy), (255, 255, 0),
                           cv2.MARKER_CROSS, 14, 2)

            # Servo tracks first known, live face — but only when exactly 1 face detected
            if i == 0 and len(last_results) == 1 and r["live"] and r["name"] != "Unknown":
                offset_x_disp = cx - FRAME_W // 2
                target_angle  = float(offset_to_angle(offset_x_disp))

        # ── Smoothed servo publish ────────────────────────────────────────────
        smooth_angle = SMOOTHING * target_angle + (1 - SMOOTHING) * smooth_angle
        servo_out    = int(round(smooth_angle))
        neck.publish(servo_out)

        # ── HUD ───────────────────────────────────────────────────────────────
        cv2.line(frame, (FRAME_W // 2, 0), (FRAME_W // 2, FRAME_H),
                 (60, 60, 60), 1)
        cv2.putText(frame, f"FPS: {fps_display:.1f}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.70, CLR_HUD, 2)
        cv2.putText(frame, f"servo: {servo_out} deg",
                    (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.60, CLR_HUD, 1)
        cv2.putText(frame, f"offset_x: {offset_x_disp} px",
                    (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 160, 160), 1)
        cv2.putText(frame, f"DB: {db.names()}",
                    (10, FRAME_H - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (120, 120, 120), 1)

        # Servo bar
        bx, by = 40, FRAME_H - 35
        bl     = FRAME_W - 80
        fill   = int(((smooth_angle - SERVO_MIN) / (SERVO_MAX - SERVO_MIN)) * bl)
        fill   = max(0, min(bl, fill))
        cv2.rectangle(frame, (bx, by - 10), (bx + bl, by + 10), (50, 50, 50), -1)
        cv2.rectangle(frame, (bx, by - 10), (bx + fill, by + 10), CLR_HUD, -1)
        cv2.circle(frame, (bx + fill, by), 9, (255, 255, 255), -1)

        cv2.imshow("EVA Face Recognition", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break
        elif key == ord("n"):
            live_enroll(db)
        elif key == ord("r"):
            db.load()
            print("[Main] Database reloaded.")

    cap.release()
    cv2.destroyAllWindows()
    neck.destroy()
    print("[Main] Stopped.")


if __name__ == "__main__":
    run()

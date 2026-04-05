"""
collect_dataset.py — Android-style guided face dataset collector.

Replicates the Android face-unlock enrollment UX:
  • Live camera feed with face oval overlay
  • 5 guided pose prompts (straight, left, right, up, down)
  • 10 quality-gated frames per pose = 50 images total
  • Immediate embedding generation + DB save after collection

Usage:
    python3 collect_dataset.py --name "Shyam" --camera 0
    python3 collect_dataset.py --name "Shyam" --camera csi
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

# Allow running from parent dir as well
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from align     import align_face, preprocess_for_facenet
from detector  import FaceDetector
from embedder  import Embedder
from database  import FaceDatabase

# ── Constants ──────────────────────────────────────────────────────────────────
FACES_DB_DIR    = os.path.join(os.path.dirname(__file__), "faces_db")
FRAMES_PER_POSE = 10
CAPTURE_DELAY   = 0.35          # seconds between accepted captures

POSES = [
    ("front", "Look STRAIGHT AHEAD"),
    ("left",  "Turn slightly LEFT"),
    ("right", "Turn slightly RIGHT"),
    ("up",    "Tilt slightly UP"),
    ("down",  "Tilt slightly DOWN"),
]

# Quality thresholds
MIN_FACE_AREA_RATIO = 0.08      # face bbox must cover >= 8% of frame
MAX_CENTER_OFFSET   = 0.30      # face centre must be within 30% of frame centre
MIN_LAPLACIAN       = 100.0     # blur rejection
MIN_BRIGHTNESS      = 40.0
MAX_BRIGHTNESS      = 220.0

# Oval guide dimensions (drawn on screen)
OVAL_COLOR_IDLE     = (200, 200, 0)
OVAL_COLOR_GOOD     = (0, 255, 0)
OVAL_COLOR_FLASH    = (255, 255, 255)

FRAME_W, FRAME_H    = 640, 480
# Oval: centred horizontally, upper-third vertically
OVAL_CX = FRAME_W // 2
OVAL_CY = FRAME_H // 3
OVAL_RX = 105
OVAL_RY = 135
# ──────────────────────────────────────────────────────────────────────────────


def open_camera(source) -> cv2.VideoCapture:
    """Open camera.  source='csi' tries GStreamer, otherwise int index."""
    if source == "csi":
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
                print("[Camera] CSI GStreamer pipeline opened.")
                return cap
            cap.release()
        print("[Camera] GStreamer failed, falling back to index 4.")

    idx = int(source) if str(source).isdigit() else 0
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera (index {idx}).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    return cap


def quality_check(
    frame_bgr: np.ndarray,
    detection: dict,
) -> tuple[bool, str]:
    """
    Gate a detected face through quality checks.
    Returns (passed: bool, reason: str).
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = detection["box"]
    face_w = x2 - x1
    face_h = y2 - y1

    # 1. Size: face must cover >= 20% of frame area
    face_area  = face_w * face_h
    frame_area = w * h
    if face_area / frame_area < MIN_FACE_AREA_RATIO:
        return False, "Move closer"

    # 2. Centre offset
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    dx = abs(cx - OVAL_CX) / w
    dy = abs(cy - OVAL_CY) / h
    if dx > MAX_CENTER_OFFSET or dy > MAX_CENTER_OFFSET:
        return False, "Centre your face"

    # 3. Blur (Laplacian variance on the crop)
    crop = frame_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if crop.size == 0:
        return False, "Bad crop"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < MIN_LAPLACIAN:
        return False, "Hold still (blur)"

    # 4. Brightness
    brightness = float(np.mean(gray))
    if brightness < MIN_BRIGHTNESS:
        return False, "Too dark"
    if brightness > MAX_BRIGHTNESS:
        return False, "Too bright"

    return True, "OK"


def draw_oval(frame, color, thickness=3):
    cv2.ellipse(frame, (OVAL_CX, OVAL_CY), (OVAL_RX, OVAL_RY),
                0, 0, 360, color, thickness)


def draw_progress_ring(frame, count, total, r=OVAL_RY + 22):
    """Green arc around the oval showing per-pose progress."""
    angle = int((count / total) * 360)
    cv2.ellipse(frame, (OVAL_CX, OVAL_CY), (r, r),
                -90, 0, 360, (50, 50, 50), 4)
    if angle > 0:
        cv2.ellipse(frame, (OVAL_CX, OVAL_CY), (r, r),
                    -90, 0, angle, (0, 255, 100), 4)


def draw_hud(frame, pose_name, pose_prompt, pose_idx, pose_count,
             total_count, total_target, reason=""):
    """Render all HUD elements on the frame in-place."""
    # Top instruction
    cv2.putText(frame, pose_prompt,
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 220, 0), 2)

    # Pose counter
    pct_text = f"Pose {pose_idx + 1}/{len(POSES)}  —  {pose_count}/{FRAMES_PER_POSE} frames"
    cv2.putText(frame, pct_text,
                (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (200, 200, 200), 1)

    # Quality status
    if reason and reason != "OK":
        cv2.putText(frame, reason,
                    (10, FRAME_H - 50), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 60, 255), 2)

    # Total bottom progress bar
    bx, by = 40, FRAME_H - 22
    bl     = FRAME_W - 80
    filled = int((total_count / total_target) * bl)
    cv2.rectangle(frame, (bx, by - 10), (bx + bl, by + 10), (50, 50, 50), -1)
    cv2.rectangle(frame, (bx, by - 10), (bx + filled, by + 10), (0, 220, 100), -1)
    cv2.putText(frame, f"{total_count}/{total_target}",
                (bx + bl + 6, by + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1)

    draw_progress_ring(frame, pose_count, FRAMES_PER_POSE)


def flash_oval(cap, window_name):
    """Briefly flash the oval white to signal a captured pose."""
    deadline = time.time() + 0.25
    while time.time() < deadline:
        ret, f = cap.read()
        if not ret:
            break
        draw_oval(f, OVAL_COLOR_FLASH, thickness=6)
        cv2.imshow(window_name, f)
        cv2.waitKey(1)


def collect(name: str, camera_source) -> str | None:
    """
    Run the guided collection loop.
    Returns the person's image directory on success, None on abort.
    """
    person_dir = os.path.join(FACES_DB_DIR, name)
    os.makedirs(person_dir, exist_ok=True)

    cap         = open_camera(camera_source)
    detector    = FaceDetector()
    window_name = f"EVA Face Collection — {name}"

    total_collected = 0
    total_target    = len(POSES) * FRAMES_PER_POSE

    for pose_idx, (pose_tag, pose_prompt) in enumerate(POSES):
        pose_count = 0
        last_save  = 0.0

        print(f"\n[Collect] Pose {pose_idx + 1}/{len(POSES)}: {pose_prompt}")

        while pose_count < FRAMES_PER_POSE:
            ret, frame = cap.read()
            if not ret:
                print("[Collect] Camera read failed.")
                break

            display = frame.copy()
            detections = detector.detect(frame)
            reason     = "No face detected"
            oval_color = OVAL_COLOR_IDLE

            if detections:
                det = detections[0]   # use largest / most confident face
                x1, y1, x2, y2 = det["box"]

                passed, reason = quality_check(frame, det)
                oval_color     = OVAL_COLOR_GOOD if passed else OVAL_COLOR_IDLE

                # Draw face box
                box_color = (0, 255, 0) if passed else (0, 80, 255)
                cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 2)

                # Accept frame
                if passed and (time.time() - last_save) > CAPTURE_DELAY:
                    # Save aligned crop
                    aligned = align_face(frame, det["landmarks"])
                    if aligned is not None:
                        filename = f"{pose_tag}_{pose_count + 1:03d}.jpg"
                        filepath = os.path.join(person_dir, filename)
                        cv2.imwrite(filepath, aligned)
                        pose_count      += 1
                        total_collected += 1
                        last_save        = time.time()
                        reason           = f"Captured {pose_count}/{FRAMES_PER_POSE}"
                        oval_color       = OVAL_COLOR_GOOD

            draw_oval(display, oval_color)
            draw_hud(display, pose_tag, pose_prompt, pose_idx,
                     pose_count, total_collected, total_target, reason)

            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:   # ESC — abort
                print("[Collect] Aborted by user.")
                cap.release()
                cv2.destroyAllWindows()
                return None

        # Pose complete → flash
        if pose_count >= FRAMES_PER_POSE:
            flash_oval(cap, window_name)

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[Collect] Done. Collected {total_collected} images to {person_dir}")
    return person_dir


def generate_embeddings(name: str, person_dir: str, db: FaceDatabase):
    """
    Compute per-image embeddings, average into one vector, upsert into DB.
    """
    embedder = Embedder()

    image_files = sorted([
        f for f in os.listdir(person_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    if not image_files:
        print(f"[Enroll] No images found in {person_dir}.")
        return

    vecs = []
    for fname in image_files:
        img = cv2.imread(os.path.join(person_dir, fname))
        if img is None:
            continue
        tensor = preprocess_for_facenet(img)   # already aligned (112 saved, resized to 160)
        vec    = embedder.embed(tensor)
        vecs.append(vec)

    if not vecs:
        print(f"[Enroll] No valid embeddings generated for '{name}'.")
        return

    avg_vec = np.mean(vecs, axis=0).astype(np.float32)
    norm    = np.linalg.norm(avg_vec)
    avg_vec /= norm + 1e-8

    db.add(name, avg_vec)
    print(f"\n[Enroll] Enrolled '{name}' with {len(vecs)} images across {len(POSES)} poses.")


# ── CLI entry point ────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="EVA guided face collection")
    ap.add_argument("--name",   required=True,  help="Person name (e.g. 'Shyam')")
    ap.add_argument("--camera", default="4",    help="Camera index or 'csi'")
    args = ap.parse_args()

    name   = args.name.strip().replace(" ", "_")
    camera = args.camera if args.camera == "csi" else int(args.camera)

    print(f"\n=== EVA Face Collection — enrolling '{name}' ===")
    print(f"    Camera : {camera}")
    print(f"    Poses  : {len(POSES)}  x  {FRAMES_PER_POSE} frames  =  {len(POSES)*FRAMES_PER_POSE} images\n")

    person_dir = collect(name, camera)
    if person_dir is None:
        print("[Collect] Collection aborted.  No data saved to DB.")
        return

    db = FaceDatabase()
    generate_embeddings(name, person_dir, db)
    print(f"\n[Done] '{name}' successfully enrolled in EVA face DB.")


if __name__ == "__main__":
    main()

"""
detector.py — MTCNN face detector wrapper.

Returns bounding boxes and 5 facial landmarks per face.
Uses facenet-pytorch MTCNN running on CUDA when available.
"""

import numpy as np
import torch
from facenet_pytorch import MTCNN

# Canonical 5-point reference landmarks for 112x112 aligned output
# (left-eye, right-eye, nose, left-mouth, right-mouth)
REF_LANDMARKS_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


class FaceDetector:
    """
    Thin wrapper around facenet-pytorch MTCNN.

    detect(frame_bgr) -> list of dict:
        {
            "box":       [x1, y1, x2, y2]  (ints),
            "landmarks": np.ndarray shape (5,2)  float32,
            "prob":      float  (detection confidence),
        }
    Returns empty list when no face is found.
    """

    def __init__(self, min_face_size: int = 60, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        # keep_all=True → return all faces in one forward pass
        self._mtcnn = MTCNN(
            image_size=160,
            margin=0,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],   # P-Net, R-Net, O-Net
            factor=0.709,
            post_process=False,
            keep_all=True,
            device=device,
        )
        print(f"[Detector] MTCNN ready on {device}")

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        """
        Detect all faces in a BGR OpenCV frame.

        Returns a list of dicts.  Empty list = no face detected.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        # MTCNN expects RGB PIL image or HxWxC uint8 numpy array
        rgb = frame_bgr[:, :, ::-1]  # BGR -> RGB

        # boxes: (N,4) float | None
        # probs: (N,)  float | None
        # landmarks: (N,5,2) float | None
        boxes, probs, landmarks = self._mtcnn.detect(rgb, landmarks=True)

        if boxes is None:
            return []

        results = []
        for box, prob, lm in zip(boxes, probs, landmarks):
            if prob is None or prob < 0.85:
                continue
            x1, y1, x2, y2 = (int(v) for v in box)
            # clip to frame
            h, w = frame_bgr.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            results.append({
                "box":       [x1, y1, x2, y2],
                "landmarks": lm.astype(np.float32),   # (5,2)
                "prob":      float(prob),
            })
        return results

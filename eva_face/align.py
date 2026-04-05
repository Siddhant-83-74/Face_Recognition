"""
align.py — Landmark-based face alignment.

Given 5 facial landmarks and the source image, applies a similarity transform
(scale + rotation + translation) to warp the face to a canonical 112×112 crop.
This is the same approach used in ArcFace / CosFace training.
"""

import cv2
import numpy as np
from skimage.transform import SimilarityTransform

# Canonical 5-point reference for a 112×112 output
# Order: left-eye, right-eye, nose, left-mouth-corner, right-mouth-corner
REF_5PT_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

OUTPUT_SIZE = 112   # pixels — square crop fed to the embedder


def align_face(image_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    """
    Warp `image_bgr` so that `landmarks` align with REF_5PT_112.

    Parameters
    ----------
    image_bgr  : H×W×3 uint8 BGR image (full frame or pre-cropped — either works)
    landmarks  : (5, 2) float32 array  [x, y] in pixel coordinates of the full image

    Returns
    -------
    aligned    : (112, 112, 3) uint8 BGR  — canonical aligned face crop
                 Returns None if the transform estimation fails.
    """
    if landmarks is None or landmarks.shape != (5, 2):
        return None

    tform = SimilarityTransform()
    ok = tform.estimate(landmarks, REF_5PT_112)
    if not ok:
        return None

    M = tform.params[:2]          # 2×3 affine matrix
    aligned = cv2.warpAffine(
        image_bgr, M, (OUTPUT_SIZE, OUTPUT_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return aligned


def preprocess_for_facenet(aligned_bgr: np.ndarray) -> np.ndarray:
    """
    Convert a 112×112 BGR crop to a (1, 3, 160, 160) float32 tensor-ready numpy array,
    normalised to [-1, 1] as required by facenet-pytorch InceptionResnetV1.

    The model expects 160×160 input, so we resize from 112 → 160 here.
    """
    # Resize 112 → 160
    resized = cv2.resize(aligned_bgr, (160, 160), interpolation=cv2.INTER_LINEAR)
    # BGR → RGB, float32, [0,1]
    rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
    # Normalize to [-1, 1]
    rgb = (rgb - 0.5) / 0.5
    # HWC → CHW → NCHW
    chw = rgb.transpose(2, 0, 1)
    return chw[np.newaxis]          # (1, 3, 160, 160)

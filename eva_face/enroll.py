"""
enroll.py — Batch enrollment from an existing image folder.

Usage:
    python3 enroll.py --name "Shyam" --images ./faces_db/Shyam/
    python3 enroll.py --name "Shyam" --images /path/to/photos/ --remove

Options:
    --name     : Person name
    --images   : Folder of images (any mix of jpg/png)
    --remove   : Remove person from DB instead of enrolling
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from align    import align_face, preprocess_for_facenet
from detector import FaceDetector
from embedder import Embedder
from database import FaceDatabase


def enroll_from_folder(name: str, folder: str, db: FaceDatabase):
    """
    Detect → align → embed each image in `folder`.
    Average embeddings into one vector and upsert into DB.
    Merges with existing DB without overwriting other people.
    """
    image_files = sorted([
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    if not image_files:
        print(f"[Enroll] No images found in '{folder}'.")
        return

    detector = FaceDetector()
    embedder = Embedder()
    vecs     = []
    skipped  = 0

    for img_path in image_files:
        img = cv2.imread(img_path)
        if img is None:
            skipped += 1
            continue

        detections = detector.detect(img)
        if not detections:
            print(f"  [skip] No face detected: {os.path.basename(img_path)}")
            skipped += 1
            continue

        det     = detections[0]
        aligned = align_face(img, det["landmarks"])
        if aligned is None:
            skipped += 1
            continue

        tensor = preprocess_for_facenet(aligned)
        vec    = embedder.embed(tensor)
        vecs.append(vec)
        print(f"  [ok]   {os.path.basename(img_path)}")

    if not vecs:
        print(f"[Enroll] No valid embeddings generated for '{name}'.")
        return

    avg_vec = np.mean(vecs, axis=0).astype(np.float32)
    norm    = np.linalg.norm(avg_vec)
    avg_vec /= norm + 1e-8

    db.add(name, avg_vec)
    print(f"\n[Enroll] '{name}' enrolled: {len(vecs)} embeddings averaged "
          f"({skipped} images skipped).")


def main():
    ap = argparse.ArgumentParser(description="EVA batch face enrollment")
    ap.add_argument("--name",   required=True, help="Person name")
    ap.add_argument("--images", default=None,  help="Folder of images")
    ap.add_argument("--remove", action="store_true",
                    help="Remove person from DB instead of enrolling")
    args = ap.parse_args()

    name = args.name.strip().replace(" ", "_")
    db   = FaceDatabase()

    if args.remove:
        removed = db.remove(name)
        if removed:
            print(f"[Enroll] '{name}' removed from DB.")
        else:
            print(f"[Enroll] '{name}' not found in DB.")
        return

    if not args.images:
        ap.error("--images is required unless --remove is set.")

    if not os.path.isdir(args.images):
        print(f"[Enroll] ERROR: '{args.images}' is not a directory.")
        sys.exit(1)

    print(f"\n=== EVA Batch Enrollment — '{name}' ===")
    enroll_from_folder(name, args.images, db)


if __name__ == "__main__":
    main()

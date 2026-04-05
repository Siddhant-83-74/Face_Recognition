# Face Recognition — CLAUDE.md

> Project context for Claude Code. Update after every relevant change.

---

## Project

Real-time face recognition for robot **EVA** (Jetson AGX Orin).
All active code lives inside `Face_Recognition/eva_face/`.

---

## Hardware

| Item | Detail |
|---|---|
| Board | Jetson AGX Orin |
| JetPack | 6.x (L4T R36.x) |
| CUDA | 12.6 |
| TensorRT | 10.16.0.72 |
| cuDNN | 9.8.0 |
| Camera | CSI (nvarguscamerasrc) or USB index 0 |

---

## Stack

| Component | Library | Notes |
|---|---|---|
| Detection | facenet-pytorch MTCNN | HOG, CUDA, returns 5 landmarks |
| Alignment | scikit-image SimilarityTransform | Warp to 112x112 canonical crop |
| Embedding | FaceNet InceptionResnetV1 (vggface2) | 512-d L2-normalised |
| TRT engine | TensorRT 10.x Python API | FP16, dynamic batch, models/facenet_fp16.engine |
| Fallback | PyTorch CUDA/CPU | Auto-selected when engine missing |
| Alt backend | insightface ArcFace R100 | Set BACKEND=arcface env var |
| Matching | Cosine similarity | Matrix multiply, threshold 0.65 |
| Liveness | Pixel variance rolling buffer | 5 frames, threshold 8.0 |
| DB | NumPy + JSON | embeddings.npy + labels.json |
| ROS2 | /neck_angle std_msgs/UInt16 | 45-135 deg, centre 90 |

---

## Pinned Versions (DO NOT UPGRADE)

| Package | Version | Reason |
|---|---|---|
| numpy | 1.26.4 | insightface / JetPack compatibility |
| Pillow | 10.2.0 | facenet-pytorch requires <10.3.0 |

Always install facenet-pytorch and insightface with `--no-deps`.

---

## eva_face/ File Map

| File | Purpose |
|---|---|
| main.py | Real-time loop: detect -> align -> embed -> match -> HUD -> /neck_angle |
| collect_dataset.py | Android-style guided collection (5 poses x 10 frames = 50 images) |
| enroll.py | Batch enroll from existing image folder |
| detector.py | MTCNN wrapper, returns boxes + 5 landmarks |
| align.py | Similarity transform -> 112x112 aligned crop + preprocess_for_facenet() |
| embedder.py | TRT FP16 engine -> PyTorch CUDA -> PyTorch CPU auto-fallback |
| database.py | FaceDatabase: add/match/remove/save/load |
| convert_models.py | ONNX export + TRT FP16 engine build + benchmark |
| models/ | .onnx and .engine files (device-specific, always rebuild on Jetson) |
| faces_db/ | Enrollment images, one subfolder per person |
| embeddings.npy | (N, 512) float32 embedding matrix |
| labels.json | List of N person name strings |

---

## Key Constants (main.py)

| Constant | Value | Meaning |
|---|---|---|
| MATCH_THRESHOLD | 0.65 | Cosine similarity to accept match |
| LIVENESS_FRAMES | 5 | Rolling buffer size for liveness |
| LIVENESS_THRESH | 8.0 | Pixel variance below = SPOOF |
| PROCESS_EVERY | 2 | Run inference every Nth frame |
| SMOOTHING | 0.25 | Servo exponential smoothing |
| SERVO_MIN/MAX | 45/135 | Neck servo range (degrees) |
| OFFSET_MIN/MAX | -270/+270 | Pixel offset range mapped to servo |

---

## Servo Mapping

offset_x [-270, +270] px  ->  np.interp  ->  angle [45, 135] deg
Unknown / no face  ->  90 deg (centre hold)

---

## Run Order

```
# One-time:
python3 convert_models.py           # build TRT engine

# Enroll:
python3 collect_dataset.py --name "Name" --camera 0

# Recognise:
source /opt/ros/humble/setup.bash   # ROS2 optional
python3 main.py
```

---

## Change Log

| Date | Change |
|---|---|
| 2026-04-02 | Initial face_recognition (dlib) scripts created |
| 2026-04-02 | neck_angle topic: Float32 -> UInt16 |
| 2026-04-04 | Full rewrite: InsightFace + TensorRT (later reverted) |
| 2026-04-04 | Reverted to face_recognition (dlib) library |
| 2026-04-05 | Full rewrite into eva_face/: MTCNN + FaceNet TRT + Android-style collection |

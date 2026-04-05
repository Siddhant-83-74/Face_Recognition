# EVA Face Recognition System

Android-style face recognition for the EVA humanoid robot running on **NVIDIA Jetson AGX Orin** (JetPack 6.x).

## Pipeline

```
Camera → MTCNN detection → Landmark alignment (112×112) → FaceNet TRT FP16 (512-d)
       → Cosine similarity → Liveness check → HUD + /neck_angle ROS2 topic
```

## Hardware

| | |
|---|---|
| Board | Jetson AGX Orin |
| JetPack | 6.x (L4T R36.x) |
| CUDA | 12.6 |
| TensorRT | 10.16 |
| Camera | CSI (nvarguscamerasrc) or USB index |

---

## Setup

### 1. System packages

```bash
sudo apt-get install -y cmake build-essential libopenblas-dev libgtk-3-dev pkg-config
```

### 2. Python packages

```bash
# Pin numpy and Pillow — do NOT upgrade
pip install "numpy==1.26.4" "Pillow==10.2.0"
pip install --no-deps facenet-pytorch==2.6.0
pip install --no-deps insightface
pip install scikit-image==0.25.2 onnx==1.21.0 onnxruntime==1.21.1 pycuda scipy tqdm
```

Or run the automated installer:

```bash
bash setup.sh
```

### 3. Set Jetson to MAXN performance mode

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
```

---

## Workflow

### Step 1 — Build TensorRT engine (run once)

```bash
python3 convert_models.py
```

Exports `InceptionResnetV1` → `models/facenet.onnx` → builds `models/facenet_fp16.engine` (FP16).  
Takes 2–5 minutes on first run. Engine is device-specific — always rebuild on the Jetson.

### Step 2 — Enroll a person (Android-style)

```bash
python3 collect_dataset.py --name "Shyam" --camera 0
# or for CSI camera:
python3 collect_dataset.py --name "Shyam" --camera csi
```

Guides you through 5 poses × 10 frames = 50 images. Quality gates:
- Face covers ≥ 20% of frame
- Face centred within 30% of oval
- Laplacian variance > 100 (not blurry)
- Brightness 40–220

After collection, embeddings are generated and saved automatically.

### Step 3 — Batch enroll from existing images

```bash
python3 enroll.py --name "Shyam" --images ./faces_db/Shyam/
```

### Step 4 — Start real-time recognition

```bash
# With ROS2:
source /opt/ros/humble/setup.bash
python3 main.py

# Without ROS2:
python3 main.py
```

**Keyboard shortcuts:**

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `N` | Enroll new person live (no restart needed) |
| `R` | Reload database from disk |

---

## Performance Targets

| Component | Target |
|---|---|
| MTCNN detection | < 25 ms/frame |
| FaceNet TRT FP16 | < 5 ms/face |
| Total pipeline | ≥ 25 FPS @ 720p |

### Benchmark command

```bash
python3 convert_models.py   # runs benchmark after building engine
```

---

## ROS2 Output

| Topic | Type | Range | Default |
|---|---|---|---|
| `/neck_angle` | `std_msgs/UInt16` | 45–135° | 90° (centre) |

Servo mapping: `offset_x [-270, +270] px → [45°, 135°]` via `np.interp`.

---

## Project Structure

```
eva_face/
├── main.py              — real-time recognition loop
├── enroll.py            — batch enrollment CLI
├── collect_dataset.py   — Android-style guided collection
├── detector.py          — MTCNN wrapper
├── embedder.py          — FaceNet/ArcFace TRT backend
├── database.py          — NumPy+JSON embedding store
├── align.py             — landmark-based face alignment
├── convert_models.py    — ONNX → TensorRT engine builder
├── models/              — .onnx and .engine files
├── faces_db/            — enrollment images per person
├── embeddings.npy       — stored embeddings (N, 512)
├── labels.json          — person names
├── setup.sh
├── requirements.txt
└── README.md
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `tensorrt` not importable | `export PYTHONPATH=/usr/lib/python3/dist-packages:$PYTHONPATH` |
| Low FPS | Increase `PROCESS_EVERY` in `main.py`; ensure MAXN mode |
| Wrong person matched | Lower `MATCH_THRESHOLD` in `main.py` (e.g. 0.70) |
| Spoof false-positives | Raise `LIVENESS_THRESH` in `main.py` (e.g. 12.0) |
| Engine build fails OOM | Reduce memory pool limit in `convert_models.py` (e.g. 2 GB) |
| numpy upgrade warning | Always use `pip install --no-deps` for insightface/facenet-pytorch |

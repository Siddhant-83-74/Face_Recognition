#!/usr/bin/env bash
# setup.sh — Install EVA face recognition dependencies on JetPack 6.x (Jetson AGX Orin)
# Run as: bash setup.sh

set -e

echo "=== EVA Face Recognition Setup (JetPack 6.x) ==="

# 1. System packages
echo "[1/6] Installing system packages …"
sudo apt-get update -qq
sudo apt-get install -y \
    cmake build-essential libopenblas-dev \
    libgtk-3-dev pkg-config \
    python3-pip python3-dev

# 2. PyTorch & torchvision are pre-installed via JetPack wheel — skip.
echo "[2/6] PyTorch/torchvision assumed pre-installed (JetPack Jetson wheel)."
python3 -c "import torch; print('  torch:', torch.__version__)"
python3 -c "import torchvision; print('  torchvision:', torchvision.__version__)"

# 3. Python packages — pin versions that match JetPack numpy/Pillow constraints
echo "[3/6] Installing Python packages …"
pip install --no-deps "facenet-pytorch==2.6.0"
pip install --no-deps "insightface"
pip install \
    "numpy==1.26.4" \
    "Pillow==10.2.0" \
    "opencv-python==4.9.0.80" \
    "scikit-image==0.25.2" \
    "onnx==1.21.0" \
    "onnxruntime==1.21.1" \
    "scipy" \
    "tqdm"

# 4. pycuda (required for TensorRT Python bindings)
echo "[4/6] Installing pycuda …"
pip install pycuda

# 5. TensorRT Python bindings (system JetPack install — just verify)
echo "[5/6] Verifying TensorRT …"
python3 -c "import tensorrt as trt; print('  TensorRT:', trt.__version__)" || {
    echo "  WARNING: tensorrt not importable. Add JetPack TensorRT to PYTHONPATH:"
    echo "    export PYTHONPATH=/usr/lib/python3/dist-packages:\$PYTHONPATH"
}

# 6. Create model and data directories
echo "[6/6] Creating directories …"
mkdir -p "$(dirname "$0")/models"
mkdir -p "$(dirname "$0")/faces_db"

echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Build TensorRT engine (run once):"
echo "       python3 convert_models.py"
echo ""
echo "  2. Enroll a person:"
echo "       python3 collect_dataset.py --name 'YourName' --camera 0"
echo ""
echo "  3. Start recognition:"
echo "       source /opt/ros/humble/setup.bash   # if using ROS2"
echo "       python3 main.py"

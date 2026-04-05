"""
convert_models.py — Export FaceNet to ONNX, then build TensorRT FP16 engine.

Run once on the Jetson before using main.py:
    python3 convert_models.py

Output:
    models/facenet.onnx
    models/facenet_fp16.engine

Notes:
    • TensorRT engine files are DEVICE-SPECIFIC.  Always rebuild on the target device.
    • Uses TensorRT 10.x Python API (no deprecated APIs).
    • FP16 precision for maximum throughput on Orin GPU.
    • Dynamic batch axis so engine accepts batch sizes 1..8.
"""

import os
import sys

import numpy as np
import torch

MODEL_DIR   = os.path.join(os.path.dirname(__file__), "models")
ONNX_PATH   = os.path.join(MODEL_DIR, "facenet.onnx")
ENGINE_PATH = os.path.join(MODEL_DIR, "facenet_fp16.engine")

os.makedirs(MODEL_DIR, exist_ok=True)


# ── Step 1: Export to ONNX ────────────────────────────────────────────────────

def export_onnx():
    if os.path.exists(ONNX_PATH):
        print(f"[Convert] ONNX already exists: {ONNX_PATH}")
        return

    print("[Convert] Loading FaceNet InceptionResnetV1 (vggface2) …")
    from facenet_pytorch import InceptionResnetV1
    model = InceptionResnetV1(pretrained="vggface2").eval()

    dummy = torch.randn(1, 3, 160, 160)
    print("[Convert] Exporting to ONNX …")
    torch.onnx.export(
        model,
        dummy,
        ONNX_PATH,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input":  {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    print(f"[Convert] ONNX saved: {ONNX_PATH}")

    # Quick validation
    import onnx
    model_onnx = onnx.load(ONNX_PATH)
    onnx.checker.check_model(model_onnx)
    print("[Convert] ONNX model verified OK.")


# ── Step 2: Build TensorRT FP16 engine ────────────────────────────────────────

def build_engine():
    if os.path.exists(ENGINE_PATH):
        print(f"[Convert] Engine already exists: {ENGINE_PATH}")
        return

    print("[Convert] Building TensorRT FP16 engine (this may take 2–5 min on first run) …")

    try:
        import tensorrt as trt
    except ImportError:
        print("[Convert] ERROR: tensorrt not importable.")
        _print_trt_fix()
        return

    # TensorRT requires an active CUDA context before trt.Builder() is called.
    import pycuda.driver as cuda
    cuda.init()
    cuda_context = cuda.Device(0).make_context()

    try:
        _build_engine_inner(trt, cuda_context)
    except (TypeError, RuntimeError) as e:
        print(f"\n[Convert] TensorRT engine build FAILED: {e}")
        _print_trt_fix()
    finally:
        cuda_context.pop()


def _print_trt_fix():
    print("""
─────────────────────────────────────────────────────────
 TensorRT Python API could not initialise on this Jetson.
 Root cause: pip TRT bindings do not match system TRT libs.

 Fix (requires sudo):
   sudo apt-get install python3-libnvinfer python3-libnvinfer-dev
   pip uninstall tensorrt -y      # remove conflicting pip build
   python3 convert_models.py      # retry

 Without TRT engine the system falls back to PyTorch CUDA,
 which is still GPU-accelerated and functional.
─────────────────────────────────────────────────────────
""")


def _build_engine_inner(trt, cuda_context):
    TRT_LOGGER = trt.Logger(trt.Logger.VERBOSE)

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(ONNX_PATH, "rb") as f:
        onnx_data = f.read()

    if not parser.parse(onnx_data):
        for i in range(parser.num_errors):
            print(f"  Parser error {i}: {parser.get_error(i)}")
        sys.exit(1)
    print("[Convert] ONNX parsed successfully.")

    # Builder config
    config = builder.create_builder_config()

    # FP16
    if not builder.platform_has_fast_fp16:
        print("[Convert] WARNING: Platform may not support fast FP16.")
    config.set_flag(trt.BuilderFlag.FP16)

    # Memory pool: 4 GB
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1 << 30))

    # Optimization profile for dynamic batch (1..8)
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "input",
        min=(1, 3, 160, 160),
        opt=(1, 3, 160, 160),
        max=(8, 3, 160, 160),
    )
    config.add_optimization_profile(profile)

    print("[Convert] Building engine (serializing) …")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        print("[Convert] ERROR: Engine build failed.")
        sys.exit(1)

    with open(ENGINE_PATH, "wb") as f:
        f.write(serialized)

    size_mb = os.path.getsize(ENGINE_PATH) / (1024 ** 2)
    print(f"[Convert] Engine saved: {ENGINE_PATH}  ({size_mb:.1f} MB)")


# ── Step 3: Quick latency benchmark ───────────────────────────────────────────

def benchmark_engine():
    if not os.path.exists(ENGINE_PATH):
        print("[Benchmark] No engine file found — skipping TRT benchmark.")
        _benchmark_pytorch()
        return

    print("\n[Benchmark] Warming up TensorRT engine …")
    import tensorrt as trt
    import pycuda.driver as cuda
    cuda.init()
    cuda_ctx = cuda.Device(0).make_context()

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    with open(ENGINE_PATH, "rb") as f:
        engine = trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(f.read())

    context  = engine.create_execution_context()
    stream   = cuda.Stream()
    h_in     = cuda.pagelocked_empty(1 * 3 * 160 * 160, dtype=np.float32)
    h_out    = cuda.pagelocked_empty(512, dtype=np.float32)
    d_in     = cuda.mem_alloc(h_in.nbytes)
    d_out    = cuda.mem_alloc(h_out.nbytes)

    dummy = np.random.randn(1, 3, 160, 160).astype(np.float32)
    np.copyto(h_in, dummy.ravel())

    # Warmup
    for _ in range(10):
        cuda.memcpy_htod_async(d_in, h_in, stream)
        context.execute_async_v3(stream_handle=stream.handle)
        cuda.memcpy_dtoh_async(h_out, d_out, stream)
        stream.synchronize()

    # Timed run
    import time
    N = 100
    t0 = time.perf_counter()
    for _ in range(N):
        cuda.memcpy_htod_async(d_in, h_in, stream)
        context.execute_async_v3(stream_handle=stream.handle)
        cuda.memcpy_dtoh_async(h_out, d_out, stream)
        stream.synchronize()
    elapsed = (time.perf_counter() - t0) / N * 1000
    cuda_ctx.pop()
    print(f"[Benchmark] FaceNet TRT FP16 inference: {elapsed:.2f} ms/face  "
          f"({1000/elapsed:.0f} faces/sec)")


def _benchmark_pytorch():
    """Fallback benchmark using PyTorch CUDA when TRT engine is unavailable."""
    print("\n[Benchmark] PyTorch CUDA inference benchmark …")
    import time
    import torch
    from facenet_pytorch import InceptionResnetV1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    dummy  = torch.randn(1, 3, 160, 160, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)
    if device == "cuda":
        torch.cuda.synchronize()

    N  = 100
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(N):
            _ = model(dummy)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / N * 1000
    print(f"[Benchmark] FaceNet PyTorch {device.upper()}: {elapsed:.2f} ms/face  "
          f"({1000/elapsed:.0f} faces/sec)")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    export_onnx()
    build_engine()
    benchmark_engine()
    print("\n[Convert] All done. Run main.py to start recognition.")

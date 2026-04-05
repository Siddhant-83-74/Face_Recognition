"""
embedder.py — FaceNet / ArcFace embedding backend.

Priority:
  1. TensorRT FP16 engine  (models/facenet_fp16.engine)   — fastest
  2. PyTorch CUDA           (InceptionResnetV1)            — fallback
  3. PyTorch CPU                                           — last resort

Select backend via BACKEND env var or constructor arg:
    BACKEND="facenet"    — facenet-pytorch InceptionResnetV1 (default)
    BACKEND="arcface"    — insightface ArcFace R100 (alternative)
"""

import os
import warnings
import numpy as np
import torch

ENGINE_PATH = os.path.join(os.path.dirname(__file__), "models", "facenet_fp16.engine")
EMBED_DIM   = 512


# ── TensorRT backend ──────────────────────────────────────────────────────────

class _TRTEmbedder:
    """Runs FaceNet inference via a pre-built TensorRT FP16 engine."""

    def __init__(self, engine_path: str):
        import tensorrt as trt
        import pycuda.driver as cuda

        # Explicitly initialise CUDA and create a context on device 0.
        # This is required before any TensorRT or pycuda allocation.
        cuda.init()
        self._cuda_ctx = cuda.Device(0).make_context()
        self._cuda     = cuda
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

        with open(engine_path, "rb") as f:
            engine_data = f.read()

        runtime = trt.Runtime(TRT_LOGGER)
        self.engine  = runtime.deserialize_cuda_engine(engine_data)
        self.context = self.engine.create_execution_context()

        # Allocate pinned host + device buffers
        # Expect one input (1,3,160,160) and one output (1,512)
        self._input_shape  = (1, 3, 160, 160)
        self._output_shape = (1, EMBED_DIM)

        nbytes_in  = int(np.prod(self._input_shape))  * 4   # fp32 input
        nbytes_out = int(np.prod(self._output_shape)) * 4   # fp32 output

        self._h_in  = cuda.pagelocked_empty(nbytes_in  // 4, dtype=np.float32)
        self._h_out = cuda.pagelocked_empty(nbytes_out // 4, dtype=np.float32)
        self._d_in  = cuda.mem_alloc(nbytes_in)
        self._d_out = cuda.mem_alloc(nbytes_out)
        self._stream = cuda.Stream()

        print(f"[Embedder] TensorRT FP16 engine loaded from {engine_path}")

    def embed(self, face_nchw: np.ndarray) -> np.ndarray:
        """
        face_nchw : (1, 3, 160, 160) float32 in [-1, 1]
        Returns   : (512,) float32 L2-normalised embedding
        """
        np.copyto(self._h_in, face_nchw.ravel())
        self._cuda.memcpy_htod_async(self._d_in,  self._h_in,  self._stream)

        # TensorRT 10.x execute_async_v3
        self.context.execute_async_v3(stream_handle=self._stream.handle)

        self._cuda.memcpy_dtoh_async(self._h_out, self._d_out, self._stream)
        self._stream.synchronize()

        vec = self._h_out.copy().reshape(EMBED_DIM)
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-8)


# ── PyTorch FaceNet backend ────────────────────────────────────────────────────

class _TorchFaceNetEmbedder:
    """FaceNet InceptionResnetV1 via facenet-pytorch (CUDA or CPU)."""

    def __init__(self):
        from facenet_pytorch import InceptionResnetV1
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model  = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        print(f"[Embedder] PyTorch FaceNet on {self.device} (TensorRT engine not found)")

    def embed(self, face_nchw: np.ndarray) -> np.ndarray:
        """
        face_nchw : (1, 3, 160, 160) float32 in [-1, 1]
        Returns   : (512,) float32 L2-normalised embedding
        """
        t = torch.from_numpy(face_nchw).to(self.device)
        with torch.no_grad():
            vec = self.model(t).cpu().numpy()[0]
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-8)


# ── ArcFace backend (insightface) ─────────────────────────────────────────────

class _ArcFaceEmbedder:
    """ArcFace R100 via insightface — alternative to FaceNet."""

    def __init__(self):
        import insightface
        from insightface.app import FaceAnalysis
        self._app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["recognition"],
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=0)
        # insightface returns 512-d embeddings already L2-normalised
        print("[Embedder] ArcFace R100 (insightface buffalo_l) ready")

    def embed(self, face_nchw: np.ndarray) -> np.ndarray:
        """
        face_nchw : (1, 3, 160, 160) float32 in [-1, 1]
        Returns   : (512,) float32 L2-normalised embedding

        Converts back to 112×112 BGR uint8 for insightface's internal pipeline.
        """
        import cv2
        # Denormalise: [-1,1] -> [0,255], RGB CHW -> BGR HWC
        arr = (face_nchw[0].transpose(1, 2, 0) * 0.5 + 0.5) * 255.0
        arr = arr.astype(np.uint8)[:, :, ::-1]                 # RGB→BGR
        arr = cv2.resize(arr, (112, 112))
        faces = self._app.get(arr)
        if not faces:
            return np.zeros(EMBED_DIM, dtype=np.float32)
        vec = faces[0].normed_embedding
        return vec.astype(np.float32)


# ── Public factory ─────────────────────────────────────────────────────────────

class Embedder:
    """
    Unified embedding interface.

    Usage:
        emb = Embedder()                        # auto-select best backend
        emb = Embedder(backend="arcface")       # force ArcFace
        vector = emb.embed(face_nchw)           # -> (512,) float32
    """

    def __init__(self, backend: str | None = None):
        if backend is None:
            backend = os.environ.get("BACKEND", "facenet").lower()

        if backend == "arcface":
            self._backend = _ArcFaceEmbedder()
            return

        # FaceNet path: try TRT engine first
        if os.path.exists(ENGINE_PATH):
            try:
                self._backend = _TRTEmbedder(ENGINE_PATH)
                return
            except Exception as e:
                warnings.warn(f"[Embedder] TensorRT load failed ({e}), falling back to PyTorch.")

        self._backend = _TorchFaceNetEmbedder()

    def embed(self, face_nchw: np.ndarray) -> np.ndarray:
        """
        face_nchw : (1, 3, 160, 160) float32 array, values in [-1, 1]
        Returns   : (512,) float32 L2-normalised embedding vector
        """
        return self._backend.embed(face_nchw)

    def embed_batch(self, faces: list[np.ndarray]) -> np.ndarray:
        """
        Embed a list of face arrays and return (N, 512) float32 matrix.
        """
        return np.stack([self.embed(f) for f in faces], axis=0)

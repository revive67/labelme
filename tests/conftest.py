# Import labelme before any Qt binding so Windows preloads the system VC
# runtime before PyQt5's bundled runtime (required for ONNX Runtime).
import labelme  # noqa: F401

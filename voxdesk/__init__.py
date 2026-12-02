"""VoxDesk: local target-speaker virtual microphone."""
import os
# ONNX Runtime's documented process-lifetime opt-out must be set before
# importing its Python extension or initializing OrtEnv.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
__version__ = "1.2.0-rc.2"

import os as _os

# RENDER_GPU (an nvidia-smi index) is the card the simulator renders on; the runtime reads it under its own names
if _os.environ.get("RENDER_GPU"):
    _os.environ["HEXA_EGL_DEVICE"] = _os.environ["HEXASHELL_EGL_DEVICE"] = _os.environ["RENDER_GPU"]

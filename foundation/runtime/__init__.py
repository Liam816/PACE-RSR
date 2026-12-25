"""Platform helpers. Discovery never imports MuJoCo, a compiler, or a GPU runtime."""
from .native import ffmpeg_dir, native_library

__all__ = ["ffmpeg_dir", "native_library"]

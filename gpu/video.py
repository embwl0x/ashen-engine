"""Stream RGB8 frames to a local software encoder, including on GPUs without NVENC."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


def stream(path, draw, frames, fps, width, height, *, hdr=False):
    if hdr:
        raise ValueError("The Warp backend exports SDR only")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Install FFmpeg with libx264 or prores_ks for movie export")
    codec = (["-c:v", "prores_ks", "-profile:v", "2", "-pix_fmt", "yuv422p10le"]
             if path.suffix == ".mov" else
             ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / path.name
        command = [ffmpeg, "-nostdin", "-loglevel", "error", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
                   "-i", "pipe:0", "-an", *codec, str(staging)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for i in range(frames):
                    pixels = np.ascontiguousarray(draw(i / fps)())
                    if pixels.shape != (height, width, 3) or pixels.dtype != np.uint8:
                        raise ValueError("Expected RGB8 at the requested dimensions")
                    encoder.stdin.write(pixels)
                encoder.stdin.close()
            except BrokenPipeError as exc:
                raise RuntimeError("FFmpeg stopped accepting frames. Check the encoder installation.") from exc
            except BaseException:
                encoder.kill()
                raise
        if encoder.returncode or not staging.stat().st_size:
            raise RuntimeError(f"FFmpeg export failed (status {encoder.returncode})")
        os.link(staging, path)

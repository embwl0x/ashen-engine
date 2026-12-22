"""Optional soundtrack for trusted Python shots. The video stream is copied."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

RATE = 48000


def soundtrack(score, source, dest, duration):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("This shot has a score. Install FFmpeg or omit score(t) for silent export")
    if source.suffix not in (".mp4", ".mov") or not source.is_file():
        raise ValueError("Pass a local .mp4 or .mov with --film")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp)/dest.name
        audio = Path(tmp)/"track.f32"
        total = round(duration * RATE)
        with audio.open("wb") as output:
            for start in range(0, total, RATE):
                time = np.arange(start, min(start + RATE, total)) / RATE
                signal = np.asarray(score(time))
                if signal.shape == time.shape:
                    signal = np.column_stack([signal, signal])
                if signal.shape != (len(time), 2) or not np.isfinite(signal).all():
                    raise ValueError("score(t) should return one mono or stereo sample per time")
                output.write(np.clip(signal, -1, 1).astype("<f4").tobytes())
        subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(source),
                        "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", str(audio),
                        "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart",
                        str(path)], check=True)
        os.link(path, dest)

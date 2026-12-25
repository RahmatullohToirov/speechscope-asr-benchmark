"""Build optional listening copies and waveform peaks from verified source audio."""

import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .corpus import CACHE, ROOT, read, file_hash


def generate(dest: Path, expected):
    (dest / "audio").mkdir(exist_ok=True, parents=True)
    peaks = {}
    for r in read():
        key = f"{r['lang']}-{r['prompt']}"
        path = CACHE / r["lang"] / r["file"]
        if expected.get(r["file"]) != file_hash(path):
            raise ValueError(f"Recording mismatch for {key}")
        wave, rate = sf.read(path, dtype="float32")
        if rate != 16000 or wave.shape != (r["samples"],):
            raise ValueError(f"Unexpected source shape for {key}")
        level = np.array([np.max(abs(block)) for block in np.array_split(wave, 160)])
        peaks[key] = (
            np.rint(100 * np.sqrt(level / max(float(level.max()), 1e-8)))
            .astype(int)
            .tolist()
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(path),
                "-map_metadata",
                "-1",
                "-c:a",
                "libmp3lame",
                "-ar",
                "16000",
                "-b:a",
                "40k",
                str(dest / "audio" / (key + ".mp3")),
            ],
            check=True,
        )
    (dest / "peaks.js").write_bytes(
        ("const peaks = " + json.dumps(peaks, separators=(",", ":")) + ";\n").encode()
    )


if __name__ == "__main__":
    generate(
        ROOT / "docs",
        {r["file"]: r["sha256"] for r in read(ROOT / "results/predictions.jsonl")},
    )

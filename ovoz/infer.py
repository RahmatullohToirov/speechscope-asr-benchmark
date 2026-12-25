"""Run paired language-token interventions on the fixed speech manifest."""

import argparse
from pathlib import Path
import subprocess
import sys

import torch

from .corpus import CACHE, SPLITS, file_hash, read, lines
from .decoder import WhisperSmall, audio, WEIGHTS
from .report import MANIFEST_HASH
from .corpus import MANIFEST

REVISION = "45f3915923c7a79a5a5b5a7d909d39aeb0e5630e"
REPO = "mlx-community/whisper-small-mlx"


def load_model(device, weights=None):
    CACHE.mkdir(exist_ok=True)
    if weights is None:
        weights = CACHE / "weights.npz"
        if not weights.exists():
            subprocess.run(
                [
                    "curl",
                    "-fL",
                    "--retry",
                    "3",
                    "-C",
                    "-",
                    "-o",
                    str(weights) + ".part",
                    f"https://huggingface.co/{REPO}/resolve/{REVISION}/weights.npz",
                ],
                check=True,
            )
            temp = Path(str(weights) + ".part")
            if file_hash(temp) != WEIGHTS:
                raise ValueError("Unexpected weight digest")
            temp.replace(weights)
    wheel = CACHE / "mlx_whisper-0.4.3-py3-none-any.whl"
    if not wheel.exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--no-deps",
                "--only-binary=:all:",
                "-d",
                str(CACHE),
                "mlx-whisper==0.4.3",
            ],
            check=True,
        )
    return WhisperSmall(weights, wheel, device)


def compare(model, encoded, spoken, limit=128):
    detected = model.detect(encoded)
    auto = list(model.decode(encoded, detected, limit))
    supplied = auto.copy()
    changed = [i for i, tag in enumerate(detected) if tag != spoken]
    if changed:
        extra = model.decode(encoded[changed], [spoken] * len(changed), limit)
        for i, out in zip(changed, extra, strict=True):
            supplied[i] = out
    for tag, (a, ac), (b, bc) in zip(detected, auto, supplied, strict=True):
        yield dict(detected=tag, auto=a, supplied=b, auto_capped=ac, supplied_capped=bc)


@torch.inference_mode()
def run(model, rows, batch, limit=128):
    for lang in SPLITS:
        sample = [r for r in rows if r["lang"] == lang]
        for start in range(0, len(sample), batch):
            clips = sample[start : start + batch]
            paths = [CACHE / lang / r["file"] for r in clips]
            waves = torch.zeros(len(clips), 480000)
            for i, (r, path) in enumerate(zip(clips, paths, strict=True)):
                waves[i, : r["samples"]] = audio(path, r["samples"])
            encoded = model.encode(waves)
            for r, path, out in zip(
                clips, paths, compare(model, encoded, lang, limit), strict=True
            ):
                yield dict(
                    prompt=r["prompt"],
                    lang=lang,
                    file=r["file"],
                    sha256=file_hash(path),
                    **out,
                )
            print(lang, start + len(clips), "/", len(sample), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--weights", type=Path)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, choices=(128, 224), default=128)
    args = p.parse_args()
    if not 1 <= args.batch <= 32:
        p.error("Choose a batch size from 1 to 32")
    if args.output.exists():
        p.error("Use a new output file")
    if file_hash(MANIFEST) != MANIFEST_HASH:
        p.error("Unexpected reference manifest")
    rows = read()
    if any(not (CACHE / r["lang"] / r["file"]).is_file() for r in rows):
        p.error("Run python -m ovoz.corpus --audio first")
    torch.set_num_threads(4)
    model = load_model(args.device, args.weights)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as f:
        for prediction in run(model, rows, args.batch, args.limit):
            f.write(lines([prediction]))
            f.flush()


if __name__ == "__main__":
    main()

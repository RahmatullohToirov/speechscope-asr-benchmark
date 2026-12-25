"""Recover a balanced prompt sample from a pinned FLEURS revision."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".work"
MANIFEST = ROOT / "data" / "clips.jsonl"
REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{REV}/data"
SPLITS = {"uz": "uz_uz", "en": "en_us"}
DIGEST = {
    "uz_uz.tsv": "8458cea9dea4f00f297a3e6f07c570e761dd98891deed27149d92f418fdc2118",
    "en_us.tsv": "74c046239374deeb60fa63f258f907388093a32bcaa3140965f70ef05c79f7ca",
    "uz_uz.tar.gz": "1c9e47b37064c4a84bb901e18c79cdc35b6f481673f500bf58ace0145dec057a",
    "en_us.tar.gz": "d9c2e37b41aacd41bc283554a0a82b5476b36887049774ecb2819dcaaa55a356",
}
MANIFEST_HASH = "558e19df42f91adf5e6a0e346431f1517db4e6d8d50881599ecaa16930a2a955"
INDEX = ROOT / "data/audio-sha256.tsv"
INDEX_HASH = "60213ada6ef69cd214263d6042010037665b506694ff7adb9c983670dda2db0d"
PILOT = 128
PAIRS = 345


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def source(lang, audio=False):
    code = SPLITS[lang]
    name = code + (".tar.gz" if audio else ".tsv")
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        src = "audio/test.tar.gz" if audio else "test.tsv"
        part = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--continue-at",
                "-",
                "--output",
                str(part),
                f"{URL}/{code}/{src}",
            ],
            check=True,
        )
        if file_hash(part) != DIGEST[name]:
            raise ValueError(f"Checksum mismatch in {part}")
        part.replace(path)
    elif file_hash(path) != DIGEST[name]:
        raise ValueError(f"Checksum mismatch in {path}")
    return path


def key(text):
    return sha256(text.encode()).digest()


def candidates(lang, rows):
    groups = {}
    seen = set()
    for prompt, filename, raw, _, _, size, _ in rows:
        if not re.fullmatch(r"[0-9]+\.wav", filename) or filename in seen:
            raise ValueError("Unexpected or repeated clip name")
        seen.add(filename)
        if not 0 < int(size) < 480000:
            continue
        ident = int(prompt)
        if ident in groups:
            if raw != groups[ident]["reference"]:
                raise ValueError("Inconsistent references for one prompt")
            if key(filename) >= key(groups[ident]["file"]):
                continue
        groups[ident] = dict(
            prompt=ident, lang=lang, file=filename, samples=int(size), reference=raw
        )
    return groups


def select(groups, count=PAIRS):
    shared = set.intersection(*(set(groups[k]) for k in SPLITS))
    if not 0 < count <= len(shared):
        raise ValueError("Insufficient shared prompts")
    # This frozen sampling key preserves the original 128 pairs across releases.
    order = sorted(shared, key=lambda i: key(f"ovoz-v1/{i}"))
    return [groups[lang][i] for i in order[:count] for lang in SPLITS]


def sample():
    groups = {}
    for lang in SPLITS:
        with source(lang).open(encoding="utf-8", newline="") as f:
            groups[lang] = candidates(
                lang, csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            )
    if len(groups["uz"].keys() & groups["en"].keys()) != PAIRS:
        raise ValueError("Expected the complete set of shared prompt IDs")
    return select(groups)


def unpack(lang, rows):
    wanted = {r["file"] for r in rows if r["lang"] == lang}
    folder = CACHE / lang
    folder.mkdir(exist_ok=True, parents=True)
    with tarfile.open(source(lang, True), "r|gz") as archive:
        for m in archive:
            if not m.isfile() or m.name not in (
                "test/" + Path(m.name).name,
                "./test/" + Path(m.name).name,
            ):
                continue
            name = Path(m.name).name
            if name in wanted:
                with archive.extractfile(m) as stream:
                    (folder / name).write_bytes(stream.read())
                wanted.remove(name)
    if wanted:
        raise ValueError(f"{len(wanted)} recordings missing")


def lines(rows):
    return "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows
    ).encode()


def read(path=MANIFEST):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def audio_index():
    if file_hash(INDEX) != INDEX_HASH:
        raise ValueError("Unexpected recording index")
    with INDEX.open(encoding="utf-8", newline="") as f:
        return {r["file"]: r["sha256"] for r in csv.DictReader(f, delimiter="\t")}


def manifest():
    if file_hash(MANIFEST) != MANIFEST_HASH:
        raise ValueError("Unexpected reference manifest")
    rows = read()
    if {r["file"] for r in rows} != audio_index().keys():
        raise ValueError("Manifest and recording index disagree")
    return rows


def verify_recordings(rows):
    index = audio_index()
    for row in rows:
        if file_hash(CACHE / row["lang"] / row["file"]) != index[row["file"]]:
            raise ValueError(f"Audio mismatch for {row['file']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio", action="store_true", help="Download and unpack the two test archives"
    )
    args = parser.parse_args()
    rows = sample()
    if MANIFEST.exists() and MANIFEST.read_bytes() != lines(rows):
        raise SystemExit("Sample differs from checked-in manifest")
    if not MANIFEST.exists():
        MANIFEST.write_bytes(lines(rows))
    for lang in SPLITS:
        minutes = sum(r["samples"] for r in rows if r["lang"] == lang) / 960000
        print(f"{lang}  {PAIRS} recordings  {minutes:.2f} min")
        if args.audio:
            unpack(lang, rows)
    if args.audio:
        verify_recordings(rows)


if __name__ == "__main__":
    main()

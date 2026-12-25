"""Score one other recognizer against a recorded SpeechScope baseline on the same WAVs."""

import argparse
import json
from pathlib import Path

from .corpus import file_hash, lines, manifest, read
from .metrics import measure, interval
from .report import PREDICTIONS, EXTENDED, STREAM_HASHES, MODES, effect, join, totals


def subset(language, stage, limit):
    path = EXTENDED if limit == 224 else PREDICTIONS
    if file_hash(path) != STREAM_HASHES[path]:
        raise ValueError("Unexpected baseline stream")
    rows = join(manifest(), read(path))
    return [r for r in rows if r["lang"] == language and stage in ("all", r["stage"])]


def hypotheses(records, expected):
    """Require an exact one-to-one file join. A deliberate empty string is valid."""
    by_name = {}
    for n, r in enumerate(records, 1):
        if (
            not isinstance(r, dict)
            or not isinstance(r.get("file"), str)
            or not isinstance(r.get("text"), str)
        ):
            raise ValueError(f"Expected string file and text on line {n}")
        key = r["file"]
        if key not in expected:
            raise ValueError(f"Unexpected file on line {n}: {key}")
        if key in by_name:
            raise ValueError(f"Duplicate recording on line {n}: {key}")
        by_name[key] = r["text"]
    missing = expected - by_name.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} recordings, including {min(missing)}")
    return by_name


def compare(rows, candidate, mode):
    references = {r["file"] for r in rows}
    if not rows or len(references) != len(rows) or len({r["lang"] for r in rows}) != 1:
        raise ValueError("Use one language with unique recordings")
    text = hypotheses(candidate, references)
    scores = {"baseline": [], "candidate": []}
    word = []
    char = []
    for r in rows:
        a, b = [
            measure(r["reference"], s, r["lang"])[0] for s in (r[mode], text[r["file"]])
        ]
        scores["baseline"].append(a)
        scores["candidate"].append(b)
        word.append((a.errors - b.errors, a.n))
        char.append((a.char_errors - b.char_errors, a.chars))
    return dict(
        clips=len(rows),
        **{k: totals(v) for k, v in scores.items()},
        wer_reduction_pp=effect(word),
        wer_interval_pp=interval(word),
        cer_reduction_pp=effect(char),
        cer_interval_pp=interval(char),
        fewer_word_errors=sum(d > 0 for d, _ in word),
        tied_word_errors=sum(d == 0 for d, _ in word),
        more_word_errors=sum(d < 0 for d, _ in word),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--input", type=Path, help="JSONL predictions, one file and text per row"
    )
    inputs.add_argument(
        "--export", type=Path, help="Save actual baseline predictions as an example"
    )
    p.add_argument("--language", choices=("uz", "en"), default="uz")
    p.add_argument("--stage", choices=("all", "pilot", "additional"), default="all")
    p.add_argument("--baseline", choices=MODES, default="supplied")
    p.add_argument("--limit", type=int, choices=(128, 224), default=128)
    args = p.parse_args()
    rows = subset(args.language, args.stage, args.limit)
    if args.export:
        args.export.parent.mkdir(exist_ok=True, parents=True)
        with args.export.open("xb") as f:
            f.write(lines(dict(file=r["file"], text=r[args.baseline]) for r in rows))
        return
    report = compare(rows, read(args.input), args.baseline)
    print(
        json.dumps(
            dict(
                language=args.language,
                stage=args.stage,
                baseline_mode=args.baseline,
                baseline_limit=args.limit,
                **report,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Comparison failed. {exc}") from None

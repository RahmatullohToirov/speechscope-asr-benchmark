"""Score two complete transcript streams. Requires only Python's standard library."""

import argparse
from collections import Counter
import csv
from io import StringIO
import json
from pathlib import Path
import re

from .corpus import (
    PAIRS,
    PILOT,
    ROOT,
    SPLITS,
    file_hash,
    manifest,
    audio_index,
    verify_recordings,
    read,
)
from .figure import intervals
from .metrics import interval, measure

PREDICTIONS = ROOT / "results/predictions.jsonl"
EXTENDED = ROOT / "results/extended/predictions.jsonl"

STREAM_HASHES = {
    PREDICTIONS: "274c497bb81b73a04f3ab5072e5d74b138157495fe99d99f79216bbb3fdd0961",
    EXTENDED: "42c20659a8f6d1ffded0e9f1907bd3af5a7eb7134d640560cb2575519cc2f8e9",
}
MODES = ("auto", "supplied")


def join(clips, records):
    """Reject missing, unpaired, duplicated or misidentified recordings."""
    expected = {(c["prompt"], c["lang"]): c for c in clips}
    if len(expected) != len(clips) or not expected:
        raise ValueError("Expected unique reference keys")
    seen = {}
    audio_hashes = audio_index()
    original = {r["prompt"] for r in clips[: 2 * PILOT]}
    for r in records:
        if (
            not isinstance(r, dict)
            or type(r.get("prompt")) is not int
            or r.get("lang") not in tuple(SPLITS)
        ):
            raise ValueError("Invalid prediction key")
        k = (r["prompt"], r["lang"])
        if k not in expected or k in seen or expected[k]["file"] != r.get("file"):
            raise ValueError(f"Unknown or repeated recording {k}")
        if not isinstance(r.get("sha256"), str) or not re.fullmatch(
            "[0-9a-f]{64}", r["sha256"]
        ):
            raise ValueError("Missing audio checksum")
        if audio_hashes.get(r["file"]) != r["sha256"]:
            raise ValueError(f"Unexpected WAV digest for {r['file']}")
        if not isinstance(r.get("detected"), str) or not re.fullmatch(
            "[a-z]{2,3}", r["detected"]
        ):
            raise ValueError("Expected a language code")
        for mode in MODES:
            if (
                not isinstance(r.get(mode), str)
                or type(r.get(mode + "_capped")) is not bool
            ):
                raise ValueError("Expected a transcript and a boolean length flag")
        if r["detected"] == r["lang"] and (
            r["auto"] != r["supplied"] or r["auto_capped"] != r["supplied_capped"]
        ):
            raise ValueError("Identical language tokens require one shared transcript")
        seen[k] = r
    if expected.keys() != seen.keys():
        raise ValueError("Incomplete predictions")
    return [
        dict(
            c,
            stage="pilot" if c["prompt"] in original else "additional",
            **{
                k2: seen[k][k2]
                for k2 in (
                    "detected",
                    "auto",
                    "supplied",
                    "auto_capped",
                    "supplied_capped",
                    "sha256",
                )
            },
        )
        for k, c in expected.items()
    ]


def totals(values):
    n = sum(c.n for c in values)
    chars = sum(c.chars for c in values)
    errors = sum(c.errors for c in values)
    char_errors = sum(c.char_errors for c in values)
    return dict(
        words=n,
        substitutions=sum(c.sub for c in values),
        deletions=sum(c.delete for c in values),
        insertions=sum(c.insert for c in values),
        errors=errors,
        wer=round(100 * errors / n, 3),
        chars=chars,
        char_errors=char_errors,
        cer=round(100 * char_errors / chars, 3),
    )


def effect(observations):
    total = sum(d for d, _ in observations)
    return round(100 * total / sum(n for _, n in observations), 3)


def direction(delta):
    return "fewer" if delta > 0 else "more" if delta < 0 else "same"


def summarize(records):
    """Aggregate the same resampled prompt indices for both error measures."""
    summary = {}
    for lang in SPLITS:
        cases = [s for s in records if s["row"]["lang"] == lang]
        if not cases:
            raise ValueError(f"Missing language {lang}")
        word = []
        char = []
        cross = {
            w: {"fewer": 0, "same": 0, "more": 0} for w in ("fewer", "same", "more")
        }
        for entry in cases:
            a, b = entry["strict"]["auto"], entry["strict"]["supplied"]
            dw = a.errors - b.errors
            dc = a.char_errors - b.char_errors
            word.append((dw, a.n))
            char.append((dc, a.chars))
            cross[direction(dw)][direction(dc)] += 1
        rows = [c["row"] for c in cases]
        summary[lang] = dict(
            clips=len(rows),
            seconds=round(sum(r["samples"] for r in rows) / 16000, 3),
            detected=dict(sorted(Counter(r["detected"] for r in rows).items())),
            correct_language=sum(r["detected"] == lang for r in rows),
            capped={m: sum(r[m + "_capped"] for r in rows) for m in MODES},
            capped_any=sum(r["auto_capped"] or r["supplied_capped"] for r in rows),
            strict={m: totals([c["strict"][m] for c in cases]) for m in MODES},
            relaxed={m: totals([c["relaxed"][m] for c in cases]) for m in MODES},
            fewer=sum(cross["fewer"].values()),
            same=sum(cross["same"].values()),
            more=sum(cross["more"].values()),
            reduction_pp=effect(word),
            interval_pp=interval(word),
            char_reduction_pp=effect(char),
            char_interval_pp=interval(char),
            word_by_character=cross,
        )
    return summary


def analyze(rows):
    """Score each recording once and retain the original prompt order."""
    records = []
    detail = []
    for r in rows:
        strict = {}
        relaxed = {}
        for mode in MODES:
            c, path = measure(r["reference"], r[mode], r["lang"])
            strict[mode] = c
            relaxed[mode], _ = measure(r["reference"], r[mode], r["lang"], loose=True)
            r[mode + "_path"] = path
            r[mode + "_char_errors"] = c.char_errors
            r["chars"] = c.chars
            detail.append(
                dict(
                    prompt=r["prompt"],
                    lang=r["lang"],
                    stage=r["stage"],
                    mode=mode,
                    detected=r["detected"],
                    samples=r["samples"],
                    capped=int(r[mode + "_capped"]),
                    **totals([c]),
                )
            )
        records.append(dict(row=r, strict=strict, relaxed=relaxed))
    groups = {"all": summarize(records)}
    for name in ("pilot", "additional"):
        groups[name] = summarize([r for r in records if r["row"]["stage"] == name])
    return groups, detail


def comparisons(groups):
    for stage, languages in groups.items():
        for lang, s in languages.items():
            for metric in ("wer", "cer"):
                p = "" if metric == "wer" else "char_"
                low, high = s[p + "interval_pp"]
                yield dict(
                    stage=stage,
                    lang=lang,
                    clips=s["clips"],
                    metric=metric,
                    auto=s["strict"]["auto"][metric],
                    supplied=s["strict"]["supplied"][metric],
                    reduction_pp=s[p + "reduction_pp"],
                    low_pp=low,
                    high_pp=high,
                    matched_tags=s["correct_language"],
                    capped_any=s["capped_any"],
                )


def tsv(rows):
    table = StringIO()
    writer = csv.DictWriter(
        table, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return table.getvalue()


def outputs(rows, *, extended=False):
    folder = "results/extended" if extended else "results"
    groups, detail = analyze(rows)
    limit = 224 if extended else 128
    yield f"docs/intervals-{limit}.svg", intervals(groups, limit)
    yield folder + "/clips.tsv", tsv(detail)
    yield folder + "/comparisons.tsv", tsv(list(comparisons(groups)))
    yield (
        folder + "/summary.json",
        json.dumps(groups["all"], indent=2, ensure_ascii=False) + "\n",
    )
    yield (
        folder + "/stages.json",
        json.dumps(
            {k: groups[k] for k in ("pilot", "additional")},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )
    if extended:
        # Only the shorter run needs to ship the shared audio metadata and reference.
        payload = dict(
            groups=groups,
            rows=[
                {
                    k: v
                    for k, v in r.items()
                    if k not in ("reference", "samples", "file", "sha256")
                }
                for r in rows
            ],
        )
    else:
        payload = dict(groups=groups, rows=rows)
    name, variable = ("extended", "longer") if extended else ("records", "corpus")
    yield (
        "docs/" + name + ".js",
        "const "
        + variable
        + " = "
        + json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        + ";\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument(
        "--extended", action="store_true", help="Check the 224-token run"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write to a new directory instead of checking committed output",
    )
    parser.add_argument("--verify-audio", action="store_true")
    args = parser.parse_args()
    path = args.predictions or (EXTENDED if args.extended else PREDICTIONS)
    if (
        path.resolve() in STREAM_HASHES
        and file_hash(path) != STREAM_HASHES[path.resolve()]
    ):
        raise ValueError("Unexpected recorded predictions")
    rows = join(manifest(), read(path))
    if len(rows) != 2 * PAIRS:
        raise ValueError("Unexpected number of recordings")
    if args.verify_audio:
        verify_recordings(rows)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    for name, text in outputs(rows, extended=args.extended):
        dest = (args.output or ROOT) / name
        if args.output:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(text.encode())
            print("Wrote", name)
        elif dest.read_bytes() != text.encode():
            raise ValueError(f"Mismatch in {name}")
        else:
            print("Matched", name)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Scoring failed. {exc}") from None

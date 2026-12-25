"""Score two complete transcript streams. Requires only Python's standard library."""

import argparse
from collections import Counter
import csv
from io import StringIO
import json
from pathlib import Path
import re

from .corpus import CACHE, MANIFEST, PAIRS, ROOT, SPLITS, file_hash, read
from .metrics import interval, measure

PREDICTIONS = ROOT / "results/predictions.jsonl"
EXTENDED = ROOT / "results/extended/predictions.jsonl"

STREAM_HASHES = {
    PREDICTIONS: "8162ebcff260bdc8db694549635b5b13735684347bf32520f23fffd774e8770a",
    EXTENDED: "29b43f4912533ca7c9723345975d000e662f8020156f7d799e61e1006716fec3",
}
MANIFEST_HASH = "bb178a04c712b157bb2247a57b45cd313d992c3ee13840fb84db83604d0dcbb9"
MODES = ("auto", "supplied")


def join(clips, records):
    """Reject missing, unpaired, duplicated or misidentified recordings."""
    expected = {(c["prompt"], c["lang"]): c for c in clips}
    if len(expected) != len(clips) or not expected:
        raise ValueError("Expected unique reference keys")
    seen = {}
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


def analyze(rows):
    detail = []
    summary = {}
    for lang in SPLITS:
        cases = [r for r in rows if r["lang"] == lang]
        strict = {m: [] for m in MODES}
        relaxed = {m: [] for m in MODES}
        for r in cases:
            for m in MODES:
                c, path = measure(r["reference"], r[m], lang)
                loose, _ = measure(r["reference"], r[m], lang, loose=True)
                strict[m].append(c)
                relaxed[m].append(loose)
                r[m + "_path"] = path
                detail.append(
                    dict(
                        prompt=r["prompt"],
                        lang=lang,
                        mode=m,
                        detected=r["detected"],
                        samples=r["samples"],
                        capped=int(r[m + "_capped"]),
                        **totals([c]),
                    )
                )
        pairs = [
            (a.errors - b.errors, a.n)
            for a, b in zip(strict["auto"], strict["supplied"], strict=True)
        ]
        supplied = sum(d for d, _ in pairs)
        summary[lang] = dict(
            clips=len(cases),
            seconds=round(sum(r["samples"] for r in cases) / 16000, 3),
            detected=dict(sorted(Counter(r["detected"] for r in cases).items())),
            correct_language=sum(r["detected"] == lang for r in cases),
            capped={m: sum(r[m + "_capped"] for r in cases) for m in MODES},
            strict={m: totals(strict[m]) for m in MODES},
            relaxed={m: totals(relaxed[m]) for m in MODES},
            fewer=sum(d > 0 for d, _ in pairs),
            same=sum(d == 0 for d, _ in pairs),
            more=sum(d < 0 for d, _ in pairs),
            reduction_pp=round(100 * supplied / sum(n for _, n in pairs), 3),
            interval_pp=interval(pairs),
        )
    return summary, detail


def outputs(rows, *, extended=False):
    folder = "results/extended" if extended else "results"
    summary, detail = analyze(rows)
    table = StringIO()
    writer = csv.DictWriter(
        table, fieldnames=list(detail[0]), delimiter="\t", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(detail)
    yield folder + "/clips.tsv", table.getvalue()
    yield (
        folder + "/summary.json",
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
    )
    if extended:
        yield (
            "docs/extended.js",
            "const longer = " + json.dumps(summary, separators=(",", ":")) + ";\n",
        )
        return
    payload = dict(summary=summary, rows=rows)
    yield (
        "docs/records.js",
        "const corpus = "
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
    if file_hash(MANIFEST) != MANIFEST_HASH:
        raise ValueError("Unexpected reference manifest")
    path = args.predictions or (EXTENDED if args.extended else PREDICTIONS)
    if (
        path.resolve() in STREAM_HASHES
        and file_hash(path) != STREAM_HASHES[path.resolve()]
    ):
        raise ValueError("Unexpected recorded predictions")
    rows = join(read(), read(path))
    if len(rows) != 2 * PAIRS:
        raise ValueError("Unexpected number of recordings")
    if args.verify_audio:
        for r in rows:
            if file_hash(CACHE / r["lang"] / r["file"]) != r["sha256"]:
                raise ValueError(f"Audio mismatch for {r['file']}")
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

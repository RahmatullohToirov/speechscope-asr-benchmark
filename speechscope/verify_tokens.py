"""Compare token-level word error rates with a pinned TorchEval proposal."""

from itertools import product
from math import isclose
from pathlib import Path

from rapidfuzz.distance import Levenshtein
from torcheval.metrics import WordErrorRate, text
from torcheval.metrics.functional import word_error_rate

from .corpus import file_hash, manifest, read
from .metrics import distance, words
from .report import EXTENDED, MODES, PREDICTIONS, STREAM_HASHES, join


def check_revision():
    root = Path(text.__file__).resolve().parents[1]
    expected = {
        "functional/text/word_error_rate.py": "be6d5c99d9f7bc795320f67cb89713cb4d1f2295c61d8c7640637281ee631229",
        "text/word_error_rate.py": "4b053b86c754924c2d07d06c8b9cfa7e2e1103f0d0b44bfcdaed28369bf66b66",
    }
    for name, digest in expected.items():
        if file_hash(root / name) != digest:
            raise ValueError(f"Expected TorchEval bcc825b at {root / name}")


def check_pair(hyp, ref):
    errors = distance(ref, hyp)
    if errors != Levenshtein.distance(ref, hyp):
        raise ValueError("RapidFuzz and SpeechScope edit counts differ")
    if word_error_rate([hyp], [ref]).item() != errors / len(ref):
        raise ValueError("TorchEval and SpeechScope word error rates differ")
    return errors


def check_stream(rows, mode, loose):
    predictions, references = [], []
    errors = total = 0
    for row in rows:
        hyp, ref = [
            words(row[k], row["lang"], loose=loose) for k in (mode, "reference")
        ]
        try:
            errors += check_pair(hyp, ref)
        except ValueError as exc:
            raise ValueError((row["file"], mode, loose)) from exc
        total += len(ref)
        predictions.append(hyp)
        references.append(ref)

    if word_error_rate(predictions, references).item() != errors / total:
        raise ValueError("Incorrect batch score")
    # A partial final batch distinguishes merging counts from averaging rates.
    stream, shards = WordErrorRate(), []
    for offset in range(0, len(rows), 37):
        batch = slice(offset, offset + 37)
        args = predictions[batch], references[batch]
        stream.update(*args)
        shards.append(WordErrorRate().update(*args))
    merged = WordErrorRate().merge_state(shards)
    for metric in (stream, merged):
        if (metric.errors.item(), metric.total.item()) != (errors, total):
            raise ValueError("Incorrect edit count or reference length")
        if not isclose(metric.compute().item(), errors / total, rel_tol=1e-7):
            raise ValueError("Incorrect accumulated score")
    return errors, total


def check_boundaries():
    # Deliberately include a token that contains a space.
    vocab = ["a", "b", "a b", "oʻ"]
    seqs = [list(s) for n in range(4) for s in product(vocab, repeat=n)]
    changed = checked = 0
    for hyp, ref in product(seqs, seqs[1:]):
        score = check_pair(hyp, ref) / len(ref)
        flattened = word_error_rate(" ".join(hyp), " ".join(ref)).item()
        changed += flattened != score
        checked += 1
    if (checked, changed) != (7140, 4405):
        raise ValueError(f"Unexpected synthetic counts: {checked}, {changed}")
    print(f"{checked} synthetic pairs matched, {changed} scores changed after joining")


if __name__ == "__main__":
    check_revision()
    clips = manifest()
    count = 0
    for path in (PREDICTIONS, EXTENDED):
        if file_hash(path) != STREAM_HASHES[path]:
            raise ValueError(f"Unexpected predictions in {path}")
        rows = join(clips, read(path))
        for mode, loose in product(MODES, (False, True)):
            errors, total = check_stream(rows, mode, loose)
            print(path.parent.name, mode, f"loose={loose}", f"{errors}/{total}")
            count += len(rows)
    if (count, len(clips)) != (5520, 690):
        raise ValueError("Incomplete speech comparison")
    print(f"{count} scores matched across {len(clips)} recordings")
    check_boundaries()

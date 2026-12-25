import csv
from collections import Counter
import json
import unittest

from ovoz.corpus import (
    ROOT,
    PAIRS,
    SPLITS,
    MANIFEST,
    read,
    file_hash,
    candidates,
    select,
)
from ovoz.report import PREDICTIONS, EXTENDED, MODES, STREAM_HASHES, MANIFEST_HASH, join


def raw(i, name, duration=16000, ref="hello"):
    return [str(i), str(name) + ".wav", ref, "", "", str(duration), ""]


class Corpus(unittest.TestCase):
    def test_exclude_long_not_whole_prompt(self):
        groups = candidates(
            "uz", [raw(1, 2, 480000), raw(1, 90, 479999), raw(5, 3, 500000)]
        )
        self.assertEqual(list(groups), [1])
        self.assertEqual(groups[1]["file"], "90.wav")

    def test_sample_invariant_to_order(self):
        rows = [raw(i, j + 3 * i) for i in range(8) for j in range(3)]

        def draw(rows):
            return select({k: candidates(k, rows) for k in SPLITS}, count=4)

        self.assertEqual(draw(rows), draw(rows[::-1]))

    def test_reject_bad_rows(self):
        for bad in (
            [raw(1, 2), raw(1, 2)],
            [raw(1, 2), raw(1, 3, ref="different")],
            [raw(3, "../x")],
        ):
            with self.assertRaises(ValueError):
                candidates("en", bad)

    def test_intersection(self):
        with self.assertRaises(ValueError):
            select({"uz": {3: "A"}, "en": {4: "B"}}, 1)

    def test_pairs(self):
        clips = read()
        self.assertEqual(file_hash(MANIFEST), MANIFEST_HASH)
        self.assertEqual(len(clips), PAIRS * 2)
        self.assertEqual(len({r["file"] for r in clips}), 256)
        for a, b in zip(clips[::2], clips[1::2], strict=True):
            self.assertEqual(a["prompt"], b["prompt"])
            self.assertEqual((a["lang"], b["lang"]), ("uz", "en"))
        self.assertTrue(all(0 < r["samples"] < 480000 for r in clips))
        self.assertEqual(sum(r["samples"] for r in clips), 46021120)

    def test_previews(self):
        expected = {f"{r['lang']}-{r['prompt']}" for r in read()}
        self.assertEqual(
            {f.stem for f in (ROOT / "docs/audio").glob("*.mp3")}, expected
        )
        peaks = json.loads(
            (ROOT / "docs/peaks.js").read_text().split(" = ")[1].strip()[:-1]
        )
        self.assertEqual(set(peaks), expected)
        self.assertTrue(
            all(len(v) == 160 and max(v) == 100 and min(v) >= 0 for v in peaks.values())
        )


class Replay(unittest.TestCase):
    def test_committed_predictions(self):
        for path, digest in STREAM_HASHES.items():
            self.assertEqual(file_hash(path), digest)
            rows = join(read(), read(path))
            self.assertEqual(len({r["sha256"] for r in rows}), 256)
            self.assertEqual(
                Counter(r["lang"] for r in rows if r["detected"] == r["lang"]),
                {"uz": 9, "en": 128},
            )

    def test_reject_incomplete_or_duplicate(self):
        preds = read(PREDICTIONS)
        for batch in [preds[:-1], preds + preds[:1]]:
            with self.assertRaises(ValueError):
                join(read(), batch)

    def test_alignment_uses_ids(self):
        clips, items = read(), read(PREDICTIONS)
        self.assertEqual(join(clips, items), join(clips, reversed(items)))

    def test_references_cannot_be_overwritten(self):
        rows = read(PREDICTIONS)
        rows[0]["reference"] = "wrong"
        self.assertEqual(join(read(), rows)[0]["reference"], read()[0]["reference"])

    def test_refuse_mismatched_rows(self):
        for field, value in [
            ("lang", "zz"),
            ("prompt", True),
            ("file", "bad.wav"),
            ("auto", 3),
            ("auto_capped", 1),
            ("supplied", "definitely wrong"),
            ("sha256", "missing"),
        ]:
            rows = read(PREDICTIONS)
            rows[-1][field] = value
            with self.assertRaises(ValueError):
                join(read(), rows)

    def test_same_content_across_limits(self):
        for first, extra in zip(read(PREDICTIONS), read(EXTENDED), strict=True):
            for k in ("prompt", "file", "sha256", "lang", "detected"):
                self.assertEqual(first[k], extra[k])
            for mode in MODES:
                if not first[mode + "_capped"]:
                    self.assertEqual(first[mode], extra[mode])
                    self.assertFalse(extra[mode + "_capped"])

    def test_raw_edits_and_totals(self):
        for path in STREAM_HASHES:
            with (path.parent / "clips.tsv").open(encoding="utf-8") as f:
                table = list(csv.DictReader(f, delimiter="\t"))
            summary = json.loads((path.parent / "summary.json").read_bytes())
            self.assertEqual(len(table), 512)
            for lang in SPLITS:
                for mode in MODES:
                    cases = [
                        r for r in table if r["lang"] == lang and r["mode"] == mode
                    ]
                    self.assertEqual(len(cases), 128)
                    counts = summary[lang]["strict"][mode]
                    for field in (
                        "errors",
                        "words",
                        "chars",
                        "char_errors",
                        "substitutions",
                        "deletions",
                        "insertions",
                    ):
                        self.assertEqual(
                            sum(int(r[field]) for r in cases), counts[field]
                        )
                    self.assertEqual(
                        counts["errors"],
                        sum(
                            counts[k]
                            for k in ("substitutions", "deletions", "insertions")
                        ),
                    )
                    self.assertEqual(
                        counts["wer"],
                        round(100 * counts["errors"] / counts["words"], 3),
                    )
                    self.assertEqual(
                        counts["cer"],
                        round(100 * counts["char_errors"] / counts["chars"], 3),
                    )

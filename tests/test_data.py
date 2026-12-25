import csv
from collections import Counter
import json
import unittest

from speechscope.corpus import (
    ROOT,
    PAIRS,
    PILOT,
    MANIFEST_HASH,
    audio_index,
    SPLITS,
    MANIFEST,
    read,
    file_hash,
    candidates,
    select,
)
from speechscope.report import PREDICTIONS, EXTENDED, MODES, STREAM_HASHES, join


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
        self.assertEqual(len({r["file"] for r in clips}), 2 * PAIRS)
        for a, b in zip(clips[::2], clips[1::2], strict=True):
            self.assertEqual(a["prompt"], b["prompt"])
            self.assertEqual((a["lang"], b["lang"]), ("uz", "en"))
        self.assertTrue(all(0 < r["samples"] < 480000 for r in clips))
        self.assertEqual(sum(r["samples"] for r in clips), 120823040)

    def test_recording_index(self):
        index = audio_index()
        self.assertEqual(len(set(index.values())), 2 * PAIRS)
        self.assertEqual(set(index), {r["file"] for r in read()})

    def test_exact_pilot_prefix(self):
        from hashlib import sha256

        pins = {
            MANIFEST: "bb178a04c712b157bb2247a57b45cd313d992c3ee13840fb84db83604d0dcbb9",
            PREDICTIONS: "8162ebcff260bdc8db694549635b5b13735684347bf32520f23fffd774e8770a",
            EXTENDED: "29b43f4912533ca7c9723345975d000e662f8020156f7d799e61e1006716fec3",
        }
        for path, digest in pins.items():
            data = b"".join(path.read_bytes().splitlines(keepends=True)[: 2 * PILOT])
            self.assertEqual(sha256(data).hexdigest(), digest)
        original, extra = read()[: 2 * PILOT], read()[2 * PILOT :]
        self.assertTrue(
            {r["prompt"] for r in original}.isdisjoint(r["prompt"] for r in extra)
        )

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
            self.assertEqual(len({r["sha256"] for r in rows}), 2 * PAIRS)
            self.assertEqual(
                Counter(
                    r["lang"]
                    for r in rows
                    if r["stage"] == "pilot" and r["detected"] == r["lang"]
                ),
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
            ("sha256", "0" * 64),
        ]:
            rows = read(PREDICTIONS)
            rows[PILOT][field] = value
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

    def test_group_totals_and_metric_directions(self):
        for path in STREAM_HASHES:
            s = json.loads((path.parent / "stages.json").read_bytes())
            s["all"] = json.loads((path.parent / "summary.json").read_bytes())
            with (path.parent / "clips.tsv").open(encoding="utf-8") as f:
                table = list(csv.DictReader(f, delimiter="\t"))
            for lang in SPLITS:
                for stage, size in (
                    ("all", PAIRS),
                    ("pilot", PILOT),
                    ("additional", PAIRS - PILOT),
                ):
                    summary = s[stage][lang]
                    lookup = {
                        (r["prompt"], r["mode"]): r
                        for r in table
                        if r["lang"] == lang and stage in ("all", r["stage"])
                    }
                    ids = {k[0] for k in lookup}
                    self.assertEqual(len(ids), size)
                    cells = Counter()
                    for ident in ids:
                        a, b = [lookup[ident, m] for m in MODES]

                        def difference(field):
                            left, right = int(a[field]), int(b[field])
                            return (
                                "fewer"
                                if right < left
                                else "same"
                                if right == left
                                else "more"
                            )

                        cells[difference("errors"), difference("char_errors")] += 1
                    for w, cols in summary["word_by_character"].items():
                        self.assertEqual(sum(cols.values()), summary[w])
                        for c, v in cols.items():
                            self.assertEqual(cells[w, c], v)
                    for m in MODES:
                        cases = [lookup[i, m] for i in ids]
                        for field in ("words", "chars", "errors", "char_errors"):
                            self.assertEqual(
                                sum(int(x[field]) for x in cases),
                                summary["strict"][m][field],
                            )
                self.assertEqual(
                    s["pilot"][lang]["correct_language"], 9 if lang == "uz" else 128
                )
            self.assertEqual(
                s["pilot"]["uz"]["interval_pp"],
                [-7.021, 3.837] if path == PREDICTIONS else [-19.595, 4.402],
            )

    def test_interval_charts_match_published_effects(self):
        from xml.etree import ElementTree

        for limit, path in [(128, PREDICTIONS), (224, EXTENDED)]:
            root = ElementTree.parse(ROOT / f"docs/intervals-{limit}.svg")
            with (path.parent / "comparisons.tsv").open(encoding="utf-8") as f:
                effects = {
                    (r["stage"], r["metric"]): float(r["reduction_pp"])
                    for r in csv.DictReader(f, delimiter="\t")
                    if r["lang"] == "uz"
                }
            points = [
                float(t.text.replace("−", "-"))
                for t in root.findall(".//{*}text[@font-family='monospace']")
            ]
            self.assertEqual(
                points,
                [
                    effects[stage, metric]
                    for stage in ("pilot", "additional", "all")
                    for metric in ("wer", "cer")
                ],
            )
            self.assertEqual(len(root.findall(".//{*}circle")), 6)

    def test_readme_example_word_and_character_edits(self):
        from speechscope.metrics import measure

        row = next(
            r
            for r in join(read(), read(PREDICTIONS))
            if r["prompt"] == 1870 and r["lang"] == "uz"
        )
        self.assertEqual(row["stage"], "additional")
        self.assertEqual(row["detected"], "ar")
        for mode, expected in (("auto", (10, 69)), ("supplied", (11, 21))):
            counts, _ = measure(row["reference"], row[mode], "uz")
            self.assertEqual((counts.errors, counts.char_errors), expected)

    def test_raw_edits_and_totals(self):
        for path in STREAM_HASHES:
            with (path.parent / "clips.tsv").open(encoding="utf-8") as f:
                table = list(csv.DictReader(f, delimiter="\t"))
            summary = json.loads((path.parent / "summary.json").read_bytes())
            self.assertEqual(len(table), 4 * PAIRS)
            for lang in SPLITS:
                for mode in MODES:
                    cases = [
                        r for r in table if r["lang"] == lang and r["mode"] == mode
                    ]
                    self.assertEqual(len(cases), PAIRS)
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

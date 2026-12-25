"""Evaluate a user-supplied stream without requiring a decoder backend."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from speechscope.compare import compare, hypotheses, main, subset
from speechscope.corpus import read


class ComparisonTests(TestCase):
    def setUp(self):
        self.rows = [
            dict(file="1.wav", lang="uz", reference="Bitta", supplied="bitta"),
            dict(
                file="2.wav",
                lang="uz",
                reference="bu bir so‘z",
                supplied="bu ikki so‘z",
            ),
        ]
        self.proposals = [
            dict(file="2.wav", text="Bu bir so'z."),
            dict(file="1.wav", text="bitta"),
        ]

    def test_order_and_sign(self):
        report = compare(self.rows, self.proposals, "supplied")
        self.assertEqual(report["baseline"]["errors"], 1)
        self.assertEqual(report["wer_reduction_pp"], 25)
        self.assertEqual(report["candidate"]["cer"], 0)
        self.assertEqual(report["fewer_word_errors"], 1)
        self.assertEqual(report["tied_word_errors"], 1)
        self.assertEqual(report["wer_interval_pp"], [0, 33.333])

    def test_empty_hypothesis_is_not_missing(self):
        self.proposals[0]["text"] = ""
        report = compare(self.rows, self.proposals, "supplied")
        self.assertEqual(report["candidate"]["deletions"], 3)
        self.assertEqual(report["wer_reduction_pp"], -50)

    def test_no_partial_or_ambiguous_joins(self):
        a, b = self.proposals
        for bad in (
            [a],
            [a, b, b],
            [b, dict(file="3.wav", text="x")],
            [a, {"file": "1.wav", "text": 1}],
            ["1.wav"],
            [],
        ):
            with self.assertRaises(ValueError):
                hypotheses(bad, {"1.wav", "2.wav"})

    def test_mixed_languages_not_pooled(self):
        self.rows[0]["lang"] = "en"
        with self.assertRaises(ValueError):
            compare(self.rows, self.proposals, "supplied")

    def test_baseline_identity_at_both_limits(self):
        for limit in (128, 224):
            rows = subset("en", "pilot", limit)
            report = compare(
                rows,
                [{"file": r["file"], "text": r["supplied"]} for r in rows],
                "supplied",
            )
            self.assertEqual(report["candidate"], report["baseline"])
            self.assertEqual(report["tied_word_errors"], 128)
            for metric in ("wer", "cer"):
                self.assertEqual(report[f"{metric}_interval_pp"], [0, 0])

    def test_export_round_trip_and_overwrite_guard(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "scores.jsonl"
            with patch(
                "sys.argv",
                [
                    "compare",
                    "--language",
                    "en",
                    "--stage",
                    "additional",
                    "--export",
                    str(p),
                ],
            ):
                main()
                with self.assertRaises(FileExistsError):
                    main()
            records = read(p)
            self.assertEqual(len(records), 217)
            self.assertEqual(set(records[0]), {"file", "text"})
            self.assertEqual(len({r["file"] for r in records}), 217)

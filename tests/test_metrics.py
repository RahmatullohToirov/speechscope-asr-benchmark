from itertools import product
import unittest
from speechscope.metrics import align, distance, measure, words, interval
from speechscope.report import totals


class Orthography(unittest.TestCase):
    def test_uzbek_apostrophe_variants(self):
        for mark in "'’‘ʻʼ":
            self.assertEqual(
                words(f"O{mark}ZBEK G{mark}isht tog{mark}", "uz"),
                ["o'zbek", "g'isht", "tog'"],
            )

    def test_elision_and_quotes(self):
        self.assertEqual(words("‘Hello!’ don't 'go'", "en"), ["hello", "don't", "go"])

    def test_relaxed_mode(self):
        self.assertNotEqual(words("o‘t", "uz"), words("ot", "uz"))
        self.assertEqual(words("o‘t", "uz", loose=True), ["ot"])

    def test_boundaries(self):
        self.assertEqual(
            words("10-yil, buyuk—obod…", "uz"), ["10", "yil", "buyuk", "obod"]
        )

    def test_no_transliteration(self):
        self.assertNotEqual(words("бир", "uz"), words("bir", "uz"))

    def test_unicode_casefold(self):
        self.assertEqual(
            words("Café ＨＥＬＬＯ", "en"), words("Cafe\u0301 hello", "en")
        )

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            measure("...", "text", "uz")
        with self.assertRaises(ValueError):
            words("text", "xx")


class Scoring(unittest.TestCase):
    def test_short_sequences(self):
        cases = ["".join(s) for n in range(5) for s in product("ab", repeat=n)]
        for a, b in product(cases, repeat=2):
            path = align(a, b)
            self.assertEqual("".join(x or "" for _, x, _ in path), a)
            self.assertEqual("".join(x or "" for _, _, x in path), b)
            self.assertEqual(sum(k != "=" for k, _, _ in path), distance(a, b))
            self.assertEqual(distance(a, b), distance(b, a))

    def test_substitution_tie_precedence(self):
        self.assertEqual([k for k, *_ in align("ab", "ba")], ["S", "S"])

    def test_empty_hypothesis(self):
        c, _ = measure("One two", "", "en")
        self.assertEqual((c.delete, c.char_errors), (2, 6))

    def test_insertions_exceed_100(self):
        c, _ = measure("a", "a b c d", "en")
        self.assertEqual(totals([c])["wer"], 300)

    def test_aggregate_is_micro(self):
        counts = [measure(a, b, "en")[0] for a, b in [("one", ""), ("a b c", "a b c")]]
        self.assertEqual(totals(counts)["wer"], 25)

    def test_chars_ignore_spacing(self):
        c, _ = measure("note book", "notebook", "en")
        self.assertEqual((c.char_errors, c.errors), (0, 2))

    def test_ratio_bootstrap(self):
        self.assertEqual(interval([(2, 10), (1, 5)], draws=20), [20.0, 20.0])
        self.assertEqual(interval([(-1, 5)], draws=1), [-20, -20])
        with self.assertRaises(ValueError):
            interval([])

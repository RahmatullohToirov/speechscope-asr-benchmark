"""Transparent speech normalization, edit alignment and paired uncertainty."""

from dataclasses import dataclass
import random
import unicodedata

QUOTES = str.maketrans({ch: "'" for ch in "’‘ʻʼ‛＇`´"})


def words(text, lang, *, loose=False):
    """Keep distinctions such as Uzbek o vs oʻ, even at the end of a word."""
    if lang not in ("en", "uz"):
        raise ValueError("Unknown language")
    s = unicodedata.normalize("NFKC", text.translate(QUOTES)).casefold()
    out = []
    for i, ch in enumerate(s):
        if ch.isalnum() or unicodedata.category(ch).startswith("M"):
            out.append(ch)
        elif (
            ch == "'"
            and i
            and s[i - 1].isalnum()
            and (
                (i + 1 < len(s) and s[i + 1].isalnum())
                or (lang == "uz" and s[i - 1] in "og")
            )
        ):
            if not loose:
                out.append("'")
        else:
            out.append(" ")
    return "".join(out).split()


def align(ref, hyp):
    """Return one minimum-cost path. Resolve ties by diagonal, deletion, insertion."""
    cost = [list(range(len(hyp) + 1))]
    for i, a in enumerate(ref, 1):
        prev = cost[-1]
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(prev[j - 1] + (a != b), prev[j] + 1, row[-1] + 1))
        cost.append(row)
    i, j = len(ref), len(hyp)
    path = []
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i -= 1
            j -= 1
            path.append(("=" if ref[i] == hyp[j] else "S", ref[i], hyp[j]))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            path.append(("D", ref[i], None))
        else:
            j -= 1
            path.append(("I", None, hyp[j]))
    return path[::-1]


def distance(a, b):
    """Unit Levenshtein distance with a single rolling row."""
    if len(b) > len(a):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j - 1] + (x != y), prev[j] + 1, row[-1] + 1))
        prev = row
    return prev[-1]


@dataclass(frozen=True)
class Counts:
    n: int
    sub: int
    delete: int
    insert: int
    chars: int
    char_errors: int

    @property
    def errors(self):
        return self.sub + self.delete + self.insert


def measure(reference, hypothesis, lang, *, loose=False):
    a = words(reference, lang, loose=loose)
    b = words(hypothesis, lang, loose=loose)
    if not a:
        raise ValueError("Empty normalized reference")
    path = align(a, b)
    codes = [x[0] for x in path]
    u, v = "".join(a), "".join(b)
    return Counts(
        len(a),
        codes.count("S"),
        codes.count("D"),
        codes.count("I"),
        len(u),
        distance(u, v),
    ), path


def interval(pairs, *, draws=5000, seed=601):
    """Bootstrap (auto errors - supplied errors, reference length) by prompt."""
    if not pairs or draws <= 0 or any(n <= 0 for _, n in pairs):
        raise ValueError("Expected paired observations with positive denominators")
    if all(diff == 0 for diff, _ in pairs):
        return [0.0, 0.0]
    rng = random.Random(seed)
    effects = []
    for _ in range(draws):
        diff = denom = 0
        for i in range(len(pairs)):
            d, n = pairs[rng.randrange(len(pairs))]
            diff += d
            denom += n
        effects.append(100 * diff / denom)
    effects.sort()

    def percentile(q):
        index = (draws - 1) * q
        lo = int(index)
        frac = index - lo
        return effects[lo] + frac * (effects[min(lo + 1, draws - 1)] - effects[lo])

    return [round(percentile(q), 3) for q in (0.025, 0.975)]

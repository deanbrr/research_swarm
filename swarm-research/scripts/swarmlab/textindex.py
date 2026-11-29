"""Okapi BM25 over a few thousand short documents, in pure Python.

The blackboard is searched far more often than it is written, but it is small
(hundreds to low thousands of messages), so the index is rebuilt per query.
That keeps the store free of any shared mutable index file.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._'-][a-z0-9]+)*")

# Deliberately tiny: BM25's idf already discounts common words.  These are only
# the glue words that would otherwise make every message match every query.
_STOP = frozenset(
    "a an and are as at be but by for from has have if in into is it its of on or that the "
    "their then there these this to was were which while with we our you your not no".split()
)


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok in _STOP:
            continue
        out.append(tok)
        # index compound tokens by their parts as well ("walk-forward" -> walk, forward)
        if any(c in tok for c in "._'-"):
            out.extend(p for p in re.split(r"[._'-]", tok) if p and p not in _STOP)
    return out


class BM25:
    """Standard Okapi BM25 (k1=1.5, b=0.75) with the non-negative idf variant."""

    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.tf = [Counter(d) for d in docs]
        self.dl = [len(d) for d in docs]
        self.avgdl = (sum(self.dl) / self.n) if self.n else 0.0
        df: Counter = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        self.idf = {t: math.log(1.0 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query: Iterable[str], i: int) -> float:
        tf = self.tf[i]
        if not tf:
            return 0.0
        norm = self.k1 * (1.0 - self.b + self.b * self.dl[i] / (self.avgdl or 1.0))
        s = 0.0
        for t in set(query):
            f = tf.get(t)
            if f:
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1.0) / (f + norm)
        return s

    def scores(self, query: Iterable[str]) -> list[float]:
        q = list(query)
        return [self.score(q, i) for i in range(self.n)]


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

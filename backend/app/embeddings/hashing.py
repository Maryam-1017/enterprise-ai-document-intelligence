"""Dependency-free fallback embedder.

This is NOT a semantic model and the code never claims it is: `semantic` is
False, and /health/capabilities reports it as a fallback. It exists so the
whole pipeline - upload, index, retrieve, cite - runs and is testable on a
clean checkout with no model download and no API key.

What it actually does is hashed TF-IDF-style lexical matching: word unigrams
and bigrams are hashed into a fixed-width vector (the hashing trick), weighted
by sublinear term frequency, then L2-normalised. Cosine similarity over that
space is a respectable lexical ranker - close to BM25 in behaviour - so
retrieval demos are meaningful offline. It cannot match paraphrases, which is
exactly what sentence-transformers is for.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np

from app.embeddings.base import Embedder

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Very common words carry no retrieval signal but dominate term counts.
_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by for from had has have he her his if in into is it its
    of on or our she that the their them there these they this to was were what when where which
    who will with would you your
    """.split()
)


class HashingEmbedder(Embedder):
    name = "hashing"
    model_id = "builtin-hashing-tfidf"
    semantic = False

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        words = [w for w in _TOKEN_RE.findall(text.lower()) if w not in _STOPWORDS]
        # Bigrams let the vector distinguish "annual leave" from "annual" + "leave".
        bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
        return words + bigrams

    def _bucket(self, token: str) -> tuple[int, float]:
        """Map a token to (index, sign).

        The signed hashing trick: a second hash bit decides the sign, so
        collisions cancel on average instead of always inflating similarity.
        """
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        return value % self.dimension, 1.0 if (value >> 63) & 1 else -1.0

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        tokens = self._tokenize(text)
        if not tokens:
            return vector
        for token, count in Counter(tokens).items():
            index, sign = self._bucket(token)
            # Sublinear TF: a word repeated 50 times is not 50x as relevant.
            vector[index] += sign * (1.0 + math.log(count))
        return vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return self.normalize(np.vstack([self._vector(t) for t in texts]))

"""Three retrievers that need no downloaded model, plus a hybrid of them."""
import re
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize


def tokens(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in ENGLISH_STOP_WORDS]


class Index:
    def __init__(self, chunks, meta):
        self.chunks = chunks
        texts = [meta[c["doc"]]["title"] + " " + c["text"] for c in chunks]
        docs = [Counter(tokens(t)) for t in texts]
        self.tf = docs
        self.length = np.array([sum(d.values()) for d in docs])
        df = Counter(w for d in docs for w in d)
        self.idf = {w: np.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.vec = TfidfVectorizer(tokenizer=tokens, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(min(200, len(chunks) - 1), random_state=42)
        self.lsa_matrix = normalize(self.svd.fit_transform(self.matrix))

    def bm25(self, query, k1=1.5, b=0.75):
        scores = np.zeros(len(self.chunks))
        norm = k1 * (1 - b + b * self.length / self.length.mean())
        for w in set(tokens(query)):
            if w in self.idf:
                f = np.array([d.get(w, 0) for d in self.tf])
                scores += self.idf[w] * f * (k1 + 1) / (f + norm)
        return scores

    def tfidf(self, query):
        return (self.matrix @ self.vec.transform([query]).T).toarray().ravel()

    def lsa(self, query):
        return self.lsa_matrix @ normalize(self.svd.transform(self.vec.transform([query])))[0]

    def hybrid(self, query):
        """Reciprocal rank fusion."""
        total = np.zeros(len(self.chunks))
        for method in (self.bm25, self.tfidf, self.lsa):
            order = np.argsort(-method(query), kind="stable")
            total[order] += 1 / (60 + np.arange(1, len(order) + 1))
        return total

    def search(self, query, method="bm25", top=5):  # best on dev questions
        scores = getattr(self, method)(query)
        return [(self.chunks[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")[:top]]

    def confidence(self, query):
        """Share of the question's word weight found in the single best passage."""
        words = set(tokens(query))
        if not words:
            return 0.0
        rare = max(self.idf.values())
        total = sum(self.idf.get(w, rare) for w in words)
        best = self.search(query, "bm25", 5)
        have = [set(tokens(c["text"])) for c, _ in best]
        return max(sum(self.idf.get(w, rare) for w in words if w in h) for h in have) / total

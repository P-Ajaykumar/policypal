"""Measure retrieval quality and refusal behaviour on hand-written questions."""
import json

import pandas as pd

from answer import MIN_CONFIDENCE, index
from ingest import DATA

ROOT = DATA.parent
questions = json.loads((ROOT / "tests/questions.json").read_text())


def evaluate(method, split):
    ranks = []
    for q in (q for q in questions if q["split"] == split and q["doc"]):
        hits = index.search(q["question"], method, 10)
        ranks.append(next((i for i, (c, _) in enumerate(hits, 1)
                           if c["doc"] == q["doc"] and c["page"] in q["pages"]), None))
    n = len(ranks)
    return {"method": method, "split": split, "questions": n,
            "hit@1": sum(r == 1 for r in ranks) / n, "hit@5": sum(bool(r and r <= 5) for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks if r) / n}


def main():
    table = pd.DataFrame([evaluate(m, s) for s in ("dev", "test") for m in ("tfidf", "bm25", "lsa", "hybrid")]).round(3)
    table.to_csv(ROOT / "reports/retrieval.csv", index=False)
    print(table.to_string(index=False))
    rows = [{"split": q["split"], "in_scope": bool(q["doc"]), "confidence": round(index.confidence(q["question"]), 2),
             "question": q["question"]} for q in questions]
    conf = pd.DataFrame(rows)
    conf["answered"] = conf.confidence >= MIN_CONFIDENCE
    conf.to_csv(ROOT / "reports/refusal.csv", index=False)
    print(conf.groupby(["split", "in_scope"]).answered.agg(["sum", "count"]))
    print(conf[["split", "in_scope", "confidence", "question"]].to_string(index=False))


if __name__ == "__main__":
    main()

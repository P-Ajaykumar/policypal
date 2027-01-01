"""Build a cited answer. Works offline; Google Gemini is optional."""
import json
import os
import re
import urllib.request

from ingest import load_chunks
from retrieve import Index, tokens

# Chosen on the development questions (see src/evaluate.py).
MIN_CONFIDENCE = 0.45

chunks, meta = load_chunks()
index = Index(chunks, meta)


def best_sentences(question, hits, n=3):
    q = set(tokens(question))
    found = []
    for rank, (c, _) in enumerate(hits[:3]):
        for s in re.split(r"(?<=[.?!])\s+(?=[A-Z])", c["text"]):
            words = set(tokens(s))
            if len(words) > 4 and not s.endswith("?"):
                score = sum(index.idf.get(w, 0) for w in q & words) / (1 + 0.3 * rank)
                found.append((score, rank, s))
    found.sort(key=lambda t: -t[0])
    return " ".join(f"{s} [{rank + 1}]" for _, rank, s in found[:n])


def gemini_answer(question, hits):
    """Send only the question and retrieved passages to Gemini. Needs GEMINI_API_KEY."""
    context = "\n\n".join(f"[{i}] ({meta[c['doc']]['title']}; status: {meta[c['doc']]['status']})\n{c['text']}"
                          for i, (c, _) in enumerate(hits, 1))
    body = {
        "systemInstruction": {"parts": [{"text":
            "Answer only from the numbered passages and cite them like [1]. Prefer passages that are not "
            "superseded. If the passages do not answer the question, say so."}]},
        "contents": [{"parts": [{"text": f"{context}\n\nQuestion: {question}"}]}],
    }
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    with urllib.request.urlopen(request, timeout=30) as response:
        reply = json.load(response)
    text = "".join(p.get("text", "") for p in reply["candidates"][0]["content"]["parts"] if not p.get("thought"))
    if not text:
        raise ValueError("empty reply")
    return text


def ask(question: str):
    if index.confidence(question) < MIN_CONFIDENCE:
        return {"answered": False, "answer": "I could not find this in the documents I have.",
                "sources": [], "warnings": []}
    hits = index.search(question)
    mode, text, warnings = "extractive", None, set()
    if os.getenv("GEMINI_API_KEY"):
        try:
            text, mode = gemini_answer(question, hits), "gemini"
        except (OSError, KeyError, IndexError, ValueError) as error:
            code = getattr(error, "code", type(error).__name__)
            warnings.add(f"Gemini call failed ({code}), so this answer copies sentences from the documents.")
    if text is None:
        text = best_sentences(question, hits)
    sources = [{"ref": i, "title": meta[c["doc"]]["title"], "page": c["page"],
                "status": meta[c["doc"]]["status"], "text": c["text"]} for i, (c, _) in enumerate(hits, 1)]
    warnings |= {meta[c["doc"]]["note"] for c, _ in hits[:3] if meta[c["doc"]]["status"] != "current"}
    return {"answered": True, "mode": mode, "answer": text, "sources": sources, "warnings": sorted(warnings)}

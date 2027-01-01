"""Read documents and cut them into overlapping word chunks that remember their page."""
import json
import re
from pathlib import Path

from pypdf import PdfReader

DATA = Path(__file__).resolve().parents[1] / "data"
SIZE, OVERLAP = 180, 40


def pages(path: Path):
    if path.suffix == ".pdf":
        return [p.extract_text() or "" for p in PdfReader(path).pages]
    return path.read_text().split("\n")


def load_chunks(data: Path = DATA):
    meta = json.loads((data / "documents.json").read_text())
    chunks = []
    for name in sorted(meta):
        for number, text in enumerate(pages(data / name), 1):
            words = re.sub(r"\s+", " ", text).split()
            for start in range(0, len(words), SIZE - OVERLAP):
                piece = words[start:start + SIZE]
                if len(piece) >= 30:
                    chunks.append({"doc": name, "page": number, "text": " ".join(piece)})
                if start + SIZE >= len(words):
                    break
    return chunks, meta

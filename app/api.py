"""Run: uvicorn app.api:app --reload   then open http://127.0.0.1:8000"""
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from answer import ask, chunks, meta  # noqa: E402

app = FastAPI(title="PolicyPal", version="1.0")
PAGE = (Path(__file__).parent / "index.html").read_text()


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(meta), "chunks": len(chunks)}


@app.post("/ask")
def ask_route(q: Question):
    return ask(q.question)

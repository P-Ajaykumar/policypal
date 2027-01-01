# PolicyPal: banking-rules question answering (RAG) with freshness warnings

Ask about RBI card, KYC and ombudsman rules; get an answer with page citations, a refusal when the documents
do not cover it, and a warning when the source is outdated.

## Documents
Three RBI PDFs (KYC 2016 updated to Aug 2025, card FAQs, Ombudsman 2021 notification), taken from
https://github.com/Vinay-Gowda1301/AI-Powered-Banking-Policy-Research-and-Compliance-Assistant ,
plus short notes on the 2026 Ombudsman Scheme written for this project (not official text).
**The KYC and 2021 Ombudsman documents have been replaced.** Their status is recorded in `data/documents.json`.

## How it works
PDF text -> 180-word chunks with page numbers -> search (TF-IDF, BM25, LSA, hybrid) -> confidence check ->
extractive answer, or a Gemini answer if `GEMINI_API_KEY` is set -> citations and warnings.

## Results (questions written for this project; small sample)
| Search (14 test questions) | Hit@1 | Hit@5 | MRR |
|---|---|---|---|
| TF-IDF | 0.71 | 0.93 | 0.80 |
| **BM25 (used)** | **0.79** | **0.93** | **0.85** |
| LSA | 0.79 | 0.93 | 0.84 |
| Hybrid | 0.79 | 0.93 | 0.85 |

BM25 was chosen on 8 development questions. Hybrid added nothing here.
Refusal: 3 of 4 off-topic test questions refused; 13 of 14 in-scope test questions attempted.

## Run
    pip install -r requirements.txt
    python src/evaluate.py
    python -m pytest -q
    uvicorn app.api:app --reload      # http://127.0.0.1:8000

## Gemini mode (free tier)
1. Create a key at https://aistudio.google.com/apikey
2. Set it in the same terminal, then start the app. Never write the key into a code file or push it to GitHub.
   - Windows PowerShell: `$env:GEMINI_API_KEY="your-key"`
   - macOS/Linux: `export GEMINI_API_KEY="your-key"`
3. `uvicorn app.api:app --reload`

Default model: `gemini-3.5-flash-lite` (change with `GEMINI_MODEL`). On the free tier Google may use what you send
to improve its products, so do not type personal or banking details. This mode was tested with a simulated
reply only, **not against the real Gemini service**.

## Limitations
- Search matches words, not meaning (no embedding model), so rephrased questions can fail.
- Offline answers copy sentences and are sometimes off target even when the right passage is retrieved.
- Page hit-rate measures search only, not whether the final answer is correct.
- The confidence check is crude. Dockerfile not built. Not legal or banking advice.

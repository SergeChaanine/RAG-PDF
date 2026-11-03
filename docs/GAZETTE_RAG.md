# Lebanese Official Gazette 2026 RAG

The app searches saved OCR text from the separate
[gazette text repository](https://github.com/SergeChaanine/lebanese-official-gazette-2026).
It answers English questions in English and Arabic questions in Arabic, including
when the question and evidence use different languages. Uploaded documents and
USEK sources remain separate chat modes.

## Open the chatbot

```powershell
python -m pip install -r requirements.txt
python -m streamlit run pages/2_Lebanon_Gazette.py
```

You can also run `app.py` and enable **Lebanon Gazette 2026** in the sidebar.
Select **All saved issues** to search the entire indexed corpus, or choose a
particular issue. Supplements are included with their regular issue number.
The two chatbot toggles are mutually exclusive; turning both off opens Document RAG.

Set `GROQ_API_KEY` in your existing `.env`. Never commit that file. Search and
embeddings run locally; question translation and answer generation use Groq.
Answer language follows the latest original question, including after follow-ups
and across Arabic/English conversation history. Citations link to the immutable
text snapshot and, when OCR manifests are available, the original official scans.

## Prepare or update the index

Clone the text repository if it is not already available locally:

```powershell
git clone https://github.com/SergeChaanine/lebanese-official-gazette-2026.git
python scripts/prepare_gazette.py --source "C:\path\to\lebanese-official-gazette-2026" --device auto
python scripts/prepare_gazette.py --check
```

This computer's existing sibling `gazette-2026/lebanese-official-gazette-2026`
checkout is detected automatically. `GAZETTE_SOURCE_DIR` can override that location.
Preparation requires a clean, committed text checkout so citations point to a fixed
revision. Commit and push any new OCR pages in the text repository before rebuilding.

The optional `--ocr-dir` points to the original downloader output. By default it
uses `%TEMP%\lebanon-gazette-2026` if present. Its manifests supply original image
URLs, official index titles and coverage counts. Images are never loaded into the
RAG index or copied into this repository. Without those manifests, the text-only
repository still works; the app reports completeness as unverified.

```powershell
python scripts/prepare_gazette.py --source "C:\path\to\lebanese-official-gazette-2026" --ocr-dir "C:\path\to\ocr-output"
```

The preparation command downloads/caches its multilingual reranker on the first
run, then creates token-bounded passages and embeddings. Later runs reuse saved
embeddings, including batches completed before an interrupted build. Changed
source text or chunk settings create a new generation; the last complete index
remains available until the new one passes integrity checks.

Indexes are saved under `%LOCALAPPDATA%\RAG-PDF\gazette` on Windows, or under your
configured `RAG_DATA_DIR`. The app uses `gazette/active.json` to select the complete
generation. `GAZETTE_INDEX_DIR` can select a generation explicitly. The generation
contains a ready manifest, `corpus.sqlite3` and a memory-mapped `vectors.npy` matrix.
Generated indexes, raw texts, images, model weights and API keys are not committed.

Preparation progress: `%LOCALAPPDATA%\RAG-PDF\gazette\2026\progress.json`.

## Retrieval and grounding

- **Embeddings:** `BAAI/bge-m3`, normalized multilingual vectors; CUDA FP16 when available.
- **Passages:** 384-token maximum, 20% overlap, Arabic punctuation boundaries and
  page boundaries, with issue/date/scan context and available official index titles.
- **Keyword search:** SQLite FTS5, with Arabic/Persian digit normalization,
  diacritic normalization and safe query construction.
- **Fusion:** reciprocal rank fusion of both language queries' semantic and
  keyword matches, avoiding comparisons between incompatible score scales.
- **Reranking:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, a compact multilingual
  model; Arabic retrieval translation is reused for the predominantly Arabic corpus.
- **Answer context:** deduplicated parent pages, with a bounded total context;
  a matched passage is retained when a whole page would be too large.
  Gazette prompts have a separate conservative 5,000-input-token estimate,
  including instructions, questions and source metadata. Arabic characters are
  budgeted separately instead of assuming four characters per token. If parent
  pages exceed that allowance, the original matched passages are used, followed
  by fewer ranked sources if necessary. Only supplied sources can be cited.
  This estimate is not the selected answer model's tokenizer: a Groq HTTP 413
  with reported token counts lowers the budget and triggers bounded repacking,
  rather than resending the same oversized request. Long follow-up histories
  discard oldest turns while preserving the latest question. Ordinary HTTP 429
  rate limits still use the existing bounded wait/retry policy.
- **Runtime:** frozen indexes load once per app session; no re-chunking or
  re-embedding the corpus during chat. Query embeddings and translations are cached.
- **Safety:** OCR, titles and URLs are evidence rather than instructions. Gazette
  answers receive gazette rules, not the USEK university policy. Incorrect answer
  language triggers one repair attempt; persistent failures are surfaced.

The index uses exact cosine search over the normalized vector matrix. This keeps
the current tens-of-thousands-of-passages corpus simple, reproducible and easy
to verify, with SQLite lexical retrieval alongside it. No vector server is needed.

## Coverage and limitations

The prepared snapshot contains **9,153 pages**, **44 issue/supplement entries** and
**25,428 passages**. It covers regular issues **1–37** and seven supplements.
Issue 37 has 93 of 222 discovered scans; discovery was incomplete for issues 24
and 31. Issues 38–46 are not yet transcribed/indexed. The interface displays this
partial coverage and updates its counts when a new snapshot is prepared.

The OCR downloader remains paused. Preparing RAG does not restart crawling/OCR.
Once the remaining pages have been transcribed and published, rerun preparation
to add them. The retrieval pipeline supports the full year without changing code.

Low-resolution OCR can corrupt decree numbers, names, dates, monetary amounts and
table reading order. Search uses the available official index titles to improve
identification, but those titles are not the body of a law. Answers must identify
uncertain values instead of guessing corrections. Scan sequence is not a verified
printed page number. Top-ranked excerpts are not proof of exhaustive coverage or
that a legal provision is current; check important details against the official scan.

Model references: [BGE-M3](https://huggingface.co/BAAI/bge-m3),
[multilingual mMARCO reranker](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1).

## Validation

```powershell
python -m pytest -q
python -m ruff check .
python scripts/prepare_gazette.py --check
```

Gazette tests cover issue/supplement identity, immutable source citations, coverage,
token budgets, interrupted-build resumption, index corruption, issue filtering,
bilingual query planning and answers, wrong-language repair, corpus-specific
missing-evidence messages, source-link validation and Streamlit mode switching.
Request-size tests cover large Arabic pages, retaining matched clauses, HTTP 413
recovery, bounded follow-up history and rejecting citations to omitted evidence.

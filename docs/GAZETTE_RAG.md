# Lebanese Official Gazette RAG (2024–2026)

The app searches saved OCR text from multiple publication years. It supports the
[2026 text repository](https://github.com/SergeChaanine/lebanese-official-gazette-2026)
and the supplied 2024–2025 archive with year folders, page text and source metadata.
It answers English questions in English and Arabic questions in Arabic, including
when the question and evidence use different languages. Uploaded documents and
USEK sources remain separate chat modes.

## Open the chatbot

```powershell
python -m pip install -r requirements.txt
python -m streamlit run pages/2_Lebanon_Gazette.py
```

You can also run `app.py` and enable **Lebanon Gazette** in the sidebar.
Select **All indexed years**, or choose a publication year and an issue.
Supplements are included with their regular issue number. An issue number without
a year requests clarification when that number occurs in several indexed years.
Explicit publication-year expressions in English/Arabic questions scope retrieval;
decree numbers such as 2024 do not by themselves activate a year filter. A question
that conflicts with the selected year asks the user to change the filter. Explicit
comparisons can retrieve both requested years.
The two chatbot toggles are mutually exclusive; turning both off opens Document RAG.

Set `GROQ_API_KEY` in your existing `.env`. Never commit that file. Search and
embeddings run locally; question translation and answer generation use Groq.
Answer language follows the latest original question, including after follow-ups
and across Arabic/English conversation history. Citations link to the immutable
text snapshot for committed 2026 sources, and to original official scans when source
metadata is available. Historical ZIP imports cite their original scans and store
the local text path and per-file SHA-256 in the frozen index; no GitHub revision is
invented for an unversioned download. Part numbers disambiguate repeated scan numbers.

## Prepare or update the index

Clone the text repository if it is not already available locally:

```powershell
git clone https://github.com/SergeChaanine/lebanese-official-gazette-2026.git
python scripts/prepare_gazette.py --source "C:\path\to\lebanese-official-gazette-2026" --device auto
# Keep 2026 and add the historical archive by including BOTH sources:
python scripts/prepare_gazette.py --source "C:\path\to\lebanese-official-gazette-2026" --source "C:\path\to\lebanese-official-gazette-2024-2025-main" --device auto
python scripts/prepare_gazette.py --check
```

This computer's existing sibling `gazette-2026/lebanese-official-gazette-2026`
checkout is detected automatically for the first run. `GAZETTE_SOURCE_DIR` can
override that fallback location. After a successful build, `gazette/sources.json`
remembers all supplied folders, so `python scripts/prepare_gazette.py` updates the
same combined collection. Explicit `--source` arguments replace that input list;
include every archive you want to keep searchable.

Git checkouts must be clean and committed so their citations point to a fixed
revision. Historical ZIP archives use their page JSON for issue dates, supplements,
parts and original image URLs. Their structure is:

```
2024/metadata/issues_index.json
2024/metadata/issues/issueNNN.json
2024/ocr_text/issueNNN/2024_issueNNN_partP_pageNNNNN.txt
2025/... (same layout, including issueNNNm / issueNNNm1 supplements)
```

Issue-level tables of contents are not assigned to arbitrary pages: the metadata
does not establish page alignment. Source page bodies remain the evidence. Each
year, issue, supplement, part and scan has a separate identity; overlapping source
inputs are rejected rather than double-counted.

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
embeddings, including batches completed before an interrupted build. The default
combined output is `gazette/library`; it seeds its cache from the previous
`gazette/2026/embedding_cache.sqlite3`, matching both model and text hashes without
modifying the old cache. `--reuse-cache` can select another prior cache. Changed
source text or chunk settings create a new generation; the last complete index
remains available until the new one passes integrity checks.

Indexes are saved under `%LOCALAPPDATA%\RAG-PDF\gazette` on Windows, or under your
configured `RAG_DATA_DIR`. The app uses `gazette/active.json` to select the complete
generation. `GAZETTE_INDEX_DIR` can select a generation explicitly. The generation
contains a ready manifest, `corpus.sqlite3` and a memory-mapped `vectors.npy` matrix.
Generated indexes, raw texts, images, model weights and API keys are not committed.

Preparation progress: `%LOCALAPPDATA%\RAG-PDF\gazette\library\progress.json`.
Legacy format-1 packages remain readable while a new combined package is built.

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
  Exact decree/law/decision headings remain eligible and precede fuzzy matches;
  a reranker's 512-token truncation must not discard a requested instrument number.
  This uses literal headings and official page-level titles, not guessed OCR corrections.
- **Answer context:** deduplicated parent pages, with a bounded total context;
  a matched passage is retained when a whole page would be too large.
  Gazette prompts have a separate conservative 5,000-input-token estimate,
  including instructions, questions and source metadata. Arabic characters are
  budgeted separately instead of assuming four characters per token. If parent
  pages exceed that allowance, the strongest full page is kept when affordable;
  lower-ranked pages use matched passages and are omitted if necessary. This
  preserves nearby clauses instead of filling the budget with unrelated snippets.
  Only supplied sources can be cited.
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

The supplied snapshot contains **16,762 pages** across three publication years:

| Publication year | OCR pages | Passages | Issue/supplement folders with OCR |
|---|---:|---:|---:|
| 2024 | 1,508 | 4,260 | 13 |
| 2025 | 6,101 | 14,976 | 53 |
| 2026 | 9,153 | 25,428 | 44 |

Total: **44,664 passages**, with 19,236 new historical embeddings and 25,428
existing 2026 vectors reused.

All three years are partial. The 2024/2025 catalogs contain 56/72 entries, so
metadata alone does not mean an issue's text is indexed. Per-year coverage records
missing catalog entries and partial page ranges. The original 2026 snapshot had
25,428 passages and covers regular issues **1–37** and seven supplements.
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

The historical OCR has substantial spelling damage on some pages. A live check of
the Elissar treasury-advance purpose in 2024 issue 1 produced missed or incorrect
interpretations despite retrieving the relevant page. The frozen OCR is preserved;
chunking and embedding cannot restore missing characters. Live smoke checks of
clearer passages verify bilingual access and year isolation, not legal accuracy on
every question. Verify sensitive wording and figures in the linked original scan.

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
Multi-year tests cover archive metadata validation, year/part page identities,
publication-year filters, ambiguous issue references, Arabic/English year scopes,
cross-year comparison, source overlap rejection and migration of existing vectors.

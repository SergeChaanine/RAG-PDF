# Redesigned USEK website snapshots

The crawler starts at `https://www.usek.edu.lb/`. It follows public university pages
and subdomains when requested, discovers links in server-rendered HTML and Next.js
Flight data, and follows the specific Azure storage account linked by the official
website. It does not execute downloaded scripts. Streaming page content outside an
initially empty `<main>` is included in extraction.

PDF, DOCX, XLSX, PPTX, XLS, RTF, TXT, CSV, ODT, ODS, ODP, DOC and PPT downloads are
retained. Modern Office documents use the existing structured extractors; original
worksheet, paragraph, table and slide locations survive indexing and citations.
Legacy DOC/PPT extraction requires an installed LibreOffice. Extraction errors,
scans and unsupported layouts remain archived and are reported as `no_text` rather
than silently becoming searchable. Existing Office extraction size limits apply.
Private/login pages, HTTP denials and oversized responses are reported. Images,
video, executables and archives are excluded. There is no guarantee that an
unlinked or browser-only page can be discovered.

## Run and monitor a complete refresh

```powershell
python -m pip install -r requirements.txt -r requirements-crawl.txt
$snapshot = Join-Path $env:LOCALAPPDATA 'RAG-PDF/usek/2026-11-13'
python scripts/refresh_usek.py --output "$snapshot" --device auto
python scripts/refresh_usek.py --output "$snapshot" --status
```

Use a new dated output directory for a fresh crawl. Reuse it to resume an interrupted
one. A per-directory lock prevents two refresh workers from running together.
The worker first fetches 60 content URLs, freezes a checkpoint, then continues the
unlimited recursive crawl while preparing that checkpoint for chat. The final index
is prepared and selected after the queue is exhausted. Server-requested pauses are
respected and resumed automatically. Failed URLs remain visible; a finished queue
does not mean every page on the website was successfully fetched.

The worker never calls answer models or runs model comparisons. It uses the existing
multilingual embedding model to prepare retrieval. Completed indexes are selected
only after the existing preparation integrity checks and retrieval warm-up pass.

Files under each run directory:

- `refresh.json`: current stage, worker PID, queue counts and selected package.
- `worker.log`, `worker-errors.log`, `crawler-output.log`: execution history.
- `crawl/crawl.sqlite3`: persistent URL frontier, parent links, HTTP results and errors.
- `crawl/manifest.json`: seeds, hosts, dates, limits and crawler settings.
- `crawl/records/`: one provenance record per fetched source with SHA-256 checksums.
- `crawl/html/`: cleaned HTML; `crawl/responses/`: original downloaded HTML bytes.
- `crawl/pdf/`, `crawl/docx/`, etc.: original downloaded documents, named by hash.
- `crawl/documents.jsonl`: atomic deduplicated export, checkpointed every 50 URLs.
- `crawl/report.json`, `crawl/report.md`, `crawl/failures.json`: coverage and omissions.
- `checkpoints/<hash>/`: frozen exports and their referenced files for reproducible indexing.
- `packages/<hash>/`: prepared search indexes; `progress.json` tracks their preparation.
- `previous-active-package.json`: original selection for rollback; old datasets are retained.

## Select the new data in the application

In the existing `.env`, set `USEK_CRAWL_DIR` to the new run's `crawl` directory.
The source configurator and check/prepare commands use this setting. When this is
set, a prepared package from a different crawl is not opened automatically. The
worker's matching completed checkpoint/final package is selected through the existing
`presentations/active.json` pointer. Checkpoints are explicitly labeled in the app.

`USEK_PREPARED_DIR` optionally pins a particular completed package instead of following
the active pointer. Leave it empty to receive the worker's final package automatically.
Restart Streamlit after changing environment settings. New sources get a new index
and conversation identity; the previous dataset and conversations remain available.

Keep the software in the original project directory. Downloaded sources and indexes
live separately under `%LOCALAPPDATA%/RAG-PDF` on C: by default, or the configured
`RAG_DATA_DIR`. Run `Launch USEK Chatbot.cmd` from the project directory, or use
`python -m streamlit run pages/1_USEK_Website.py --server.fileWatcherType none`.

## Ollama storage migration on this machine

All nine installed models are served from `D:/Ollama/models`. The user environment
variable and the Ollama desktop app's saved `settings.models` agree on that path.
The former C: path is a junction to D: for applications retaining the old path.
`D:/Ollama/migration-2026-11-13` contains the before/after inventories, per-file SHA-256
verification, an application-settings backup, and an `original-models` rollback copy.
The rollback copy is on D: so it does not consume model storage on C:.

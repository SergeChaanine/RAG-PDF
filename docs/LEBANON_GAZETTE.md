# Lebanon official gazette: scans to local Arabic text

The standalone script discovers the published sidebar links starting at
<http://www.pcm.gov.lb/arabic/subpg.aspx?pageid=26725>. It selects regular issues
1–46 of 2026 and their supplements. On 31 October 2026, the sidebar contains
46 regular issues plus 7 supplements (53 entries). Publication is not always on
Thursday, and page IDs are not sequential, so neither is guessed.

Each issue's content links lead to old archive viewers. For example,
`archive/j2026/j1/wfm/m2173.htm` declares `pagestart=1`, `pagecur=1`,
`pageend=2` and displays `../doc45/1.gif`. The script expands that explicit
range, including pages only reachable through JavaScript next/previous buttons.
Overlapping article ranges are deduplicated by image URL within each issue.
It finishes an issue's scans before proceeding chronologically to the next issue.

## Install

Run from this repository in PowerShell:

```powershell
python -m pip install -r requirements-gazette.txt
```

The `tesserocr` binary wheel bundles Tesseract and its native libraries; a
separate Windows installer or administrator access is unnecessary. The first
run with `--download-models` downloads official `tessdata_best` models for Arabic,
English and French into `OUTPUT/.cache/tessdata_best`. Later runs
reuse them. Model files' SHA-256 hashes are recorded with every OCR page.

If your platform has no binary wheel, install Tesseract with `ara`, `eng`, and
`fra` language data, install the other three dependencies in the requirements
file, and use `--ocr-backend cli --tesseract-cmd PATH`. See
[Tesseract installation](https://tesseract-ocr.github.io/tessdoc/Installation.html).

## Run

Windows Controlled folder access currently prevents Python from writing to this
machine's Documents folder. The approved temporary output location is:

```text
C:\Users\user\AppData\Local\Temp\lebanon-gazette-2026
```

Discover the sidebar without OCR:

```powershell
python scripts/ocr_gazette.py --output "$env:TEMP\lebanon-gazette-2026" --list-issues
```

Test two real scan pages from the first issue:

```powershell
python scripts/ocr_gazette.py --output "$env:TEMP\lebanon-gazette-2026" --download-models --limit-issues 1 --limit-pages 2
```

Run every scan in issues 1–46 and all their supplements:

```powershell
python scripts/ocr_gazette.py --output "$env:TEMP\lebanon-gazette-2026" --download-models
```

Rerun the same command after an interruption. Successfully saved OCR pages are
verified by text hash and OCR settings and skipped; downloaded images and HTML
are reused. Failed scans are retried. `Ctrl+C` stops and exports completed pages.
Do not run two copies against the same output directory simultaneously.

The requested original location remains the Python script's default:

```powershell
python scripts/ocr_gazette.py --download-models
# Default: C:\Users\user\Documents\USEK\Year 5, 26-27\Fall Semester (#9)\GIN515 - Deep Learning\v5
```

Use that after allowing your Python executable through Controlled folder access,
or pass any writable folder via `--output`. Temporary folders can be removed by
Windows cleanup, so copy the finished output to permanent storage.

## Saved files

```text
OUTPUT/
  issues.json                       Discovered issue titles, dates and source URLs
  gazette.log                       Request/OCR progress and failures
  progress.json                     Current issue and latest processed scan
  run_report.json                   Latest run's completion and error summary
  gazette_2026_pages.jsonl           One record per successful scan, with text + sources
  .cache/html/                      Cached index and archive viewer HTML
  .cache/responses/                 Failed/block responses and URL/status metadata
  2026/2026-01-01_issue_001_26725/
    manifest.json                   Unique images, linked articles, discovery errors
    images/<id>.gif                 Original downloaded scan
    pages/<id>.txt                  UTF-8 Arabic/multilingual OCR text
    pages/<id>.json                 Sources, hashes, settings, quality indicators
    issue.txt                      Combined issue text, with scan URL separators
    pages.jsonl                    Issue's successful scan records
```

The JSONL export is for the next RAG ingestion step. Records include `issue`,
`image_url`, `entry_urls`, `entry_titles`, `sequence`, `archive_page`, `text`,
`ocr`, and relative image/text paths. `sequence` is archive order; it is **not**
an asserted printed gazette page number. The existing USEK chatbot does not
automatically ingest this new corpus.

`run_report.json` only says `complete: true` when every selected issue has complete
discovery, every discovered scan has text, no primary issue 1–46 is missing, and
no sample limit was used. Missing archive entries appear in each issue's manifest;
page/issue processing errors appear in the report and log. Nonzero exit codes:
`1` setup/unexpected error, `2` incomplete/error, `130` interrupted/site blocked.
Intentional sample runs can exit successfully while reporting `complete: false`.

## OCR quality and access

The original scans are small (the inspected first page is 516 × 934 pixels).
Default preprocessing enlarges narrow pages to 2,000 pixels and removes isolated
noise before Tesseract's automatic layout analysis. This improves readability
but cannot recover detail absent from the original. Word confidence below 55,
very short text, small originals, and landscape/table pages flag a page for review.
The live sample recovered Arabic prose but still misread some numbers and dates. Confidence is an OCR heuristic, not an
accuracy guarantee. Compare important extracted wording/numbers with the saved
scan before using it in answers.

Useful switches:

- `--no-supplements`: restrict to the 46 regular issues.
- `--max-issue 1`: process all scans in issue 1 (including its supplements).
- `--refresh`: refresh HTML/discovery; required to see newly published sidebar links.
- `--redo-ocr`: recompute saved OCR with the current settings.
- `--model-set fast --download-models`: faster official models at an accuracy tradeoff.
- `--languages ara+eng`: omit French, if desired.
- `--preprocess resize`: preserve scan texture while enlarging, without denoising.
- `--psm 6`: alternative layout mode for known single-block pages; default is 3.
- `--delay 5`: increase the minimum interval between website requests (default 3 seconds).
- `--block-retries 2 --block-cooldown 60`: retry temporary blocks after 60s, then 120s.
- `--block-retries 0`: stop immediately on every block response.

The supplied HTTP URL is used because the tested `www` HTTPS endpoint has a
hostname/certificate problem. Certificate verification is never disabled.
Server failures/timeouts and HTTP 404 responses get bounded retries with backoff.
This site has returned temporary 404s for viewer URLs that later worked normally.
The government gateway's explicit temporary-unavailability page is recognized even
when it uses HTTP 404 or HTTP 200. It receives cooldown retries and stops the run
if the outage persists, rather than treating all remaining issue URLs as missing.
Temporary HTTP-200 rejection pages and HTTP 429 responses get at most two cooldown
retries, after 60s and 120s by default. A longer `Retry-After` from the server is
honored. After a block, request spacing doubles (up to 30 seconds, without reducing
a larger explicit delay). Persistent blocks, HTTP 401/403, and CAPTCHA/browser
verification challenges stop the run. Block/error bodies and source/status metadata
are saved under `.cache/responses`; they never become cached source HTML or OCR text.
Partial page discovery is checkpointed before stopping, alongside the HTML cache.
These measures recover short interruptions; they cannot guarantee access or diagnose
the server's exact security rule.
The script never executes page instructions or arbitrary embedded JavaScript
in HTTP mode. OCR does not remove the need to access the server; a server block
can still prevent downloads.

If an ordinary browser session works while HTTP requests are blocked, optional
browser mode can retain cookies and render the viewer:

```powershell
python -m pip install playwright
python -m playwright install chromium
python scripts/ocr_gazette.py --output "$env:TEMP\lebanon-gazette-2026" --download-models --transport browser --headed
```

Browser mode uses a dedicated profile under `%LOCALAPPDATA%\GazetteOCR`, without
reading your personal browser profile. It stops if the server still denies access;
it does not automatically solve CAPTCHAs. Browser mode is an optional fallback
and was not required for the live HTTP smoke test.

Implementation references: [official OCR model choices](https://tesseract-ocr.github.io/tessdoc/Data-Files.html),
[tesserocr installation and API](https://github.com/sirfz/tesserocr),
[Playwright browser/session requests](https://playwright.dev/python/docs/network).

## Validation

```powershell
python -m pytest tests/test_gazette_ocr.py -q
python -m ruff check --no-cache src/rag_pdf/gazette_ocr.py scripts/ocr_gazette.py tests/test_gazette_ocr.py
```

Tests use a local HTTP archive fixture with the actual viewer structure and cover
sidebar selection, Arabic dates, JavaScript page ranges, overlap deduplication,
failure recovery, invalid images, temporary 404/block recovery, bounded cooldowns,
Retry-After headers, manual challenges, discovery checkpoints, completeness, samples,
and cache invalidation after OCR setting/text changes. They do not contact the
government server or require a native OCR engine.

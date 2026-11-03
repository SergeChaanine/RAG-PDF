"""Standalone Lebanon gazette scan downloader and local Arabic OCR."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_pdf.gazette_ocr import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

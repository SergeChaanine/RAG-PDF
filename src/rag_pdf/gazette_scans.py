"""Find original scan files paired with the historical Gazette OCR archives."""

import json
from functools import lru_cache
from pathlib import Path

from rag_pdf.gazette_import import ARCHIVE_PAGE


@lru_cache(maxsize=4)
def supplied_scans(manifest_path: Path, modified_ns: int) -> dict[str, str]:
    """Match the canonical OCR file to the scan supplied with the 2025 exchange."""
    with manifest_path.open(encoding="utf-8-sig") as manifest:
        records = (json.loads(line) for line in manifest if line.strip())
        return {
            record["ocr_file"]: record["scan_file"]
            for record in records
            if record.get("scan_included") and record.get("scan_file")
        }


def saved_scan(page) -> Path | None:
    """Resolve a local scan from the existing index metadata."""
    year = page.get("year")
    if year not in {2024, 2025} or page.get("source_kind") != "local_ocr":
        return None

    relative = Path(page.get("relative_path", ""))
    source = Path(page.get("source_path", ""))
    folders = {2024: "ocr_nuqta", 2025: "ocr"}
    if (
        not source.is_absolute()
        or len(relative.parts) not in {4, 5}
        or ".." in relative.parts
        or relative.parts[:2] != (str(year), folders[year])
        or source.parts[-len(relative.parts):] != relative.parts
    ):
        return None

    ocr_name = relative.name.replace("_reviewed.txt", ".txt")
    match = ARCHIVE_PAGE.fullmatch(ocr_name)
    if not match or (match[1], match[2]) != (str(year), relative.parts[2]):
        return None

    year_folder = source.parents[len(relative.parts) - 2]
    try:
        if year == 2024:
            scan_root = year_folder / "original_scans"
            scan = scan_root / match[2] / Path(ocr_name).with_suffix(".gif")
        else:
            manifest = year_folder / "metadata" / "manifest.jsonl"
            scans = supplied_scans(manifest, manifest.stat().st_mtime_ns)
            scan_file = scans.get(f"ocr/{match[2]}/{ocr_name}")
            if not scan_file:
                return None
            scan_root = year_folder / "original scans"
            scan = year_folder / scan_file

        scan = scan.resolve()
        if (
            scan.is_relative_to(scan_root.resolve())
            and scan.suffix.lower() in {".gif", ".png"}
            and scan.is_file()
        ):
            return scan
    except (OSError, ValueError):
        return None
    return None

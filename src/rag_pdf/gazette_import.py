"""Import year/ocr_text archives without conflating issue, part or scan identities."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path

ARCHIVE_PAGE = re.compile(r"(\d{4})_(issue\d{3}(?:m\d*)?)_part(\d+)_page(\d+)\.txt$")


def read_historical(source, clean):
    source = Path(source)
    folders = (
        [source]
        if (source / "ocr_text").is_dir()
        else [
            path
            for path in sorted(source.iterdir())
            if re.fullmatch(r"\d{4}", path.name) and (path / "ocr_text").is_dir()
        ]
    )
    pages, coverages = [], {}
    for folder in folders:
        year = int(folder.name)
        catalog_path = folder / "metadata/issues_index.json"
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        if catalog.get("year") != year:
            raise ValueError(f"Gazette year metadata does not match {folder}")
        known = catalog["issues"]
        imported, seen_issues = [], set()
        year_pages = []
        for directory in sorted((folder / "ocr_text").iterdir()):
            if not directory.is_dir():
                continue
            paths = sorted(
                directory.glob("*.txt"),
                key=lambda path: (
                    (
                        int(ARCHIVE_PAGE.fullmatch(path.name)[3]),
                        int(ARCHIVE_PAGE.fullmatch(path.name)[4]),
                    )
                    if ARCHIVE_PAGE.fullmatch(path.name)
                    else (0, 0)
                ),
            )
            if not paths:
                continue
            meta_path = folder / "metadata/issues" / (directory.name + ".json")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if directory.name not in known or meta["year"] != year:
                raise ValueError(f"Missing or inconsistent gazette issue metadata: {directory}")
            published = date.fromisoformat(meta["date"]).isoformat()
            if not published.startswith(str(year) + "-"):
                raise ValueError(f"Gazette publication date/year mismatch: {meta_path}")
            number, supplement = int(meta["number"]), meta.get("suffix", "")
            references = {(int(p["part"]), int(p["page"])): p for p in meta["pages"]}
            saved = 0
            for path in paths:
                match = ARCHIVE_PAGE.fullmatch(path.name)
                if not match or int(match[1]) != year or match[2] != directory.name:
                    raise ValueError(f"Invalid historical gazette page name: {path}")
                if path.is_symlink() or not path.resolve().is_relative_to(source.resolve()):
                    raise ValueError(f"Gazette text path leaves its source folder: {path}")
                part, scan = int(match[3]), int(match[4])
                raw = path.read_bytes()
                text = clean(raw.decode("utf-8-sig"))
                if not text:
                    raise ValueError(f"Empty gazette OCR page: {path}")
                reference = references.get((part, scan))
                if reference is None:
                    raise ValueError(f"Gazette page has no matching source metadata: {path}")
                identity = f"{year}/{directory.name}/part{part}/scan{scan}"
                label = f"Official Gazette {year} | Issue {number}"
                if supplement:
                    label += f" supplement {supplement}"
                label += f" | {published} | part {part}"
                year_pages.append(
                    {
                        "page_id": hashlib.sha256(identity.encode()).hexdigest()[:32],
                        "year": year,
                        "issue": number,
                        "supplement": supplement,
                        "published": published,
                        "part": part,
                        "scan": scan,
                        "filename": label,
                        "location": f"{year}, Issue {number}"
                        + (f" supplement {supplement}" if supplement else "")
                        + f", {published}, part {part}, scan {scan} (OCR)",
                        "text": text,
                        "relative_path": f"{year}/ocr_text/{directory.name}/{path.name}",
                        "source_path": str(path.resolve()),
                        "text_sha256": hashlib.sha256(raw).hexdigest(),
                        "source_kind": "local_ocr",
                        "source_url": reference["url"],
                        "image_url": reference["url"],
                        "official_url": meta["url"],
                    }
                )
                saved += 1
            parts = meta.get("parts", {})
            expected = sum(int(p["end"]) - int(p["start"]) + 1 for p in parts.values())
            discovered = max(len(references), expected)
            imported.append(
                {
                    "year": year,
                    "issue": number,
                    "supplement": supplement,
                    "published": published,
                    "saved_pages": saved,
                    "discovered_pages": discovered,
                    "discovery_complete": bool(parts)
                    and not meta.get("errors")
                    and all(str(item["part"]) in parts for item in meta.get("toc", [])),
                }
            )
            seen_issues.add(directory.name)
        regular = sorted({i["issue"] for i in imported if not i["supplement"]})
        missing = [value for key, value in known.items() if key not in seen_issues]
        partial = [
            i
            for i in imported
            if i["saved_pages"] < i["discovered_pages"] or not i["discovery_complete"]
        ]
        verified = bool(catalog.get("complete")) and all(i["discovery_complete"] for i in imported)
        coverages[str(year)] = {
            "year": year,
            "page_count": len(year_pages),
            "issue_count": len(imported),
            "regular_issues": regular,
            "supplements": sum(bool(i["supplement"]) for i in imported),
            "missing_regular_issues": sorted(
                {int(i["number"]) for i in missing if not i["suffix"]}
            ),
            "unindexed_issues": [
                {"issue": i["number"], "supplement": i["suffix"], "published": i["date"]}
                for i in missing
            ],
            "partial_issues": partial,
            "discovery_verified": verified,
            "complete": bool(year_pages) and verified and not missing and not partial,
            "source_repository": "",
            "source_revision": "",
        }
        pages.extend(year_pages)
    return pages, coverages

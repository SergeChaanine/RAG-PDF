"""Discover Next.js data links and extract downloaded office documents."""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

DOCUMENT_TYPES = frozenset(
    {"pdf", "docx", "xlsx", "pptx", "doc", "xls", "ppt", "rtf", "txt", "csv", "odt", "ods", "odp"}
)
MIME_TYPES = {
    "application/pdf": "pdf",
    "application/msword": "doc",
    "application/vnd.ms-excel": "xls",
    "application/vnd.ms-powerpoint": "ppt",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
    "application/vnd.oasis.opendocument.text": "odt",
    "application/vnd.oasis.opendocument.spreadsheet": "ods",
    "application/vnd.oasis.opendocument.presentation": "odp",
    "application/rtf": "rtf",
    "text/rtf": "rtf",
    "text/csv": "csv",
    "text/plain": "txt",
}
# Exact storage account linked by the redesigned official USEK website.
ASSET_HOST = "stusekwebsiteprod.blob.core.windows.net"
ASSET_PREFIX = "/stusekcontainer/"


def next_page_data(tree):
    """Read serialized links/rich text without executing scripts.

    Flight chunks can split a JSON value; concatenate before scanning strings.
    Nested CMS JSON is decoded separately from the Flight protocol itself.
    """
    from lxml import html

    decoder, chunks = json.JSONDecoder(), []
    for script in tree.xpath("//script/text()"):
        for match in re.finditer(r"(?:self\.)?__next_f\.push\(", script):
            try:
                value, _ = decoder.raw_decode(script[match.end() :])
                if len(value) > 1 and value[0] == 1 and isinstance(value[1], str):
                    chunks.append(value[1])
            except (ValueError, TypeError, IndexError):
                continue
    links, fragments = [], []

    def visit(value, depth=0):
        if depth > 12:
            return
        if isinstance(value, dict):
            for child in value.values():
                visit(child, depth + 1)
        elif isinstance(value, list):
            for child in value:
                visit(child, depth + 1)
        elif isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith(("https://", "http://", "/")) and not any(
                char.isspace() for char in stripped
            ):
                links.append(stripped)
            if stripped.startswith(("{", "[")):
                with suppress(ValueError):
                    visit(json.loads(stripped), depth + 1)
            if re.search(r"<(?:p|a|h[1-6]|table|ul|ol|div)\b", value, re.I):
                try:
                    fragment = html.fromstring(value)
                    links.extend(fragment.xpath(".//a/@href | .//iframe/@src"))
                    if fragment.tag == "a" and fragment.get("href"):
                        links.append(fragment.get("href"))
                    fragments.append(value)
                except (ValueError, TypeError):
                    pass

    for match in re.finditer(r'"(?:\\.|[^"\\])*"', "".join(chunks)):
        try:
            visit(json.loads(match.group()))
        except ValueError:
            continue
    return list(dict.fromkeys(links)), list(dict.fromkeys(fragments))


def document_type(url, content_type="", disposition="", content=b""):
    mime = content_type.lower().split(";", 1)[0].strip()
    if b"%PDF-" in content[:1024]:
        return "pdf"
    for name in (unquote(urlsplit(url).path), disposition.strip('"')):
        match = re.search(r"\.(\w+)(?:[\"';\s]|$)", name)
        if match and match[1].lower() in DOCUMENT_TYPES:
            return match[1].lower()
    if content.startswith(b"PK"):
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                names = archive.namelist()
                for prefix, kind in (("word/", "docx"), ("xl/", "xlsx"), ("ppt/", "pptx")):
                    if any(name.startswith(prefix) for name in names):
                        return kind
        except zipfile.BadZipFile:
            pass
    return MIME_TYPES.get(mime)


def extract_office(content, kind, url):
    """Preserve structured locations and report failures while saving originals."""
    from rag_pdf.document_processing import extract_document, make_table
    from rag_pdf.models import PageText

    filename = unquote(Path(urlsplit(url).path).name) or f"document.{kind}"
    warnings, pages, tables, links = [], [], [], []
    try:
        if kind in {"docx", "xlsx", "pptx"}:
            document = extract_document(content, f"document.{kind}")
            pages, tables, warnings = (
                list(document.pages),
                list(document.tables),
                list(document.warnings),
            )
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                from lxml import etree

                for name in archive.namelist():
                    if name.endswith(".rels"):
                        tree = etree.fromstring(
                            archive.read(name),
                            parser=etree.XMLParser(resolve_entities=False, no_network=True),
                        )
                        links.extend(
                            tree.xpath(
                                "//*[local-name()='Relationship'][@TargetMode='External']/@Target"
                            )
                        )
        elif kind == "xls":
            import xlrd

            book = xlrd.open_workbook(file_contents=content, on_demand=True)
            try:
                for index, sheet in enumerate(book.sheets()):
                    if sheet.nrows * sheet.ncols > 500_000:
                        raise ValueError("Worksheet exceeds 500,000 cells.")
                    rows = [
                        [str(value) for value in sheet.row_values(i)] for i in range(sheet.nrows)
                    ]
                    pages.append(
                        PageText(
                            0, "\n".join(" | ".join(row) for row in rows), f"Worksheet {sheet.name}"
                        )
                    )
                    table = make_table(f"sheet-{index}", rows, f"Worksheet {sheet.name}")
                    if table:
                        tables.append(table)
            finally:
                book.release_resources()
        elif kind in {"doc", "ppt"}:
            converter = shutil.which("soffice") or shutil.which("libreoffice")
            windows_converter = Path("C:/Program Files/LibreOffice/program/soffice.exe")
            if not converter and windows_converter.is_file():
                converter = str(windows_converter)
            if not converter:
                raise ValueError("Legacy Office conversion needs LibreOffice; original preserved.")
            target = {"doc": "docx", "ppt": "pptx"}[kind]
            with tempfile.TemporaryDirectory(prefix="usek-convert-") as folder:
                root = Path(folder)
                source = root / f"document.{kind}"
                source.write_bytes(content)
                subprocess.run(
                    [
                        converter,
                        f"-env:UserInstallation={(root / 'profile').as_uri()}",
                        "--headless",
                        "--convert-to",
                        target,
                        "--outdir",
                        str(root),
                        str(source),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=120,
                )
                return extract_office((root / f"document.{target}").read_bytes(), target, url)
        elif kind in {"odt", "ods", "odp"}:
            from lxml import etree

            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if archive.getinfo("content.xml").file_size > 100 * 1024 * 1024:
                    raise ValueError("Expanded OpenDocument exceeds 100 MiB.")
                tree = etree.fromstring(
                    archive.read("content.xml"),
                    parser=etree.XMLParser(resolve_entities=False, no_network=True),
                )
                text = "\n".join(
                    " ".join(node.itertext())
                    for node in tree.xpath("//*[local-name()='p' or local-name()='h']")
                )
                links = tree.xpath("//@*[local-name()='href']")
                pages = [PageText(0, text, "Document text")]
                warnings.append("OpenDocument text extracted; original preserves full layout.")
        else:
            from charset_normalizer import from_bytes

            decoded = from_bytes(content).best()
            text = str(decoded) if decoded else content.decode("utf-8", errors="replace")
            if kind == "rtf":
                from striprtf.striprtf import rtf_to_text

                text = rtf_to_text(text)
            elif kind == "csv":
                rows = list(csv.reader(io.StringIO(text)))
                table = make_table("csv-1", rows, "CSV rows")
                if table:
                    tables.append(table)
            pages = [PageText(0, text, "Document text")]
    except Exception as exc:
        warnings.append(f"Extraction unavailable ({type(exc).__name__}: {exc}); original saved.")
    text = "\n\n".join([p.text for p in pages] + [table.render() for table in tables])
    links.extend(re.findall(r'https?://[^\s<>"\x27]+', text))
    return {
        "title": filename,
        "language": "und",
        "text": text,
        "text_available": bool(text.strip()),
        "page_count": max((p.page_number for p in pages), default=0),
        "sections": [asdict(page) for page in pages],
        "document_tables": [asdict(table) for table in tables],
        "links": list(dict.fromkeys(links)),
        "warnings": warnings,
    }

"""Redesigned USEK data discovery and Office crawl-to-index coverage."""

import io
import json

import pytest
from docx import Document
from openpyxl import Workbook
from pptx import Presentation
from test_pipeline import FakeEmbedder

from rag_pdf.config import ChunkConfig, Settings
from rag_pdf.crawl_core import CrawlStore, extract_html, normalize_url
from rag_pdf.crawl_formats import ASSET_HOST, document_type, extract_office
from rag_pdf.lexical import KeywordIndex
from rag_pdf.vector_store import create_store
from rag_pdf.website import index_website, load_crawl_dataset, official_source_url


def flight_page(payload):
    encoded = json.dumps([1, payload])
    return (
        "<html><title>Test</title><body><main></main><script>"
        f"self.__next_f.push({encoded})</script></body></html>"
    )


def test_flight_links_include_documents_and_nested_rich_text():
    asset = f"https://{ASSET_HOST}/stusekcontainer/global/document/guide.pdf"
    payload = "1:" + json.dumps(
        {
            "fileUrl": asset,
            "data": json.dumps(
                {
                    "body": ('<p>New admission requirements include a transcript.</p>'
                             '<a href="/apply">Apply</a>')
                }
            ),
        }
    )
    parsed, snapshot = extract_html(flight_page(payload), "https://www.usek.edu.lb/")
    assert asset in parsed["links"] and normalize_url(asset, "https://www.usek.edu.lb/")
    assert "https://www.usek.edu.lb/apply" in parsed["links"]
    assert "transcript" in parsed["text"]
    assert b"<script" not in snapshot
    assert official_source_url(asset) == asset
    assert normalize_url(f"https://{ASSET_HOST}/other-account/guide.pdf", asset) is None
    with pytest.raises(ValueError):
        official_source_url("https://other.blob.core.windows.net/stusekcontainer/a.pdf")


def test_split_flight_payload_and_streamed_html_outside_empty_main():
    payload = "1:" + json.dumps({"fileUrl": "/files/requirements.xlsx"})
    chunks = [payload[:20], payload[20:]]
    scripts = "".join(
        f"<script>self.__next_f.push({json.dumps([1, part])})</script>" for part in chunks
    )
    content = (
        '<html><main></main><div hidden id="S:0"><h1>New policy</h1><p>'
        + "Applications require transcripts and assessment by the admissions office. " * 5
        + "</p></div>"
        + scripts
        + "</html>"
    )
    parsed, _ = extract_html(content, "https://www.usek.edu.lb/")
    assert "transcripts" in parsed["text"]
    assert "https://www.usek.edu.lb/files/requirements.xlsx" in parsed["links"]


@pytest.mark.parametrize("kind", ["docx", "xlsx", "pptx"])
def test_office_documents_survive_crawl_export_import_with_locations(tmp_path, kind):
    stream = io.BytesIO()
    if kind == "docx":
        document = Document()
        document.add_heading("Application requirements", 1)
        document.add_paragraph("Applicants must submit transcripts.")
        document.save(stream)
    elif kind == "xlsx":
        book = Workbook()
        sheet = book.active
        sheet.title = "Requirements"
        sheet.append(["Document", "Count"])
        sheet.append(["Transcript", 1])
        sheet["A2"].hyperlink = "https://www.usek.edu.lb/admission"
        book.save(stream)
    else:
        document = Presentation()
        slide = document.slides.add_slide(document.slide_layouts[1])
        slide.shapes.title.text = "Application requirements"
        slide.placeholders[1].text = "Submit a transcript."
        document.save(stream)
    content = stream.getvalue()
    url = f"https://{ASSET_HOST}/stusekcontainer/global/document/requirements.{kind}"
    parsed = extract_office(content, kind, url)
    assert parsed["text_available"] and not parsed["warnings"]
    assert document_type("https://www.usek.edu.lb/download?id=7", content=content) == kind
    store = CrawlStore(tmp_path)
    store.enqueue(url)
    task = store.claim()
    store.save_document(task, url, content, kind, parsed)
    store.export()
    store.close()
    dataset = load_crawl_dataset(tmp_path)
    assert len(dataset.documents) == 1 and not dataset.issues
    document = dataset.documents[0]
    assert document.file_type == kind and document.source_url == url
    assert document.pages[0].location
    if kind == "xlsx":
        assert document.tables and "https://www.usek.edu.lb/admission" in parsed["links"]
    store = create_store("Chroma", tmp_path / "indexes")
    index = index_website(dataset, ChunkConfig(), FakeEmbedder(), store)
    hits = KeywordIndex(store.path / "keywords.sqlite3").search([index.index_id], "transcript", 3)
    assert hits and all(hit.source_url == url and hit.location for hit in hits)
    if hasattr(store, "close"):
        store.close()


def test_failed_office_extraction_is_archived_and_reported(tmp_path):
    url = "https://www.usek.edu.lb/files/broken.docx"
    parsed = extract_office(b"broken file", "docx", url)
    assert not parsed["text_available"] and parsed["warnings"]
    store = CrawlStore(tmp_path)
    store.enqueue(url)
    record = store.save_document(store.claim(), url, b"broken file", "docx", parsed)
    report = store.export()
    store.close()
    assert (tmp_path / record["raw_path"]).read_bytes() == b"broken file"
    assert report["states"]["no_text"] == 1


def test_configured_crawl_uses_a_separate_preparation_directory(tmp_path, monkeypatch):
    selected = tmp_path / "new-snapshot" / "crawl"
    monkeypatch.setenv("USEK_CRAWL_DIR", str(selected))
    monkeypatch.setenv("USEK_PREPARED_DIR", "")
    settings = Settings.from_env()
    assert settings.usek_source == selected
    assert settings.usek_package == selected.parent / "prepared"
    pinned = tmp_path / "pinned-package"
    monkeypatch.setenv("USEK_PREPARED_DIR", str(pinned))
    assert Settings.from_env().usek_package == pinned

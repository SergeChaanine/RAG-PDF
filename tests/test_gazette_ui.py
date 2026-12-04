"""Real Streamlit entry points and isolation of the three corpus modes."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from test_gazette import text_repo
from test_pipeline import FakeEmbedder

from rag_pdf.config import Settings
from rag_pdf.gazette import prepare_gazette

ROOT = Path(__file__).resolve().parents[1]


def settings(monkeypatch, root):
    monkeypatch.setattr(
        Settings, "from_env", classmethod(lambda cls: Settings(groq_api_key="", data_dir=root))
    )


def test_gazette_toggle_is_exclusive_and_upload_mode_still_available(tmp_path, monkeypatch):
    settings(monkeypatch, tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
    assert not app.exception and app.title[0].value == "Document RAG"
    app.toggle(key="gazette_chatbot_enabled").set_value(True).run()
    assert not app.exception and app.title[0].value == "Lebanon Official Gazette"
    assert not app.toggle(key="usek_chatbot_enabled").value
    assert "Prepare the gazette" in app.info[0].value
    app.toggle(key="usek_chatbot_enabled").set_value(True).run()
    assert not app.exception and app.title[0].value == "USEK Chatbot"
    assert not app.toggle(key="gazette_chatbot_enabled").value
    app.toggle(key="usek_chatbot_enabled").set_value(False).run()
    assert not app.exception and app.title[0].value == "Document RAG"


def test_dedicated_gazette_page_shows_coverage_without_loading_models(tmp_path, monkeypatch):
    settings(monkeypatch, tmp_path)
    package = prepare_gazette(text_repo(tmp_path), tmp_path / "gazette/2026", FakeEmbedder())
    from rag_pdf import gazette_ui

    monkeypatch.setattr(gazette_ui, "get_gazette_index", lambda *args: package)

    def fail(*_args):
        raise AssertionError("Query models should load only when the user asks a question")

    monkeypatch.setattr(gazette_ui, "get_gazette_chat", fail)
    app = AppTest.from_file(str(ROOT / "pages/2_Lebanon_Gazette.py")).run(timeout=30)
    assert not app.exception and app.title[0].value == "Lebanon Official Gazette"
    assert app.toggle(key="gazette_chatbot_enabled").value
    assert any("Partial gazette collection" in warning.value for warning in app.warning)
    assert app.metric[0].value == "3"
    assert app.chat_input[0].disabled


def test_multi_year_page_has_year_filter_and_separate_issue_scope(tmp_path, monkeypatch):
    from test_gazette_multiyear import archive_repo

    from rag_pdf import gazette_ui

    settings(monkeypatch, tmp_path)
    package = prepare_gazette([text_repo(tmp_path), archive_repo(tmp_path)],
                              tmp_path / "gazette/library", FakeEmbedder())
    monkeypatch.setattr(gazette_ui, "get_gazette_index", lambda *args: package)
    app = AppTest.from_file(str(ROOT / "pages/2_Lebanon_Gazette.py")).run(timeout=30)
    assert not app.exception
    assert app.selectbox(key="gazette_year").options == [
        "All indexed years", "2024", "2025", "2026"
    ]
    app.selectbox(key="gazette_year").set_value(2024).run(timeout=30)
    assert not app.exception and app.selectbox(key="gazette_issue_2024").options == [
        "All saved issues", "Issue 1"
    ]


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://www.pcm.gov.lb/archive/j2026/j1/doc45/1.gif", True),
        ("https://github.com/SergeChaanine/lebanese-official-gazette-2026", True),
        ("javascript:alert(1)", False),
        ("https://pcm.gov.lb.evil.test/file", False),
        ("https://user:password@www.pcm.gov.lb/file", False),
    ],
)
def test_citation_links_are_restricted_to_actual_source_hosts(url, expected):
    from rag_pdf.gazette_ui import safe_source_url

    assert bool(safe_source_url(url)) is expected


def test_historical_source_uses_saved_scan_and_omits_old_archive_link(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from PIL import Image

    from rag_pdf import gazette_ui

    pages = []
    for year, ocr_folder in [(2024, "ocr_nuqta"), (2025, "ocr")]:
        basename = f"{year}_issue001_part1_page00001"
        ocr_path = Path(str(year)) / ocr_folder / "issue001" / f"{basename}.txt"
        pages.append(
            {
                "page_id": str(year),
                "year": year,
                "source_kind": "local_ocr",
                "relative_path": ocr_path.as_posix(),
                "source_path": str(tmp_path / ocr_path),
                "image_url": f"http://www.pcm.gov.lb/archive/j{year}/j1/doc45/1.gif",
            }
        )
        if year == 2024:
            scan = tmp_path / "2024" / "original_scans" / "issue001" / f"{basename}.gif"
            scan.parent.mkdir(parents=True)
            Image.new("RGB", (2, 2)).save(scan)

    sources = [
        {
            "document_id": p["page_id"],
            "location": p["page_id"],
            "source_url": p["image_url"],
            "text": "Gazette OCR text.",
        }
        for p in pages
    ]
    monkeypatch.setattr(
        gazette_ui, "citation_fixture", (sources, SimpleNamespace(pages=dict(enumerate(pages)))),
        raising=False,
    )
    app = AppTest.from_string(
        "from rag_pdf.gazette_ui import citation_fixture, render_sources\n"
        "render_sources(*citation_fixture, turn=1)\n",
        default_timeout=30,
    ).run()
    assert not app.exception
    assert not app.get("link_button")
    assert [toggle.label for toggle in app.toggle] == ["View saved scan"]
    assert any("Original scan unavailable" in item.value for item in app.caption)
    app.toggle[0].set_value(True).run()
    assert not app.exception and len(app.get("image")) == 1


def test_reviewed_2025_page_uses_scan_from_exchange_manifest(tmp_path):
    import json

    from rag_pdf.gazette_scans import saved_scan

    archive = tmp_path / "2025"
    manifest = archive / "metadata" / "manifest.jsonl"
    manifest.parent.mkdir(parents=True)
    scan = archive / "original scans" / "issue_41" / "images" / "scan.png"
    scan.parent.mkdir(parents=True)
    scan.touch()
    manifest.write_text(
        json.dumps(
            {
                "ocr_file": "ocr/issue041/2025_issue041_part1_page02736.txt",
                "scan_file": scan.relative_to(archive).as_posix(),
                "scan_included": True,
            }
        ),
        encoding="utf-8",
    )
    ocr_path = Path("2025/ocr/issue041/reviewed/2025_issue041_part1_page02736_reviewed.txt")
    page = {
        "year": 2025,
        "source_kind": "local_ocr",
        "relative_path": ocr_path.as_posix(),
        "source_path": str(tmp_path / ocr_path),
    }
    assert saved_scan(page) == scan.resolve()

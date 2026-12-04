"""Historical archive import, year isolation, citations and cached-vector migration."""

import json
from unittest.mock import Mock

import pytest
from test_gazette import text_repo
from test_pipeline import FakeEmbedder

from rag_pdf.config import ChunkConfig
from rag_pdf.embedding_cache import EmbeddingCache
from rag_pdf.gazette import GAZETTE_NOT_FOUND, GazetteChat, prepare_gazette, read_corpus


def archive_repo(tmp_path):
    root = tmp_path / "historical"
    for year in (2024, 2025):
        folder = root / str(year)
        metadata = folder / "metadata/issues"
        metadata.mkdir(parents=True)
        pages = []
        for part in (1, 2):
            relative = f"{year}/ocr_text/issue001/{year}_issue001_part{part}_page00001.txt"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f"وزارة المالية مرسوم عام {year} الجزء {part} سلفة خزينة.", encoding="utf-8"
            )
            pages.append(
                {
                    "part": part,
                    "page": 1,
                    "text": relative,
                    "url": f"http://www.pcm.gov.lb/archive/j{year}/j1/doc{44 + part}/1.gif",
                }
            )
        issue = {
            "issue_id": "issue001",
            "number": 1,
            "suffix": "",
            "year": year,
            "date": f"{year}-01-04",
            "url": "http://www.pcm.gov.lb/arabic/subpg.aspx?pageid=1",
            "parts": {str(p): {"start": 1, "end": 1} for p in (1, 2)},
            "toc": [{"part": 1, "title": "An issue-level title has no page alignment"}],
            "pages": pages,
            "errors": [],
        }
        (metadata / "issue001.json").write_text(json.dumps(issue), encoding="utf-8")
        missing = {**issue, "number": 2, "issue_id": "issue002"}
        catalog = {
            "year": year,
            "complete": True,
            "issues": {"issue001": issue, "issue002": missing},
        }
        (folder / "metadata/issues_index.json").write_text(json.dumps(catalog), encoding="utf-8")
    return root


def test_all_years_parts_and_repeated_page_numbers_have_distinct_citations(tmp_path):
    historical = archive_repo(tmp_path)
    pages, _, coverage = read_corpus([text_repo(tmp_path), historical])
    assert coverage["years"] == [2024, 2025, 2026]
    assert len(pages) == 7 and len({p["page_id"] for p in pages}) == 7
    for page in pages:
        assert str(page["year"]) in page["filename"]
        if page["year"] != 2026:
            assert f"part {page['part']}" in page["location"]
            assert page["source_url"] == page["image_url"]
            assert page["text_sha256"] and page["source_kind"] == "local_ocr"
            assert "entry_titles" not in page  # A whole-issue TOC is not page evidence.
    assert coverage["by_year"]["2024"]["missing_regular_issues"] == [2]
    assert not coverage["complete"]


def test_archive_rejects_wrong_year_or_missing_page_reference(tmp_path):
    root = archive_repo(tmp_path)
    path = root / "2024/metadata/issues/issue001.json"
    value = json.loads(path.read_text())
    value["pages"].pop()
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="no matching source metadata"):
        read_corpus(root)


def test_overlapping_inputs_are_rejected_instead_of_double_counting(tmp_path):
    root = archive_repo(tmp_path)
    with pytest.raises(ValueError, match="Overlapping"):
        read_corpus([root, root / "2024"])


def test_year_and_issue_filters_apply_to_both_search_methods(tmp_path):
    embedder = FakeEmbedder()
    package = prepare_gazette(
        [text_repo(tmp_path), archive_repo(tmp_path)], tmp_path / "gazette/library", embedder
    )
    query = ["وزارة المالية"]
    for year in (2024, 2025, 2026):
        hits = package.search(query, embedder.embed_queries(query), issue=1, year=year)
        assert hits and all(f"Gazette {year}" in hit.filename for hit in hits)
        assert all(hit.matched_text for hit in hits)
    assert not package.search(query, embedder.embed_queries(query), year=2023)
    cross = package.search(query, embedder.embed_queries(query), year=(2024, 2025))
    assert {"2024", "2025"} == {hit.filename.split()[2] for hit in cross}


def test_legacy_embeddings_are_reused_in_the_combined_generation(tmp_path):
    legacy = text_repo(tmp_path)
    historical = archive_repo(tmp_path)
    embedder = FakeEmbedder()
    config = ChunkConfig(64, 20)
    old = tmp_path / "gazette/2026"
    prepare_gazette(legacy, old, embedder, config=config)
    original = embedder.embed_documents
    encoded = []

    def encode(texts):
        assert all("Official Gazette 2026" not in text for text in texts)
        encoded.extend(texts)
        return original(texts)

    embedder.embed_documents = encode
    combined = prepare_gazette(
        [legacy, historical],
        tmp_path / "gazette/library",
        embedder,
        config=config,
        reuse_caches=[old / "embedding_cache.sqlite3"],
    )
    assert encoded and combined.manifest["coverage"]["page_count"] == 7
    assert len(encoded) < len(combined.chunks)


def test_seed_cache_does_not_reuse_vectors_from_another_model(tmp_path):
    old = EmbeddingCache(tmp_path / "old.sqlite3", "other-model")
    old.put_many(["sample"], [[1, 0]])
    old.close()
    cache = EmbeddingCache(tmp_path / "new.sqlite3", "selected-model")
    cache.seed_from(tmp_path / "old.sqlite3")
    assert cache.get_many(["sample"]) == [None]
    cache.close()


def chat_fixture(tmp_path):
    embedder = FakeEmbedder()
    index = prepare_gazette(archive_repo(tmp_path), tmp_path / "gazette/library", embedder)
    model = Mock()
    model.prepare_search.side_effect = lambda question, *_: (question, (question,))
    model.answer.return_value = "Treasury advance. [Source 1]"
    return GazetteChat(index, embedder, model), model


@pytest.mark.parametrize(
    "question,year",
    [
        ("Summarize issue 1 of 2024", 2024),
        ("لخّص العدد 1 لعام ٢٠٢٥", 2025),
    ],
)
def test_question_year_scopes_retrieval_in_both_languages(tmp_path, question, year):
    chat, model = chat_fixture(tmp_path)
    answer = chat.answer(question)
    assert answer.sources and all(f"Gazette {year}" in hit.filename for hit in answer.sources)
    assert model.answer.call_args.kwargs["original_question"] == question


@pytest.mark.parametrize("question", ["Summarize issue 1", "لخص العدد ١"])
def test_repeated_issue_number_without_year_requests_clarification(tmp_path, question):
    chat, model = chat_fixture(tmp_path)
    answer = chat.answer(question)
    assert not answer.sources
    assert "year" in answer.text or "سنة" in answer.text
    model.answer.assert_not_called()


def test_comparison_can_retrieve_both_requested_publication_years(tmp_path):
    chat, _ = chat_fixture(tmp_path)
    answer = chat.answer("Compare issue 1 in 2024 and 2025")
    assert {hit.filename.split()[2] for hit in answer.sources} == {"2024", "2025"}


def test_missing_year_and_filter_conflict_do_not_use_another_year(tmp_path):
    chat, model = chat_fixture(tmp_path)
    assert chat.answer("What was published in 2023?").text == GAZETTE_NOT_FOUND
    answer = chat.answer("Summarize issue 1 of 2025", year=2024)
    assert "filter" in answer.text and not answer.sources
    model.answer.assert_not_called()


def test_decree_number_is_not_mistaken_for_a_publication_year(tmp_path):
    chat, model = chat_fixture(tmp_path)
    answer = chat.answer("What is decree 2024 about?")
    assert {hit.filename.split()[2] for hit in answer.sources} == {"2024", "2025"}
    model.answer.assert_called_once()


@pytest.mark.parametrize("question", [
    "What does the decree say about the budget for 2025?",
    "ما الأحكام المتعلقة بموازنة عام 2025؟",
])
def test_budget_year_does_not_implicitly_restrict_publication_year(tmp_path, question):
    chat, _ = chat_fixture(tmp_path)
    answer = chat.answer(question)
    assert {hit.filename.split()[2] for hit in answer.sources} == {"2024", "2025"}


@pytest.mark.parametrize(
    "question", ["What did decree 12805 grant?", "ما موضوع المرسوم رقم ١٢٨٠٥؟"]
)
def test_exact_instrument_heading_survives_a_misleading_reranker(tmp_path, question):
    source = archive_repo(tmp_path)
    page = source / "2024/ocr_text/issue001/2024_issue001_part1_page00001.txt"
    page.write_text("مرسوم رقم ١٢٨٠٥\nإعطاء رئاسة الجمهورية سلفة خزينة.", encoding="utf-8")
    model = FakeEmbedder()
    package = prepare_gazette(source, tmp_path / "gazette/library", model)

    class MisleadingReranker:
        def rank(self, question, hits):
            return [(hit, 1.0) for hit in reversed(hits)]

    hits = package.search([question], model.embed_queries([question]), year=2024,
                          reranker=MisleadingReranker())
    assert hits and "part 1, scan 1" in hits[0].location
    assert "١٢٨٠٥" in hits[0].text

"""Gazette snapshot integrity, resumable embeddings, filtering and bilingual answers."""

import json

import pytest
from test_pipeline import FakeEmbedder, WordTokenizer

from rag_pdf.config import ChunkConfig
from rag_pdf.gazette import (
    GAZETTE_NOT_FOUND_AR,
    GazetteChat,
    GazetteIndex,
    active_gazette,
    plan_chunks,
    prepare_gazette,
    read_corpus,
)
from rag_pdf.lexical import normalize
from rag_pdf.models import ChatTurn


def text_repo(tmp_path):
    root = tmp_path / "sources"
    records = [
        ("issue_001_2026-01-01", 1, "مرسوم رقم 2173 قبول هبة عينية من شركة ENB لصالح أمن الدولة."),
        ("issue_001_2026-01-01", 2, "المادة الثانية ينشر هذا المرسوم حيث تدعو الحاجة."),
        (
            "issue_004_supplement_1_2026-01-22",
            1,
            "وزارة المالية منحة مالية شهرية للمتقاعدين غير العسكريين.",
        ),
    ]
    for folder, page, text in records:
        path = root / folder / f"page_{page:04d}" / "content.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_import_preserves_issue_and_supplement_boundaries(tmp_path):
    root = text_repo(tmp_path)
    pages, fingerprint, coverage = read_corpus(root)
    assert len(pages) == 3 and len(fingerprint) == 64
    assert coverage["regular_issues"] == [1] and coverage["supplements"] == 1
    assert not coverage["complete"] and 46 in coverage["missing_regular_issues"]
    assert pages[1]["scan"] == 2 and pages[2]["supplement"] == "1"
    assert pages[0]["source_url"].endswith("issue_001_2026-01-01/page_0001/content.txt")
    chunks = plan_chunks(pages, WordTokenizer(), ChunkConfig(64, 20))
    assert all(chunk["tokens"] <= 64 for chunk in chunks)
    assert all("Issue" in chunk["text"] for chunk in chunks)
    assert {chunk["page"] for chunk in chunks} == {0, 1, 2}


def test_original_index_titles_and_partial_coverage_are_retained(tmp_path):
    root = text_repo(tmp_path)
    manifest = tmp_path / "ocr/2026/example/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "issue": {
                    "number": 1,
                    "supplement": "",
                    "published": "2026-01-01",
                    "url": "http://www.pcm.gov.lb/arabic/subpg.aspx?pageid=26725",
                },
                "discovery_complete": False,
                "pages": [
                    {
                        "sequence": n,
                        "image_url": f"http://www.pcm.gov.lb/archive/{n}.gif",
                        "entry_titles": ["مرسوم رقم 2173"],
                        "entry_urls": [],
                    }
                    for n in [1, 2, 3]
                ],
            }
        ),
        encoding="utf-8",
    )
    pages, _, coverage = read_corpus(root, ocr_dir=tmp_path / "ocr")
    assert pages[0]["entry_titles"] == ["مرسوم رقم 2173"]
    assert coverage["partial_issues"][0]["discovered_pages"] == 3
    assert not coverage["discovery_verified"]  # Supplement metadata was not supplied.


def test_persistent_index_resumes_without_reembedding_and_filters_issues(tmp_path):
    source = text_repo(tmp_path)
    embedder = FakeEmbedder()
    package = prepare_gazette(
        source, tmp_path / "gazette/2026", embedder, config=ChunkConfig(64, 20)
    )
    assert active_gazette(tmp_path) == package.path
    hits = package.search(["مرسوم ٢١٧٣"], embedder.embed_queries(["مرسوم ٢١٧٣"]))
    assert "2173" in hits[0].text and hits[0].source_url
    scoped = package.search(["وزارة المالية"], embedder.embed_queries(["وزارة المالية"]), issue=4)
    assert scoped and all("Issue 4" in source.filename for source in scoped)
    assert not package.search(["test"], [[0, 1]], issue=46)

    def fail(_):
        raise AssertionError("Saved embeddings must be reused")

    embedder.embed_documents = fail
    reused = prepare_gazette(
        source, tmp_path / "gazette/2026", embedder, config=ChunkConfig(64, 20)
    )
    assert reused.path == package.path
    assert normalize("رقم ٢١٧٣ و۲۱۷۳") == normalize("رقم 2173 و2173")


def test_changed_corpus_builds_new_generation_and_keeps_old_index_usable(tmp_path):
    source = text_repo(tmp_path)
    model = FakeEmbedder()
    first = prepare_gazette(source, tmp_path / "gazette/2026", model)
    path = source / "issue_001_2026-01-01/page_0002/content.txt"
    path.write_text("نص جديد مختلف عن الصفحة السابقة.", encoding="utf-8")
    second = prepare_gazette(source, tmp_path / "gazette/2026", model)
    assert first.path != second.path
    assert len(GazetteIndex(first.path).pages) == 3
    assert active_gazette(tmp_path) == second.path


def test_corrupt_vector_file_is_rejected(tmp_path):
    package = prepare_gazette(text_repo(tmp_path), tmp_path / "gazette/2026", FakeEmbedder())
    path = package.path / "corpus.sqlite3"
    with path.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        GazetteIndex(package.path)


def test_bilingual_query_planning_and_original_answer_language(tmp_path):
    model = FakeEmbedder()
    package = prepare_gazette(text_repo(tmp_path), tmp_path / "gazette/2026", model)

    class LanguageModel:
        def prepare_search(self, question, history, filenames):
            assert len(filenames) == 1  # Never send thousands of page filenames to translation.
            assert history == [ChatTurn("user", "Previous Arabic topic")]
            return "مرسوم رقم 2173", (question, "مرسوم رقم 2173")

        def answer(self, question, sources, *, original_question, visualization):
            assert self.evidence_domain == "gazette" and visualization == "off"
            assert original_question == "What does decree 2173 concern?"
            return "It concerns an in-kind donation. [Source 1]"

    chat = GazetteChat(package, model, LanguageModel())
    answer = chat.answer(
        "What does decree 2173 concern?", [ChatTurn("user", "Previous Arabic topic")]
    )
    assert answer.text.startswith("It concerns") and answer.sources


def test_empty_filtered_corpus_returns_arabic_without_calling_answer_model(tmp_path):
    model = FakeEmbedder()
    package = prepare_gazette(text_repo(tmp_path), tmp_path / "gazette/2026", model)

    class LanguageModel:
        def prepare_search(self, question, history, filenames):
            return question, (question,)

        def answer(self, *args, **kwargs):
            raise AssertionError("No model answer without evidence")

    answer = GazetteChat(package, model, LanguageModel()).answer("ما مضمون العدد؟", issue=46)
    assert answer.text == GAZETTE_NOT_FOUND_AR and not answer.sources


def test_partial_embedding_build_recovers_cached_batches_after_interruption(tmp_path):
    source = text_repo(tmp_path)
    # More than one durable 128-vector write batch, with distinct page headers.
    for number in range(3, 11):
        path = source / "issue_001_2026-01-01" / f"page_{number:04d}/content.txt"
        path.parent.mkdir(parents=True)
        path.write_text(" ".join(f"term{x}" for x in range(1000)), encoding="utf-8")

    class Interrupted(FakeEmbedder):
        calls = 0

        def embed_documents(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("Simulated interruption")
            return super().embed_documents(texts)

    output = tmp_path / "gazette/2026"
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        prepare_gazette(source, output, Interrupted(), config=ChunkConfig(64, 20))
    assert active_gazette(tmp_path) is None

    class Resumed(FakeEmbedder):
        encoded = 0

        def embed_documents(self, texts):
            self.encoded += len(texts)
            return super().embed_documents(texts)

    resumed = Resumed()
    ready = prepare_gazette(source, output, resumed, config=ChunkConfig(64, 20))
    assert resumed.encoded == len(ready.chunks) - 128
    assert active_gazette(tmp_path) == ready.path


def test_reranker_receives_arabic_translation_without_changing_answer_language(tmp_path):
    model = FakeEmbedder()
    package = prepare_gazette(text_repo(tmp_path), tmp_path / "gazette/2026", model)

    class Reranker:
        def rank(self, question, sources):
            assert question == "ما موضوع المرسوم؟"
            return [(source, 1.0) for source in sources]

    queries = ["What is the decree about?", "ما موضوع المرسوم؟"]
    results = package.search(queries, model.embed_queries(queries), reranker=Reranker())
    assert results and "multilingual reranker" in results[0].retrieval_method


def test_output_must_not_pollute_source_text_repository(tmp_path):
    source = text_repo(tmp_path)
    with pytest.raises(ValueError, match="outside the original"):
        prepare_gazette(source, source / "index", FakeEmbedder())
    assert not (source / "index").exists()


@pytest.mark.parametrize("question", ["What is in issue 46?", "ما مضمون العدد ٤٦؟"])
def test_explicit_missing_issue_is_not_answered_from_other_issues(tmp_path, question):
    from rag_pdf.gazette import GAZETTE_NOT_FOUND

    model = FakeEmbedder()
    package = prepare_gazette(text_repo(tmp_path), tmp_path / "gazette/2026", model)

    class LanguageModel:
        def prepare_search(self, question, history, filenames):
            return question, (question,)

        def answer(self, *args, **kwargs):
            raise AssertionError("A missing issue must not use another issue's passages")

    answer = GazetteChat(package, model, LanguageModel()).answer(question)
    assert answer.text in {GAZETTE_NOT_FOUND, GAZETTE_NOT_FOUND_AR}
    assert not answer.sources

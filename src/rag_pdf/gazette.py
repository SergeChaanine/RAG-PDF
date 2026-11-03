"""Versioned, resumable OCR corpus preparation and bilingual gazette retrieval."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import portalocker
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_pdf.config import ChunkConfig
from rag_pdf.embedding_cache import EmbeddingCache
from rag_pdf.lexical import STOP_WORDS, normalize
from rag_pdf.models import Answer, SearchResult

FORMAT_VERSION = 1
DATA_REPO = "https://github.com/SergeChaanine/lebanese-official-gazette-2026"
EMBEDDING_MODEL = "BAAI/bge-m3"
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
ISSUE_FOLDER = re.compile(r"issue_(\d{3})(?:_supplement_(\d+))?_(\d{4}-\d{2}-\d{2})$")
PAGE_FOLDER = re.compile(r"page_(\d{4})$")
GAZETTE_NOT_FOUND = "I could not find this information in the indexed 2026 gazette pages."
GAZETTE_NOT_FOUND_AR = (
    "لم أتمكن من العثور على هذه المعلومة في صفحات الجريدة الرسمية لعام 2026 المفهرسة."
)


def digest(value):
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * 2**attempt)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def default_source():
    configured = os.environ.get("GAZETTE_SOURCE_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    project = Path(__file__).resolve().parents[2]
    return project.parent.parent / "gazette-2026/lebanese-official-gazette-2026"


def clean_ocr(text):
    """Remove directional/control artifacts for indexing; never alter the source file."""
    return re.sub(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\x00]", "", text).strip()


def _original_metadata(ocr_dir):
    lookup, discovery = {}, {}
    if not ocr_dir:
        return lookup, discovery
    for path in sorted(Path(ocr_dir).glob("2026/*/manifest.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        issue = record["issue"]
        supplement = re.sub(r"\D", "", issue["supplement"]) or ("1" if issue["supplement"] else "")
        key = (issue["number"], supplement, issue["published"])
        discovery[key] = {
            "discovered_pages": len(record["pages"]),
            "discovery_complete": record["discovery_complete"],
        }
        for page in record["pages"]:
            lookup[(*key, page["sequence"])] = {
                "official_url": issue["url"],
                "image_url": page["image_url"],
                "entry_titles": page.get("entry_titles", []),
                "entry_urls": page.get("entry_urls", []),
            }
    return lookup, discovery


def read_corpus(source, *, ocr_dir=None):
    source = Path(source).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"Gazette text folder does not exist: {source}")
    import subprocess

    revision = "main"
    if (source / ".git").is_dir():
        revision = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=normal"],
            text=True,
        ).strip()
        if dirty:
            raise ValueError(
                "Commit the text repository changes before indexing an immutable snapshot."
            )
    metadata, discovery = _original_metadata(ocr_dir)
    pages, issues = [], []
    for directory in sorted(source.iterdir()):
        match = ISSUE_FOLDER.fullmatch(directory.name)
        if not directory.is_dir() or not match:
            continue
        number, supplement, published = int(match[1]), match[2] or "", match[3]
        if not published.startswith("2026-") or not 1 <= number <= 46:
            continue
        key = (number, supplement, published)
        saved = 0
        for path in sorted(directory.glob("page_*/content.txt")):
            page_match = PAGE_FOLDER.fullmatch(path.parent.name)
            if not page_match or path.is_symlink():
                raise ValueError(f"Invalid gazette page path: {path}")
            sequence = int(page_match[1])
            text = clean_ocr(path.read_text(encoding="utf-8"))
            if not text:
                raise ValueError(f"Empty gazette OCR page: {path}")
            relative = path.relative_to(source).as_posix()
            label = f"Official Gazette 2026 | Issue {number}"
            if supplement:
                label += f" supplement {supplement}"
            label += f" | {published}"
            pages.append(
                {
                    "page_id": digest(relative)[:32],
                    "issue": number,
                    "supplement": supplement,
                    "published": published,
                    "scan": sequence,
                    "filename": label,
                    "location": (
                        f"Issue {number}"
                        + (f" supplement {supplement}" if supplement else "")
                        + f", {published}, scan {sequence} (OCR)"
                    ),
                    "text": text,
                    "relative_path": relative,
                    "source_url": f"{DATA_REPO}/blob/{revision}/{relative}",
                    **metadata.get((*key, sequence), {}),
                }
            )
            saved += 1
        if saved:
            issues.append(
                {
                    "issue": number,
                    "supplement": supplement,
                    "published": published,
                    "saved_pages": saved,
                    **discovery.get(key, {}),
                }
            )
    if not pages:
        raise ValueError("No issue_XXX_YYYY-MM-DD/page_XXXX/content.txt gazette pages found.")
    fingerprint = digest(json.dumps(pages, sort_keys=True, ensure_ascii=False))
    regular = sorted({issue["issue"] for issue in issues if not issue["supplement"]})
    coverage = {
        "year": 2026,
        "page_count": len(pages),
        "issue_count": len(issues),
        "regular_issues": regular,
        "supplements": sum(bool(i["supplement"]) for i in issues),
        "missing_regular_issues": sorted(set(range(1, 47)) - set(regular)),
        "partial_issues": [
            i
            for i in issues
            if i.get("discovered_pages", i["saved_pages"]) > i["saved_pages"]
            or i.get("discovery_complete") is False
        ],
        "source_revision": revision,
        "source_repository": DATA_REPO,
        "discovery_verified": bool(discovery) and all("official_url" in page for page in pages),
    }
    coverage["complete"] = (
        not coverage["missing_regular_issues"]
        and not coverage["partial_issues"]
        and coverage["discovery_verified"]
    )
    return pages, fingerprint, coverage


def plan_chunks(pages, tokenizer, config):
    length = lambda text: len(tokenizer.encode(text, add_special_tokens=False))  # noqa: E731
    chunks = []
    for page_index, page in enumerate(pages):
        titles = " | ".join(page.get("entry_titles", []))[:350]
        header = page["filename"] + f" | scan {page['scan']}\n"
        if titles:
            header += "Official index entry titles: " + titles + "\n"
        available = config.size_tokens - length(header) - 8
        if available < 64:
            header = page["filename"] + f" | scan {page['scan']}\n"
            available = config.size_tokens - length(header) - 8
        if available < 16:
            raise ValueError("Gazette chunk size is too small for the issue/page context.")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=available,
            chunk_overlap=min(config.overlap_tokens, available // 3),
            length_function=length,
            separators=["\n\n", "\n", "؛ ", ". ", "؟ ", " ", ""],
            add_start_index=True,
        )
        for part in splitter.create_documents([page["text"]]):
            text = header + part.page_content
            if length(text) > config.size_tokens:
                raise ValueError("Gazette chunk exceeded its token budget; no text was truncated.")
            chunks.append(
                {
                    "chunk_id": digest(page["page_id"] + text)[:32],
                    "page": page_index,
                    "text": text,
                    "tokens": length(text),
                    "start": part.metadata.get("start_index", 0),
                }
            )
    return chunks


def active_gazette(data_dir):
    configured = os.environ.get("GAZETTE_INDEX_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    try:
        pointer = Path(data_dir) / "gazette/active.json"
        return Path(json.loads(pointer.read_text(encoding="utf-8"))["path"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def prepare_gazette(source, output, embedder, *, config=None, ocr_dir=None, progress=None):
    config = config or ChunkConfig(384, 20)
    root = Path(output).expanduser().resolve()
    if root.is_relative_to(Path(source).expanduser().resolve()):
        raise ValueError("Keep the search package outside the original text repository.")
    root.mkdir(parents=True, exist_ok=True)
    with portalocker.Lock(str(root / "prepare.lock"), timeout=1):
        pages, fingerprint, coverage = read_corpus(source, ocr_dir=ocr_dir)
        signature = {
            "format": FORMAT_VERSION,
            "corpus": fingerprint,
            "model": embedder.model_name,
            "chunk_config": asdict(config),
        }
        generation = root / digest(json.dumps(signature, sort_keys=True))[:20]
        generation.mkdir(exist_ok=True)
        manifest_path = generation / "manifest.json"
        if manifest_path.exists():
            prepared = GazetteIndex(generation)
            if prepared.manifest.get("reranker_model") != RERANKER_MODEL:
                prepared.manifest["reranker_model"] = RERANKER_MODEL
                write_json(manifest_path, prepared.manifest)
            write_json(root.parent / "active.json", {"path": str(generation), "updated_at": now()})
            return prepared
        started = time.monotonic()

        def report(stage, **values):
            record = {
                "stage": stage,
                "updated_at": now(),
                "elapsed_seconds": round(time.monotonic() - started, 1),
                **values,
            }
            write_json(root / "progress.json", record)
            if progress:
                progress(record)

        report("chunking", pages=len(pages))
        chunks = plan_chunks(pages, embedder.tokenizer, config)
        db_path = generation / "corpus.sqlite3"
        # The generation is not visible to readers until its ready manifest is published.
        with closing(sqlite3.connect(db_path)) as db, db:
            db.executescript(
                "DROP TABLE IF EXISTS pages; DROP TABLE IF EXISTS chunks; "
                "DROP TABLE IF EXISTS search; "
                "CREATE TABLE pages(id INTEGER PRIMARY KEY, metadata TEXT); "
                "CREATE TABLE chunks(id INTEGER PRIMARY KEY, page_id INTEGER, payload TEXT); "
                "CREATE VIRTUAL TABLE search USING fts5(body, tokenize='unicode61');"
            )
            db.executemany(
                "INSERT INTO pages VALUES (?,?)",
                ((i, json.dumps(page, ensure_ascii=False)) for i, page in enumerate(pages)),
            )
            db.executemany(
                "INSERT INTO chunks VALUES (?,?,?)",
                (
                    (i, chunk["page"], json.dumps(chunk, ensure_ascii=False))
                    for i, chunk in enumerate(chunks)
                ),
            )
            db.executemany(
                "INSERT INTO search(rowid,body) VALUES (?,?)",
                ((i + 1, normalize(chunk["text"])) for i, chunk in enumerate(chunks)),
            )
        cache = EmbeddingCache(root / "embedding_cache.sqlite3", embedder.model_name)
        matrix = None
        try:
            for offset in range(0, len(chunks), 128):
                batch = chunks[offset : offset + 128]
                texts = [chunk["text"] for chunk in batch]
                vectors = cache.get_many(texts)
                missing = list(
                    dict.fromkeys(t for t, v in zip(texts, vectors, strict=True) if v is None)
                )
                if missing:
                    fresh = embedder.embed_documents(missing)
                    cache.put_many(missing, fresh)
                    recovered = dict(zip(missing, fresh, strict=True))
                    vectors = [
                        recovered[t] if v is None else v
                        for t, v in zip(texts, vectors, strict=True)
                    ]
                array = np.asarray(vectors, dtype=np.float32)
                norms = np.linalg.norm(array, axis=1, keepdims=True)
                if not np.isfinite(array).all() or np.any(norms <= 0):
                    raise ValueError("Embedding model returned invalid vectors.")
                array /= norms
                if matrix is None:
                    matrix = np.lib.format.open_memmap(
                        generation / "vectors.npy",
                        mode="w+",
                        dtype=np.float32,
                        shape=(len(chunks), array.shape[1]),
                    )
                matrix[offset : offset + len(batch)] = array
                report(
                    "embedding",
                    done=offset + len(batch),
                    total=len(chunks),
                    cached=len(texts) - len(missing),
                    pages=len(pages),
                )
        finally:
            if matrix is not None:
                matrix.flush()
                del matrix
            cache.close()
        manifest = {
            "state": "ready",
            "format_version": FORMAT_VERSION,
            "created_at": now(),
            "signature": signature,
            "coverage": coverage,
            "embedding_model": embedder.model_name,
            "reranker_model": RERANKER_MODEL,
            "chunk_config": asdict(config),
            "chunk_count": len(chunks),
            "files": {
                name: file_hash(generation / name) for name in ("corpus.sqlite3", "vectors.npy")
            },
        }
        write_json(manifest_path, manifest)
        prepared = GazetteIndex(generation)
        write_json(root.parent / "active.json", {"path": str(generation), "updated_at": now()})
        report("ready", done=len(chunks), total=len(chunks), pages=len(pages))
        return prepared


class GazetteIndex:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        if (
            self.manifest.get("state") != "ready"
            or self.manifest.get("format_version") != FORMAT_VERSION
        ):
            raise ValueError("Gazette package is incomplete or incompatible; prepare it first.")
        for name, expected in self.manifest["files"].items():
            if (
                name not in {"corpus.sqlite3", "vectors.npy"}
                or file_hash(self.path / name) != expected
            ):
                raise ValueError("Gazette index integrity check failed.")
        self.vectors = np.load(self.path / "vectors.npy", mmap_mode="r", allow_pickle=False)
        with self.connect() as db:
            self.pages = {row[0]: json.loads(row[1]) for row in db.execute("SELECT * FROM pages")}
            self.chunks = [
                json.loads(row[0]) for row in db.execute("SELECT payload FROM chunks ORDER BY id")
            ]
            count = db.execute("SELECT count(*) FROM search").fetchone()[0]
        if (
            len(self.chunks) != self.manifest["chunk_count"]
            or count != len(self.chunks)
            or self.vectors.shape[0] != len(self.chunks)
            or len(self.pages) != self.manifest["coverage"]["page_count"]
        ):
            raise ValueError("Gazette vector, keyword, and page counts do not match.")

    def connect(self):
        return closing(
            sqlite3.connect((self.path / "corpus.sqlite3").as_uri() + "?mode=ro", uri=True)
        )

    def search(self, queries, embeddings, *, top_k=8, issue=None, reranker=None):
        if not 1 <= top_k <= 20:
            raise ValueError("Top K must be between 1 and 20.")
        scores = {}
        limit = 40
        eligible = np.asarray(
            [issue is None or self.pages[c["page"]]["issue"] == issue for c in self.chunks]
        )
        if not eligible.any():
            return ()
        for query, vector in zip(queries, embeddings, strict=True):
            vector = np.asarray(vector, dtype=np.float32)
            if vector.shape != (self.vectors.shape[1],) or not np.isfinite(vector).all():
                raise ValueError("Query embedding does not match this gazette index.")
            values = np.asarray(self.vectors @ (vector / max(np.linalg.norm(vector), 1e-12)))
            values[~eligible] = -np.inf
            order = np.argsort(-values)[: min(limit, int(eligible.sum()))]
            for rank, row in enumerate(order):
                scores[int(row)] = scores.get(int(row), 0) + 1 / (60 + rank)
            terms = list(dict.fromkeys(re.findall(r"[^\W_]+", normalize(query))))
            terms = [term for term in terms if term not in STOP_WORDS][:48]
            if terms:
                match = " OR ".join('"' + term + '"' for term in terms)
                with self.connect() as db:
                    rows = db.execute(
                        "SELECT rowid FROM search WHERE search MATCH ? "
                        "ORDER BY bm25(search) LIMIT 250",
                        (match,),
                    ).fetchall()
                accepted = [row[0] - 1 for row in rows if eligible[row[0] - 1]][:limit]
                for rank, row in enumerate(accepted):
                    scores[row] = scores.get(row, 0) + 1 / (60 + rank)
        order = sorted(scores, key=lambda row: (-scores[row], row))[:40]
        candidates = []
        for row in order:
            chunk = self.chunks[row]
            page = self.pages[chunk["page"]]
            candidates.append(
                SearchResult(
                    chunk["chunk_id"],
                    chunk["text"],
                    page["scan"],
                    row,
                    scores[row],
                    page["page_id"],
                    page["filename"],
                    page["location"],
                    retrieval_method="multilingual semantic + keyword (RRF)",
                    source_url=page["source_url"],
                )
            )
        if reranker and candidates:
            # The corpus is predominantly Arabic; reuse the Arabic retrieval
            # translation for ranking while retaining the original answer language.
            rerank_query = max(
                queries,
                key=lambda query: len(re.findall(r"[\u0621-\u064a]", query)),
            )
            candidates = [
                replace(hit, retrieval_method=hit.retrieval_method + " + multilingual reranker")
                for hit, _ in reranker.rank(rerank_query, candidates)
            ]
        # Parent page expansion gives whole clauses instead of isolated OCR fragments.
        selected, seen, used = [], set(), 0
        for hit in candidates:
            if hit.document_id in seen:
                continue
            page = self.pages[self.chunks[hit.chunk_index]["page"]]
            header = page["filename"] + "\n" + page["location"] + "\n"
            if page.get("entry_titles"):
                header += (
                    "Official index titles (navigation metadata): "
                    + " | ".join(page["entry_titles"])[:800]
                    + "\n"
                )
            text = header + page["text"]
            if len(text) > 6500:
                text = hit.text  # Keep the matched passage, not the start of a long page.
            if used + len(text) > 18000:
                continue
            selected.append(replace(hit, text=text, matched_text=hit.text))
            seen.add(hit.document_id)
            used += len(text)
            if len(selected) == top_k:
                break
        return tuple(selected)


class GazetteChat:
    def __init__(self, index, embedder, language_model, reranker=None):
        self.index, self.embedder = index, embedder
        self.language_model, self.reranker = language_model, reranker
        self._vectors = lru_cache(maxsize=128)(lambda queries: self.embedder.embed_queries(queries))

    def answer(self, question, history=(), *, top_k=8, issue=None):
        from rag_pdf.llm import _text_language

        if not question.strip() or len(question) > 4000:
            raise ValueError("Enter a question between 1 and 4,000 characters.")
        standalone, queries = self.language_model.prepare_search(
            question,
            history,
            ("Lebanese Official Gazette 2026",),
        )
        if standalone.startswith("CLARIFY:"):
            return Answer(standalone.removeprefix("CLARIFY:").strip(), "")
        if issue is None:
            explicit = set(
                int(number)
                for number in re.findall(
                    r"(?:\bissue(?:\s+(?:number|no\.?))?|العدد)\s*(?:رقم\s*)?[:#]?\s*(\d{1,3})\b",
                    normalize(standalone),
                )
            )
            if len(explicit) == 1:
                issue = explicit.pop()
        not_found = (
            GAZETTE_NOT_FOUND_AR if _text_language(question) == "Arabic" else GAZETTE_NOT_FOUND
        )
        if issue is not None and not any(
            page["issue"] == issue for page in self.index.pages.values()
        ):
            return Answer(not_found, standalone)
        queries = tuple(dict.fromkeys([standalone, *queries]))
        sources = self.index.search(
            queries, self._vectors(queries), top_k=top_k, issue=issue, reranker=self.reranker
        )
        if not sources:
            return Answer(not_found, standalone)
        self.language_model.evidence_domain = "gazette"
        text = self.language_model.answer(
            standalone, sources, original_question=question, visualization="off"
        )
        count = getattr(self.language_model, "last_source_count", None)
        if isinstance(count, int):
            sources = sources[:count]
        if text.strip() in {GAZETTE_NOT_FOUND, GAZETTE_NOT_FOUND_AR}:
            return Answer(text, standalone)
        return Answer(text, standalone, sources)

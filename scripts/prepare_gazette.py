"""Prepare saved gazette years for local bilingual RAG; resume cached embeddings."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dotenv import load_dotenv  # noqa: E402

from rag_pdf.config import ChunkConfig, Settings  # noqa: E402
from rag_pdf.embeddings import LocalEmbeddingModel  # noqa: E402
from rag_pdf.gazette import (  # noqa: E402
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    GazetteIndex,
    active_gazette,
    default_sources,
    now,
    prepare_gazette,
    write_json,
)
from rag_pdf.reranking import LocalReranker  # noqa: E402


def main(argv=None):
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, action="append", help="Repeat for multiple archives."
    )
    parser.add_argument("--output", type=Path, default=settings.data_dir / "gazette/library")
    parser.add_argument("--reuse-cache", type=Path, action="append")
    parser.add_argument(
        "--ocr-dir", type=Path, default=(Path(os.environ.get("TEMP", ".")) / "lebanon-gazette-2026")
    )
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--device", default=settings.embedding_device)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=384)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        path = active_gazette(settings.data_dir)
        if not path:
            parser.error("No completed gazette index is active. Run preparation first.")
        package = GazetteIndex(path)
    else:
        print(f"Preparing multilingual reranker {RERANKER_MODEL}...", flush=True)
        reranker = LocalReranker(RERANKER_MODEL, device="cpu")
        del reranker
        print(f"Loading {args.embedding_model} on {args.device}...", flush=True)
        model = LocalEmbeddingModel(args.embedding_model, args.device, args.batch_size)
        print(f"Embedding device: {model.device_label}", flush=True)
        package = prepare_gazette(
            args.source or default_sources(settings.data_dir),
            args.output,
            model,
            config=ChunkConfig(args.chunk_size, args.overlap),
            ocr_dir=args.ocr_dir if args.ocr_dir.is_dir() else None,
            progress=lambda record: print(json.dumps(record, ensure_ascii=False), flush=True),
            reuse_caches=args.reuse_cache or [
                settings.data_dir / "gazette/2026/embedding_cache.sqlite3"
            ],
        )
        write_json(settings.data_dir / "gazette/sources.json", {
            "sources": [item["path"] for item in package.manifest["coverage"]["sources"]],
            "updated_at": now(),
        })
    print(
        json.dumps(
            {
                "ready": True,
                "path": str(package.path),
                "chunks": len(package.chunks),
                "coverage": package.manifest["coverage"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Crawl a versioned USEK snapshot, prepare a checkpoint, then publish its final index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import portalocker  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from rag_pdf.config import Settings  # noqa: E402
from rag_pdf.crawl_core import utc_now, write_json  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SEEDS = [
    "https://www.usek.edu.lb/",
    "https://www.usek.edu.lb/discover",
    "https://www.usek.edu.lb/usek-documents",
    "https://www.usek.edu.lb/admission",
    "https://www.usek.edu.lb/academics/programs",
    "https://www.usek.edu.lb/students/academic-calendar",
]


def queue_status(crawl):
    database = Path(crawl) / "crawl.sqlite3"
    if not database.is_file():
        return {}
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=10) as connection:
        return dict(connection.execute("SELECT state,COUNT(*) FROM urls GROUP BY state"))


def freeze_export(crawl, snapshots):
    """Copy one atomic export and exactly its referenced assets into immutable input."""
    content = (crawl / "documents.jsonl").read_bytes()
    fingerprint = hashlib.sha256(content).hexdigest()
    target = snapshots / fingerprint[:16]
    marker = target / "snapshot.json"
    if marker.is_file():
        return target
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    for line in content.decode("utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        for key in ("raw_path", "original_path"):
            if not record.get(key):
                continue
            relative = Path(record[key])
            source = (crawl / relative).resolve()
            if relative.is_absolute() or not source.is_relative_to(crawl.resolve()):
                raise ValueError("Export asset escapes crawl directory.")
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copy2(source, destination)
        count += 1
    (target / "documents.jsonl").write_bytes(content)
    report = json.loads((crawl / "report.json").read_text("utf-8"))
    report["origin_crawl"] = str(crawl.resolve())
    write_json(target / "report.json", report)
    write_json(
        marker,
        {
            "created_at": utc_now(),
            "origin_crawl": str(crawl.resolve()),
            "sha256": fingerprint,
            "records": count,
        },
    )
    return target


def main(argv=None):
    load_dotenv(REPO / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Versioned refresh directory.")
    parser.add_argument("--initial-pages", type=int, default=60)
    parser.add_argument("--delay", type=float, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--status", action="store_true")
    options = parser.parse_args(argv)
    root = options.output.resolve()
    state_path = root / "refresh.json"
    if options.status:
        state = json.loads(state_path.read_text("utf-8")) if state_path.is_file() else {}
        state["live_states"] = queue_status(root / "crawl")
        print(json.dumps(state, indent=2))
        return 0
    if options.initial_pages < 1 or options.delay < 0:
        parser.error("Initial page count must be positive; delay must be nonnegative.")
    root.mkdir(parents=True, exist_ok=True)
    settings = Settings.from_env()
    crawl = root / "crawl"
    state = {
        "created_at": utc_now(),
        "pid": os.getpid(),
        "crawl_dir": str(crawl),
        "seeds": SEEDS,
        "repo": str(REPO),
    }
    if state_path.is_file():
        state = {**json.loads(state_path.read_text("utf-8")), **state}

    def update(stage, **values):
        state.update(stage=stage, updated_at=utc_now(), **values)
        state["states"] = queue_status(crawl)
        write_json(state_path, state)
        print(json.dumps({"stage": stage, **values, "states": state["states"]}), flush=True)

    def crawl_command(limit):
        command = [
            sys.executable,
            "-u",
            str(REPO / "scripts/crawl_usek.py"),
            "--output",
            str(crawl),
            "--depth",
            "0",
            "--max-pages",
            str(limit),
            "--delay",
            str(options.delay),
            "--include-sitemap",
            "--include-subdomains",
        ]
        for seed in SEEDS:
            command += ["--start-url", seed]
        return command

    def start_crawler(limit):
        log = (root / "crawler-output.log").open("a", encoding="utf-8")
        try:
            child = subprocess.Popen(
                crawl_command(limit), cwd=REPO, stdout=log, stderr=subprocess.STDOUT
            )
        finally:
            log.close()
        return child

    def wait_crawler(child, stage):
        while child.poll() is None:
            update(stage, crawler_pid=child.pid)
            time.sleep(10)
        if child.returncode:
            raise RuntimeError(f"Crawler exited with {child.returncode}; see crawler-output.log.")

    def prepare(snapshot, label):
        package = root / "packages" / snapshot.name
        update(f"indexing_{label}", snapshot=str(snapshot), preparing_package=str(package))
        with (root / f"prepare-{snapshot.name}.log").open("a", encoding="utf-8") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(REPO / "scripts/prepare_usek.py"),
                    "--crawl-dir",
                    str(snapshot),
                    "--output",
                    str(package),
                    "--device",
                    options.device,
                    "--batch-size",
                    "16",
                ],
                cwd=REPO,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        while child.poll() is None:
            update(f"indexing_{label}", preparation_pid=child.pid)
            time.sleep(10)
        if child.returncode:
            raise RuntimeError(f"Index preparation failed; see prepare-{snapshot.name}.log.")
        update(f"{label}_ready", active_package=str(package))
        return package

    child = None
    try:
        with portalocker.Lock(str(root / "refresh.lock"), mode="a", timeout=1):
            # Back up the prior selection once; publish only verified completed packages.
            pointer = settings.data_dir / "presentations" / "active.json"
            backup = root / "previous-active-package.json"
            if pointer.is_file() and not backup.exists():
                shutil.copy2(pointer, backup)
            if not state.get("checkpoint_complete"):
                update("initial_crawl")
                child = start_crawler(options.initial_pages)
                wait_crawler(child, "initial_crawl")
                snapshot = freeze_export(crawl, root / "checkpoints")
                # Continue discovery while the GPU builds a usable, frozen checkpoint.
                child = start_crawler(0)
                update("full_crawl", crawler_pid=child.pid)
                prepare(snapshot, "checkpoint")
                update("full_crawl", checkpoint_complete=True)
            else:
                child = start_crawler(0)
            while True:
                wait_crawler(child, "full_crawl")
                pause = crawl / "resume_after.json"
                if pause.is_file():
                    resume_epoch = json.loads(pause.read_text("utf-8"))["not_before_epoch"]
                    remaining = resume_epoch - time.time()
                    if remaining > 0:
                        update("server_pause", resume_after_seconds=round(remaining))
                        time.sleep(min(remaining + 1, 60))
                        continue
                if queue_status(crawl).get("queued", 0):
                    update("resuming_crawl")
                    child = start_crawler(0)
                else:
                    break
            snapshot = freeze_export(crawl, root / "checkpoints")
            package = prepare(snapshot, "final")
            update("ready", active_package=str(package), finished_at=utc_now())
            return 0
    except portalocker.exceptions.LockException:
        print("Another refresh worker is already running for this output directory.",
              file=sys.stderr)
        return 2
    except Exception as exc:
        update("failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if child and child.poll() is None:
            child.terminate()


if __name__ == "__main__":
    raise SystemExit(main())

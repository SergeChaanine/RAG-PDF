"""Offline tests for the real archive layout, completeness, and safe resumption."""

import contextlib
import io
import json
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from PIL import Image

from rag_pdf import gazette_ocr as gazette


def scan_entry(start=1, current=1, end=2):
    # Structure observed at /archive/j2026/j1/wfm/m2173.htm.
    return f"""<html><head><meta http-equiv=Content-Type
        content="text/html; charset=windows-1256"><script>
        var pagestart={start}; var pagecur={current}; var pageend={end};
        </script><script src="fct.js"></script></head><body>
        <a href="#" onclick="gonext()">next</a>
        <img name="pagen" src="../doc45/{current}.gif"></body></html>""".encode()


def test_discover_issues_includes_unclickable_current_and_supplements():
    document = """<html><head><title>عدد 1 تاريخ 1-1-2026</title></head>
        <body><a href="javascript:;">عدد 1 تاريخ 1-1-2026</a>
        <a href="/arabic/subpg.aspx?pageid=26733">عدد 2 تاريخ 8-1-2026</a>
        <a href="/arabic/subpg.aspx?pageid=26733">عدد 2 تاريخ 8-1-2026</a>
        <a href="/arabic/subpg.aspx?pageid=26762">عدد 4م تاريخ 22-1-2026</a>
        <a href="/arabic/subpg.aspx?pageid=99">عدد 1 تاريخ 1-1-2025</a>
        <a href="https://evil.test/arabic/subpg.aspx?pageid=3">عدد 3 تاريخ 15-1-2026</a>
        </body></html>""".encode()
    issues = gazette.discover_issues(document)
    assert [issue.number for issue in issues] == [1, 2, 4]
    assert issues[0].url == gazette.START_URL
    assert issues[-1].supplement == "م"
    assert "supplement" in issues[-1].folder
    arabic = gazette.issue_from_label("عدد ١٠ م٢ تاريخ ٢٠٢٦-٢-٢٧", "http://x", 2026)
    assert arabic.number == 10 and arabic.published == "2026-02-27"
    assert arabic.supplement == "م2"


def test_expand_actual_javascript_pagination_and_numeric_order():
    entry = "http://www.pcm.gov.lb/archive/j2026/j1/wfm/m2173.htm"
    assert gazette.image_links(scan_entry(1, 1, 3), entry) == [
        f"http://www.pcm.gov.lb/archive/j2026/j1/doc45/{n}.gif" for n in range(1, 4)
    ]
    assert gazette.image_links(scan_entry(8, 9, 10), entry)[0].endswith("/8.gif")
    paths = [entry.replace("m2173.htm", f"{n}.gif") for n in [10, 2, 1]]
    assert [p.rsplit("/", 1)[-1] for p in sorted(paths, key=gazette.natural_key)] == [
        "1.gif",
        "2.gif",
        "10.gif",
    ]
    with pytest.raises(gazette.GazetteError, match="Invalid image page range"):
        gazette.image_links(scan_entry(3, 3, 1), entry)
    with pytest.raises(gazette.GazetteError, match="No scan images"):
        gazette.image_links(b"<html><body>no scans here</body></html>", entry)
    assert gazette.scoped_url("javascript:alert(1)", entry) is None
    assert gazette.scoped_url("https://pcm.gov.lb/archive/x.gif#top", entry) == (
        "http://www.pcm.gov.lb/archive/x.gif"
    )


@pytest.fixture
def archive():
    hits = Counter()
    state = {
        "block": False,
        "bad_image": False,
        "broken_entry": False,
        "temporary_404": 0,
        "temporary_blocks": 0,
        "captcha": False,
        "forbidden": False,
        "entry_block": False,
        "rate_limit": 0,
        "outage_count": 0,
        "outage_status": 404,
    }
    image = io.BytesIO()
    Image.new("RGB", (50, 80), "white").save(image, format="GIF")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits[self.path] += 1
            status, content_type = 200, "text/html; charset=utf-8"
            retry_after = None
            if state["outage_count"]:
                state["outage_count"] -= 1
                status = state["outage_status"]
                content = (
                    b"<div>You have reached OMSAR: The Website requested is not "
                    b"available at this moment. Please Try Again Later!</div>"
                )
            elif state["temporary_404"]:
                state["temporary_404"] -= 1
                status, content = 404, b"not found"
            elif (
                state["block"]
                or state["temporary_blocks"]
                or state["forbidden"]
                or (state["entry_block"] and self.path.endswith("two.htm"))
            ):
                if state["temporary_blocks"]:
                    state["temporary_blocks"] -= 1
                if state["forbidden"]:
                    status = 403
                content = b"<html>The requested URL was rejected. Your support ID is 123.</html>"
            elif state["captcha"]:
                content = b"<html>Verify you are human. CAPTCHA required.</html>"
            elif state["rate_limit"]:
                state["rate_limit"] -= 1
                status, content, retry_after = 429, b"<html>Too many requests</html>", "180"
            elif self.path.startswith("/arabic/subpg.aspx"):
                content = """<html><h1>عدد 1 تاريخ 1-1-2026</h1>
                    <div id="contentToEnalrge">
                    <a href="/archive/j2026/j1/wfm/one.htm">first decree</a>
                    <a href="/archive/j2026/j1/wfm/two.htm">second decree</a>
                    </div></html>""".encode()
            elif self.path.endswith("one.htm"):
                content = scan_entry()
            elif self.path.endswith("two.htm"):
                content = (
                    b"<html>no images</html>" if state["broken_entry"] else scan_entry(2, 2, 3)
                )
            elif self.path.endswith(".gif"):
                content_type = "image/gif"
                content = b"<html>not a scan</html>" if state["bad_image"] else image.getvalue()
            else:
                status, content = 404, b"not found"
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if retry_after:
                self.send_header("Retry-After", retry_after)
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", hits, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class FakeOCR:
    calls = 0
    fail_once = False
    settings = {"engine": "offline-test", "languages": "ara"}

    def __init__(self, _args):
        pass

    def extract(self, _source):
        FakeOCR.calls += 1
        if FakeOCR.fail_once:
            FakeOCR.fail_once = False
            raise gazette.GazetteError("temporary OCR failure")
        return "النص العربي المستخرج من الصفحة الرسمية\n", {
            "warnings": [],
            "settings": self.settings,
            "mean_word_confidence": 90,
        }


def run_args(tmp_path, base, *extra):
    return gazette.parser().parse_args(
        [
            "--output",
            str(tmp_path),
            "--start-url",
            base + "/arabic/subpg.aspx?pageid=1",
            "--max-issue",
            "1",
            "--delay",
            "0",
            *extra,
        ]
    )


def test_real_http_pipeline_deduplicates_resumes_and_recovers_failure(
    archive, tmp_path, monkeypatch
):
    base, hits, _state = archive
    monkeypatch.setattr(gazette, "TesseractOCR", FakeOCR)
    FakeOCR.calls, FakeOCR.fail_once = 0, True
    args = run_args(tmp_path, base)
    assert gazette.run(args) == 2
    assert (
        json.loads((tmp_path / "run_report.json").read_text(encoding="utf-8"))["complete"] is False
    )
    assert FakeOCR.calls == 3  # Three unique scans, despite overlapping article ranges.
    first_hits = hits.copy()
    assert gazette.run(args) == 0
    assert FakeOCR.calls == 4  # Only the failed OCR is retried; its download was retained.
    assert hits == first_hits
    report = json.loads((tmp_path / "run_report.json").read_text(encoding="utf-8"))
    assert report["complete"] and report["exported_pages"] == 3
    records = [
        json.loads(line)
        for line in (tmp_path / "gazette_2026_pages.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 3
    assert len(records[1]["entry_urls"]) == 2
    assert "النص العربي" in records[0]["text"]
    assert all(record["image_sha256"] and record["text_sha256"] for record in records)
    assert gazette.run(run_args(tmp_path, base, "--limit-pages", "1")) == 0
    assert (
        len((tmp_path / "gazette_2026_pages.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    )
    assert FakeOCR.calls == 4


def test_sample_does_not_claim_full_completion(archive, tmp_path, monkeypatch):
    base, _hits, _state = archive
    monkeypatch.setattr(gazette, "TesseractOCR", FakeOCR)
    FakeOCR.calls, FakeOCR.fail_once = 0, False
    assert gazette.run(run_args(tmp_path, base, "--limit-pages", "1")) == 0
    report = json.loads((tmp_path / "run_report.json").read_text(encoding="utf-8"))
    assert report["sample_run"] and not report["complete"]
    assert report["exported_pages"] == 1
    assert gazette.run(run_args(tmp_path, base)) == 0
    assert (
        json.loads((tmp_path / "run_report.json").read_text(encoding="utf-8"))["exported_pages"]
        == 3
    )


@pytest.mark.parametrize("failure", ["bad_image", "broken_entry"])
def test_invalid_scan_or_missing_entry_never_marks_issue_complete(
    archive,
    tmp_path,
    monkeypatch,
    failure,
):
    base, _hits, state = archive
    state[failure] = True
    monkeypatch.setattr(gazette, "TesseractOCR", FakeOCR)
    FakeOCR.calls, FakeOCR.fail_once = 0, False
    assert gazette.run(run_args(tmp_path, base)) == 2
    report = json.loads((tmp_path / "run_report.json").read_text(encoding="utf-8"))
    assert not report["complete"]
    assert not report["issues"][0]["complete"]


def test_http_200_block_page_stops_without_fake_success(archive, tmp_path):
    base, hits, state = archive
    state["block"] = True
    assert gazette.run(run_args(tmp_path, base, "--block-retries", "0")) == 130
    assert sum(hits.values()) == 1
    report = json.loads((tmp_path / "run_report.json").read_text(encoding="utf-8"))
    assert report["interrupted"] and not report["complete"]
    assert not list(tmp_path.rglob("pages/*.txt"))


def test_ocr_setting_changes_invalidate_saved_text(archive, tmp_path, monkeypatch):
    base, _hits, _state = archive
    monkeypatch.setattr(gazette, "TesseractOCR", FakeOCR)
    FakeOCR.calls, FakeOCR.fail_once = 0, False
    assert gazette.run(run_args(tmp_path, base)) == 0
    monkeypatch.setattr(FakeOCR, "settings", {"engine": "new-ocr-model", "languages": "ara"})
    assert gazette.run(run_args(tmp_path, base)) == 0
    assert FakeOCR.calls == 6


def test_mutated_text_is_reprocessed(archive, tmp_path, monkeypatch):
    base, _hits, _state = archive
    monkeypatch.setattr(gazette, "TesseractOCR", FakeOCR)
    FakeOCR.calls, FakeOCR.fail_once = 0, False
    assert gazette.run(run_args(tmp_path, base)) == 0
    page = next(tmp_path.rglob("pages/*.txt"))
    page.write_text("corrupted text", encoding="utf-8")
    assert gazette.run(run_args(tmp_path, base)) == 0
    assert FakeOCR.calls == 4


def test_cli_rejects_bad_limits_before_network(tmp_path):
    with contextlib.suppress(FileNotFoundError):
        (tmp_path / "run_report.json").unlink()
    assert gazette.main(["--output", str(tmp_path), "--limit-pages", "0"]) == 1
    assert not (tmp_path / "run_report.json").exists()


def test_temporary_404_then_block_recovers_without_caching_block_page(
    archive,
    tmp_path,
    monkeypatch,
):
    base, hits, state = archive
    state["temporary_404"], state["temporary_blocks"] = 1, 1
    pauses = []
    monkeypatch.setattr(gazette.time, "sleep", pauses.append)
    assert gazette.run(run_args(tmp_path, base, "--list-issues")) == 0
    assert sum(hits.values()) == 3
    assert 2 in pauses and 60 in pauses
    cached = list((tmp_path / ".cache/html").glob("*.html"))
    assert len(cached) == 1 and b"contentToEnalrge" in cached[0].read_bytes()
    responses = list((tmp_path / ".cache/responses").glob("*.html"))
    assert len(responses) == 1 and b"rejected" in responses[0].read_bytes()


def test_persistent_temporary_block_has_bounded_cooldown_retries(archive, tmp_path, monkeypatch):
    base, hits, state = archive
    state["block"] = True
    pauses = []
    monkeypatch.setattr(gazette.time, "sleep", pauses.append)
    assert gazette.run(run_args(tmp_path, base)) == 130
    assert sum(hits.values()) == 3
    assert 60 in pauses and 120 in pauses
    assert len(list((tmp_path / ".cache/responses").glob("*.html"))) == 3
    assert not list((tmp_path / ".cache/html").glob("*.html"))


@pytest.mark.parametrize("challenge", ["captcha", "forbidden"])
def test_manual_challenges_stop_without_automatic_retries(
    archive, tmp_path, monkeypatch, challenge
):
    base, hits, state = archive
    state[challenge] = True
    pauses = []
    monkeypatch.setattr(gazette.time, "sleep", pauses.append)
    assert gazette.run(run_args(tmp_path, base)) == 130
    assert sum(hits.values()) == 1
    assert not any(pause >= 30 for pause in pauses)


def test_rate_limit_honors_server_retry_after(archive, tmp_path, monkeypatch):
    base, hits, state = archive
    state["rate_limit"] = 1
    pauses = []
    monkeypatch.setattr(gazette.time, "sleep", pauses.append)
    assert gazette.run(run_args(tmp_path, base, "--list-issues")) == 0
    assert sum(hits.values()) == 2 and 180 in pauses


def test_retry_after_http_dates_and_invalid_values(monkeypatch):
    monkeypatch.setattr(gazette.time, "time", lambda: 0)
    assert gazette.Downloader.retry_delay({"Retry-After": "180"}, 60) == 180
    assert (
        gazette.Downloader.retry_delay({"Retry-After": "Thu, 01 Jan 1970 00:02:00 GMT"}, 60) == 120
    )
    assert (
        gazette.Downloader.retry_delay({"Retry-After": "Thu, 01 Jan 1970 00:00:00 GMT"}, 60) == 60
    )
    assert gazette.Downloader.retry_delay({"Retry-After": "invalid"}, 60) == 60


def test_permanent_404_is_reported_after_bounded_retries(archive, tmp_path, monkeypatch):
    base, hits, _state = archive
    pauses = []
    monkeypatch.setattr(gazette.time, "sleep", pauses.append)
    downloader = gazette.Downloader(tmp_path / ".cache", run_args(tmp_path, base, "--retries", "2"))
    try:
        with pytest.raises(gazette.GazetteError, match="HTTP 404"):
            downloader.get(base + "/missing")
    finally:
        downloader.close()
    assert hits["/missing"] == 3
    assert len(list((tmp_path / ".cache/responses").glob("*.html"))) == 1


def test_discovery_checkpoint_survives_block_at_later_entry(archive, tmp_path, monkeypatch):
    base, _hits, state = archive
    state["entry_block"] = True
    monkeypatch.setattr(gazette, "TesseractOCR", FakeOCR)
    assert gazette.run(run_args(tmp_path, base, "--block-retries", "0")) == 130
    manifest = json.loads(next(tmp_path.glob("2026/*/manifest.json")).read_text(encoding="utf-8"))
    assert len(manifest["pages"]) == 2 and not manifest["discovery_complete"]
    assert manifest["errors"][0]["entry_url"].endswith("two.htm")


@pytest.mark.parametrize("status", [200, 404])
def test_gateway_outage_uses_cooldown_and_recovers_without_caching_error(
    archive,
    tmp_path,
    monkeypatch,
    status,
):
    base, hits, state = archive
    state["outage_count"], state["outage_status"] = 1, status
    pauses = []
    monkeypatch.setattr(gazette.time, "sleep", pauses.append)
    assert gazette.run(run_args(tmp_path, base, "--list-issues")) == 0
    assert sum(hits.values()) == 2 and 60 in pauses
    assert len(list((tmp_path / ".cache/responses").glob("*.html"))) == 1
    cached = next((tmp_path / ".cache/html").glob("*.html")).read_bytes()
    assert b"OMSAR" not in cached and b"contentToEnalrge" in cached


def test_persistent_gateway_outage_stops_instead_of_skipping_all_remaining_issues(
    archive,
    tmp_path,
    monkeypatch,
):
    base, hits, state = archive
    state["outage_count"] = 100
    pauses = []
    monkeypatch.setattr(gazette.time, "sleep", pauses.append)
    assert gazette.run(run_args(tmp_path, base)) == 130
    assert sum(hits.values()) == 3 and 60 in pauses and 120 in pauses
    report = json.loads((tmp_path / "run_report.json").read_text(encoding="utf-8"))
    assert report["interrupted"] and not report["complete"]


def test_brief_windows_file_lock_preserves_old_file_then_completes_write(tmp_path, monkeypatch):
    from pathlib import Path

    target = tmp_path / "progress.json"
    target.write_text("old complete status\n", encoding="utf-8")
    original_replace = Path.replace
    calls, pauses = [], []

    def temporarily_locked(source, destination):
        calls.append(destination)
        if len(calls) <= 2:
            assert target.read_text(encoding="utf-8") == "old complete status\n"
            raise PermissionError("File is temporarily open in a viewer")
        return original_replace(source, destination)

    monkeypatch.setattr(Path, "replace", temporarily_locked)
    monkeypatch.setattr(gazette.time, "sleep", pauses.append)
    gazette.atomic_write(target, "new complete status\n")
    assert target.read_text(encoding="utf-8") == "new complete status\n"
    assert len(calls) == 3 and len(pauses) == 2
    assert not target.with_name("progress.json.tmp").exists()


def test_persistent_file_lock_stops_after_bounded_retries(tmp_path, monkeypatch):
    from pathlib import Path

    target = tmp_path / "progress.json"
    target.write_text("old complete status\n", encoding="utf-8")
    calls, pauses = [], []

    def locked(_source, destination):
        calls.append(destination)
        raise PermissionError("File remains locked")

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(gazette.time, "sleep", pauses.append)
    with pytest.raises(gazette.GazetteError, match="Cannot save"):
        gazette.atomic_write(target, "new status\n")
    assert len(calls) == 6 and len(pauses) == 5
    assert target.read_text(encoding="utf-8") == "old complete status\n"

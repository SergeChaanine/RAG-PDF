"""Download Lebanon's official gazette scans and OCR them without a cloud service.

The standalone entry point is scripts/ocr_gazette.py. Source HTML is parsed as data;
embedded scripts are never executed by the HTTP transport.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import requests
from lxml import html
from PIL import Image, ImageFilter, ImageOps

START_URL = "http://www.pcm.gov.lb/arabic/subpg.aspx?pageid=26725"
DEFAULT_OUTPUT = (
    Path.home() / "Documents/USEK/Year 5, 26-27/Fall Semester (#9)" / "GIN515 - Deep Learning/v5"
)
LOG = logging.getLogger("gazette")
IMAGE_SUFFIXES = {".gif", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
BLOCK_MARKERS = (
    "the requested url was rejected",
    "your support id is",
    "verify you are human",
    "checking your browser",
    "access denied",
    "request rejected",
    "captcha",
    # The government gateway serves this outage page with HTTP 404 or 200.
    "the website requested is not available at this moment",
)
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


class GazetteError(RuntimeError):
    """An actionable download, parsing, or OCR failure."""


class SiteBlocked(GazetteError):
    """An outage/access challenge needs user action or exhausted cooldown retries."""


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def atomic_write(path: Path, value: str | bytes):
    temporary = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, str):
            with temporary.open("w", encoding="utf-8", newline="\n") as output:
                output.write(value)
        else:
            temporary.write_bytes(value)
        # Windows viewers/antivirus can briefly hold the old progress file open
        # without delete sharing. Preserve the old complete file while retrying.
        for attempt in range(6):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * 2**attempt)
    except OSError as exc:
        raise GazetteError(
            f"Cannot save {path}: {exc}. On Windows, check Controlled folder access "
            f"and allow this Python executable if necessary: {sys.executable}"
        ) from exc


def write_json(path, value):
    atomic_write(Path(path), json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def clean_label(value):
    return " ".join(re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", value).split())


def scoped_url(href, base, seed=START_URL):
    """Keep published links inside the seed host; preserve archive path case."""
    try:
        parts = urlsplit(urljoin(base, href.strip()))
        origin = urlsplit(seed)
        hosts = {origin.hostname}
        if origin.hostname in {"pcm.gov.lb", "www.pcm.gov.lb"}:
            hosts = {"pcm.gov.lb", "www.pcm.gov.lb"}
        if (
            parts.scheme not in {"http", "https"}
            or parts.hostname not in hosts
            or parts.username
            or parts.password
            or parts.port != origin.port
        ):
            return None
        # The supplied official site uses HTTP and has a broken HTTPS certificate.
        scheme = (
            origin.scheme if parts.hostname in {"pcm.gov.lb", "www.pcm.gov.lb"} else parts.scheme
        )
        host = origin.netloc if parts.hostname in {"pcm.gov.lb", "www.pcm.gov.lb"} else parts.netloc
        return urlunsplit((scheme, host, parts.path, urlencode(parse_qsl(parts.query)), ""))
    except ValueError:
        return None


def parse_html(data, url):
    try:
        encoding = "utf-8"
        if isinstance(data, bytes):
            declared = re.search(rb"charset\s*=\s*[\"']?\s*([a-zA-Z0-9_-]+)", data[:4096], re.I)
            if declared:
                encoding = declared[1].decode("ascii")
        return html.fromstring(data, base_url=url, parser=html.HTMLParser(encoding=encoding))
    except (ValueError, html.etree.ParserError) as exc:
        raise GazetteError(f"Invalid HTML at {url}") from exc


@dataclass(frozen=True)
class Issue:
    number: int
    supplement: str
    published: str
    title: str
    url: str

    @property
    def folder(self):
        pageid = dict((k.lower(), v) for k, v in parse_qsl(urlsplit(self.url).query)).get(
            "pageid", digest(self.url)[:10]
        )
        extra = (
            "_supplement" + (re.sub(r"\D", "", self.supplement) or "1") if self.supplement else ""
        )
        return f"{self.published}_issue_{self.number:03d}{extra}_{pageid}"


def issue_from_label(label, url, year):
    label = clean_label(label)
    value = label.translate(DIGITS)
    match = re.search(
        r"(?:العدد|عدد)\s*(\d+)\s*([^\d]*?\d*?)\s*تاريخ\s*"
        r"(\d{1,4})\s*[-/]\s*(\d{1,2})\s*[-/]\s*(\d{1,4})",
        value,
    )
    if not match:
        return None
    number, supplement, first, month, last = match.groups()
    y, d = (int(first), int(last)) if len(first) == 4 else (int(last), int(first))
    try:
        published = date(y, int(month), d)
    except ValueError:
        return None
    if published.year != year:
        return None
    return Issue(int(number), supplement.strip(), published.isoformat(), label, url)


def discover_issues(data, seed=START_URL, year=2026):
    root = parse_html(data, seed)
    found = {}
    for node in root.xpath("//h1 | //title"):
        issue = issue_from_label(node.text_content(), seed, year)
        if issue:
            found[seed] = issue
            break
    for anchor in root.xpath("//a[@href]"):
        url = scoped_url(anchor.get("href"), seed, seed)
        if not url or "subpg.aspx" not in urlsplit(url).path.lower():
            continue
        issue = issue_from_label(anchor.text_content(), url, year)
        if issue:
            found[url] = issue
    if not found:
        raise GazetteError("No gazette issues found. The server may have returned a block page.")
    return sorted(found.values(), key=lambda x: (x.published, x.number, x.supplement, x.url))


def entry_links(data, issue_url, seed=START_URL):
    root = parse_html(data, issue_url)
    containers = root.xpath('//*[@id="contentToEnalrge"]')
    if not containers:
        raise GazetteError(f"Missing gazette content container at {issue_url}")
    found = {}
    for anchor in containers[0].xpath(".//a[@href]"):
        url = scoped_url(anchor.get("href"), issue_url, seed)
        if url and "/archive/" in urlsplit(url).path.lower():
            found.setdefault(url, clean_label(anchor.text_content()))
    if not found:
        raise GazetteError(f"No archive links found at {issue_url}; refusing to mark it complete.")
    return list(found.items())


def image_links(data, entry_url, seed=START_URL):
    """Expand the site's declared JS page range without executing JavaScript.

    Actual archive HTML has pagestart/pagecur/pageend and <img name=pagen>.
    Several articles link to overlapping page ranges in the same doc45 directory.
    """
    if Path(urlsplit(entry_url).path).suffix.lower() in IMAGE_SUFFIXES:
        return [entry_url]
    root = parse_html(data, entry_url)
    scripts = "\n".join(root.xpath("//script[not(@src)]/text()"))
    variables = {
        key.lower(): int(value)
        for key, value in re.findall(
            r"\b(pagestart|pagecur|pageend)\s*=\s*(\d+)\s*;?", scripts, re.I
        )
    }
    images = root.xpath('//img[translate(@name,"PAGEN","pagen")="pagen"]')
    if variables and images:
        if not {"pagestart", "pagecur", "pageend"} <= variables.keys():
            raise GazetteError(f"Incomplete image page range at {entry_url}")
        start, current, end = (variables[key] for key in ("pagestart", "pagecur", "pageend"))
        source = scoped_url(images[0].get("src", ""), entry_url, seed)
        if source is None or not 0 <= start <= current <= end or end - start > 10000:
            raise GazetteError(f"Invalid image page range at {entry_url}")
        parts = urlsplit(source)
        match = re.search(r"(\d+)(\.[^.\/]+)$", parts.path)
        if not match or int(match[1]) != current:
            raise GazetteError(f"Image numbering differs from pagecur at {entry_url}")
        width = len(match[1]) if match[1].startswith("0") else 0
        return [
            urlunsplit(
                parts._replace(path=parts.path[: match.start(1)] + str(n).zfill(width) + match[2])
            )
            for n in range(start, end + 1)
        ]
    found = {}
    for node in root.xpath("//img[@src] | //a[@href]"):
        source = scoped_url(node.get("src") or node.get("href"), entry_url, seed)
        # Exclude navigation artwork; archive scans live alongside the entry.
        if (
            source
            and Path(urlsplit(source).path).suffix.lower() in IMAGE_SUFFIXES
            and "/archive/" in urlsplit(source).path.lower()
        ):
            found[source] = None
    if not found:
        raise GazetteError(f"No scan images found at {entry_url}")
    return list(found)


def natural_key(url):
    return tuple(
        (0, int(s)) if s.isdigit() else (1, s.lower())
        for s in re.split(r"(\d+)", urlsplit(url).path)
    )


class Downloader:
    """One polite session, bounded retries, optional browser session, disk cache."""

    def __init__(self, root, args):
        self.root, self.args = root, args
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (compatible; LebanonGazetteOCR/1.0; local research)",
                "Accept-Language": "ar,en;q=0.8",
            }
        )
        self.last_request = 0.0
        self.request_delay = args.delay
        self.browser = self.context = self.page = self.playwright = None
        if args.transport == "browser":
            try:
                from playwright.sync_api import sync_playwright
            except ImportError as exc:
                raise GazetteError(
                    "Browser mode needs: python -m pip install playwright; "
                    "python -m playwright install chromium"
                ) from exc
            self.playwright = sync_playwright().start()
            self.context = self.playwright.chromium.launch_persistent_context(
                str(args.browser_profile),
                headless=not args.headed,
            )
            self.page = self.context.new_page()

    def close(self):
        self.session.close()
        if self.context:
            self.context.close()
        if self.playwright:
            self.playwright.stop()

    @staticmethod
    def retry_delay(headers, fallback):
        """Honor both forms of Retry-After without retrying earlier than our backoff."""
        value = headers.get("Retry-After", "").strip()
        if value.isdigit():
            return max(fallback, int(value))
        if value:
            try:
                when = parsedate_to_datetime(value)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                return max(fallback, when.timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
        return fallback

    def save_failure(self, url, status, content):
        stem = f"{digest(url)[:16]}_{time.time_ns()}"
        directory = self.root / "responses"
        atomic_write(directory / (stem + ".html"), content)
        write_json(
            directory / (stem + ".json"),
            {
                "url": url,
                "status": status,
                "received_at": now(),
            },
        )

    def get(self, url, referer=None):
        failures = block_failures = 0
        while True:
            time.sleep(max(0, self.request_delay - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            headers = {"Referer": referer or self.args.start_url}
            try:
                if self.page:
                    if Path(urlsplit(url).path).suffix.lower() in IMAGE_SUFFIXES:
                        response = self.context.request.get(
                            url,
                            headers=headers,
                            timeout=self.args.timeout * 1000,
                        )
                        status, content, response_headers = (
                            response.status,
                            response.body(),
                            response.headers,
                        )
                        response.dispose()
                    else:
                        response = self.page.goto(
                            url, wait_until="load", timeout=self.args.timeout * 1000
                        )
                        if response is None:
                            raise GazetteError(f"No browser response from {url}")
                        status, response_headers = response.status, response.headers
                        content = self.page.content().encode("utf-8")
                else:
                    response = self.session.get(url, headers=headers, timeout=self.args.timeout)
                    status, content, response_headers = (
                        response.status_code,
                        response.content,
                        response.headers,
                    )
                response_text = content[:50000].decode("utf-8", "ignore").lower()
                blocked = status in {401, 403, 429} or (
                    b"<" in content[:100]
                    and any(marker in response_text for marker in BLOCK_MARKERS)
                )
                if blocked:
                    self.save_failure(url, status, content)
                    manual_challenge = status in {401, 403} or any(
                        marker in response_text
                        for marker in ("captcha", "verify you are human", "checking your browser")
                    )
                    if not manual_challenge and block_failures < self.args.block_retries:
                        seconds = self.retry_delay(
                            response_headers,
                            self.args.block_cooldown * 2**block_failures,
                        )
                        block_failures += 1
                        self.request_delay = max(
                            self.request_delay,
                            min(30, max(5, self.request_delay * 2)),
                        )
                        LOG.warning(
                            "Temporary website access failure (HTTP %s): waiting %.0fs "
                            "before retry %s/%s "
                            "of %s; new requests spaced at least %.1fs apart",
                            status,
                            seconds,
                            block_failures,
                            self.args.block_retries,
                            url,
                            self.request_delay,
                        )
                        time.sleep(seconds)
                        continue
                    raise SiteBlocked(
                        f"Website unavailable, blocked, or challenged {url} (HTTP {status}); "
                        "manual access is needed or cooldown retries were exhausted. "
                        "The response was saved under .cache/responses for diagnosis, "
                        "and was not saved as OCR text. Try later or use "
                        "--transport browser --headed with an ordinary browser session."
                    )
                if (status == 404 or status >= 500) and failures < self.args.retries:
                    failures += 1
                    seconds = self.retry_delay(response_headers, min(60, 2**failures))
                    LOG.warning(
                        "HTTP %s: waiting %.0fs before retry %s/%s of %s",
                        status,
                        seconds,
                        failures,
                        self.args.retries,
                        url,
                    )
                    time.sleep(seconds)
                    continue
                if status >= 400:
                    self.save_failure(url, status, content)
                    raise GazetteError(f"HTTP {status}: {url}")
                if not content:
                    raise GazetteError(f"Empty response from {url}")
                if failures or block_failures:
                    LOG.info("Request recovered after retry: %s", url)
                return content
            except requests.RequestException as exc:
                if failures >= self.args.retries:
                    raise GazetteError(f"Request failed for {url}: {exc}") from exc
                failures += 1
                seconds = min(60, 2**failures)
                LOG.warning(
                    "Request failed: waiting %ss before retry %s/%s of %s: %s",
                    seconds,
                    failures,
                    self.args.retries,
                    url,
                    exc,
                )
                time.sleep(seconds)

    def cached_html(self, url, referer=None):
        target = self.root / "html" / (digest(url) + ".html")
        if target.exists() and not self.args.refresh:
            return target.read_bytes()
        data = self.get(url, referer)
        atomic_write(target, data)
        return data


class TesseractOCR:
    def __init__(self, args):
        self.args = args
        self.native = None
        if args.ocr_backend != "cli" and importlib.util.find_spec("tesserocr"):
            import tesserocr

            self.native = tesserocr
        if args.ocr_backend == "native" and self.native is None:
            raise GazetteError("Install the bundled OCR engine: python -m pip install tesserocr")
        if self.native:
            if not args.tessdata_dir:
                raise GazetteError("Use --download-models or supply --tessdata-dir for native OCR.")
            available = self.native.get_languages(str(args.tessdata_dir))[1]
            version_text = self.native.tesseract_version().splitlines()[0]
            self.command, self.base = None, []
        else:
            available, version_text = self.configure_cli(args)
        missing = set(args.languages.split("+")) - set(available)
        if missing:
            raise GazetteError(
                f"Missing Tesseract languages: {', '.join(sorted(missing))}. "
                "Use --download-models or select their folder with --tessdata-dir."
            )
        self.settings = {
            "engine": version_text,
            "languages": args.languages,
            "psm": args.psm,
            "min_width": args.min_width,
            "preprocess": args.preprocess,
            "models": {
                lang: digest((args.tessdata_dir / f"{lang}.traineddata").read_bytes())
                for lang in args.languages.split("+")
            }
            if args.tessdata_dir
            else "installed",
        }

    def configure_cli(self, args):
        candidates = [args.tesseract_cmd, shutil.which("tesseract")]
        if os.name == "nt":
            candidates += [
                str(
                    Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
                    / "Tesseract-OCR/tesseract.exe"
                ),
                str(
                    Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
                    / "Programs/Tesseract-OCR/tesseract.exe"
                ),
            ]
        self.command = next((str(p) for p in candidates if p and Path(p).is_file()), None)
        if not self.command:
            raise GazetteError(
                "Tesseract is not installed. See docs/LEBANON_GAZETTE.md or pass "
                "--tesseract-cmd with the path to tesseract.exe."
            )
        self.base = [self.command]
        if args.tessdata_dir:
            self.base += ["--tessdata-dir", str(args.tessdata_dir)]
        result = subprocess.run(
            self.base + ["--list-langs"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if result.returncode:
            raise GazetteError(f"Cannot list Tesseract languages: {result.stderr.strip()}")
        version = subprocess.run(
            [self.command, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        return result.stdout.splitlines()[1:], (version.stdout or version.stderr).splitlines()[0]

    def extract(self, source):
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            original_size = image.size
            image = ImageOps.grayscale(image)
            if image.width < self.args.min_width:
                scale = self.args.min_width / image.width
                image = image.resize(
                    (self.args.min_width, round(image.height * scale)), Image.Resampling.LANCZOS
                )
            if self.args.preprocess == "clean":
                image = ImageOps.autocontrast(image.filter(ImageFilter.MedianFilter(3)))
            if self.native:
                try:
                    # One API per page bounds native memory on long runs. Recognition has
                    # a cooperative deadline and respects Ctrl+C on the main thread.
                    with self.native.PyTessBaseAPI(
                        path=str(self.args.tessdata_dir),
                        lang=self.args.languages,
                        psm=self.args.psm,
                        oem=self.native.OEM.LSTM_ONLY,
                    ) as api:
                        api.SetImage(image)
                        api.SetSourceResolution(300)
                        if not api.Recognize(timeout=round(self.args.ocr_timeout * 1000)):
                            raise GazetteError(f"OCR failed or exceeded its timeout for {source}")
                        text = api.GetUTF8Text().strip()
                        confidences = api.AllWordConfidences()
                        words = [("word", float(conf)) for conf in confidences if conf >= 0]
                except RuntimeError as exc:
                    raise GazetteError(f"Native Tesseract failed for {source}: {exc}") from exc
                return self.finish(text, words, original_size)
            with tempfile.TemporaryDirectory(prefix="gazette-ocr-") as temporary:
                input_path, output_path = Path(temporary) / "scan.png", Path(temporary) / "ocr"
                image.save(input_path, dpi=(300, 300))
                command = (
                    [self.command, str(input_path), str(output_path)]
                    + self.base[1:]
                    + [
                        "-l",
                        self.args.languages,
                        "--oem",
                        "1",
                        "--psm",
                        str(self.args.psm),
                        "--dpi",
                        "300",
                        "txt",
                        "tsv",
                    ]
                )
                environment = os.environ.copy()
                environment["OMP_THREAD_LIMIT"] = "1"
                try:
                    result = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=self.args.ocr_timeout,
                        env=environment,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise GazetteError(
                        f"OCR exceeded {self.args.ocr_timeout}s for {source}"
                    ) from exc
                if result.returncode:
                    raise GazetteError(f"Tesseract failed: {result.stderr.strip()}")
                text = output_path.with_suffix(".txt").read_text(encoding="utf-8").strip()
                rows = csv.DictReader(
                    io.StringIO(output_path.with_suffix(".tsv").read_text(encoding="utf-8")),
                    delimiter="\t",
                    quoting=csv.QUOTE_NONE,
                )
                words = [
                    (row.get("text", "").strip(), float(row["conf"]))
                    for row in rows
                    if row.get("text", "").strip() and float(row["conf"]) >= 0
                ]
        return self.finish(text, words, original_size)

    def finish(self, text, words, original_size):
        if not text:
            raise GazetteError("OCR returned no text; page remains failed and will be retried.")
        confidence = round(sum(conf for _, conf in words) / len(words), 2) if words else 0
        warnings = []
        if confidence < self.args.min_confidence:
            warnings.append("low_ocr_confidence")
        if len(text) < 30:
            warnings.append("very_short_text")
        if min(original_size) < 1000:
            warnings.append("low_resolution_source_check_numbers_and_dates")
        if original_size[0] > original_size[1]:
            warnings.append("landscape_page_check_table_reading_order")
        return text + "\n", {
            "original_size": original_size,
            "mean_word_confidence": confidence,
            "word_count": len(words),
            "warnings": warnings,
            "settings": self.settings,
        }


def download_models(args):
    if not re.fullmatch(r"[A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*", args.languages):
        raise GazetteError("Languages must be '+' separated Tesseract codes, e.g. ara+eng+fra.")
    if not args.tessdata_dir:
        args.tessdata_dir = args.output / ".cache" / ("tessdata_" + args.model_set)
    sources = {}
    for language in args.languages.split("+"):
        target = args.tessdata_dir / f"{language}.traineddata"
        source = (
            "https://raw.githubusercontent.com/tesseract-ocr/"
            f"tessdata_{args.model_set}/main/{language}.traineddata"
        )
        if not target.exists():
            LOG.info("Downloading official %s OCR model: %s", args.model_set, language)
            try:
                response = requests.get(source, timeout=(15, 120))
                response.raise_for_status()
            except requests.RequestException as exc:
                raise GazetteError(f"Could not download language model {source}: {exc}") from exc
            atomic_write(target, response.content)
        sources[language] = {"url": source, "sha256": digest(target.read_bytes())}
    write_json(args.tessdata_dir / "sources.json", sources)


def discover_pages(downloader, issue, issue_dir, args):
    saved_manifest = issue_dir / "manifest.json"
    if saved_manifest.exists() and not args.refresh:
        saved = json.loads(saved_manifest.read_text(encoding="utf-8"))
        if saved.get("discovery_complete") and saved.get("issue", {}).get("url") == issue.url:
            return saved
    index = downloader.cached_html(issue.url)
    entries = entry_links(index, issue.url, args.start_url)
    pages, errors = {}, []
    limited = False
    stopped = None
    for position, (entry_url, label) in enumerate(entries, 1):
        try:
            data = (
                b""
                if Path(urlsplit(entry_url).path).suffix.lower() in IMAGE_SUFFIXES
                else downloader.cached_html(entry_url, issue.url)
            )
            for image_url in image_links(data, entry_url, args.start_url):
                page = pages.setdefault(
                    image_url,
                    {
                        "image_url": image_url,
                        "entry_urls": [],
                        "entry_titles": [],
                    },
                )
                if entry_url not in page["entry_urls"]:
                    page["entry_urls"].append(entry_url)
                    page["entry_titles"].append(label)
            if args.limit_pages and len(pages) >= args.limit_pages:
                limited = position < len(entries)
                break
        except SiteBlocked as exc:
            errors.append({"entry_url": entry_url, "error": str(exc)})
            stopped = exc
            break
        except GazetteError as exc:
            LOG.error("Archive entry failed: %s", exc)
            errors.append({"entry_url": entry_url, "error": str(exc)})
        if position % 10 == 0:
            LOG.info(
                "Issue %s: %s/%s entries, %s unique scans",
                issue.number,
                position,
                len(entries),
                len(pages),
            )
    ordered = sorted(pages.values(), key=lambda page: natural_key(page["image_url"]))
    for number, page in enumerate(ordered, 1):
        # This is an archive sequence, not an asserted printed gazette page number.
        page["sequence"] = number
        page["id"] = digest(page["image_url"])[:20]
        page["archive_page"] = Path(urlsplit(page["image_url"]).path).stem
    manifest = {
        "issue": asdict(issue),
        "discovered_at": now(),
        "entry_count": len(entries),
        "discovery_complete": not limited and not errors,
        "errors": errors,
        "pages": ordered,
    }
    write_json(issue_dir / "manifest.json", manifest)
    if stopped:
        raise stopped
    return manifest


def process_page(downloader, ocr, issue, page, issue_dir, args):
    suffix = Path(urlsplit(page["image_url"]).path).suffix.lower()
    image_path = issue_dir / "images" / (page["id"] + suffix)
    text_path = issue_dir / "pages" / (page["id"] + ".txt")
    metadata_path = text_path.with_suffix(".json")
    if text_path.exists() and metadata_path.exists() and not args.redo_ocr:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("status") == "done"
            and metadata.get("ocr", {}).get("settings") == ocr.settings
            and digest(text_path.read_bytes()) == metadata.get("text_sha256")
        ):
            return metadata
    if not image_path.exists():
        content = downloader.get(page["image_url"], page["entry_urls"][0])
        try:
            with Image.open(io.BytesIO(content)) as image:
                image.verify()
        except (OSError, ValueError) as exc:
            raise GazetteError(f"Response is not a valid image: {page['image_url']}") from exc
        atomic_write(image_path, content)
    text, quality = ocr.extract(image_path)
    atomic_write(text_path, text)
    metadata = {
        "status": "done",
        "issue": asdict(issue),
        **page,
        "processed_at": now(),
        "image_path": image_path.relative_to(args.output).as_posix(),
        "text_path": text_path.relative_to(args.output).as_posix(),
        "image_sha256": digest(image_path.read_bytes()),
        "text_sha256": digest(text),
        "ocr": quality,
    }
    write_json(metadata_path, metadata)
    return metadata


def export_issue(issue, manifest, issue_dir, args, ocr_settings=None):
    records, text_parts = [], []
    for page in manifest["pages"]:
        metadata_path = issue_dir / "pages" / (page["id"] + ".json")
        text_path = metadata_path.with_suffix(".txt")
        if not metadata_path.exists() or not text_path.exists():
            continue
        record = json.loads(metadata_path.read_text(encoding="utf-8"))
        if record.get("status") != "done":
            continue
        if ocr_settings and record.get("ocr", {}).get("settings") != ocr_settings:
            continue
        text = text_path.read_text(encoding="utf-8")
        if digest(text) != record.get("text_sha256"):
            continue
        record.update(page)
        record["text"] = text
        records.append(record)
        text_parts.append(f"===== Scan {page['sequence']} | {page['image_url']} =====\n{text}")
    atomic_write(issue_dir / "issue.txt", f"{issue.title}\n{issue.url}\n\n" + "\n".join(text_parts))
    atomic_write(
        issue_dir / "pages.jsonl",
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
    )
    return {
        "issue": asdict(issue),
        "discovered_pages": len(manifest["pages"]),
        "completed_pages": len(records),
        "review_pages": sum(bool(record["ocr"]["warnings"]) for record in records),
        "complete": manifest["discovery_complete"] and len(records) == len(manifest["pages"]),
        "issue_dir": issue_dir.relative_to(args.output).as_posix(),
    }


def export_corpus(args, issues):
    """Rebuild from disk, so resuming or limiting a run cannot duplicate records."""
    target = args.output / f"gazette_{args.year}_pages.jsonl"
    temporary = target.with_suffix(".jsonl.tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        for issue in issues:
            source = args.output / str(args.year) / issue.folder / "pages.jsonl"
            if source.exists():
                for line in source.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        output.write(line + "\n")
                        count += 1
    temporary.replace(target)
    return count


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    result.add_argument("--start-url", default=START_URL)
    result.add_argument("--year", type=int, default=2026)
    result.add_argument(
        "--max-issue",
        type=int,
        default=46,
        help="Include primary issues 1..46 and their supplements by default",
    )
    result.add_argument("--no-supplements", action="store_true")
    result.add_argument("--limit-issues", type=int)
    result.add_argument("--limit-pages", type=int, help="Sample at most this many scans per issue")
    result.add_argument(
        "--list-issues", action="store_true", help="Only discover the issue sidebar"
    )
    result.add_argument("--discover-only", action="store_true", help="Discover scans without OCR")
    result.add_argument(
        "--refresh", action="store_true", help="Re-fetch cached index and entry HTML"
    )
    result.add_argument("--redo-ocr", action="store_true")
    result.add_argument("--delay", type=float, default=3.0, help="Minimum seconds between requests")
    result.add_argument("--retries", type=int, default=3)
    result.add_argument(
        "--block-retries",
        type=int,
        default=2,
        help="Bounded retries of temporary block/429 pages; 0 stops immediately",
    )
    result.add_argument(
        "--block-cooldown",
        type=float,
        default=60,
        help="Initial block cooldown in seconds; doubles on the next retry",
    )
    result.add_argument("--timeout", type=float, default=45)
    result.add_argument("--ocr-timeout", type=float, default=180)
    result.add_argument("--tesseract-cmd")
    result.add_argument("--ocr-backend", choices=["auto", "native", "cli"], default="auto")
    result.add_argument("--tessdata-dir", type=Path)
    result.add_argument(
        "--download-models",
        action="store_true",
        help="Download official language models locally (once)",
    )
    result.add_argument("--model-set", choices=["best", "fast"], default="best")
    result.add_argument("--languages", default="ara+eng+fra")
    result.add_argument("--psm", type=int, choices=range(3, 14), default=3)
    result.add_argument("--min-width", type=int, default=2000)
    result.add_argument("--min-confidence", type=float, default=55)
    result.add_argument("--preprocess", choices=["clean", "resize"], default="clean")
    result.add_argument("--transport", choices=["http", "browser"], default="http")
    result.add_argument("--headed", action="store_true")
    result.add_argument(
        "--browser-profile",
        type=Path,
        default=(
            Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir()))
            / "GazetteOCR/browser-profile"
        ),
    )
    return result


def run(args):
    args.output = args.output.expanduser().resolve()
    if args.delay < 0 or args.retries < 0 or args.timeout <= 0 or args.ocr_timeout <= 0:
        raise GazetteError("Delay and retry count must be nonnegative; timeouts must be positive.")
    if args.block_retries < 0 or args.block_cooldown < 30:
        raise GazetteError(
            "Block retries must be nonnegative; block cooldown must be at least 30s."
        )
    if any(
        n is not None and n <= 0
        for n in [
            args.limit_issues,
            args.limit_pages,
            args.max_issue,
            args.min_width,
        ]
    ):
        raise GazetteError("Issue, page, and image width limits must be positive.")
    # Fail before downloading anything if Windows is protecting the output directory.
    atomic_write(args.output / ".write-check", "Gazette OCR write check\n")
    (args.output / ".write-check").unlink()
    handler = logging.FileHandler(args.output / "gazette.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.addHandler(handler)
    downloader = None
    summaries, page_errors, discovered, missing = [], [], [], []
    interrupted = False
    try:
        downloader = Downloader(args.output / ".cache", args)
        seed = downloader.cached_html(args.start_url)
        discovered = [
            issue
            for issue in discover_issues(seed, args.start_url, args.year)
            if issue.number <= args.max_issue and (not args.no_supplements or not issue.supplement)
        ]
        write_json(args.output / "issues.json", [asdict(issue) for issue in discovered])
        main_numbers = {issue.number for issue in discovered if not issue.supplement}
        missing = sorted(set(range(1, args.max_issue + 1)) - main_numbers)
        if missing:
            LOG.warning("Primary issues missing from the sidebar: %s", missing)
        LOG.info(
            "Found %s primary issues and %s supplements",
            len(main_numbers),
            sum(bool(issue.supplement) for issue in discovered),
        )
        if args.list_issues:
            for issue in discovered:
                print(f"{issue.published} | {issue.title} | {issue.url}")
            return 2 if missing else 0
        if args.download_models and not args.discover_only:
            download_models(args)
        if not args.discover_only:
            os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        ocr = None if args.discover_only else TesseractOCR(args)
        selected = discovered[: args.limit_issues] if args.limit_issues else discovered
        for issue in selected:
            LOG.info("Starting %s (%s)", issue.title, issue.url)
            write_json(
                args.output / "progress.json",
                {
                    "updated_at": now(),
                    "status": "discovering_pages",
                    "issue": asdict(issue),
                },
            )
            issue_dir = args.output / str(args.year) / issue.folder
            try:
                manifest = discover_pages(downloader, issue, issue_dir, args)
                LOG.info("Issue %s: %s unique scan URLs", issue.number, len(manifest["pages"]))
                if not args.discover_only:
                    pages = (
                        manifest["pages"][: args.limit_pages]
                        if args.limit_pages
                        else manifest["pages"]
                    )
                    try:
                        for position, page in enumerate(pages, 1):
                            try:
                                record = process_page(downloader, ocr, issue, page, issue_dir, args)
                                write_json(
                                    args.output / "progress.json",
                                    {
                                        "updated_at": now(),
                                        "status": "running",
                                        "issue": asdict(issue),
                                        "scan": position,
                                        "scans_in_issue": len(pages),
                                        "image_url": page["image_url"],
                                        "text_path": record["text_path"],
                                    },
                                )
                                LOG.info(
                                    "Issue %s: scan %s/%s saved (confidence %.1f)%s",
                                    issue.number,
                                    position,
                                    len(pages),
                                    record["ocr"]["mean_word_confidence"],
                                    " REVIEW" if record["ocr"]["warnings"] else "",
                                )
                            except SiteBlocked:
                                raise
                            except (GazetteError, OSError, ValueError) as exc:
                                page_errors.append(
                                    {"issue_url": issue.url, **page, "error": str(exc)}
                                )
                                LOG.error("Scan failed: %s", exc)
                    finally:
                        summaries.append(
                            export_issue(issue, manifest, issue_dir, args, ocr.settings)
                        )
                else:
                    summaries.append(
                        {
                            "issue": asdict(issue),
                            "discovered_pages": len(manifest["pages"]),
                            "complete": manifest["discovery_complete"],
                        }
                    )
            except SiteBlocked:
                raise
            except (GazetteError, OSError, ValueError) as exc:
                page_errors.append({"issue_url": issue.url, "error": str(exc)})
                LOG.error("Issue failed: %s", exc)
            export_corpus(args, discovered)
    except (KeyboardInterrupt, SiteBlocked) as exc:
        interrupted = True
        LOG.warning("Stopped; rerun the same command to resume. %s", exc)
    finally:
        if downloader:
            downloader.close()
        exported = export_corpus(args, discovered) if discovered else 0
        report = {
            "updated_at": now(),
            "year": args.year,
            "interrupted": interrupted,
            "discovered_issues": len(discovered),
            "issues": summaries,
            "errors": page_errors,
            "exported_pages": exported,
            "sample_run": bool(args.limit_issues or args.limit_pages),
            "complete": (
                not interrupted
                and not args.discover_only
                and not args.list_issues
                and not args.limit_issues
                and not args.limit_pages
                and not page_errors
                and bool(summaries)
                and len(summaries) == len(discovered)
                and not missing
                and all(issue["complete"] for issue in summaries)
            ),
        }
        write_json(args.output / "run_report.json", report)
        write_json(
            args.output / "progress.json",
            {
                "updated_at": now(),
                "status": "complete"
                if report["complete"]
                else "stopped"
                if interrupted
                else "partial",
                "exported_pages": exported,
            },
        )
        LOG.info("%s page records saved under %s", exported, args.output)
        LOG.removeHandler(handler)
        handler.close()
    if interrupted:
        return 130
    incomplete = any(not issue["complete"] for issue in summaries)
    intentional_sample = args.limit_pages or args.limit_issues
    return 2 if page_errors or missing or (incomplete and not intentional_sample) else 0


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return run(parser().parse_args(argv))
    except (GazetteError, OSError) as exc:
        LOG.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""
Shared HTTP utilities and HTML parsing helpers.
"""
import re
import time
import threading
import logging
from datetime import date

import requests
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from crawler.config import (
    BASE_URL, REQUEST_DELAY, REQUEST_TIMEOUT, MAX_RETRIES, USER_AGENT
)

logger = logging.getLogger(__name__)


class PageNotFound(Exception):
    """Raised when the server returns 404 (no more pages)."""
# ── Thread-local HTTP sessions ─────────────────────────────────────────────────
# Each worker thread gets its own requests.Session so concurrent crawling is safe.

_local = threading.local()


def _get_session() -> requests.Session:
    """Return a per-thread requests.Session, creating one on first access."""
    if not hasattr(_local, "session"):
        sess = requests.Session()
        sess.headers.update({
            "User-Agent": USER_AGENT,
            "Accept-Language": "en-US,en;q=0.9",
            "Accept": "text/html,application/xhtml+xml",
        })
        _local.session = sess
    return _local.session


@retry(
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((requests.RequestException, ConnectionError)),
    reraise=True,
)
def fetch(url: str) -> BeautifulSoup:
    """Fetch a URL and return a BeautifulSoup object. Throttles automatically."""
    time.sleep(REQUEST_DELAY)
    resp = _get_session().get(url, timeout=REQUEST_TIMEOUT)
    if resp.status_code == 404:
        raise PageNotFound(url)   # not a transient error, don't retry
    if resp.status_code == 429:
        raise requests.RequestException("Rate limited (429)")
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "lxml")


def absolute_url(path: str) -> str:
    if path.startswith("http"):
        return path
    return BASE_URL + path


# ── Citation / title parsing ──────────────────────────────────────────────────

# Matches e.g. [2026] KESC 24 (KLR)  or  [2025] KEHC 1234 (KLR) (Comm)
CITATION_RE = re.compile(
    r"\[(\d{4})\]\s+([A-Z]+)\s+(\d+)\s+\(KLR\)"
)

# Matches the document type at end of title string: (Judgment), (Ruling), etc.
DOCTYPE_RE = re.compile(
    r"\((Judgment|Ruling|Order|Decree|Advisory Opinion|Directions|Sentence)\)\s*$",
    re.IGNORECASE
)


def parse_case_title(raw_title: str) -> dict:
    """
    Parse a raw case title string and return structured fields.

    Example input:
    "Abdallah v IEBC (Petition E010 of 2025) [2026] KESC 20 (KLR) (20 February 2026) (Ruling)"
    """
    data: dict = {"title": raw_title.strip()}

    # Extract citation
    m = CITATION_RE.search(raw_title)
    if m:
        data["citation"] = m.group(0)
        data["year"] = int(m.group(1))
        data["court_code_from_citation"] = m.group(2)
    else:
        data["citation"] = None
        data["year"] = None
        data["court_code_from_citation"] = None

    # Extract document type
    dm = DOCTYPE_RE.search(raw_title)
    data["doc_type"] = dm.group(1) if dm else None

    # Extract parties (everything up to the first open parenthesis)
    parties_match = re.match(r"^(.+?)(?:\s*\()", raw_title)
    data["parties"] = parties_match.group(1).strip() if parties_match else None

    # Extract case number (first parenthesised group, before the citation)
    case_num_match = re.search(r"\(([^)]+(?:of \d{4})[^)]*)\)", raw_title)
    data["case_number"] = case_num_match.group(1).strip() if case_num_match else None

    # Extract date from title
    date_match = re.search(
        r"\((\d{1,2}\s+\w+\s+\d{4})\)",
        raw_title
    )
    if date_match:
        try:
            from datetime import datetime
            data["judgment_date"] = datetime.strptime(
                date_match.group(1), "%d %B %Y"
            ).date()
        except ValueError:
            data["judgment_date"] = None
    else:
        data["judgment_date"] = None

    return data


def extract_full_text(soup: BeautifulSoup) -> str:
    """
    Extract the readable full text from an AKN document page.
    Removes navigation, header and footer noise.
    """
    # The main document body is inside <div class="akn-body"> or similar
    body = (
        soup.find("div", class_="akn-body")
        or soup.find("div", id="document-body")
        or soup.find("main")
        or soup.find("article")
    )
    if not body:
        body = soup

    # Remove script/style/nav
    for tag in body.find_all(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    return body.get_text(separator="\n", strip=True)


def has_next_page(soup: BeautifulSoup) -> bool:
    """Return True if there is a 'Next' pagination link on this page."""
    # Look for a link whose text is "Next" or "›" or "»" or contains "next"
    for a in soup.find_all("a"):
        text = a.get_text(strip=True).lower()
        if text in ("next", "›", "»", "next »", "next page", ">"):
            return True
        # Also check aria-label
        label = (a.get("aria-label") or "").lower()
        if "next" in label:
            return True
    return False


def get_total_pages(soup: BeautifulSoup) -> int:
    """
    Detect total number of pages from a paginator.
    Tries to find the largest explicit page number visible.
    Falls back to 1 if not determinable.
    """
    page_links = soup.find_all("a", href=re.compile(r"[?&]page=\d+"))
    if page_links:
        pages = []
        for a in page_links:
            m = re.search(r"[?&]page=(\d+)", a["href"])
            if m:
                pages.append(int(m.group(1)))
        if pages:
            return max(pages)

    # Fallback: numbered links in any paginator element
    pager = (
        soup.find("ul", class_=re.compile(r"paginat|paginator", re.I))
        or soup.find(attrs={"aria-label": re.compile(r"paginat", re.I)})
    )
    if pager:
        numbers = [int(a.get_text()) for a in pager.find_all("a")
                   if a.get_text().strip().isdigit()]
        if numbers:
            return max(numbers)

    return 1  # single page

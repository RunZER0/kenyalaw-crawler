"""
MICUSP (Michigan Corpus of Upper-level Student Papers) crawler
Source: https://elicorpora.info

Strategy
--------
1.  Paginate through the browse listing at:
        /browse?start={N}&sort=dept&direction=asc
    Pages are 20 papers each; step N by 20 starting at 1.
2.  For each row extract: paper_id, title, discipline, paper_type.
3.  Download the PDF for each paper from:
        /static/search/pdf/{paper_id}.pdf
4.  Save to  MICUSP_PDF_DIR/{discipline}/{paper_id}.pdf
5.  Already-downloaded PDFs are skipped by checking disk (no DB needed).
"""

import logging
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from crawler.config import (
    MICUSP_BASE_URL, MICUSP_BROWSE_URL, MICUSP_PDF_DIR,
    MICUSP_PAGE_SIZE, REQUEST_DELAY, REQUEST_TIMEOUT, USER_AGENT,
)

logger = logging.getLogger(__name__)

_session = requests.Session()
_session.headers.update({
    "User-Agent": USER_AGENT,
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
})


def _get(url: str, stream: bool = False) -> requests.Response:
    """Throttled GET with 3 retries."""
    time.sleep(REQUEST_DELAY)
    for attempt in range(1, 4):
        try:
            resp = _session.get(url, timeout=REQUEST_TIMEOUT, stream=stream)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            if attempt == 3:
                raise
            logger.warning("Retry %d for %s: %s", attempt, url, exc)
            time.sleep(2 ** attempt)


def _browse_url(start: int) -> str:
    return f"{MICUSP_BROWSE_URL}?start={start}&sort=dept&direction=asc"


def _pdf_dest(paper_id: str, discipline: str) -> Path:
    """Return the full local path where a PDF will be saved."""
    discipline_safe = discipline.replace("/", "-").replace(" ", "_")
    return Path(MICUSP_PDF_DIR) / discipline_safe / f"{paper_id}.pdf"


def _extract_papers_from_page(soup: BeautifulSoup) -> list[dict]:
    """
    Parse all paper rows from a browse listing page.
    Each <tr> has: [paper_id_link, title, discipline, paper_type]
    """
    papers = []
    seen = set()
    for row in soup.find_all("tr"):
        cells = row.find_all("td")
        if len(cells) < 4:
            continue
        link = cells[0].find("a", href=True)
        if not link:
            continue
        paper_id = link.get_text(strip=True)
        if not paper_id or paper_id in seen:
            continue
        seen.add(paper_id)
        papers.append({
            "paper_id":   paper_id,
            "title":      cells[1].get_text(strip=True),
            "discipline": cells[2].get_text(strip=True),
            "paper_type": cells[3].get_text(strip=True),
            "pdf_url":    f"{MICUSP_BASE_URL}/static/search/pdf/{paper_id}.pdf",
        })
    return papers


def _parse_total(soup: BeautifulSoup) -> int:
    """Extract total paper count from 'Showing X to Y of Z papers' text."""
    for text in soup.find_all(string=True):
        t = text.strip()
        if t.startswith("Showing") and "of" in t and "papers" in t:
            try:
                return int(t.split("of")[1].strip().split()[0].replace(",", ""))
            except (ValueError, IndexError):
                pass
    return 0


def crawl_micusp(verbose: bool = True):
    """
    Enumerate all 829 MICUSP papers and download their PDFs to disk.
    Already-downloaded PDFs are skipped automatically.
    No database connection is used.
    """
    # ── Phase 1: enumerate all papers ────────────────────────────────────────
    try:
        resp = _get(_browse_url(1))
        first_soup = BeautifulSoup(resp.text, "lxml")
    except Exception as exc:
        print(f"[MICUSP] Cannot reach elicorpora.info: {exc}")
        return

    total = _parse_total(first_soup) or 829
    total_pages = (total + MICUSP_PAGE_SIZE - 1) // MICUSP_PAGE_SIZE
    logger.info("MICUSP: %d papers across %d pages", total, total_pages)

    all_papers: list[dict] = []
    pbar = tqdm(total=total_pages, desc="MICUSP listing", unit="pg", leave=False) if verbose else None

    for page_num, start in enumerate(
        range(1, total + MICUSP_PAGE_SIZE, MICUSP_PAGE_SIZE), start=1
    ):
        soup = first_soup if start == 1 else BeautifulSoup(_get(_browse_url(start)).text, "lxml")
        all_papers.extend(_extract_papers_from_page(soup))
        if pbar:
            pbar.update(1)

    if pbar:
        pbar.close()

    # ── Phase 2: download PDFs ────────────────────────────────────────────────
    print(f"\n[MICUSP] {len(all_papers)} papers found. Downloading PDFs to:")
    print(f"         {MICUSP_PDF_DIR}\\")

    iter_ = tqdm(all_papers, desc="MICUSP PDFs", unit="pdf") if verbose else all_papers
    success = skip = fail = 0

    for p in iter_:
        dest = _pdf_dest(p["paper_id"], p["discipline"])

        # Skip if already on disk
        if dest.exists():
            skip += 1
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)

        try:
            r = _get(p["pdf_url"])
            if "html" in r.headers.get("Content-Type", "") or len(r.content) < 500:
                logger.warning("Bad PDF for %s – skipping", p["paper_id"])
                fail += 1
                continue
            dest.write_bytes(r.content)
            success += 1
        except Exception as exc:
            logger.error("Failed %s: %s", p["paper_id"], exc)
            fail += 1

    print(
        f"\n[MICUSP] Done.  Downloaded: {success}  |  "
        f"Already had: {skip}  |  Failed: {fail}"
    )
    print(f"[MICUSP] Saved to: {MICUSP_PDF_DIR}")

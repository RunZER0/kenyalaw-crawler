"""
Statutes (Laws of Kenya) crawler for new.kenyalaw.org

Strategy
--------
1.  Enumerate all Acts from the paginated listing at:
        /legislation/?page={N}
2.  For each Act, record (name, chapter, URL).
3.  If full_text is requested, follow the link to the AKN document page and
    extract the complete readable text, then store it in PostgreSQL.
4.  Optionally also save individual .txt files to STATUTE_TEXT_DIR.
5.  Every statute page fetch is checkpointed; the crawl is fully resumable.
"""

import os
import re
import logging
from pathlib import Path

from tqdm import tqdm

from crawler.config import BASE_URL, LEGISLATION_URL, STATUTE_TEXT_DIR
from crawler.db import (
    upsert_statute, statute_url_exists,
    is_page_done, mark_page_done,
)
from crawler.utils import fetch, absolute_url, extract_full_text, get_total_pages, has_next_page

logger = logging.getLogger(__name__)

STATUTE_LINK_RE = re.compile(r"^/akn/ke/act/")


def _safe_filename(name: str) -> str:
    """Convert a statute name to a filesystem-safe filename."""
    return re.sub(r'[<>:"/\\|?*]', "_", name)[:160] + ".txt"


def _extract_statutes_from_listing(soup) -> list[dict]:
    """
    Pull all statute <a href="/akn/ke/act/..."> links from a listing page.
    Returns a list of dicts with name, chapter, url.
    """
    statutes = []
    seen = set()

    # Each row in the table has: [checkbox, name, chapter]  or just  [name, chapter]
    rows = soup.find_all("tr")
    for row in rows:
        cells = row.find_all(["td", "th"])
        link = row.find("a", href=STATUTE_LINK_RE)
        if not link:
            continue
        href = link["href"].strip()
        if href in seen:
            continue
        seen.add(href)

        name = link.get_text(strip=True)

        # Chapter / cap number – last non-empty cell that isn't the name
        chapter = None
        for cell in reversed(cells):
            text = cell.get_text(strip=True)
            if text and text != name and re.match(r"(Cap\.|Act No\.|\d)", text, re.I):
                chapter = text
                break

        statutes.append({
            "name":    name,
            "chapter": chapter,
            "url":     absolute_url(href),
        })

    return statutes


def crawl_statute_listings(verbose: bool = True) -> list[dict]:
    """
    Enumerate every Act from the /legislation/all listing.
    Returns a flat list of all statute dicts (name, chapter, url).
    """
    all_statutes: list[dict] = []

    # Use /legislation/ which shows Acts in Force (paginated alphabetically)
    try:
        first_soup = fetch(LEGISLATION_URL)
    except Exception as exc:
        logger.error("Cannot fetch legislation index: %s", exc)
        return []

    logger.info("Legislation: paginating until no Next link")

    page = 1
    current_soup = first_soup
    pbar = tqdm(desc="Statute listing", unit="pg", leave=False) if verbose else None

    while True:
        if not is_page_done("statutes_index", None, page):
            statutes = _extract_statutes_from_listing(current_soup)
            all_statutes.extend(statutes)

            for s in statutes:
                upsert_statute(s["name"], s["chapter"], s["url"], full_text=None)

            mark_page_done("statutes_index", None, page)
            if pbar is not None:
                pbar.set_postfix({"page": page, "found": len(statutes)})
                pbar.update(1)

        if not has_next_page(current_soup):
            break

        page += 1
        try:
            current_soup = fetch(f"{LEGISLATION_URL}?page={page}")
        except Exception as exc:
            logger.error("Failed statute listing page %d: %s", page, exc)
            break

    if pbar is not None:
        pbar.close()

    logger.info("Found %d statutes in listing", len(all_statutes))
    return all_statutes


def download_statute_text(statute: dict, save_to_disk: bool = True) -> str | None:
    """
    Fetch the full text of a single statute from its AKN page.
    Stores in DB and optionally writes a .txt file.
    Returns the full text string, or None on failure.
    """
    url = statute["url"]

    if statute_url_exists(url):
        logger.debug("Skip (already scraped): %s", url)
        return None

    try:
        soup = fetch(url)
    except Exception as exc:
        logger.error("Failed to fetch statute %s: %s", url, exc)
        return None

    full_text = extract_full_text(soup)
    if not full_text:
        logger.warning("Empty text for %s", url)
        return None

    # Save to DB
    upsert_statute(statute["name"], statute["chapter"], url, full_text)

    # Optionally save to .txt file
    if save_to_disk:
        out_dir = Path(STATUTE_TEXT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = out_dir / _safe_filename(statute["name"])
        fname.write_text(full_text, encoding="utf-8")

    return full_text


def crawl_all_statutes(download_text: bool = True, save_to_disk: bool = True,
                       verbose: bool = True):
    """
    Full pipeline: enumerate statutes → optionally download full text.
    """
    # Phase 1: enumerate
    statutes = crawl_statute_listings(verbose=verbose)

    if not download_text:
        print(f"[OK] Statute index done ({len(statutes)} acts). Full text skipped.")
        return

    # Phase 2: download full text for each
    print(f"\nDownloading full text for {len(statutes)} statutes …")

    iter_ = statutes
    if verbose:
        iter_ = tqdm(statutes, desc="Statute text", unit="act")

    success = 0
    for stat in iter_:
        result = download_statute_text(stat, save_to_disk=save_to_disk)
        if result:
            success += 1

    print(f"[OK] Statute text downloaded: {success}/{len(statutes)}")

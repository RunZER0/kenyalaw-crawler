"""
Case law crawler for new.kenyalaw.org

Strategy (updated)
------------------
The site hard-caps listings at 10 pages (500 results) per URL regardless
of court size. To crawl all ~312k cases we iterate by:

    /judgments/{COURT}/?year={YEAR}&month={MONTH}

Each court × year × month slice has at most ~500 cases (well under the cap).
Progress is checkpointed per (court, year, month, page) so the crawl is
fully resumable.
"""

import re
import logging
from datetime import date
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from crawler.config import BASE_URL, COURTS, CRAWL_WORKERS
from crawler.db import (
    upsert_courts, update_court_total,
    bulk_upsert_cases, mark_page_done, get_resume_page
)
from crawler.utils import fetch, absolute_url, parse_case_title, has_next_page, PageNotFound

logger = logging.getLogger(__name__)

CASE_LINK_RE = re.compile(r"^/akn/ke/judgment/")

# Earliest year that might have data on Kenya Law
FIRST_YEAR = 1950
CURRENT_YEAR = date.today().year


def _extract_cases_from_page(soup, court_code: str) -> list[dict]:
    """Pull all judgment links from a listing page and return structured records."""
    cases = []
    seen_urls = set()

    for a in soup.find_all("a", href=CASE_LINK_RE):
        href = a["href"].strip()
        if href in seen_urls:
            continue
        seen_urls.add(href)

        raw_title = a.get_text(separator=" ", strip=True)
        if not raw_title:
            continue

        parsed = parse_case_title(raw_title)

        topics = None
        parent = a.find_parent("td") or a.find_parent("li")
        if parent:
            topic_spans = parent.find_all("span", class_=re.compile(r"topic|tag|badge", re.I))
            if topic_spans:
                topics = ", ".join(
                    s.get_text(strip=True) for s in topic_spans if s.get_text(strip=True)
                )

        cases.append({
            "title":         parsed.get("title"),
            "parties":       parsed.get("parties"),
            "case_number":   parsed.get("case_number"),
            "citation":      parsed.get("citation"),
            "court_code":    court_code,
            "year":          parsed.get("year"),
            "judgment_date": parsed.get("judgment_date"),
            "doc_type":      parsed.get("doc_type"),
            "topics":        topics,
            "url":           absolute_url(href),
        })

    return cases


def _get_court_total(soup) -> int | None:
    """Try to read the 'N judgments' counter from the court page."""
    for pattern in [
        re.compile(r"([\d,]+)\s+judgments?", re.I),
        re.compile(r"([\d,]+)\s+results?", re.I),
    ]:
        m = pattern.search(soup.get_text())
        if m:
            try:
                return int(m.group(1).replace(",", ""))
            except ValueError:
                pass
    return None


def _crawl_month(court_code: str, year: int, month: int, verbose: bool = False) -> int:
    """
    Crawl all pages for a single court/year/month combination.
    Resumes from the first unprocessed page with zero re-fetches of done pages.
    Returns count of genuinely new cases inserted.
    """
    base = f"{BASE_URL}/judgments/{court_code}/{year}/{month}/"
    total_new = 0

    # Jump straight to the first unprocessed page — no re-fetching old pages
    start_page = get_resume_page("cases", court_code, year=year, month=month)
    if start_page is None:
        return 0  # month fully done

    page = start_page

    while True:
        url = base if page == 1 else f"{base}?page={page}"

        try:
            soup = fetch(url)
        except PageNotFound:
            # 404 = no more pages for this month; mark done and move on
            try:
                mark_page_done("cases", court_code, page, year=year, month=month, has_next=False)
            except Exception:
                pass  # DB write failed but we still stop — 404 is definitive
            logger.debug("  %s %d-%02d p%d: 404, end of month", court_code, year, month, page)
            break
        except Exception as exc:
            logger.error("Failed fetch %s y=%d m=%02d p=%d: %s", court_code, year, month, page, exc)
            break

        cases = _extract_cases_from_page(soup, court_code)
        new_count = 0
        try:
            if cases:
                new_count = bulk_upsert_cases(cases)
                total_new += new_count
            next_page = has_next_page(soup)
            mark_page_done("cases", court_code, page, year=year, month=month, has_next=next_page)
        except Exception as exc:
            # Transient DB error (e.g. SSL reset) — log and skip this page;
            # get_resume_page will re-attempt it on the next run.
            logger.error("DB error %s y=%d m=%02d p=%d: %s", court_code, year, month, page, exc)
            break

        if cases:
            logger.info("  %s %d-%02d p%d: %d found, %d new",
                        court_code, year, month, page, len(cases), new_count)
        else:
            logger.debug("  %s %d-%02d p%d: 0 cases", court_code, year, month, page)

        if not next_page:
            break

        page += 1

    return total_new


def _crawl_year(court_code: str, year: int, listing_url: str) -> int:
    """
    Worker function: quick-check whether a court/year has any cases, then
    crawl all 12 months for that year. Returns total cases upserted.
    Designed to run inside a ThreadPoolExecutor worker thread.
    """
    try:
        year_soup = fetch(f"{listing_url}{year}/")
    except Exception as exc:
        logger.debug("Skip %s/%d (fetch error: %s)", court_code, year, exc)
        return 0

    if not _extract_cases_from_page(year_soup, court_code) and not has_next_page(year_soup):
        logger.debug("  %s %d: empty, skipping", court_code, year)
        return 0  # Empty year -- nothing to crawl

    logger.info("  %s %d: has data, crawling 12 months...", court_code, year)

    total = 0
    for month in range(1, 13):
        count = _crawl_month(court_code, year, month, verbose=False)
        total += count

    if total:
        logger.info("  %s %d: %d cases indexed", court_code, year, total)
    return total


def crawl_court(court_code: str, court_name: str, court_class: str,
                verbose: bool = True):
    """
    Crawl ALL judgments for a single court using parallel year workers.
    Years are distributed across CRAWL_WORKERS threads; month pages within
    each year are fetched sequentially by that worker.
    Fully resumable via crawl_progress checkpoints.
    """
    listing_url = f"{BASE_URL}/judgments/{court_code}/"
    logger.info("Crawling court %s (%s) with %d workers", court_code, court_name, CRAWL_WORKERS)

    # Get and store total judgments count
    try:
        soup = fetch(listing_url)
        total = _get_court_total(soup)
        if total:
            update_court_total(court_code, total)
        logger.info("  %s: ~%s judgments total", court_code, f"{total:,}" if total else "?")
    except Exception as exc:
        logger.warning("Could not fetch court overview for %s: %s", court_code, exc)

    years = list(range(CURRENT_YEAR, FIRST_YEAR - 1, -1))  # newest first
    grand_total = 0

    pbar = tqdm(total=len(years), desc=f"  {court_code}", unit="yr", leave=False) if verbose else None

    with ThreadPoolExecutor(max_workers=CRAWL_WORKERS) as executor:
        futures = {
            executor.submit(_crawl_year, court_code, yr, listing_url): yr
            for yr in years
        }
        for fut in as_completed(futures):
            yr = futures[fut]
            try:
                count = fut.result()
                grand_total += count
            except Exception as exc:
                logger.error("Year worker %s/%d failed: %s", court_code, yr, exc)
            if pbar is not None:
                pbar.set_postfix({"indexed": grand_total})
                pbar.update(1)

    if pbar is not None:
        pbar.close()

    logger.info("  [done] %s: %d total cases indexed", court_code, grand_total)


def crawl_all_courts(courts=None, verbose: bool = True):
    """
    Crawl the full case-law directory for all (or specified) courts.

    All (court, year) slices across every court run in parallel using
    CRAWL_WORKERS threads -- giving a ~CRAWL_WORKERS x speedup overall.
    courts: list of (code, name, class) tuples -- defaults to COURTS in config
    """
    if courts is None:
        courts = COURTS

    upsert_courts([
        {"code": code, "name": name, "class": cls,
         "listing_url": f"{BASE_URL}/judgments/{code}/"}
        for code, name, cls in courts
    ])

    # Build work list ordered YEAR-FIRST so workers spread across all courts
    # from the start rather than pile-driving a single court.
    # e.g. KESC-2026, KECA-2026, KEHC-2026 ... KESC-2025, KECA-2025 ...
    tasks = [
        (code, yr, f"{BASE_URL}/judgments/{code}/")
        for yr in range(CURRENT_YEAR, FIRST_YEAR - 1, -1)
        for code, _name, _cls in courts
    ]

    total_tasks = len(tasks)
    logger.info(
        "Starting parallel crawl: %d (court x year) tasks across %d workers",
        total_tasks, CRAWL_WORKERS,
    )

    grand_total = 0
    pbar = (
        tqdm(total=total_tasks, desc="Crawling", unit="yr-slice")
        if verbose else None
    )

    with ThreadPoolExecutor(max_workers=CRAWL_WORKERS) as executor:
        futures = {
            executor.submit(_crawl_year, code, yr, url): (code, yr)
            for code, yr, url in tasks
        }
        for fut in as_completed(futures):
            code, yr = futures[fut]
            try:
                count = fut.result()
                grand_total += count
            except Exception as exc:
                logger.error("Task %s/%d: %s", code, yr, exc)
            if pbar is not None:
                pbar.set_postfix({"indexed": f"{grand_total:,}"})
                pbar.update(1)

    if pbar is not None:
        pbar.close()

    print(f"[OK] All courts crawled. {grand_total:,} cases indexed.")


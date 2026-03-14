"""
Live test: fetch KESC page 1 and one statute page, check extraction.
"""
import sys
sys.path.insert(0, r"c:\Users\victo\Desktop\kenyalaw and statutes")

from crawler.utils import fetch, get_total_pages, extract_full_text
from crawler.cases import _extract_cases_from_page
from crawler.statutes import _extract_statutes_from_listing

# ── Test case listing page ────────────────────────────────────────────────────
print("=== KESC listing page 1 ===")
soup = fetch("https://new.kenyalaw.org/judgments/KESC/")
pages = get_total_pages(soup)
print(f"Total pages detected: {pages}")
cases = _extract_cases_from_page(soup, "KESC")
print(f"Cases found on page 1: {len(cases)}")
if cases:
    c = cases[0]
    print(f"  First case URL   : {c['url']}")
    print(f"  Citation         : {c['citation']}")
    print(f"  Parties          : {c['parties']}")
    print(f"  Date             : {c['judgment_date']}")
    print(f"  Doc type         : {c['doc_type']}")

# ── Test statute listing ──────────────────────────────────────────────────────
print("\n=== Statute listing page 1 ===")
soup2 = fetch("https://new.kenyalaw.org/legislation/all")
pages2 = get_total_pages(soup2)
print(f"Total pages detected: {pages2}")
statutes = _extract_statutes_from_listing(soup2)
print(f"Statutes found on page 1: {len(statutes)}")
if statutes:
    s = statutes[0]
    print(f"  First statute    : {s['name']}")
    print(f"  Chapter          : {s['chapter']}")
    print(f"  URL              : {s['url']}")

# ── Test individual statute full text ─────────────────────────────────────────
if statutes:
    print(f"\n=== Downloading full text: {statutes[0]['name']} ===")
    soup3 = fetch(statutes[0]["url"])
    text = extract_full_text(soup3)
    print(f"  Full text length : {len(text)} chars")
    print(f"  First 300 chars  :\n{text[:300]}")

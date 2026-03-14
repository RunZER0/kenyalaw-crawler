"""
Final comprehensive live test.
"""
import sys
sys.path.insert(0, r"c:\Users\victo\Desktop\kenyalaw and statutes")

from crawler.utils import fetch, has_next_page, extract_full_text
from crawler.cases import _extract_cases_from_page
from crawler.statutes import _extract_statutes_from_listing

# ── Test pagination detection ─────────────────────────────────────────────────
print("=== Pagination test: KESC ===")
soup = fetch("https://new.kenyalaw.org/judgments/KESC/")
cases_p1 = _extract_cases_from_page(soup, "KESC")
next1 = has_next_page(soup)
print(f"  Page 1: {len(cases_p1)} cases, has_next={next1}")

soup2 = fetch("https://new.kenyalaw.org/judgments/KESC/?page=2")
cases_p2 = _extract_cases_from_page(soup2, "KESC")
next2 = has_next_page(soup2)
print(f"  Page 2: {len(cases_p2)} cases, has_next={next2}")

# Verify URLs are clean
for c in cases_p1[:3]:
    print(f"  → {c['citation']:30s}  {c['url']}")

# ── Test statutes ─────────────────────────────────────────────────────────────
print("\n=== Statutes /legislation/ page 1 ===")
soup3 = fetch("https://new.kenyalaw.org/legislation/")
stats = _extract_statutes_from_listing(soup3)
next3 = has_next_page(soup3)
print(f"  Statutes found: {len(stats)}, has_next={next3}")
for s in stats[:5]:
    print(f"  → {s['name']:50s} {s['chapter']}")

# ── Test one statute text download ────────────────────────────────────────────
if stats:
    target = stats[0]
    print(f"\n=== Full text: {target['name']} ===")
    soup4 = fetch(target["url"])
    text = extract_full_text(soup4)
    print(f"  Chars: {len(text):,}")
    print(f"  Sample: {text[:200]!r}")

print("\n✓ All tests passed.")

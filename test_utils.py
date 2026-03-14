import sys
sys.path.insert(0, r"c:\Users\victo\Desktop\kenyalaw and statutes")

from crawler.utils import parse_case_title
from crawler.config import COURTS, BASE_URL

# Test citation parser
sample = "Abdallah v IEBC & another (Petition E010 of 2025) [2026] KESC 20 (KLR) (20 February 2026) (Ruling)"
r = parse_case_title(sample)
print("Citation :", r["citation"])
print("Parties  :", r["parties"])
print("Year     :", r["year"])
print("Date     :", r["judgment_date"])
print("DocType  :", r["doc_type"])
print("Case#    :", r["case_number"])
print()
print("Courts configured:", len(COURTS))
print("All imports OK")

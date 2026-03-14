"""
Configuration for the Kenya Law crawler.
Copy .env.example to .env and fill in your DATABASE_URL.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── Database ────────────────────────────────────────────────────────────────
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/kenyalaw"
)

# ── Request settings ─────────────────────────────────────────────────────────
BASE_URL = "https://new.kenyalaw.org"
REQUEST_DELAY  = float(os.getenv("REQUEST_DELAY",   "1.2"))   # seconds between requests
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))
MAX_RETRIES    = int(os.getenv("MAX_RETRIES",    "5"))
# Number of parallel worker threads for the case crawler.
# Workers spend most of their time sleeping (REQUEST_DELAY between fetches),
# so more workers = more throughput without hammering the server.
# 12 workers × 1.2 s delay ≈ 10 concurrent requests in flight at any time.
CRAWL_WORKERS  = int(os.getenv("CRAWL_WORKERS",  "12"))
USER_AGENT = (
    "Mozilla/5.0 (compatible; KenyaLawCrawler/1.0; "
    "+https://github.com/kenyalaw-research)"
)

# ── Courts to crawl ──────────────────────────────────────────────────────────
# Each entry: (court_code, court_name, court_class)
COURTS = [
    # Superior Courts
    ("KESC",   "Supreme Court",                          "superior"),
    ("KECA",   "Court of Appeal",                        "superior"),
    ("KEHC",   "High Court",                             "superior"),
    ("KEELRC", "Employment and Labour Relations Court",  "superior"),
    ("KEELC",  "Environment and Land Court",             "superior"),
    ("KEIC",   "Industrial Court",                       "superior"),
    # Subordinate Courts
    ("KEMC",   "Magistrate's Court",                     "subordinate"),
    ("KEKC",   "Kadhis Courts",                          "subordinate"),
    # Small Claims
    ("SCC",    "Small Claims Court",                     "small_claims"),
    # Civil & Human Rights Tribunals
    ("KECMAT", "Communication and Multimedia Appeals Tribunal", "tribunal"),
    ("KEEAT",  "Education Appeals Tribunal",             "tribunal"),
    ("KEHAT",  "HIV and AIDS Tribunal",                  "tribunal"),
    ("KELEAT", "Legal Education Appeals Tribunal",       "tribunal"),
    ("KEPPDT", "Political Parties Disputes Tribunal",    "tribunal"),
    ("KESDT",  "Sports Disputes Tribunal",               "tribunal"),
    ("KESCAT", "State Corporations Appeals Tribunal",    "tribunal"),
    # Commercial Tribunals
    ("KECMT",  "Capital Markets Tribunal",               "tribunal"),
    ("KECT",   "Competition Tribunal",                   "tribunal"),
    ("KECPT",  "Cooperative Tribunal",                   "tribunal"),
    ("KEIAT",  "Insurance Appeals Tribunal",             "tribunal"),
    ("KEMSET", "Micro and Small Enterprises Tribunal",   "tribunal"),
    ("KENCCART", "National Civil Aviation Administrative Review Tribunal", "tribunal"),
    ("KEST",   "Standards Tribunal",                    "tribunal"),
    ("KETAT",  "Tax Appeal Tribunal",                   "tribunal"),
    ("KETLABT", "Transport Licensing Appeals Board",     "tribunal"),
    # Environment & Land Tribunals
    ("KEBPRT", "Business Premises Rent Tribunal",        "tribunal"),
    ("KEET",   "Energy and Petroleum Tribunal",          "tribunal"),
    ("KELAT",  "Land Acquisition Tribunal",              "tribunal"),
    ("KENET",  "National Environment Tribunal",          "tribunal"),
    ("KERRT",  "Rent Restriction Tribunal",              "tribunal"),
    ("WAT",    "Water Appeals Tribunal",                 "tribunal"),
    # Intellectual Property Tribunals
    ("CPT",    "Copyright Tribunal",                     "tribunal"),
    ("KEIPT",  "Industrial Property Tribunal",           "tribunal"),
    # Regional / International
    ("AfCHPR", "African Court on Human and Peoples Rights", "international"),
    ("CT",     "Continental Court",                      "international"),
]

# Legislation listing (paginated)
LEGISLATION_URL = f"{BASE_URL}/legislation/"

# ── MICUSP ───────────────────────────────────────────────────────────────────
MICUSP_BASE_URL   = "https://elicorpora.info"
MICUSP_BROWSE_URL = f"{MICUSP_BASE_URL}/browse"
MICUSP_PDF_DIR    = os.getenv("MICUSP_PDF_DIR", r"C:\Users\victo\Desktop\micusp_pdfs")
MICUSP_PAGE_SIZE  = 20

# ── BAWE ─────────────────────────────────────────────────────────────────────
BAWE_ZIP_URL = (
    "https://ota.bodleian.ox.ac.uk/repository/xmlui/bitstream/"
    "handle/20.500.12024/2539/2539.zip?sequence=3&isAllowed=y"
)
BAWE_PDF_DIR = os.getenv("BAWE_PDF_DIR", r"C:\Users\victo\Desktop\bawe_pdfs")
LEGISLATION_ALL_URL = f"{BASE_URL}/legislation/all"

# ── Output ───────────────────────────────────────────────────────────────────
STATUTE_TEXT_DIR = os.getenv("STATUTE_TEXT_DIR", "statutes_text")
# ── MICUSP ───────────────────────────────────────────────────────────────
MICUSP_BASE_URL  = "https://elicorpora.info"
MICUSP_BROWSE_URL = f"{MICUSP_BASE_URL}/browse"
MICUSP_PDF_DIR   = os.getenv("MICUSP_PDF_DIR", r"C:\Users\victo\Desktop\micusp_pdfs")
MICUSP_PAGE_SIZE = 20   # papers per page (fixed by the site)

"""
PostgreSQL database setup and operations for the Kenya Law crawler.
"""
import psycopg2
from psycopg2.extras import execute_values, RealDictCursor
from contextlib import contextmanager
from crawler.config import DATABASE_URL

# ── Schema ────────────────────────────────────────────────────────────────────
SCHEMA_SQL = """
-- Courts registry
CREATE TABLE IF NOT EXISTS courts (
    code        VARCHAR(20) PRIMARY KEY,
    name        TEXT        NOT NULL,
    class       TEXT,
    listing_url TEXT,
    total_judgments INTEGER
);

-- Full case directory
CREATE TABLE IF NOT EXISTS cases (
    id          SERIAL PRIMARY KEY,
    title       TEXT        NOT NULL,
    parties     TEXT,
    case_number TEXT,
    citation    TEXT,
    court_code  VARCHAR(20) REFERENCES courts(code),
    year        INTEGER,
    judgment_date  DATE,
    doc_type    TEXT,
    topics      TEXT,
    url         TEXT        UNIQUE NOT NULL,
    scraped_at  TIMESTAMP   DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cases_court  ON cases(court_code);
CREATE INDEX IF NOT EXISTS idx_cases_year   ON cases(year);
CREATE INDEX IF NOT EXISTS idx_cases_citation ON cases(citation);

-- In-force Acts / Statutes
CREATE TABLE IF NOT EXISTS statutes (
    id          SERIAL PRIMARY KEY,
    name        TEXT        NOT NULL,
    chapter     TEXT,
    url         TEXT        UNIQUE NOT NULL,
    full_text   TEXT,
    scraped_at  TIMESTAMP   DEFAULT NOW()
);

-- MICUSP (Michigan Corpus of Upper-level Student Papers)
CREATE TABLE IF NOT EXISTS micusp_papers (
    id          SERIAL PRIMARY KEY,
    paper_id    VARCHAR(30) UNIQUE NOT NULL,  -- e.g. BIO.G0.15.1
    title       TEXT,
    discipline  TEXT,
    paper_type  TEXT,
    pdf_url     TEXT,
    pdf_path    TEXT,                         -- local file path if saved to disk
    scraped_at  TIMESTAMP   DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_micusp_discipline ON micusp_papers(discipline);
CREATE INDEX IF NOT EXISTS idx_micusp_paper_type ON micusp_papers(paper_type);

-- Crawl checkpoint (so we can resume after interruption)
CREATE TABLE IF NOT EXISTS crawl_progress (
    id          SERIAL PRIMARY KEY,
    task_type   VARCHAR(20) NOT NULL,   -- 'cases' | 'statutes'
    court_code  VARCHAR(20),
    year        INTEGER,
    month       INTEGER,
    page        INTEGER     DEFAULT 1,
    completed   BOOLEAN     DEFAULT FALSE,
    completed_at TIMESTAMP,
    has_next    BOOLEAN     DEFAULT FALSE,
    UNIQUE (task_type, court_code, year, month, page)
);
"""


MIGRATE_SQL = """
DO $$
BEGIN
    -- Add year column if missing
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name='crawl_progress' AND column_name='year'
    ) THEN
        ALTER TABLE crawl_progress ADD COLUMN year INTEGER;
    END IF;
    -- Add month column if missing
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name='crawl_progress' AND column_name='month'
    ) THEN
        ALTER TABLE crawl_progress ADD COLUMN month INTEGER;
    END IF;
    -- Add has_next column if missing
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name='crawl_progress' AND column_name='has_next'
    ) THEN
        ALTER TABLE crawl_progress ADD COLUMN has_next BOOLEAN DEFAULT FALSE;
    END IF;
END$$;
-- Backfill has_next=TRUE for any page that has a page+1 recorded in the same group.
-- This correctly marks intermediate pages vs final pages for existing rows.
UPDATE crawl_progress cp
SET has_next = TRUE
WHERE EXISTS (
    SELECT 1 FROM crawl_progress cp2
    WHERE cp2.task_type    = cp.task_type
      AND cp2.court_code IS NOT DISTINCT FROM cp.court_code
      AND cp2.year       IS NOT DISTINCT FROM cp.year
      AND cp2.month      IS NOT DISTINCT FROM cp.month
      AND cp2.page       = cp.page + 1
)
  AND (cp.has_next IS NULL OR cp.has_next = FALSE);
-- Drop old unique constraint if it exists and lacks year/month
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'crawl_progress_task_type_court_code_page_key'
    ) THEN
        ALTER TABLE crawl_progress DROP CONSTRAINT crawl_progress_task_type_court_code_page_key;
    END IF;
END$$;
-- Create new unique constraint if it doesn't exist
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'crawl_progress_task_type_court_code_year_month_page_key'
    ) THEN
        ALTER TABLE crawl_progress
            ADD CONSTRAINT crawl_progress_task_type_court_code_year_month_page_key
            UNIQUE (task_type, court_code, year, month, page);
    END IF;
END$$;
"""

@contextmanager
def get_conn():
    conn = psycopg2.connect(DATABASE_URL)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Create all tables (idempotent)."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
            cur.execute(MIGRATE_SQL)
    print("[OK] Database schema initialised")


# ── Court helpers ─────────────────────────────────────────────────────────────

def upsert_courts(courts: list[dict]):
    sql = """
        INSERT INTO courts (code, name, class, listing_url)
        VALUES %s
        ON CONFLICT (code) DO UPDATE SET
            name = EXCLUDED.name,
            class = EXCLUDED.class,
            listing_url = EXCLUDED.listing_url
    """
    rows = [(c["code"], c["name"], c["class"], c["listing_url"]) for c in courts]
    with get_conn() as conn:
        with conn.cursor() as cur:
            execute_values(cur, sql, rows)


def update_court_total(code: str, total: int):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE courts SET total_judgments = %s WHERE code = %s",
                (total, code)
            )


# ── Case helpers ──────────────────────────────────────────────────────────────

def bulk_upsert_cases(cases: list[dict]) -> int:
    """Upsert cases and return the count of genuinely new rows inserted."""
    if not cases:
        return 0
    sql = """
        INSERT INTO cases
            (title, parties, case_number, citation, court_code, year,
             judgment_date, doc_type, topics, url)
        VALUES %s
        ON CONFLICT (url) DO UPDATE SET
            title        = EXCLUDED.title,
            parties      = EXCLUDED.parties,
            citation     = EXCLUDED.citation,
            judgment_date = EXCLUDED.judgment_date,
            doc_type     = EXCLUDED.doc_type,
            topics       = EXCLUDED.topics,
            scraped_at   = NOW()
        RETURNING (xmax = 0)::int
    """
    rows = [
        (
            c.get("title"), c.get("parties"), c.get("case_number"),
            c.get("citation"), c.get("court_code"), c.get("year"),
            c.get("judgment_date"), c.get("doc_type"), c.get("topics"),
            c["url"]
        )
        for c in cases
    ]
    with get_conn() as conn:
        with conn.cursor() as cur:
            results = execute_values(cur, sql, rows, fetch=True)
            return sum(r[0] for r in results)


def case_url_exists(url: str) -> bool:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM cases WHERE url = %s", (url,))
            return cur.fetchone() is not None


# ── Statute helpers ───────────────────────────────────────────────────────────

def upsert_statute(name: str, chapter: str, url: str, full_text: str | None = None):
    sql = """
        INSERT INTO statutes (name, chapter, url, full_text)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (url) DO UPDATE SET
            name      = EXCLUDED.name,
            chapter   = EXCLUDED.chapter,
            full_text = COALESCE(EXCLUDED.full_text, statutes.full_text),
            scraped_at = NOW()
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (name, chapter, url, full_text))


def statute_url_exists(url: str) -> bool:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM statutes WHERE url = %s AND full_text IS NOT NULL", (url,))
            return cur.fetchone() is not None


# ── MICUSP helpers ────────────────────────────────────────────────────────────

def upsert_micusp_paper(paper_id: str, title: str, discipline: str,
                        paper_type: str, pdf_url: str,
                        pdf_path: str | None = None):
    sql = """
        INSERT INTO micusp_papers (paper_id, title, discipline, paper_type, pdf_url, pdf_path)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (paper_id) DO UPDATE SET
            title       = EXCLUDED.title,
            discipline  = EXCLUDED.discipline,
            paper_type  = EXCLUDED.paper_type,
            pdf_url     = EXCLUDED.pdf_url,
            pdf_path    = COALESCE(EXCLUDED.pdf_path, micusp_papers.pdf_path),
            scraped_at  = NOW()
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (paper_id, title, discipline, paper_type, pdf_url, pdf_path))


def micusp_paper_exists(paper_id: str) -> bool:
    """Return True if this paper already has a PDF path saved (already downloaded)."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM micusp_papers WHERE paper_id = %s AND pdf_path IS NOT NULL",
                (paper_id,)
            )
            return cur.fetchone() is not None


# ── Progress helpers ───────────────────────────────────────────────────────────

def is_page_done(task_type: str, court_code: str | None, page: int,
                 year: int | None = None, month: int | None = None) -> bool:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT completed FROM crawl_progress
                   WHERE task_type = %s
                     AND court_code IS NOT DISTINCT FROM %s
                     AND year  IS NOT DISTINCT FROM %s
                     AND month IS NOT DISTINCT FROM %s
                     AND page  = %s""",
                (task_type, court_code, year, month, page)
            )
            row = cur.fetchone()
            return bool(row and row[0])


def mark_page_done(task_type: str, court_code: str | None, page: int,
                   year: int | None = None, month: int | None = None,
                   has_next: bool = False):
    sql = """
        INSERT INTO crawl_progress
            (task_type, court_code, year, month, page, completed, completed_at, has_next)
        VALUES (%s, %s, %s, %s, %s, TRUE, NOW(), %s)
        ON CONFLICT (task_type, court_code, year, month, page) DO UPDATE SET
            completed    = TRUE,
            completed_at = NOW(),
            has_next     = EXCLUDED.has_next
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (task_type, court_code, year, month, page, has_next))


def get_resume_page(task_type: str, court_code: str | None,
                    year: int | None = None, month: int | None = None) -> int | None:
    """
    Return the page number to start/resume crawling from.
    - Returns 1 if no progress recorded yet.
    - Returns None if all pages are done (last completed page had has_next=False).
    - Returns max_done_page + 1 if the last done page had has_next=True (or NULL, conservative).
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT page, has_next FROM crawl_progress
                   WHERE task_type = %s
                     AND court_code IS NOT DISTINCT FROM %s
                     AND year  IS NOT DISTINCT FROM %s
                     AND month IS NOT DISTINCT FROM %s
                     AND completed = TRUE
                   ORDER BY page DESC LIMIT 1""",
                (task_type, court_code, year, month)
            )
            row = cur.fetchone()
            if row is None:
                return 1           # no progress at all
            last_page, had_next = row
            if had_next is False:  # explicitly False = was last page
                return None        # month fully done, nothing to fetch
            return last_page + 1   # had_next True or NULL = try next page

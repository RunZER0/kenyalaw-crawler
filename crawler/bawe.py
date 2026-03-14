"""
BAWE (British Academic Written English) corpus downloader
Source: Oxford Text Archive
  https://ota.bodleian.ox.ac.uk/repository/xmlui/handle/20.500.12024/2539

License: CC BY-NC-SA 3.0 — free to non-commercial researchers.

Strategy
--------
1.  Download the corpus ZIP (~108 MB) once and cache it locally.
2.  Enumerate all TEI-XML essays inside the ZIP.
3.  Parse each XML: extract metadata (paper_id, discipline, genre) and body text.
4.  Render each essay to PDF using fpdf2, saving to:
        BAWE_PDF_DIR / {discipline} / {paper_id}.pdf
5.  Already-converted PDFs are skipped by checking disk (no DB needed).
"""

import logging
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import requests
from fpdf import FPDF
from tqdm import tqdm

from crawler.config import (
    BAWE_PDF_DIR,
    BAWE_ZIP_URL,
    REQUEST_TIMEOUT,
    USER_AGENT,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
#  TEI-XML parsing helpers                                                     #
# --------------------------------------------------------------------------- #

# BAWE files use the TEI P4 namespace (or no namespace — varies by file)
_TEI_NS = "{http://www.tei-c.org/ns/1.0}"


def _strip_ns(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def _flatten_text(elem) -> str:
    """Recursively collect all text inside an XML element."""
    parts: list[str] = []
    if elem.text:
        parts.append(elem.text)
    for child in elem:
        parts.append(_flatten_text(child))
        if child.tail:
            parts.append(child.tail)
    return " ".join(p for p in "".join(parts).split("\n") if p.strip())


def _find(parent, *local_names):
    """Find the first element matching any of the local tag names (ignoring NS)."""
    for name in local_names:
        # try with TEI namespace
        el = parent.find(f".//{_TEI_NS}{name}")
        if el is not None:
            return el
        # try without namespace
        el = parent.find(f".//{name}")
        if el is not None:
            return el
    return None


def _findtext(parent, *local_names) -> str:
    el = _find(parent, *local_names)
    return (el.text or "").strip() if el is not None else ""


def _source_meta(root) -> dict:
    """Extract all <p n="..."> values from <sourceDesc> into a dict."""
    meta: dict[str, str] = {}
    src = _find(root, "sourceDesc")
    if src is None:
        return meta
    for p in src.iter():
        if _strip_ns(p.tag) == "p":
            n = p.get("n", "")
            if n and p.text:
                meta[n] = p.text.strip()
    return meta


def _extract_body(elem, paragraphs: list) -> None:
    """
    Recursively walk body elements.
    When we hit a <head> or <p> we collect its full text and stop recursing
    into it (to avoid double-counting nested <s> / <p> elements).
    """
    tag = _strip_ns(elem.tag)
    if tag == "head":
        txt = re.sub(r"\s+", " ", _flatten_text(elem)).strip()
        if txt and len(txt) > 2:
            paragraphs.append(("head", txt))
    elif tag == "p":
        txt = re.sub(r"\s+", " ", _flatten_text(elem)).strip()
        if len(txt) > 15:   # skip trivially short/empty paragraphs
            paragraphs.append(("p", txt))
    else:
        for child in elem:
            _extract_body(child, paragraphs)


def _parse_bawe_xml(xml_bytes: bytes, xml_name: str = "") -> dict | None:
    """
    Parse a BAWE TEI P4 XML file.
    BAWE uses <TEI.2 id="_0001a"> (not TEI P5).
    Metadata lives in <sourceDesc><p n="discipline">, <p n="genre family">, etc.
    Body lives in <text><body><div1><p><s>...
    """
    # Strip DOCTYPE declaration — ET doesn't fetch external DTDs but the
    # declaration can occasionally trip up the parser on some Python builds.
    raw = xml_bytes.decode("utf-8", errors="replace")
    raw = re.sub(r"<!DOCTYPE[^>]*(?:>|\[.*?\]\s*>)", "", raw, flags=re.DOTALL)

    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        logger.warning("XML parse error in %s: %s", xml_name, exc)
        return None

    # ── Paper ID ──────────────────────────────────────────────────────────── #
    # Root element is <TEI.2 id="_0001a">; strip the leading underscore.
    paper_id = root.get("id", "").lstrip("_")
    if not paper_id:
        paper_id = Path(xml_name).stem  # fallback: use filename without extension

    # ── Title ─────────────────────────────────────────────────────────────── #
    title_el = _find(root, "title")
    title = (title_el.text or "").strip() if title_el is not None else ""

    # ── Metadata from <sourceDesc><p n="..."> ─────────────────────────────── #
    smeta     = _source_meta(root)
    discipline = smeta.get("discipline", "General") or "General"
    genre      = smeta.get("genre family", "")
    date       = smeta.get("date", "")
    module     = smeta.get("module title", "")

    # ── Body ──────────────────────────────────────────────────────────────── #
    paragraphs: list[tuple[str, str]] = []
    body = _find(root, "body")
    if body is not None:
        _extract_body(body, paragraphs)

    return {
        "paper_id":   paper_id,
        "title":      title or module or "Untitled Essay",
        "genre":      genre,
        "discipline": discipline,
        "year":       date[:4] if date else "",
        "paragraphs": paragraphs,
    }


# --------------------------------------------------------------------------- #
#  PDF rendering                                                               #
# --------------------------------------------------------------------------- #

class _BAWEDoc(FPDF):
    """Minimal FPDF subclass with header and footer."""

    def __init__(self, paper_id: str, discipline: str, genre: str):
        super().__init__()
        self._paper_id   = paper_id
        self._discipline = discipline
        self._genre      = genre

    def header(self):
        self.set_font("Helvetica", "B", 7.5)
        self.set_text_color(140, 140, 140)
        label = f"BAWE Corpus  ·  {self._paper_id}  ·  {self._discipline}"
        if self._genre:
            label += f"  ·  {self._genre}"
        self.cell(0, 5, label, align="L")
        self.ln(7)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(170, 170, 170)
        self.cell(
            0, 5,
            f"Page {self.page_no()}  ·  "
            "British Academic Written English Corpus (CC BY-NC-SA 3.0)",
            align="C",
        )


def _render_pdf(meta: dict) -> bytes:
    """Convert parsed essay metadata + paragraphs to PDF bytes."""
    pdf = _BAWEDoc(
        paper_id=meta["paper_id"],
        discipline=meta["discipline"],
        genre=meta["genre"],
    )
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # ── Title ──────────────────────────────────────────────────────────────── #
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(15, 15, 15)
    pdf.multi_cell(0, 7, meta["title"], align="L")
    pdf.ln(3)

    # ── Metadata line ─────────────────────────────────────────────────────── #
    parts = [p for p in [meta["discipline"], meta["genre"], meta["year"]] if p]
    if parts:
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(110, 110, 110)
        pdf.cell(0, 5, "  ·  ".join(parts), align="L")
        pdf.ln(3)

    # ── Divider ───────────────────────────────────────────────────────────── #
    pdf.set_draw_color(210, 210, 210)
    y = pdf.get_y() + 2
    pdf.line(pdf.get_x(), y, pdf.get_x() + 172, y)
    pdf.ln(7)

    # ── Body ──────────────────────────────────────────────────────────────── #
    pdf.set_text_color(25, 25, 25)
    for kind, text in meta["paragraphs"]:
        if kind == "head":
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.ln(3)
            pdf.multi_cell(0, 6, text, align="L")
            pdf.ln(1)
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 5.5, text, align="J")
            pdf.ln(2.5)

    return bytes(pdf.output())


# --------------------------------------------------------------------------- #
#  Destination path                                                            #
# --------------------------------------------------------------------------- #

def _pdf_dest(paper_id: str, discipline: str) -> Path:
    safe = discipline.replace("/", "-").replace(" ", "_")
    return Path(BAWE_PDF_DIR) / safe / f"{paper_id}.pdf"


# --------------------------------------------------------------------------- #
#  Main entry point                                                            #
# --------------------------------------------------------------------------- #

def crawl_bawe(verbose: bool = True):
    """
    Download the BAWE corpus ZIP, parse TEI-XML essays, and render each to PDF.
    Already-converted PDFs are skipped automatically.  No database connection needed.
    """
    zip_cache = Path(BAWE_PDF_DIR) / ".cache" / "bawe_corpus.zip"
    zip_cache.parent.mkdir(parents=True, exist_ok=True)

    # ── Step 1: download ZIP ─────────────────────────────────────────────── #
    if zip_cache.exists():
        print(f"[BAWE] Using cached ZIP: {zip_cache}")
    else:
        print("[BAWE] Downloading corpus ZIP (~108 MB) from Oxford Text Archive …")
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
        try:
            with session.get(
                BAWE_ZIP_URL, stream=True, timeout=REQUEST_TIMEOUT * 4
            ) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("content-length", 0))
                downloaded = 0
                with zip_cache.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=65536):
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if verbose and total_bytes:
                            pct = downloaded / total_bytes * 100
                            print(
                                f"\r[BAWE] {pct:5.1f}%  "
                                f"({downloaded // 1_048_576} / {total_bytes // 1_048_576} MB)",
                                end="",
                                flush=True,
                            )
        except Exception as exc:
            print(f"\n[BAWE] Download failed: {exc}")
            if zip_cache.exists():
                zip_cache.unlink()
            return
        print(f"\n[BAWE] Download complete → {zip_cache}")

    # ── Step 2: enumerate XML files ──────────────────────────────────────── #
    try:
        with zipfile.ZipFile(zip_cache, "r") as zf:
            xml_files = sorted(
                n for n in zf.namelist()
                if n.endswith(".xml") and "dtd" not in n.lower() and "header" not in n.lower()
            )
    except zipfile.BadZipFile as exc:
        print(f"[BAWE] Bad ZIP file ({exc}). Deleting cache — re-run to re-download.")
        zip_cache.unlink(missing_ok=True)
        return

    print(f"[BAWE] {len(xml_files)} XML essays found in ZIP")
    print(f"[BAWE] Converting to PDF → {BAWE_PDF_DIR}")

    # ── Step 3: convert each XML → PDF ──────────────────────────────────── #
    success = skip = fail = 0
    iter_ = tqdm(xml_files, desc="BAWE → PDF", unit="essay") if verbose else xml_files

    with zipfile.ZipFile(zip_cache, "r") as zf:
        for xml_name in iter_:
            try:
                xml_bytes = zf.read(xml_name)
                meta = _parse_bawe_xml(xml_bytes, xml_name)

                if not meta:
                    logger.warning("Could not parse %s", xml_name)
                    fail += 1
                    continue

                if not meta["paragraphs"]:
                    logger.warning("No body text in %s — skipping", xml_name)
                    fail += 1
                    continue

                dest = _pdf_dest(meta["paper_id"], meta["discipline"])

                if dest.exists():
                    skip += 1
                    continue

                dest.parent.mkdir(parents=True, exist_ok=True)
                pdf_bytes = _render_pdf(meta)
                dest.write_bytes(pdf_bytes)
                logger.info("Saved %s", dest)
                success += 1

            except Exception as exc:
                logger.error("Failed %s: %s", xml_name, exc)
                fail += 1

    print(
        f"\n[BAWE] Done.  "
        f"Converted: {success}  |  Already had: {skip}  |  Failed: {fail}"
    )
    print(f"[BAWE] Saved to: {BAWE_PDF_DIR}")

"""
Training-data pipeline — OpenAI GPT-4.1-mini, AI-Humanizer focus
=================================================================
Made by RunZer0

PURPOSE
-------
Train a model to transform AI-generated academic text into natural human
student writing while:
  • Preserving all quoted passages VERBATIM
  • Preserving all citations and reference lists EXACTLY
  • Preserving paragraph structure / section headings
  • Producing properly formatted multi-paragraph output

FOUR INDEPENDENT JOBS (each can run separately):
  run_sft()      → sft_train.jsonl    token budget: 2 000 000
  run_dpo()      → dpo_train.jsonl    token budget: 1 500 000
  run_eval_sft() → sft_eval.jsonl     token budget:   250 000
  run_eval_dpo() → dpo_eval.jsonl     token budget:   200 000
  Total limit: ≤ 5 000 000 tokens across all four files combined.

STRICT PARTITION RULE
---------------------
An essay assigned to SFT can NEVER appear in DPO or evals, and vice-versa.
The partition is computed once and saved to .partition.json so re-runs are
deterministic and consistent.

ESSAY SELECTION
---------------
• Quality scored: length, citations, paragraph structure, in-text quotes
• Domain-balanced: no single discipline > 30 % of any pool
• Minimum 300 words; maximum ~6 000 words per essay

CHECKPOINT / RESUME
-------------------
Each job has its own checkpoint file. If a run is killed mid-way, the next
run picks up exactly where it left off — no duplicate API calls, no data loss.

OUTPUT FORMATS
--------------
SFT / SFT-eval  : {"messages": [{system}, {user}, {assistant}]}
DPO / DPO-eval  : OpenAI preference format with preferred / non_preferred output
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import pickle
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Optional

import pypdf

try:
    import tiktoken
    def _count_tokens(text: str) -> int:
        try:
            enc = tiktoken.get_encoding("o200k_base")   # GPT-4o / GPT-4.1 family
            return len(enc.encode(text))
        except Exception:
            return max(1, len(text) // 4)
except ImportError:
    def _count_tokens(text: str) -> int:  # type: ignore[misc]
        return max(1, len(text) // 4)

from openai import AsyncOpenAI
from openai import RateLimitError as _OAIRateLimitError

from .bawe import _parse_bawe_xml
from .config import MICUSP_PDF_DIR, BAWE_PDF_DIR

log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────── #

TRAINING_DIR = Path(os.getenv("TRAINING_DIR", r"C:\Users\victo\Desktop\lax_training"))

SFT_TRAIN_FILE  = TRAINING_DIR / "sft_train.jsonl"
DPO_TRAIN_FILE  = TRAINING_DIR / "dpo_train.jsonl"
SFT_EVAL_FILE   = TRAINING_DIR / "sft_eval.jsonl"
DPO_EVAL_FILE   = TRAINING_DIR / "dpo_eval.jsonl"
PARTITION_FILE  = TRAINING_DIR / ".partition.json"

CHECKPOINT_SFT      = TRAINING_DIR / ".ckpt_sft.json"
CHECKPOINT_DPO      = TRAINING_DIR / ".ckpt_dpo.json"
CHECKPOINT_EVAL_SFT = TRAINING_DIR / ".ckpt_eval_sft.json"
CHECKPOINT_EVAL_DPO = TRAINING_DIR / ".ckpt_eval_dpo.json"
ESSAY_CACHE_FILE    = TRAINING_DIR / ".essays_cache.pkl"

DEFAULT_CONCURRENCY = 5   # conservative — avoids 429 rate-limit bursts
OPENAI_MODEL        = "gpt-4.1-mini"

# Global rate-limit gate: when a 429 is received, all workers pause here
# until the cooldown expires.  This prevents a thundering-herd of retries.
_RL_LOCK    = None   # asyncio.Lock — created inside the event loop
_RL_UNTIL   = 0.0    # epoch seconds; workers sleep until this time
_PARTITION_CACHE: dict | None = None   # built once per process; avoids save/reload race

# ── Token budgets ─────────────────────────────────────────────────────────── #

TOKEN_BUDGET_SFT_TRAIN  = 2_000_000
TOKEN_BUDGET_DPO_TRAIN  = 1_500_000
TOKEN_BUDGET_SFT_EVAL   =   250_000
TOKEN_BUDGET_DPO_EVAL   =   200_000
TOKEN_BUDGET_TOTAL      = 5_000_000

# ── Essay count caps (applied on top of token budgets) ────────────────────── #

MAX_ESSAYS_SFT_TRAIN  = 50
MAX_ESSAYS_DPO_TRAIN  = 50
MAX_ESSAYS_SFT_EVAL   =  6
MAX_ESSAYS_DPO_EVAL   =  6

# ── Essay constraints ─────────────────────────────────────────────────────── #

MIN_WORDS       = 600    # below this, essays lack enough paragraph structure for humanizer training
MAX_WORDS       = 6_000
MAX_DOMAIN_PCT  = 0.30   # no single discipline > 30% of any pool

# ── Prompts ───────────────────────────────────────────────────────────────── #

HUMANIZER_SYSTEM = """\
Rewrite the input to sound like natural human academic writing.
Preserve all quoted passages, citations, and references exactly.
Do not copy sentence structure — rephrase every sentence.
Return only the rewritten text with no preamble or commentary."""

ROBOTICIZER_SYSTEM = """\
Rewrite the input as polished AI-generated academic prose.
Preserve all quoted passages, citations, and references exactly.
Do not copy sentence structure — rephrase every sentence in a clean, objective, third-person academic voice.
Return only the rewritten text with no preamble or commentary."""

# ── Text extraction ───────────────────────────────────────────────────────── #


def _essays_cache_is_valid() -> bool:
    """True when the pickle cache is newer than both source directories."""
    if not ESSAY_CACHE_FILE.exists():
        return False
    cache_mtime = ESSAY_CACHE_FILE.stat().st_mtime
    # Invalidate if MICUSP dir has been updated
    micusp_dir = Path(MICUSP_PDF_DIR)
    if micusp_dir.exists() and micusp_dir.stat().st_mtime > cache_mtime:
        return False
    # Invalidate if BAWE ZIP has been updated
    bawe_zip = Path(BAWE_PDF_DIR) / ".cache" / "bawe_corpus.zip"
    if bawe_zip.exists() and bawe_zip.stat().st_mtime > cache_mtime:
        return False
    return True


def _load_all_essays_cached() -> list[dict]:
    """
    Load MICUSP + BAWE essays with a pickle cache.
    First call (or after source data changes) extracts from PDFs/ZIP and saves
    the cache.  Subsequent calls load in ~1 second instead of 2-3 minutes.
    """
    if _essays_cache_is_valid():
        try:
            log.info("Loading essays from cache: %s", ESSAY_CACHE_FILE)
            with ESSAY_CACHE_FILE.open("rb") as fh:
                essays = pickle.load(fh)
            log.info("Cache hit: %d essays loaded instantly.", len(essays))
            return essays
        except Exception as exc:
            log.warning("Cache load failed (%s), re-extracting…", exc)

    log.info("No valid cache found — extracting from source files (one-time, ~2-3 min)…")
    micusp  = _extract_micusp()
    bawe    = _extract_bawe()
    essays  = micusp + bawe
    log.info("Extraction complete: %d MICUSP + %d BAWE = %d total essays", len(micusp), len(bawe), len(essays))

    # Deduplicate by ID (same PDF/XML appearing twice would corrupt the partition)
    seen: set[str] = set()
    deduped: list[dict] = []
    for e in essays:
        if e["id"] not in seen:
            seen.add(e["id"])
            deduped.append(e)
    if len(deduped) < len(essays):
        log.warning("Removed %d duplicate essay IDs during extraction.", len(essays) - len(deduped))
    essays = deduped

    # Save cache
    try:
        ESSAY_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with ESSAY_CACHE_FILE.open("wb") as fh:
            pickle.dump(essays, fh, protocol=pickle.HIGHEST_PROTOCOL)
        log.info("Essay cache saved to %s (%.1f MB)", ESSAY_CACHE_FILE,
                 ESSAY_CACHE_FILE.stat().st_size / 1_048_576)
    except Exception as exc:
        log.warning("Could not save essay cache: %s", exc)

    return essays


def _extract_micusp() -> list[dict]:
    pdf_dir = Path(MICUSP_PDF_DIR)
    essays: list[dict] = []
    if not pdf_dir.exists():
        log.warning("MICUSP dir not found: %s", pdf_dir)
        return essays
    # Suppress noisy pypdf decode warnings (harmless — text still extracts)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    logging.getLogger("pypdf._page").setLevel(logging.ERROR)
    logging.getLogger("pypdf.generic._data_structures").setLevel(logging.ERROR)
    all_pdfs = sorted(pdf_dir.rglob("*.pdf"))
    log.info("MICUSP: reading %d PDFs from %s …", len(all_pdfs), pdf_dir)
    for idx, pdf_path in enumerate(all_pdfs, 1):
        discipline = pdf_path.parent.name or "General"
        paper_id   = f"micusp_{pdf_path.stem}"
        try:
            reader = pypdf.PdfReader(str(pdf_path), strict=False)
            pages  = [p.extract_text() or "" for p in reader.pages]
            text   = "\n\n".join(p.strip() for p in pages if p.strip())
            if not text:
                continue
            essays.append({
                "id":         paper_id,
                "discipline": discipline,
                "title":      pdf_path.stem,
                "text":       text,
                "source":     "MICUSP",
            })
        except Exception as exc:
            log.debug("MICUSP skip %s: %s", pdf_path.name, exc)
        if idx % 100 == 0 or idx == len(all_pdfs):
            log.info("MICUSP: %d / %d PDFs read (%d usable so far)…", idx, len(all_pdfs), len(essays))
    log.info("MICUSP: extracted %d essays", len(essays))
    return essays


def _extract_bawe() -> list[dict]:
    bawe_dir  = Path(BAWE_PDF_DIR)
    cache_zip = bawe_dir / ".cache" / "bawe_corpus.zip"
    essays: list[dict] = []
    if not cache_zip.exists():
        log.warning("BAWE cache not found: %s", cache_zip)
        return essays
    with zipfile.ZipFile(cache_zip, "r") as zf:
        xml_names = sorted(n for n in zf.namelist() if n.lower().endswith(".xml"))
    log.info("BAWE: found %d XML files", len(xml_names))
    total_xml = len(xml_names)
    with zipfile.ZipFile(cache_zip, "r") as zf:
        for idx, xml_name in enumerate(xml_names, 1):
            try:
                parsed = _parse_bawe_xml(zf.read(xml_name), xml_name)
                if not parsed:
                    continue
                text = "\n\n".join(t for (_k, t) in parsed["paragraphs"] if t.strip())
                if not text:
                    continue
                essays.append({
                    "id":         f"bawe_{parsed['paper_id']}",
                    "discipline": parsed.get("discipline") or "Academic",
                    "title":      parsed.get("title")      or parsed["paper_id"],
                    "text":       text,
                    "source":     "BAWE",
                })
            except Exception as exc:
                log.debug("BAWE skip %s: %s", xml_name, exc)
            if idx % 2000 == 0 or idx == total_xml:
                log.info("BAWE: %d / %d XML files parsed (%d usable so far)…", idx, total_xml, len(essays))
    log.info("BAWE: extracted %d essays", len(essays))
    return essays

# ── Quality scoring ───────────────────────────────────────────────────────── #

_CITATION_RE   = re.compile(r'\([A-Z][a-zÀ-ÿ]+(?:[\s&,][A-Z][a-z]+)*,?\s+\d{4}\)|\[\d+\]|\(\d+\)')
_BLOCKQUOTE_RE = re.compile(r'"[^"]{30,}"')


def _score_essay(essay: dict) -> float:
    """Return quality score; 0.0 means reject."""
    text  = essay["text"]
    words = len(text.split())

    if words < MIN_WORDS or words > MAX_WORDS:
        return 0.0

    score = 0.0

    # Length — sweet spot 800-3000 words
    if words >= 800:
        score += min((words - 800) / 2200, 1.0) + 1.0
    else:
        score += words / 800

    # Complete reference section
    text_lower = text.lower()
    if any(kw in text_lower for kw in ("references", "bibliography", "works cited", "reference list")):
        score += 1.5

    # In-text citations
    citations = len(_CITATION_RE.findall(text))
    score += min(citations / 6, 1.0)

    # Verbatim quoted passages — great training signal for preservation
    quotes = len(_BLOCKQUOTE_RE.findall(text))
    score += min(quotes / 3, 1.5)

    # Multi-paragraph structure (reject walls of text / one big block)
    paragraphs = [p for p in text.split("\n\n") if len(p.split()) > 20]
    if len(paragraphs) < 3:
        return 0.0
    score += min(len(paragraphs) / 5, 1.0)

    return score


# ── Essay selection & partitioning ───────────────────────────────────────── #

def _domain_balanced_select(candidates: list[dict], token_budget: int) -> list[dict]:
    """
    Pick essays from candidates (sorted best-first) up to token_budget,
    enforcing MAX_DOMAIN_PCT cap on any single discipline.

    Uses a multi-pass approach: rejected essays are re-examined each round as
    the selected pool grows and the per-domain cap rises, ensuring the budget
    is fully utilised rather than stalling after the first pass.
    """
    selected: list[dict] = []
    selected_ids: set[str] = set()   # guard against any duplicate IDs in input
    domain_count: dict[str, int] = defaultdict(int)
    total_tokens = 0
    OVERHEAD_MULT = 2.6   # essay appears twice (user+assistant) + prompts

    # Deduplicate candidates by ID (keep first occurrence, which is highest-scored)
    seen_input: set[str] = set()
    unique_candidates: list[dict] = []
    for e in candidates:
        if e["id"] not in seen_input:
            seen_input.add(e["id"])
            unique_candidates.append(e)
    if len(unique_candidates) < len(candidates):
        log.warning(
            "_domain_balanced_select: removed %d duplicate IDs from input pool.",
            len(candidates) - len(unique_candidates),
        )

    pending = list(unique_candidates)  # already sorted best-first

    for round_num in range(1, 200):   # terminates well before 200
        added = 0
        next_pending: list[dict] = []

        for essay in pending:
            disc = essay["discipline"]
            est  = int(_count_tokens(essay["text"]) * OVERHEAD_MULT + 350)

            if total_tokens + est > token_budget:
                # Too large for remaining budget — skip permanently
                continue

            # Cap: after adding this essay, no domain may exceed MAX_DOMAIN_PCT
            # of the new pool size.  Using (len+1) so the cap grows immediately.
            cap = max(1, int((len(selected) + 1) * MAX_DOMAIN_PCT))
            if domain_count[disc] >= cap:
                next_pending.append(essay)   # revisit in next round
                continue

            if essay["id"] in selected_ids:
                continue   # paranoia guard — should not happen after dedup above
            selected.append(essay)
            selected_ids.add(essay["id"])
            domain_count[disc] += 1
            total_tokens += est
            added += 1

        pending = next_pending
        log.info(
            "  [pass %d] +%d essays  total=%d  tokens≈%d / %d",
            round_num, added, len(selected), total_tokens, token_budget,
        )
        if added == 0:
            break

    log.info(
        "  Final: %d essays  ~%d tokens (budget %d) | domain spread: %s",
        len(selected), total_tokens, token_budget,
        {k: v for k, v in sorted(domain_count.items(), key=lambda x: -x[1])},
    )
    return selected


def _build_or_load_partition(all_essays: list[dict]) -> dict[str, list[str]]:
    """
    Four-way strict partition (sft / dpo / eval_sft / eval_dpo).
    Saved to PARTITION_FILE after first computation; subsequent calls load it.
    A module-level singleton (_PARTITION_CACHE) ensures the partition is built
    at most once per process, eliminating any save/reload race window.
    """
    global _PARTITION_CACHE

    # Fast path: already built this run — return in-memory copy
    if _PARTITION_CACHE is not None:
        return _PARTITION_CACHE

    if PARTITION_FILE.exists():
        try:
            part = json.loads(PARTITION_FILE.read_text(encoding="utf-8"))
            sft_n = len(part.get("sft", []))
            dpo_n = len(part.get("dpo", []))
            # Sanity check: if the main slots are smaller than expected caps
            # the partition was built with old settings.  Rebuild automatically.
            if sft_n < MAX_ESSAYS_SFT_TRAIN or dpo_n < MAX_ESSAYS_DPO_TRAIN:
                log.warning(
                    "Partition looks stale (sft=%d, dpo=%d) — "
                    "deleting and rebuilding.", sft_n, dpo_n
                )
                PARTITION_FILE.unlink(missing_ok=True)
                # Also clear per-job checkpoints so we don't mix data from the
                # old (too-small) partition with the new one.
                for ckpt in (CHECKPOINT_SFT, CHECKPOINT_DPO,
                             CHECKPOINT_EVAL_SFT, CHECKPOINT_EVAL_DPO):
                    if ckpt.exists():
                        ckpt.unlink()
                        log.warning("  Cleared checkpoint: %s", ckpt.name)
            else:
                log.info(
                    "Partition loaded from file: sft=%d  dpo=%d  eval_sft=%d  eval_dpo=%d",
                    sft_n, dpo_n,
                    len(part.get("eval_sft", [])), len(part.get("eval_dpo", [])),
                )
                _PARTITION_CACHE = part
                return part
        except Exception as exc:
            log.warning("Could not read partition file, rebuilding: %s", exc)

    log.info("Computing essay partition for %d total essays…", len(all_essays))

    # Score and filter
    log.info("Scoring %d essays for quality (word count, citations, structure)…", len(all_essays))
    scored_raw = []
    for i, e in enumerate(all_essays, 1):
        scored_raw.append((e, _score_essay(e)))
        if i % 2000 == 0 or i == len(all_essays):
            log.info("  Scored %d / %d essays…", i, len(all_essays))
    scored = sorted(scored_raw, key=lambda x: x[1], reverse=True)
    valid = [e for e, s in scored if s > 0]
    log.info("%d / %d essays pass quality filter", len(valid), len(all_essays))

    if not valid:
        return {"sft": [], "dpo": [], "eval_sft": [], "eval_dpo": []}

    # Deduplicate by ID one final time (defence-in-depth; cache dedup above should
    # already handle this, but scored list could theoretically re-introduce dups).
    seen_pool: set[str] = set()
    pool: list[dict] = []
    for e in valid:
        if e["id"] not in seen_pool:
            seen_pool.add(e["id"])
            pool.append(e)

    def _take(pool_list: list[dict], budget: int, max_count: int | None = None):
        sel = _domain_balanced_select(pool_list, budget)
        if max_count is not None:
            sel = sel[:max_count]
        sel_ids = {e["id"] for e in sel}
        remaining = [e for e in pool_list if e["id"] not in sel_ids]
        return sel, remaining

    log.info("Selecting SFT train pool  (budget %d, max %d)…", TOKEN_BUDGET_SFT_TRAIN, MAX_ESSAYS_SFT_TRAIN)
    sft_essays,      pool = _take(pool, TOKEN_BUDGET_SFT_TRAIN, MAX_ESSAYS_SFT_TRAIN)
    log.info("Selecting DPO train pool  (budget %d, max %d)…", TOKEN_BUDGET_DPO_TRAIN, MAX_ESSAYS_DPO_TRAIN)
    dpo_essays,      pool = _take(pool, TOKEN_BUDGET_DPO_TRAIN, MAX_ESSAYS_DPO_TRAIN)
    log.info("Selecting SFT eval pool   (budget %d, max %d)…", TOKEN_BUDGET_SFT_EVAL, MAX_ESSAYS_SFT_EVAL)
    eval_sft_essays, pool = _take(pool, TOKEN_BUDGET_SFT_EVAL, MAX_ESSAYS_SFT_EVAL)
    log.info("Selecting DPO eval pool   (budget %d, max %d)…", TOKEN_BUDGET_DPO_EVAL, MAX_ESSAYS_DPO_EVAL)
    eval_dpo_essays, _    = _take(pool, TOKEN_BUDGET_DPO_EVAL, MAX_ESSAYS_DPO_EVAL)

    partition = {
        "sft":      [e["id"] for e in sft_essays],
        "dpo":      [e["id"] for e in dpo_essays],
        "eval_sft": [e["id"] for e in eval_sft_essays],
        "eval_dpo": [e["id"] for e in eval_dpo_essays],
    }
    PARTITION_FILE.parent.mkdir(parents=True, exist_ok=True)
    PARTITION_FILE.write_text(json.dumps(partition, indent=2, ensure_ascii=False), encoding="utf-8")

    total_assigned = sum(len(v) for v in partition.values())
    log.info(
        "Partition saved → sft=%d  dpo=%d  eval_sft=%d  eval_dpo=%d  "
        "(total=%d / %d eligible)",
        len(partition["sft"]), len(partition["dpo"]),
        len(partition["eval_sft"]), len(partition["eval_dpo"]),
        total_assigned, len(valid),
    )
    _PARTITION_CACHE = partition
    return partition


# ── OpenAI API call ───────────────────────────────────────────────────────── #

async def _roboticize(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    essay: dict,
) -> tuple[dict, Optional[str]]:
    """Generate the AI-robotic version of one essay. Returns (essay, ai_text|None)."""
    global _RL_LOCK, _RL_UNTIL
    if _RL_LOCK is None:
        _RL_LOCK = asyncio.Lock()

    prompt = (
        f"Academic essay — discipline: {essay['discipline']}.\n\n"
        f"{essay['text']}"
    )
    async with sem:
        for attempt in range(6):   # up to 6 attempts per essay
            # ── Respect global rate-limit cooldown ─────────────────────
            now = asyncio.get_event_loop().time()
            if _RL_UNTIL > now:
                wait_for = _RL_UNTIL - now + random.uniform(0.5, 2.0)
                log.info("Rate-limit cooldown: waiting %.0fs before %s", wait_for, essay["id"])
                await asyncio.sleep(wait_for)

            try:
                resp = await client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": ROBOTICIZER_SYSTEM},
                        {"role": "user",   "content": prompt},
                    ],
                    temperature=0.2,
                    max_tokens=16_000,
                )
                ai_text = (resp.choices[0].message.content or "").strip()
                if len(ai_text) < 80:
                    log.warning("Short AI response for %s (attempt %d)", essay["id"], attempt + 1)
                    await asyncio.sleep(2)
                    continue
                return essay, ai_text

            except _OAIRateLimitError as exc:
                # Parse retry-after from headers or use exponential backoff
                retry_after = 60.0
                try:
                    ra = getattr(exc, "response", None)
                    if ra is not None:
                        ra_hdr = ra.headers.get("retry-after") or ra.headers.get("x-ratelimit-reset-requests")
                        if ra_hdr:
                            retry_after = max(float(ra_hdr), 10.0)
                except Exception:
                    pass
                cooldown = retry_after * (1.5 ** attempt) + random.uniform(1, 5)
                loop_time = asyncio.get_event_loop().time()
                async with _RL_LOCK:
                    _RL_UNTIL = max(_RL_UNTIL, loop_time + cooldown)
                log.warning(
                    "Rate-limited on %s (attempt %d) — global cooldown %.0fs",
                    essay["id"], attempt + 1, cooldown,
                )
                await asyncio.sleep(cooldown)

            except Exception as exc:
                wait = min(30 * (2 ** attempt), 300) + random.uniform(0, 5)
                log.warning(
                    "OpenAI error for %s (attempt %d): %s — waiting %.0fs",
                    essay["id"], attempt + 1, exc, wait,
                )
                await asyncio.sleep(wait)

        log.error("All retries exhausted for %s — skipping.", essay["id"])
        return essay, None


# ── JSONL builders ────────────────────────────────────────────────────────── #

_USER_PROMPT = (
    "Field: {discipline}\n\n"
    "{ai_text}"
)


def _sft_line(essay: dict, ai_text: str) -> str:
    """SFT: user=AI essay → assistant=human original."""
    return json.dumps({
        "messages": [
            {"role": "system",    "content": HUMANIZER_SYSTEM},
            {"role": "user",      "content": _USER_PROMPT.format(
                discipline=essay.get("discipline", "Academic"),
                ai_text=ai_text,
            )},
            {"role": "assistant", "content": essay["text"]},
        ]
    }, ensure_ascii=False)


def _sft_eval_line(essay: dict, ai_text: str) -> str:
    """SFT eval: same schema as SFT train — label column for OpenAI Evals API."""
    return json.dumps({
        "messages": [
            {"role": "system",    "content": HUMANIZER_SYSTEM},
            {"role": "user",      "content": _USER_PROMPT.format(
                discipline=essay.get("discipline", "Academic"),
                ai_text=ai_text,
            )},
            {"role": "assistant", "content": essay["text"]},
        ],
    }, ensure_ascii=False)


def _dpo_line(essay: dict, ai_text: str) -> str:
    """
    DPO preference pair.
    Prompt:   humanize this AI text
    Chosen:   the human-original essay   (natural, well-structured student writing)
    Rejected: the AI-robotic version     (what we want the model to learn NOT to produce)
    """
    messages = [
        {"role": "system", "content": HUMANIZER_SYSTEM},
        {"role": "user",   "content": _USER_PROMPT.format(
            discipline=essay.get("discipline", "Academic"),
            ai_text=ai_text,
        )},
    ]
    return json.dumps({
        "input": {
            "messages":            messages,
            "tools":               [],
            "parallel_tool_calls": False,
        },
        "preferred_output":     [{"role": "assistant", "content": essay["text"]}],
        "non_preferred_output": [{"role": "assistant", "content": ai_text}],
    }, ensure_ascii=False)


def _dpo_eval_line(essay: dict, ai_text: str) -> str:
    """DPO eval — same schema as DPO train."""
    messages = [
        {"role": "system", "content": HUMANIZER_SYSTEM},
        {"role": "user",   "content": _USER_PROMPT.format(
            discipline=essay.get("discipline", "Academic"),
            ai_text=ai_text,
        )},
    ]
    return json.dumps({
        "input": {
            "messages":            messages,
            "tools":               [],
            "parallel_tool_calls": False,
        },
        "preferred_output":     [{"role": "assistant", "content": essay["text"]}],
        "non_preferred_output": [{"role": "assistant", "content": ai_text}],
    }, ensure_ascii=False)


# ── Checkpoint helpers ────────────────────────────────────────────────────── #

def _load_ckpt(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_ckpt(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ── Core async generator ──────────────────────────────────────────────────── #

async def _generate_and_write(
    essays:     list[dict],
    line_fn,                 # callable(essay, ai_text) -> str
    out_file:   Path,
    ckpt_file:  Path,
    api_key:    str,
    concurrency: int,
    verbose:    bool,
    job_label:  str,
) -> int:
    global _RL_LOCK, _RL_UNTIL
    # Reset rate-limit state for this event-loop
    _RL_LOCK  = asyncio.Lock()
    _RL_UNTIL = 0.0
    """
    Crash-safe streaming writer:
      1. Rebuild out_file from checkpoint (so existing entries are always present)
      2. For each essay not yet in checkpoint: call OpenAI, write line, save checkpoint
    Returns total lines in the output file at the end.
    """
    checkpoint = _load_ckpt(ckpt_file)
    essay_map  = {e["id"]: e for e in essays}

    # ── Phase 1: Rebuild from checkpoint ─────────────────────────────────── #
    written_count = 0
    with out_file.open("w", encoding="utf-8") as f:
        for eid, ai_text in checkpoint.items():
            if eid in essay_map:
                f.write(line_fn(essay_map[eid], ai_text) + "\n")
                written_count += 1
    log.info("[%s] Rebuilt %d lines from checkpoint", job_label, written_count)

    # ── Phase 2: Generate new entries ─────────────────────────────────────── #
    pending = [e for e in essays if e["id"] not in checkpoint]
    if not pending:
        log.info("[%s] All %d essays done — nothing new to generate.", job_label, len(essays))
        return written_count

    log.info(
        "[%s] Generating AI versions for %d essays (concurrency=%d, model=%s)…",
        job_label, len(pending), concurrency, OPENAI_MODEL,
    )

    client = AsyncOpenAI(api_key=api_key)
    sem    = asyncio.Semaphore(concurrency)
    total  = len(pending)
    done   = 0
    new    = 0

    tasks = [asyncio.create_task(_roboticize(client, sem, e)) for e in pending]

    with out_file.open("a", encoding="utf-8") as f:
        for coro in asyncio.as_completed(tasks):
            essay, ai_text = await coro
            done += 1
            if ai_text:
                f.write(line_fn(essay, ai_text) + "\n")
                f.flush()
                checkpoint[essay["id"]] = ai_text
                _save_ckpt(ckpt_file, checkpoint)
                new          += 1
                written_count += 1
                if verbose:
                    log.info(
                        "[%s] [%d/%d] ✓ %-40s  (total lines: %d)",
                        job_label, done, total, essay["id"], written_count,
                    )
            else:
                log.warning(
                    "[%s] [%d/%d] ✗ %s  (API failed — will retry on next run)",
                    job_label, done, total, essay["id"],
                )

    log.info(
        "[%s] Done. %d new + %d from checkpoint = %d total lines.",
        job_label, new, written_count - new, written_count,
    )
    return written_count


# ── Slot loader ───────────────────────────────────────────────────────────── #

def _load_slot(slot: str) -> list[dict]:
    """Load essays and partition, return essays for the given slot."""
    all_essays = _load_all_essays_cached()
    if not all_essays:
        raise RuntimeError(
            "No essays found. Run the MICUSP and BAWE crawlers first "
            "(use the Corpora page)."
        )
    partition = _build_or_load_partition(all_essays)
    ids = set(partition.get(slot, []))
    if not ids:
        raise RuntimeError(
            f"No essays were assigned to the '{slot}' slot. "
            "This usually means no essays passed the quality filter — check that "
            "MICUSP/BAWE downloads are complete."
        )
    essay_map = {e["id"]: e for e in all_essays}
    selected  = [essay_map[i] for i in ids if i in essay_map]

    # Sanity check: if <80% of partition IDs are found in the current cache,
    # the partition is stale (built from a different extraction run).
    # Delete it so the next call to _build_or_load_partition rebuilds cleanly.
    match_pct = len(selected) / len(ids)
    if match_pct < 0.80:
        log.warning(
            "Partition/cache mismatch on slot '%s': only %d / %d IDs found "
            "(%.0f%%). Deleting stale partition and checkpoints — will rebuild.",
            slot, len(selected), len(ids), match_pct * 100,
        )
        PARTITION_FILE.unlink(missing_ok=True)
        for ckpt in (CHECKPOINT_SFT, CHECKPOINT_DPO,
                     CHECKPOINT_EVAL_SFT, CHECKPOINT_EVAL_DPO):
            if ckpt.exists():
                ckpt.unlink()
                log.warning("  Cleared checkpoint: %s", ckpt.name)
        # Rebuild partition now with current essays
        partition = _build_or_load_partition(all_essays)
        ids       = set(partition.get(slot, []))
        selected  = [essay_map[i] for i in ids if i in essay_map]

    log.info("Slot '%s' → %d essays", slot, len(selected))
    return selected


# ── File info helper ──────────────────────────────────────────────────────── #

def get_file_info(path: Path) -> dict:
    if not path.exists():
        return {"exists": False, "lines": 0, "size_mb": 0.0}
    try:
        lines = sum(1 for ln in path.open("r", encoding="utf-8", errors="replace") if ln.strip())
        size  = round(path.stat().st_size / 1_048_576, 2)
        return {"exists": True, "lines": lines, "size_mb": size}
    except Exception:
        return {"exists": False, "lines": 0, "size_mb": 0.0}


# ── Public entry points ───────────────────────────────────────────────────── #

def run_sft(api_key: str, concurrency: int = DEFAULT_CONCURRENCY, verbose: bool = True) -> None:
    """Generate SFT training dataset (token budget: 2 000 000)."""
    if not api_key:
        raise ValueError("OpenAI API key is required.")
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    log.info("=== START: SFT TRAIN (budget %d tokens) ===", TOKEN_BUDGET_SFT_TRAIN)
    essays = _load_slot("sft")
    total  = asyncio.run(_generate_and_write(
        essays, _sft_line, SFT_TRAIN_FILE, CHECKPOINT_SFT,
        api_key, concurrency, verbose, "SFT-TRAIN",
    ))
    _print_summary("SFT Train", total, SFT_TRAIN_FILE)


def run_dpo(api_key: str, concurrency: int = DEFAULT_CONCURRENCY, verbose: bool = True) -> None:
    """Generate DPO training dataset (token budget: 1 500 000)."""
    if not api_key:
        raise ValueError("OpenAI API key is required.")
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    log.info("=== START: DPO TRAIN (budget %d tokens) ===", TOKEN_BUDGET_DPO_TRAIN)
    essays = _load_slot("dpo")
    total  = asyncio.run(_generate_and_write(
        essays, _dpo_line, DPO_TRAIN_FILE, CHECKPOINT_DPO,
        api_key, concurrency, verbose, "DPO-TRAIN",
    ))
    _print_summary("DPO Train", total, DPO_TRAIN_FILE)


def run_eval_sft(api_key: str, concurrency: int = DEFAULT_CONCURRENCY, verbose: bool = True) -> None:
    """Generate SFT evaluation dataset (token budget: 250 000)."""
    if not api_key:
        raise ValueError("OpenAI API key is required.")
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    log.info("=== START: SFT EVAL (budget %d tokens) ===", TOKEN_BUDGET_SFT_EVAL)
    essays = _load_slot("eval_sft")
    total  = asyncio.run(_generate_and_write(
        essays, _sft_eval_line, SFT_EVAL_FILE, CHECKPOINT_EVAL_SFT,
        api_key, concurrency, verbose, "SFT-EVAL",
    ))
    _print_summary("SFT Eval", total, SFT_EVAL_FILE)


def run_eval_dpo(api_key: str, concurrency: int = DEFAULT_CONCURRENCY, verbose: bool = True) -> None:
    """Generate DPO evaluation dataset (token budget: 200 000)."""
    if not api_key:
        raise ValueError("OpenAI API key is required.")
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    log.info("=== START: DPO EVAL (budget %d tokens) ===", TOKEN_BUDGET_DPO_EVAL)
    essays = _load_slot("eval_dpo")
    total  = asyncio.run(_generate_and_write(
        essays, _dpo_eval_line, DPO_EVAL_FILE, CHECKPOINT_EVAL_DPO,
        api_key, concurrency, verbose, "DPO-EVAL",
    ))
    _print_summary("DPO Eval", total, DPO_EVAL_FILE)


# ── Legacy shim ───────────────────────────────────────────────────────────── #

def run_pipeline(api_key: str, concurrency: int = DEFAULT_CONCURRENCY, verbose: bool = True) -> None:
    """Deprecated — sequential SFT then DPO. Use run_sft() / run_dpo() instead."""
    log.warning("run_pipeline() is deprecated. Prefer run_sft() and run_dpo() separately.")
    run_sft(api_key, concurrency, verbose)
    run_dpo(api_key, concurrency, verbose)


# ── Helpers ───────────────────────────────────────────────────────────────── #

def _print_summary(label: str, total_lines: int, path: Path) -> None:
    size_mb = round(path.stat().st_size / 1_048_576, 2) if path.exists() else 0
    print(f"\n{'='*60}")
    print(f"  {label} COMPLETE")
    print(f"  Lines  : {total_lines:,}")
    print(f"  File   : {path}")
    print(f"  Size   : {size_mb} MB")
    print(f"{'='*60}\n")

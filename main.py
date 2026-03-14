"""
Lax Crawler – main entry point
Made by Victor
=====================================

Usage examples
--------------
  # Initialise DB tables
  python main.py init-db

  # Crawl all case law (directory + links only, no full text)
  python main.py cases

  # Crawl a single court
  python main.py cases --court KESC

  # Crawl statutes – index only (no full text download)
  python main.py statutes --no-text

  # Crawl statutes + download full text + save .txt files
  python main.py statutes

  # Run everything
  python main.py all
"""

import argparse
import logging
import sys

from crawler.db import init_db
from crawler.config import COURTS
from crawler.cases import crawl_all_courts, crawl_court
from crawler.statutes import crawl_all_statutes
from crawler.micusp import crawl_micusp
from crawler.bawe import crawl_bawe
from crawler.training_data import run_sft, run_dpo, run_eval_sft, run_eval_dpo


def setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quieten noisy libs
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)


def cmd_init_db(args):
    print("Initialising database...")
    init_db()
    print("Done.")


def cmd_cases(args):
    if args.court:
        court_map = {c[0].upper(): c for c in COURTS}
        code_upper = args.court.upper()
        if code_upper not in court_map:
            sys.exit(f"Unknown court code '{args.court}'. "
                     f"Known codes: {', '.join(court_map)}")
        code, name, cls = court_map[code_upper]
        crawl_court(code, name, cls, verbose=not args.quiet)
    else:
        crawl_all_courts(verbose=not args.quiet)


def cmd_statutes(args):
    crawl_all_statutes(
        download_text=not args.no_text,
        save_to_disk=not args.no_disk,
        verbose=not args.quiet,
    )


def cmd_micusp(args):
    crawl_micusp(
        verbose=not args.quiet,
    )


def cmd_bawe(args):
    crawl_bawe(
        verbose=not args.quiet,
    )


def cmd_training_data(args):
    _JOB_MAP = {
        "sft":      run_sft,
        "dpo":      run_dpo,
        "eval-sft": run_eval_sft,
        "eval-dpo": run_eval_dpo,
    }
    fn = _JOB_MAP.get(args.job)
    if fn is None:
        sys.exit(f"Unknown --job '{args.job}'. Choose: sft | dpo | eval-sft | eval-dpo")
    fn(
        api_key=args.openai_key,
        concurrency=args.concurrency,
        verbose=not args.quiet,
    )


def cmd_all(args):
    crawl_all_courts(verbose=not args.quiet)
    crawl_all_statutes(
        download_text=not args.no_text,
        save_to_disk=not args.no_disk,
        verbose=not args.quiet,
    )


def main():
    parser = argparse.ArgumentParser(
        prog="lax-crawler",
        description="Lax Crawler by RunZer0 — case law, statutes, MICUSP & BAWE",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress bars")

    sub = parser.add_subparsers(dest="command", required=True)

    # init-db
    sub.add_parser("init-db", help="Create PostgreSQL tables")

    # cases
    p_cases = sub.add_parser("cases", help="Crawl case law directory")
    p_cases.add_argument(
        "--court", metavar="CODE",
        help="Crawl only this court (e.g. KESC, KEHC, KECA)"
    )

    # statutes
    p_stat = sub.add_parser("statutes", help="Crawl Acts / Laws of Kenya")
    p_stat.add_argument(
        "--no-text", action="store_true",
        help="Only build the statute index – do NOT download full text"
    )
    p_stat.add_argument(
        "--no-disk", action="store_true",
        help="Store text in DB only – do not write .txt files to disk"
    )

    # micusp
    sub.add_parser("micusp", help="Crawl MICUSP essays from elicorpora.info and save PDFs to Desktop")

    # bawe
    sub.add_parser("bawe", help="Download BAWE corpus and convert TEI-XML essays to PDF")

    # training-data
    p_td = sub.add_parser(
        "training-data",
        help="Build SFT / DPO / Eval training JSONL from MICUSP & BAWE using OpenAI GPT-4.1-mini",
    )
    p_td.add_argument(
        "--openai-key", required=True, metavar="KEY",
        help="OpenAI API key (sk-…)",
    )
    p_td.add_argument(
        "--job", required=True,
        choices=["sft", "dpo", "eval-sft", "eval-dpo"],
        help="Which dataset to generate: sft | dpo | eval-sft | eval-dpo",
    )
    p_td.add_argument(
        "--concurrency", type=int, default=5, metavar="N",
        help="Max concurrent OpenAI API calls (default: 5)",
    )

    # all
    p_all = sub.add_parser("all", help="Run both cases and statutes crawl")
    p_all.add_argument("--no-text", action="store_true")
    p_all.add_argument("--no-disk", action="store_true")

    args = parser.parse_args()
    setup_logging(args.debug)

    dispatch = {
        "init-db":       cmd_init_db,
        "cases":         cmd_cases,
        "statutes":      cmd_statutes,
        "micusp":        cmd_micusp,
        "bawe":          cmd_bawe,
        "training-data": cmd_training_data,
        "all":           cmd_all,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()

"""
Lax Crawler — Web Dashboard
============================
Made by RunZer0
Run with:  python dashboard.py
Then open: http://localhost:5000
"""

import json
import os
import platform
import queue
import random
import subprocess
import sys
import threading
import time
from datetime import datetime

import psycopg2
from flask import Flask, Response, jsonify, render_template, request, send_file
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

app = Flask(__name__)

# ── Process registry ──────────────────────────────────────────────────────────
# Maps job_id -> {"proc": Popen, "log_q": Queue, "status": str, "started": str}
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()

PYTHON = sys.executable  # always use the venv python


# ── Helpers ───────────────────────────────────────────────────────────────────

def _run_job(job_id: str, cmd: list[str]):
    """Launch a subprocess, stream its stdout+stderr into a queue."""
    with JOBS_LOCK:
        if job_id in JOBS and JOBS[job_id]["status"] == "running":
            return  # already running

    log_q: queue.Queue = queue.Queue(maxsize=2000)
    started = datetime.now().strftime("%H:%M:%S")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        cwd=os.path.dirname(os.path.abspath(__file__)),
        env=env,
    )

    with JOBS_LOCK:
        JOBS[job_id] = {
            "proc": proc,
            "log_q": log_q,
            "status": "running",
            "started": started,
            "cmd": " ".join(cmd),
            "output_lines": [],
        }

    def _reader():
        try:
            for line in proc.stdout:
                line = line.rstrip()
                try:
                    log_q.put_nowait(line)
                except queue.Full:
                    log_q.get_nowait()  # drop oldest
                    log_q.put_nowait(line)
        except Exception as read_err:
            try:
                log_q.put_nowait(f"[Log reader error: {read_err}]")
            except queue.Full:
                pass
        proc.wait()
        exit_msg = f"[Process exited with code {proc.returncode}]"
        try:
            log_q.put_nowait(exit_msg)
        except queue.Full:
            pass
        # Only update status if this reader's proc is still the current one
        # (guards against a stopped+restarted job being overwritten)
        with JOBS_LOCK:
            if JOBS.get(job_id, {}).get("proc") is proc:
                JOBS[job_id]["status"] = "done" if proc.returncode == 0 else "error"

    threading.Thread(target=_reader, daemon=True).start()


def _stop_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job and job["status"] == "running":
        proc = job["proc"]
        try:
            if platform.system() == "Windows":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True, timeout=5
                )
            else:
                proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "stopped"


def _get_disk_stats() -> dict:
    """Count PDFs stored on disk for MICUSP and BAWE (no DB needed)."""
    micusp_dir   = Path(os.getenv("MICUSP_PDF_DIR",  r"C:\Users\victo\Desktop\micusp_pdfs"))
    bawe_dir     = Path(os.getenv("BAWE_PDF_DIR",    r"C:\Users\victo\Desktop\bawe_pdfs"))
    training_dir = Path(os.getenv("TRAINING_DIR",    r"C:\Users\victo\Desktop\lax_training"))

    def _count_pdfs(d: Path) -> int:
        if not d.exists():
            return 0
        return sum(1 for _ in d.rglob("*.pdf"))

    def _count_jsonl_lines(p: Path) -> int:
        if not p.exists():
            return 0
        try:
            with p.open("r", encoding="utf-8", errors="replace") as f:
                return sum(1 for line in f if line.strip())
        except Exception:
            return 0

    return {
        "micusp_pdfs":     _count_pdfs(micusp_dir),
        "bawe_pdfs":       _count_pdfs(bawe_dir),
        "sft_examples":    _count_jsonl_lines(training_dir / "sft_train.jsonl"),
        "dpo_pairs":       _count_jsonl_lines(training_dir / "dpo_train.jsonl"),
    }


def _get_db_stats() -> dict:
    db_url = os.getenv("DATABASE_URL", "")
    if not db_url:
        return {"error": "No DATABASE_URL configured"}
    try:
        conn = psycopg2.connect(db_url, connect_timeout=5)
        cur = conn.cursor()

        stats = {}

        # cases total
        cur.execute("SELECT COUNT(*) FROM cases")
        stats["total_cases"] = cur.fetchone()[0]

        # cases this minute (for rate)
        cur.execute("SELECT COUNT(*) FROM cases WHERE scraped_at >= NOW() - INTERVAL '1 minute'")
        stats["cases_last_minute"] = cur.fetchone()[0]

        # cases per court
        cur.execute("""
            SELECT court_code, COUNT(*) as n
            FROM cases GROUP BY court_code ORDER BY n DESC
        """)
        stats["cases_by_court"] = [
            {"court": r[0], "count": r[1]} for r in cur.fetchall()
        ]

        # statutes total
        cur.execute("SELECT COUNT(*) FROM statutes")
        stats["total_statutes"] = cur.fetchone()[0]

        # statutes with full text
        cur.execute("SELECT COUNT(*) FROM statutes WHERE full_text IS NOT NULL")
        stats["statutes_with_text"] = cur.fetchone()[0]

        # crawl progress
        cur.execute("""
            SELECT task_type, court_code,
                   COUNT(*) FILTER (WHERE completed) as done_pages,
                   COUNT(*) as total_pages
            FROM crawl_progress
            GROUP BY task_type, court_code
            ORDER BY task_type, court_code
        """)
        rows = cur.fetchall()
        stats["crawl_progress"] = [
            {"task": r[0], "court": r[1], "done": r[2], "total": r[3]}
            for r in rows
        ]

        # latest case
        cur.execute("SELECT title, scraped_at FROM cases ORDER BY scraped_at DESC LIMIT 1")
        row = cur.fetchone()
        stats["latest_case"] = {"title": row[0], "at": str(row[1])} if row else None

        cur.close()
        conn.close()
        return stats

    except Exception as exc:
        return {"error": str(exc)}


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/kenya-law")
def kenya_law():
    return render_template("kenya_law.html")

@app.route("/corpora")
def corpora():
    return render_template("corpora.html")

@app.route("/training")
def training():
    return render_template("training.html")


@app.route("/api/stats")
def api_stats():
    stats = _get_db_stats()
    stats.update(_get_disk_stats())
    return jsonify(stats)


@app.route("/api/jobs")
def api_jobs():
    with JOBS_LOCK:
        result = {
            jid: {"status": j["status"], "started": j["started"], "cmd": j["cmd"]}
            for jid, j in JOBS.items()
        }
    return jsonify(result)


@app.route("/api/start/<job_id>", methods=["POST"])
def api_start(job_id: str):
    data = request.get_json(silent=True) or {}
    extra = data.get("args", [])

    cmd_map = {
        "init-db":            [PYTHON, "main.py", "init-db"],
        "cases-all":          [PYTHON, "main.py", "cases"],
        "statutes":           [PYTHON, "main.py", "statutes"],
        "micusp":             [PYTHON, "main.py", "micusp"],
        "bawe":               [PYTHON, "main.py", "bawe"],
        "all":                [PYTHON, "main.py", "all"],
        # Training jobs — four independent datasets
        "training-sft":       [PYTHON, "main.py", "training-data", "--job", "sft"],
        "training-dpo":       [PYTHON, "main.py", "training-data", "--job", "dpo"],
        "training-eval-sft":  [PYTHON, "main.py", "training-data", "--job", "eval-sft"],
        "training-eval-dpo":  [PYTHON, "main.py", "training-data", "--job", "eval-dpo"],
    }

    # single-court crawl: job_id = "court-KESC" etc.
    if job_id.startswith("court-"):
        code = job_id.split("-", 1)[1].lower()
        cmd = [PYTHON, "main.py", "cases", "--court", code]
    elif job_id in cmd_map:
        # extra is ["--openai-key", "sk-..."] for training jobs, [] for others
        cmd = cmd_map[job_id] + extra
    else:
        return jsonify({"error": f"Unknown job '{job_id}'"}), 400

    threading.Thread(target=_run_job, args=(job_id, cmd), daemon=True).start()
    return jsonify({"ok": True, "job_id": job_id})


@app.route("/api/stop/<job_id>", methods=["POST"])
def api_stop(job_id: str):
    _stop_job(job_id)
    return jsonify({"ok": True})


@app.route("/api/download/<file_type>")
def api_download(file_type: str):
    """Download one of the four training JSONL files."""
    training_dir = Path(os.getenv("TRAINING_DIR", r"C:\Users\victo\Desktop\lax_training"))
    training_dir = Path(os.getenv("TRAINING_DIR", r"C:\Users\victo\Desktop\lax_training"))
    file_map = {
        "sft":      training_dir / "sft_train.jsonl",
        "dpo":      training_dir / "dpo_train.jsonl",
        "eval-sft": training_dir / "sft_eval.jsonl",
        "eval-dpo": training_dir / "dpo_eval.jsonl",
    }
    if file_type not in file_map:
        return jsonify({"error": "Unknown file. Use: sft | dpo | eval-sft | eval-dpo"}), 400
    target = file_map[file_type]
    if not target.exists():
        return jsonify({"error": f"{target.name} does not exist yet. Run the pipeline first."}), 404
    return send_file(
        str(target),
        as_attachment=True,
        download_name=target.name,
        mimetype="application/x-ndjson",
    )


@app.route("/api/training/halve/<file_type>", methods=["POST"])
def api_training_halve(file_type: str):
    """Randomly discard half the lines of a training JSONL in-place."""
    training_dir = Path(os.getenv("TRAINING_DIR", r"C:\Users\victo\Desktop\lax_training"))
    file_map = {
        "sft":      training_dir / "sft_train.jsonl",
        "dpo":      training_dir / "dpo_train.jsonl",
        "eval-sft": training_dir / "sft_eval.jsonl",
        "eval-dpo": training_dir / "dpo_eval.jsonl",
    }
    if file_type not in file_map:
        return jsonify({"error": "Unknown file type"}), 400
    target = file_map[file_type]
    if not target.exists():
        return jsonify({"error": f"{target.name} does not exist"}), 404

    lines = [l for l in target.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(lines) < 2:
        return jsonify({"error": "File too small to halve"}), 400

    half = len(lines) // 2
    kept = random.sample(lines, half)
    target.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return jsonify({"ok": True, "before": len(lines), "after": half})


@app.route("/api/training/status")
def api_training_status():
    """Return file sizes and line counts for all four training files."""
    training_dir = Path(os.getenv("TRAINING_DIR", r"C:\Users\victo\Desktop\lax_training"))

    def _file_info(p: Path) -> dict:
        if not p.exists():
            return {"lines": 0, "size_mb": 0.0, "exists": False}
        try:
            lines = sum(1 for ln in p.open("r", encoding="utf-8", errors="replace") if ln.strip())
            size  = round(p.stat().st_size / 1_048_576, 2)
            return {"lines": lines, "size_mb": size, "exists": True}
        except Exception:
            return {"lines": 0, "size_mb": 0.0, "exists": False}

    # Count partition assignments for progress display
    partition_counts: dict = {}
    part_path = training_dir / ".partition.json"
    if part_path.exists():
        try:
            part = json.loads(part_path.read_text(encoding="utf-8"))
            partition_counts = {k: len(v) for k, v in part.items()}
        except Exception:
            pass

    return jsonify({
        "sft":      _file_info(training_dir / "sft_train.jsonl"),
        "dpo":      _file_info(training_dir / "dpo_train.jsonl"),
        "eval_sft": _file_info(training_dir / "sft_eval.jsonl"),
        "eval_dpo": _file_info(training_dir / "dpo_eval.jsonl"),
        "partition": partition_counts,
    })


@app.route("/api/logs/<job_id>")
def api_logs_sse(job_id: str):
    """Server-Sent Events stream of log lines for a job."""

    def generate():
        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if not job:
            yield f"data: [No job '{job_id}' found]\n\n"
            return

        log_q = job["log_q"]
        # drain existing lines first
        existing = []
        try:
            while True:
                existing.append(log_q.get_nowait())
        except queue.Empty:
            pass
        for line in existing:
            yield f"data: {line}\n\n"

        # then stream new ones
        while True:
            with JOBS_LOCK:
                status = JOBS[job_id]["status"]
            try:
                line = log_q.get(timeout=1)
                yield f"data: {line}\n\n"
            except queue.Empty:
                if status != "running":
                    yield "data: [Stream closed]\n\n"
                    return
                yield ": heartbeat\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ── Entry ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    print(f"Dashboard running at http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)

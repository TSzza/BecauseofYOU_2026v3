"""Persistent overnight supervisor for the real NLP+Agent full-stack run.

This process owns the test subprocess and writes durable JSONL status. It does
not fabricate passes or invoke Critic before the five-run gate is reached.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "tom_brown_game"
LOG = OUTPUT / "overnight_monitor.jsonl"
WORKER_STDOUT = OUTPUT / "fullstack_worker.stdout.log"
WORKER_STDERR = OUTPUT / "fullstack_worker.stderr.log"

ARGS = [
    sys.executable, "-m", "tools.fullstack_streak",
    "--base-url", "http://127.0.0.1:4206",
    "--output", str(OUTPUT), "--runs", "5",
    "--novel-id", "narrative_novels/11_Tom_Browns_School_Days_Thomas_Hughes.txt",
    "--questionnaire-id", "game_design/questionnaires/mssmhs.json",
    "--character-id", "CHAR_006", "--setup-timeout", "7200", "--resume-report",
]


def emit(event: dict) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    event = {"timestamp": time.time(), **event}
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    print(json.dumps(event, ensure_ascii=False), flush=True)


def main() -> None:
    emit({"event": "monitor_started", "pid": None, "target": "5_consecutive_fullstack_passes"})
    while True:
        started = time.time()
        emit({"event": "run_started"})
        # Keep the worker's complete output durable.  The supervisor may be
        # detached from the Codex terminal, so inherited stdio is not a
        # reliable monitoring channel.
        stdout_handle = WORKER_STDOUT.open("a", encoding="utf-8")
        stderr_handle = WORKER_STDERR.open("a", encoding="utf-8")
        process = subprocess.Popen(
            ARGS,
            cwd=ROOT,
            stdout=stdout_handle,
            stderr=stderr_handle,
        )
        emit({"event": "worker_started", "pid": process.pid})
        stop_heartbeat = threading.Event()
        def heartbeat() -> None:
            while not stop_heartbeat.wait(60):
                report_path = OUTPUT / "fullstack_streak.json"
                report = {}
                if report_path.exists():
                    try:
                        report = json.loads(report_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        pass
                emit({
                    "event": "heartbeat", "worker_pid": process.pid,
                    "worker_alive": process.poll() is None,
                    "attempts": report.get("attempts", 0),
                    "consecutive_passed": report.get("consecutive_passed", 0),
                    "completed": report.get("completed", False),
                })
        heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
        heartbeat_thread.start()
        code = process.wait()
        stdout_handle.close()
        stderr_handle.close()
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=1)
        report_path = OUTPUT / "fullstack_streak.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        emit({
            "event": "worker_finished", "returncode": code,
            "elapsed_seconds": round(time.time() - started, 3),
            "attempts": report.get("attempts", 0),
            "consecutive_passed": report.get("consecutive_passed", 0),
            "completed": report.get("completed", False),
        })
        if report.get("completed") and report.get("consecutive_passed") == 5:
            emit({"event": "fullstack_gate_reached", "next": "critic_manual_phase"})
            return
        time.sleep(2)


if __name__ == "__main__":
    main()

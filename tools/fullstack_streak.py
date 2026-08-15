from __future__ import annotations

import argparse
import json
import sqlite3
import time
import shutil
from pathlib import Path

from tools.audit_full_play import request_json


def audit_artifacts(output: Path, runtime: dict) -> dict:
    graph = json.loads((output / "graph.json").read_text(encoding="utf-8"))
    required_items = {
        str(value)
        for value in graph.get("measurement_model", {}).get("coverage_plan", {}).get("required_item_ids", [])
    }
    db_path = output / "game.sqlite3"
    connection = sqlite3.connect(db_path)
    try:
        session_id = runtime.get("session", {}).get("session_id")
        session = connection.execute(
            "select status,current_round from sessions where session_id=?", (session_id,)
        ).fetchone()
        critic = connection.execute(
            "select status from critic_jobs where session_id=?", (session_id,)
        ).fetchone()
        total_round_rows = connection.execute(
            "select count(*) from rounds where session_id=?", (session_id,)
        ).fetchone()[0]
        # Opening is persisted as a round for memory/critic context but is not
        # an answerable player decision. Only playable rounds must be answered.
        rounds = connection.execute(
            "select count(*) from rounds where session_id=? and mode <> 'opening'", (session_id,)
        ).fetchone()[0]
        responses = connection.execute(
            "select count(*) from rounds where session_id=? and answered_at is not null", (session_id,)
        ).fetchone()[0]
        observation_rows = connection.execute(
            "select item_ids_json from measurement_observations where session_id=?", (session_id,)
        ).fetchall()
    finally:
        connection.close()
    if not session or session[0] != "critic_completed":
        raise RuntimeError(f"database session is not critic_completed: {session}")
    if not critic or critic[0] != "completed":
        raise RuntimeError(f"critic job is not completed: {critic}")
    if rounds != responses:
        raise RuntimeError(f"unanswered rounds remain: rounds={rounds}, responses={responses}")
    observed_items = {
        str(item_id)
        for row in observation_rows
        for item_id in json.loads(row[0])
    }
    if observed_items != required_items:
        raise RuntimeError(
            "questionnaire coverage incomplete at Critic boundary: "
            f"observed={len(observed_items)}/{len(required_items)}, "
            f"missing={sorted(required_items - observed_items)}"
        )
    return {
        "session_status": session[0], "rounds": rounds, "total_round_rows": total_round_rows,
        "responses": responses,
        "measurement_observations": len(observation_rows),
        "unique_questionnaire_items": len(observed_items),
    }


def play_once(base_url: str, output: Path, reading_seconds: float = 0.0) -> dict:
    started = time.perf_counter()
    runtime = request_json(f"{base_url}/api/current?prefetch=0")
    seen = 0
    timings: list[float] = []
    while True:
        round_data = runtime.get("round", {})
        if round_data.get("terminal"):
            break
        options = round_data.get("options", [])
        if not options:
            raise RuntimeError(f"round {round_data.get('round_number')} has no options")
        if reading_seconds:
            time.sleep(reading_seconds)
        choice = options[seen % len(options)]
        tick = time.perf_counter()
        runtime = request_json(f"{base_url}/api/choose?prefetch=0", {
            "session_id": runtime["session"]["session_id"],
            "round_id": round_data["round_id"],
            "option_id": choice["option_id"],
            "edge_id": choice["edge_id"],
        })
        timings.append(round(time.perf_counter() - tick, 3))
        seen += 1
        print(json.dumps({
            "phase": "play", "session_id": runtime.get("session", {}).get("session_id"),
            "rounds_answered": seen, "next_round": runtime.get("round", {}).get("round_number"),
            "choice_seconds": timings[-1],
        }, ensure_ascii=False), flush=True)
    result = audit_artifacts(output, runtime)
    result.update({
        "session_id": runtime.get("session", {}).get("session_id"),
        "critic_status": runtime.get("critic", {}).get("status"),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "max_choice_seconds": max(timings or [0]), "round_calls": seen,
    })
    return result


def fresh_setup(base_url: str, selection: dict[str, str], timeout_seconds: float) -> dict:
    try:
        request_json(f"{base_url}/api/setup/reset", {})
    except RuntimeError:
        pass
    request_json(f"{base_url}/api/setup/start", selection)
    deadline = time.monotonic() + timeout_seconds
    last_progress = None
    last_reported_at = 0.0
    while time.monotonic() < deadline:
        status = request_json(f"{base_url}/api/setup/status")
        progress = (
            status.get("state"), status.get("stage"), status.get("progress"),
            status.get("message"),
        )
        now = time.monotonic()
        if progress != last_progress or now - last_reported_at >= 15:
            print(json.dumps({
                "phase": "setup", "state": status.get("state"),
                "stage": status.get("stage"), "progress": status.get("progress"),
                "message": status.get("message"),
            }, ensure_ascii=False), flush=True)
            last_progress = progress
            last_reported_at = now
        if status.get("state") == "ready":
            return status
        if status.get("state") == "error":
            diagnostic = status.get("diagnostic_error") or status.get("error") or "setup failed"
            traceback_text = str(status.get("traceback") or "").strip()
            raise RuntimeError(
                f"{diagnostic}\n{traceback_text}" if traceback_text else str(diagnostic)
            )
        time.sleep(2)
    raise TimeoutError(f"setup did not finish within {timeout_seconds:.0f}s")


def persist_report(output: Path, report: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "fullstack_streak.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def preserve_failure_artifacts(output: Path, attempt: int) -> Path:
    """Keep the exact failed run inputs/state before the next setup resets them."""
    target = output / "failure_artifacts" / f"attempt_{attempt:04d}"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("graph.json", "plot_tree.json", "runtime.json", "game.sqlite3", "fullstack_streak.json"):
        source = output / name
        if source.exists():
            shutil.copy2(source, target / name)
    return target


def update_streak(report: dict, row: dict) -> None:
    report["attempts"] += 1
    if row["status"] == "passed":
        report["total_passed"] += 1
        report["consecutive_passed"] += 1
    else:
        report["total_failed"] += 1
        report["consecutive_passed"] = 0
    row["consecutive_passed"] = report["consecutive_passed"]
    report["runs"].append(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:4174")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--novel-id", required=True)
    parser.add_argument("--questionnaire-id", required=True)
    parser.add_argument("--character-id", required=True)
    parser.add_argument("--setup-timeout", type=float, default=7200)
    parser.add_argument(
        "--max-attempts", type=int, default=0,
        help="optional safety limit; 0 keeps retrying until the consecutive target is reached",
    )
    parser.add_argument(
        "--resume-report", action="store_true",
        help="resume an existing report and preserve prior passed runs",
    )
    args = parser.parse_args()
    report_path = args.output / "fullstack_streak.json"
    if args.resume_report and report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["requested_consecutive_passes"] = args.runs
        # A transport-only failure must not erase already verified passes.
        # Resume from the last contiguous passed prefix, discarding failed
        # retry attempts from the active streak while retaining them on disk
        # in failure_artifacts for diagnostics.
        prefix = []
        for row in report.get("runs", []):
            if row.get("status") != "passed":
                break
            prefix.append(row)
        report["runs"] = prefix
        report["attempts"] = len(prefix)
        report["total_passed"] = len(prefix)
        report["total_failed"] = 0
        report["consecutive_passed"] = len(prefix)
        report["completed"] = len(prefix) >= args.runs
    else:
        report = {
            "requested_consecutive_passes": args.runs,
            "attempts": 0, "total_passed": 0, "total_failed": 0,
            "consecutive_passed": 0, "completed": False, "runs": [],
        }
    persist_report(args.output, report)
    while report["consecutive_passed"] < args.runs:
        number = report["attempts"] + 1
        print(json.dumps({
            "phase": "attempt_start", "attempt": number,
            "consecutive_passed": report["consecutive_passed"], "target": args.runs,
        }, ensure_ascii=False), flush=True)
        try:
            setup_started = time.perf_counter()
            fresh_setup(args.base_url, {
                "novel_id": args.novel_id,
                "questionnaire_id": args.questionnaire_id,
                "character_id": args.character_id,
            }, args.setup_timeout)
            row = {
                "run": number,
                "status": "passed",
                "setup_seconds": round(time.perf_counter() - setup_started, 3),
                **play_once(args.base_url, args.output),
            }
        except KeyboardInterrupt:
            persist_report(args.output, report)
            raise
        except Exception as error:
            artifact_dir = preserve_failure_artifacts(args.output, number)
            row = {"run": number, "status": "failed", "error": str(error), "failure_artifacts": str(artifact_dir)}
        update_streak(report, row)
        report["completed"] = report["consecutive_passed"] >= args.runs
        persist_report(args.output, report)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if row["status"] == "failed":
            print(json.dumps({
                "phase": "streak_reset", "attempt": number,
                "consecutive_passed": 0, "target": args.runs,
            }, ensure_ascii=False), flush=True)
        if args.max_attempts and report["attempts"] >= args.max_attempts and not report["completed"]:
            raise RuntimeError(
                f"consecutive target not reached after {args.max_attempts} attempts: "
                f"{report['consecutive_passed']}/{args.runs}"
            )
    print(json.dumps({
        "phase": "streak_complete", "attempts": report["attempts"],
        "consecutive_passed": report["consecutive_passed"], "target": args.runs,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

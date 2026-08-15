from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controller import ControllerAgent, GameDatabase
from narrative_nlp.pipeline import NovelIndexer
from pipeline import PipelineConfig, PipelineRunner
from plot_tree import SearchConfig


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def model_call_summary(database_path: Path) -> dict:
    if not database_path.exists():
        return {"total": 0, "by_stage": {}, "repairs": 0, "errors": []}
    connection = sqlite3.connect(database_path)
    try:
        rows = connection.execute(
            "SELECT stage, request_json, error FROM model_calls ORDER BY started_at"
        ).fetchall()
    finally:
        connection.close()
    by_stage: dict[str, int] = {}
    repairs = 0
    errors = []
    for stage, request_json, error in rows:
        by_stage[stage] = by_stage.get(stage, 0) + 1
        try:
            repairs += int("player_copy_repair" in json.loads(request_json))
        except (TypeError, ValueError):
            pass
        if error:
            errors.append({"stage": stage, "error": error})
    return {"total": len(rows), "by_stage": by_stage, "repairs": repairs, "errors": errors}


def run_once(run_number: int, args: argparse.Namespace, run_dir: Path) -> dict:
    started = time.time()
    nlp_started = time.time()
    novel_text = args.novel.read_text(encoding="utf-8")
    # Keep the source id resolvable to the original novel.  Run isolation is
    # provided by the per-run output directory; replacing the source id with a
    # synthetic run id severs every source span from its paragraph and leaves
    # Designer/Controller with sentence fragments instead of the novel.
    nlp_index = NovelIndexer(args.novel.stem).index_text(novel_text)
    nlp_index_path = run_dir / "nlp_index.json"
    atomic_json(nlp_index_path, nlp_index)
    nlp_seconds = round(time.time() - nlp_started, 2)
    config = PipelineConfig(
        condition="nlp_agent",
        novel_path=args.novel,
        questionnaire_path=args.questionnaire,
        output_dir=run_dir,
        nlp_index_path=nlp_index_path,
        build_tree=True,
        protagonist_id=args.protagonist,
        tree={"initial_depth": 1, "branch_factor": 3, "beam_width": 4},
    )
    result = PipelineRunner().run(config)
    graph, tree = result["graph"], result["tree"]
    root = next(node for node in tree["nodes"] if node["node_id"] == tree["root_node_id"])
    database_path = run_dir / "game.sqlite3"
    database = GameDatabase(database_path)
    try:
        total = int(graph["measurement_model"]["runtime_plan"]["total_rounds"])
        controller = ControllerAgent(
            database,
            search=SearchConfig(max_depth=total, initial_depth=1, branch_factor=3, beam_width=4),
        )
        evidence = controller._opening_evidence(graph, args.protagonist)
        selected = next(row for row in graph["character_profiles"] if row["character_id"] == args.protagonist)
        opening = controller._generate_player_copy("opening", {
            "world_basics": controller._opening_world_basics(graph.get("world_profile", {})),
            "protagonist_id": args.protagonist,
            "selected_character": selected,
            "identity_facts": controller._opening_identity_facts(selected),
            "opening_context": [{
                "plot_event_id": row.get("plot_event_id"), "raw_text": row.get("raw_text"),
                "source_context": row.get("source_context"), "decision_context": row.get("decision_context"),
                "participants": row.get("participants"),
                "continuity_context": row.get("continuity_context", [])[:6],
            } for row in evidence[:8]],
        })["opening"]
        root["opening"] = opening
        root["source_plot_event_ids"] = [row["plot_event_id"] for row in evidence[:1] if row.get("plot_event_id")]
        atomic_json(run_dir / "plot_tree.json", tree)
        session = controller.start_session(graph, tree, args.protagonist)
        known = session.get("known_entities", [])
        first = controller.generate_round(
            session["session_id"], graph, tree, session["node_id"],
            [{"kind": "opening", "visible_stem": opening, "presented_option_labels": []}], known,
        )
        runtime = {
            "session": session, "round": first, "history": [],
            "known_entities": sorted(set(known + first.get("introduced_entities", []))),
            "opening_entered": False,
        }
        atomic_json(run_dir / "runtime.json", runtime)
    finally:
        database.close()
    return {
        "run": run_number, "status": "passed", "elapsed_seconds": round(time.time() - started, 2),
        "nlp_seconds": nlp_seconds,
        "nlp_index_path": str(nlp_index_path),
        "nlp_character_count": len(nlp_index.get("character_profiles", [])),
        "nlp_event_count": len(nlp_index.get("world_line", {}).get("events", [])),
        "session_id": session["session_id"], "total_rounds": total,
        "opening": opening, "stem": first["stem"],
        "options": [row["label"] for row in first.get("options", [])],
        "introduced_entities": first.get("introduced_entities", []),
        "model_calls": model_call_summary(database_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the real Designer-to-first-round pipeline repeatedly")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--novel", type=Path, required=True)
    parser.add_argument("--questionnaire", type=Path, required=True)
    parser.add_argument("--protagonist", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "stress_first_round_50")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.novel, args.questionnaire = (
        path.resolve() for path in (args.novel, args.questionnaire)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if args.resume and report_path.exists() else {
        "requested_runs": args.runs, "completed_runs": 0, "passed": 0, "failed": 0, "runs": [],
    }
    report["requested_runs"] = args.runs
    report["runs"] = [row for row in report["runs"] if row.get("run", 0) <= args.runs]
    completed = {row["run"] for row in report["runs"] if row.get("status") == "passed"}
    for run_number in range(1, args.runs + 1):
        if run_number in completed:
            continue
        run_dir = args.output / f"run_{run_number:03d}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        started = time.time()
        try:
            row = run_once(run_number, args, run_dir)
        except Exception as exc:
            row = {
                "run": run_number, "status": "failed", "elapsed_seconds": round(time.time() - started, 2),
                "error": str(exc), "traceback": traceback.format_exc(),
                "model_calls": model_call_summary(run_dir / "game.sqlite3"),
            }
        report["runs"] = [item for item in report["runs"] if item["run"] != run_number] + [row]
        report["runs"].sort(key=lambda item: item["run"])
        report["completed_runs"] = len(report["runs"])
        report["passed"] = sum(item["status"] == "passed" for item in report["runs"])
        report["failed"] = sum(item["status"] == "failed" for item in report["runs"])
        atomic_json(report_path, report)
        print(json.dumps({key: row.get(key) for key in ("run", "status", "elapsed_seconds", "error")}, ensure_ascii=False), flush=True)
        if row["status"] == "failed":
            raise SystemExit(1)


if __name__ == "__main__":
    main()

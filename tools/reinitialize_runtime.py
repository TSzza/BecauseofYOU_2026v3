from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controller import ControllerAgent, GameDatabase
from plot_tree import PlotTreeBuilder, SearchConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate a playable opening and first round")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-opening", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    graph_path = output_dir / "graph.json"
    tree_path = output_dir / "plot_tree.json"
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    root = next(node for node in tree["nodes"] if node["node_id"] == tree["root_node_id"])
    protagonist_id = root.get("state", {}).get("protagonist_id")

    database = GameDatabase(output_dir / "game.sqlite3")
    total_rounds = graph.get("measurement_model", {}).get("runtime_plan", {}).get("total_rounds", 3)
    controller = ControllerAgent(
        database,
        search=SearchConfig(max_depth=max(1, int(total_rounds)), initial_depth=1, branch_factor=3, beam_width=4),
    )
    controller._require_protagonist(graph, protagonist_id)
    opening_evidence = controller._opening_evidence(graph, protagonist_id)
    selected_character = next(
        row for row in graph.get("character_profiles", []) if row["character_id"] == protagonist_id
    )
    opening_result = {"opening": root.get("opening")} if args.reuse_opening else controller._generate_player_copy(
        "opening",
        {
            "world_basics": controller._opening_world_basics(graph.get("world_profile", {})),
            "protagonist_id": protagonist_id,
            "selected_character": selected_character,
            "identity_facts": controller._opening_identity_facts(selected_character),
            "opening_context": [{"plot_event_id": row.get("plot_event_id"), "raw_text": row.get("raw_text"), "source_context": row.get("source_context"), "decision_context": row.get("decision_context"), "participants": row.get("participants"), "continuity_context": row.get("continuity_context", [])[:6]} for row in opening_evidence],
            "entity_registry": graph.get("entity_registry", {}),
            "known_entity_ids": [protagonist_id],
        },
    )
    if not opening_result.get("opening"):
        raise ValueError("plot tree root has no reusable opening")
    root["opening"] = opening_result["opening"]
    root["opening_entity_mentions"] = opening_result.get("entity_mentions", [])
    root["source_plot_event_ids"] = [
        row["plot_event_id"] for row in opening_evidence[:1] if row.get("plot_event_id")
    ]
    tree_path.write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")

    session = controller.start_session(graph, tree, protagonist_id)
    opening_known = session.get("known_entities", [])
    round_data = controller.generate_round(session["session_id"], graph, tree, session["node_id"], [{"kind": "opening", "visible_stem": session["opening"], "presented_option_labels": []}], opening_known)
    authoritative = round_data.get("authoritative_state", {})
    runtime = {"session": session, "round": round_data, "history": [], "known_entities": controller._known_display_forms(authoritative), "known_entity_ids": authoritative.get("known_entity_ids", []), "entity_display_history": authoritative.get("entity_display_history", {}), "opening_entered": False}
    (output_dir / "runtime.json").write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "session_id": session["session_id"],
                "protagonist_id": protagonist_id,
                "opening_chars": len(session["opening"]),
                "stem_chars": len(round_data.get("stem", "")),
                "opening": session["opening"],
                "stem": round_data.get("stem"),
                "options": [row["label"] for row in round_data.get("options", [])],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.designer import DesignerAgent
from backend.designer_input import DesignerInputAdapter
from backend.measurement_model import build_measurement_model
from plot_tree.builder import PlotTreeBuilder


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate only Designer measurement_model")
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--novel", type=Path, required=True)
    parser.add_argument("--questionnaire", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protagonist", help="Require every opportunity to be playable from this character line")
    args = parser.parse_args()

    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    novel = args.novel.read_text(encoding="utf-8")
    questionnaire = json.loads(args.questionnaire.read_text(encoding="utf-8"))
    bundle = DesignerInputAdapter(max_plot_events=80).prepare(
        novel,
        graph,
        questionnaire,
        source_name=args.novel.name,
        source_path=str(args.novel.resolve()),
        nlp_index_path=str(args.graph.resolve()),
        questionnaire_path=str(args.questionnaire.resolve()),
    )
    designer = DesignerAgent()
    prompt = designer.prompts.load("designer")
    payload = {
        "mode": "design_measurement_model",
        "source_bundle": {
            "plot_evidence": bundle["plot_evidence"],
            "characters": bundle["characters"],
            "questionnaire": questionnaire,
            "measurement_inventory": bundle["measurement_inventory"],
            "round_planning_formula": designer.round_planning_formula(graph, questionnaire),
        },
        "output_contract": {
            "measurement_design": designer.refinement_contract()["measurement_design"]
        },
    }
    if args.protagonist:
        payload["selected_protagonist_contract"] = {
            "protagonist_id": args.protagonist,
            "requirement": "Every measurement opportunity must include this ID in linked_character_ids and cite an event playable from this character's perspective.",
        }
    payload["compact_coverage_contract"] = {
        "opportunity_count": len(questionnaire.get("factors", [])),
        "rule": "Return exactly one opportunity per factor. Each opportunity maps all and only the six source items of that factor. Keep every string and list concise; do not add alternate opportunities.",
    }
    playable_event_position = {
        event_id: position
        for position, plot in enumerate(PlotTreeBuilder._playable_plots(graph, args.protagonist, pack=False))
        for event_id in [plot.get("plot_event_id"), *plot.get("member_world_event_ids", [])]
        if event_id
    } if args.protagonist else {}
    if args.protagonist:
        unpaced = PlotTreeBuilder._playable_plots(graph, args.protagonist, pack=False)
        sample_size = min(80, len(unpaced))
        sampled = [unpaced[index * len(unpaced) // sample_size] for index in range(sample_size)] if sample_size else []
        payload["source_bundle"]["plot_evidence"] = [{
            "plot_event_id": row.get("plot_event_id"),
            "member_world_event_ids": row.get("member_world_event_ids", []),
            "sequence": row.get("sequence"),
            "raw_text": row.get("raw_text", ""),
            "source_spans": row.get("source_spans", []),
            "participants": row.get("participants", []),
            "source_context": row.get("source_context", ""),
        } for row in sampled]
        payload["source_bundle"]["round_planning_formula"]["selected_protagonist_id"] = args.protagonist
        payload["source_bundle"]["round_planning_formula"]["selected_protagonist_recovered_anchor_count"] = len(unpaced)
        payload["source_bundle"]["round_planning_formula"]["category_partition_rule"] = f"category_counts must be mutually exclusive and sum exactly to {len(unpaced)} recovered anchors"
        payload["runtime_coverage_contract"] = {
            "reachable_event_positions": playable_event_position,
            "requirement": "Every opportunity must cite at least one event in reachable_event_positions. Controller packs the complete ordered protagonist line into total_rounds, so raw event position must not be compared directly with the round count.",
        }

    def validate(data: dict) -> bool:
        designer._valid_measurement_wrapper(data, questionnaire, graph)
        if args.protagonist:
            category_total = sum(data["measurement_design"]["runtime_plan"]["calculation"]["category_counts"].values())
            if category_total != len(unpaced):
                raise ValueError(f"category_counts must sum to {len(unpaced)}, got {category_total}")
            invalid = [
                row.get("opportunity_id")
                for row in data["measurement_design"]["opportunities"]
                if args.protagonist not in row.get("linked_character_ids", [])
            ]
            if invalid:
                raise ValueError(
                    f"every opportunity must include selected protagonist {args.protagonist}; invalid: {invalid}"
                )
        opportunities = data["measurement_design"]["opportunities"]
        expected_count = len(questionnaire.get("factors", []))
        if len(opportunities) != expected_count:
            raise ValueError(f"expected exactly {expected_count} compact opportunities, got {len(opportunities)}")
        if args.protagonist:
            unreachable = [
                row.get("opportunity_id")
                for row in opportunities
                if not any(str(event_id) in playable_event_position for event_id in row.get("linked_event_ids", []))
            ]
            if unreachable:
                raise ValueError(
                    f"every opportunity needs an event on the recovered protagonist line; invalid: {unreachable}"
                )
        return True

    result, errors = designer._generate_validated(
        prompt,
        payload,
        validate,
    )
    if result is None:
        raise RuntimeError(f"Designer measurement design failed after 3 attempts: {errors}")

    graph["measurement_model"] = build_measurement_model(result["measurement_design"], questionnaire)
    args.output.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    coverage = graph["measurement_model"]["coverage_plan"]
    print(json.dumps({
        "output": str(args.output.resolve()),
        "opportunities": len(graph["measurement_model"]["opportunities"]),
        "required_items": len(coverage["required_item_ids"]),
        "mapped_items": len(coverage["mapped_item_ids"]),
        "unmapped_item_ids": coverage["unmapped_item_ids"],
        "coverage_complete": coverage["coverage_complete"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

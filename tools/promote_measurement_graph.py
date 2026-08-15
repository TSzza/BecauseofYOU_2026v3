from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plot_tree.builder import PlotTreeBuilder


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and promote a full-coverage measurement graph")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protagonist", required=True)
    args = parser.parse_args()

    graph = json.loads(args.input.read_text(encoding="utf-8"))
    model = graph["measurement_model"]
    coverage = model["coverage_plan"]
    if not coverage.get("coverage_complete") or coverage.get("unmapped_item_ids"):
        raise ValueError("measurement graph does not cover every questionnaire item")
    opportunities = model.get("opportunities", [])
    if any(args.protagonist not in row.get("linked_character_ids", []) for row in opportunities):
        raise ValueError("measurement graph is not fully playable by selected protagonist")

    playable = PlotTreeBuilder._playable_plots(graph, args.protagonist)
    positions = {
        event_id: position
        for position, plot in enumerate(playable)
        for event_id in plot.get("member_world_event_ids", [])
    }
    earliest = {}
    for row in opportunities:
        candidates = [positions[event_id] for event_id in row.get("linked_event_ids", []) if event_id in positions]
        if not candidates:
            raise ValueError(f"{row.get('opportunity_id')} has no reachable protagonist event")
        earliest[row["opportunity_id"]] = min(candidates)
    required_rounds = max(earliest.values()) + 1
    plan = model["runtime_plan"]
    plan["total_rounds"] = max(int(plan["total_rounds"]), required_rounds)
    plan["measurement_coverage_floor"] = required_rounds
    plan["coverage_rationale"] = "总轮数不得早于所有量表维度最早可达证据锚点。"

    args.output.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "coverage_complete": True,
        "mapped_items": len(coverage["mapped_item_ids"]),
        "opportunities": len(opportunities),
        "total_rounds": plan["total_rounds"],
        "measurement_coverage_floor": required_rounds,
        "earliest_anchor_positions": earliest,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations
import argparse, json
from pathlib import Path
from .designer import AgentOnlyDesigner

def main() -> None:
    parser = argparse.ArgumentParser(description="Build a dual-index graph directly with the agent-only Designer")
    parser.add_argument("novel", type=Path); parser.add_argument("questionnaire", type=Path); parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = AgentOnlyDesigner().design_from_files(args.novel, args.questionnaire)
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"condition": result["experimental_condition"], "events": len(result["world_line"]["events"]), "opportunities": len(result["measurement_model"]["opportunities"])}, ensure_ascii=False))

if __name__ == "__main__": main()

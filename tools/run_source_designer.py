from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.designer import DesignerAgent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run novel -> NLP dual index -> source-faithful Designer adaptation."
    )
    parser.add_argument("novel", type=Path)
    parser.add_argument("--nlp-index", type=Path)
    parser.add_argument(
        "--questionnaire",
        type=Path,
        default=ROOT / "game_design" / "questionnaires" / "mssmhs.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260810)
    args = parser.parse_args()

    design = DesignerAgent().refine_index_from_files(
        novel_path=args.novel,
        nlp_index_path=args.nlp_index,
        questionnaire_path=args.questionnaire,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(design, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output.resolve()),
        "generator": design.get("designer_refinement", {}).get("generator"),
        "status": design.get("designer_refinement", {}).get("status"),
        "revision_count": design.get("designer_refinement", {}).get("revision_count"),
        "world_events": len(design.get("world_line", {}).get("events", [])),
        "plot_events": len(design.get("world_line", {}).get("plot_events", [])),
        "source_sha256": design.get("designer_refinement", {}).get("source_sha256"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from pipeline import PipelineConfig, PipelineRunner

def main() -> None:
    parser = argparse.ArgumentParser(description="Run one controlled experimental pipeline condition")
    parser.add_argument("--config", type=Path, default=ROOT / "pipeline.json")
    parser.add_argument("--condition", choices=["nlp_agent", "nlp_only", "agent_only"])
    args = parser.parse_args()
    path = args.config.resolve(); data = json.loads(path.read_text(encoding="utf-8"))
    if args.condition: data["condition"] = args.condition
    result = PipelineRunner().run(PipelineConfig.from_dict(data, path.parent))
    print(json.dumps({"condition": result["condition"], "graph_path": result["graph_path"], "tree_path": result["tree_path"]}, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()

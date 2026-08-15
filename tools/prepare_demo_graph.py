from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main() -> None:
    source = Path("outputs/tom_brown_designed.json")
    target = Path("outputs/tom_brown_game/graph.json")
    graph = json.loads(source.read_text(encoding="utf-8"))
    novel = Path("narrative_novels/11_Tom_Browns_School_Days_Thomas_Hughes.txt")
    questionnaire = Path("game_design/questionnaires/mssmhs.json")
    graph["experimental_condition"] = "nlp_agent"
    graph["pipeline_provenance"] = {
        "schema_version": "pipeline-provenance-1.0",
        "condition": "nlp_agent",
        "novel_sha256": hashlib.sha256(novel.read_bytes()).hexdigest(),
        "questionnaire_sha256": hashlib.sha256(questionnaire.read_bytes()).hexdigest(),
        "nlp_index_sha256": hashlib.sha256(Path("narrative_nlp/batch_results_en_v5/11_Tom_Browns_School_Days_Thomas_Hughes.json").read_bytes()).hexdigest(),
        "build_tree": True,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(target), "condition": graph["experimental_condition"], "plot_events": len(graph["world_line"]["plot_events"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()

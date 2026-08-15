from __future__ import annotations
import argparse, json
from pathlib import Path
from .measurement_aligner import AlignmentConfig, NLPOnlyMeasurementAligner

def main() -> None:
    parser = argparse.ArgumentParser(description="Attach an NLP-only measurement model to an NLP v5 graph")
    parser.add_argument("nlp_index", type=Path); parser.add_argument("questionnaire", type=Path); parser.add_argument("output", type=Path)
    parser.add_argument("--minimum-score", type=float, default=.08); parser.add_argument("--opportunities-per-factor", type=int, default=8)
    args = parser.parse_args()
    index = json.loads(args.nlp_index.read_text(encoding="utf-8")); questionnaire = json.loads(args.questionnaire.read_text(encoding="utf-8"))
    result = NLPOnlyMeasurementAligner(AlignmentConfig(minimum_score=args.minimum_score, opportunities_per_factor=args.opportunities_per_factor)).attach(index, questionnaire)
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    model = result["measurement_model"]
    print(json.dumps({"opportunities": len(model["opportunities"]), "coverage_complete": model["coverage_plan"]["coverage_complete"], "unmapped_items": len(model["coverage_plan"]["unmapped_item_ids"]), "input_quality": model["alignment_provenance"]["input_quality"]}, ensure_ascii=False))

if __name__ == "__main__": main()

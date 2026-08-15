from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).parent.parent
SPECS = (
    ("en", ROOT / "narrative_novels", Path(__file__).with_name("batch_results_en_v5")),
    ("zh", ROOT / "narrative_novels_zh", Path(__file__).with_name("batch_results_zh_v5")),
)


def audit_file(language: str, novel: Path, result: Path) -> dict:
    raw = novel.read_text(encoding="utf-8")
    data = json.loads(result.read_text(encoding="utf-8"))
    events = data["world_line"]["events"]
    plots = data["world_line"]["plot_events"]
    event_ids = {item["event_id"] for item in events}
    frames = [frame for item in events for frame in item["event"].get("semantic_frames", [])]
    coref = [mention for item in events for mention in item["event"].get("coreference", {}).get("mentions", [])]
    implicit = [candidate for item in events for candidate in item["event"].get("affect", {}).get("implicit_candidates", [])]
    ecpe = data["world_line"].get("semantic_summary", {}).get("ecpe_candidates", [])
    worldview = data["world_line"].get("semantic_summary", {}).get("worldview_assertions", [])
    affect_spans = [e["source_span"] for item in events for e in item["event"].get("affect", {}).get("expressions", [])]
    implicit_spans = [e["source_span"] for e in implicit]
    span_mismatches = sum(raw[s["start"]:s["end"]] != s["text"] for s in affect_spans + implicit_spans)
    bad_event_refs = sum(pair["cause_event_id"] not in event_ids or pair["emotion_event_id"] not in event_ids for pair in ecpe)
    bad_event_refs += sum(item["event_id"] not in event_ids for item in worldview)
    bad_event_refs += sum(
        member not in event_ids
        for plot in plots for member in plot["member_world_event_ids"]
    )
    temporal = [item["time"].get("temporal_context", {}) for item in events]
    resolution = data.get("character_resolution", {})
    title_alias = resolution.get("title_alias_candidates", [])
    return {
        "language": language,
        "book": novel.stem,
        "events": len(events),
        "plot_events": len(plots),
        "plot_reduction": len(events) - len(plots),
        "semantic_frame_events": sum(len(item["event"].get("semantic_frames", [])) > 0 for item in events),
        "nested_frames": sum(frame.get("layer") == "embedded_memory" for frame in frames),
        "flashback_events": sum(item.get("relation_to_previous") == "FLASHBACK" for item in temporal),
        "temporal_review_events": sum(bool(item.get("requires_review")) for item in temporal),
        "coreference_mentions": len(coref),
        "coreference_resolved": sum(item.get("resolved_entity_id") is not None for item in coref),
        "coreference_review_required": sum(bool(item.get("requires_review")) for item in coref),
        "implicit_affect_candidates": len(implicit),
        "semantic_ecpe_candidates": len(ecpe),
        "explicit_ecpe_candidates": sum(item.get("relation_type") == "cause" for item in ecpe),
        "worldview_assertions": len(worldview),
        "title_alias_candidates": len(title_alias),
        "canonical_alias_groups": len(resolution.get("canonical_alias_groups", [])),
        "bad_event_refs": bad_event_refs,
        "span_mismatches": span_mismatches,
    }


def main() -> None:
    rows = []
    for language, novels_dir, results_dir in SPECS:
        for novel in sorted(novels_dir.glob("*.txt")):
            result = results_dir / f"{novel.stem}.json"
            if not result.exists():
                raise FileNotFoundError(f"Missing result: {result}")
            rows.append(audit_file(language, novel, result))
    numeric = [key for key, value in rows[0].items() if isinstance(value, int)]
    report = {
        "schema_version": "semantic-audit-v5",
        "documents": len(rows),
        "rows": rows,
        "aggregate": {key: sum(row[key] for row in rows) for key in numeric},
        "method_note": "Counts candidates and structural integrity only; no semantic precision/recall is claimed without a human gold set.",
    }
    target = Path(__file__).with_name("semantic_batch_audit_v5.json")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

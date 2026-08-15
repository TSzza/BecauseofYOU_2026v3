from __future__ import annotations

from collections import Counter
import math
from typing import Any


class MeasurementModelError(ValueError):
    pass


def validate_measurement_design(design: dict[str, Any], questionnaire: dict[str, Any], index: dict[str, Any]) -> None:
    if not isinstance(design, dict) or set(design) != {"dimension_designs", "opportunities", "validity_constraints", "runtime_plan"}:
        raise MeasurementModelError("measurement_design has invalid root fields")
    runtime_plan = design["runtime_plan"]
    if not isinstance(runtime_plan, dict) or set(runtime_plan) != {"total_rounds", "rationale", "calculation"}:
        raise MeasurementModelError("runtime_plan has invalid fields")
    questionnaire_item_count = sum(len(factor.get("items", [])) for factor in questionnaire.get("factors", []))
    if not isinstance(runtime_plan["total_rounds"], int) or isinstance(runtime_plan["total_rounds"], bool) or runtime_plan["total_rounds"] <= questionnaire_item_count:
        raise MeasurementModelError("Designer total_rounds must exceed the source questionnaire item count")
    if not isinstance(runtime_plan["rationale"], str) or not runtime_plan["rationale"].strip():
        raise MeasurementModelError("runtime_plan requires a rationale")
    calculation = runtime_plan["calculation"]
    required_calculation = {"Q", "category_counts", "weights", "W", "L", "M", "B", "R", "questionnaire_candidate", "narrative_candidate", "total_rounds"}
    if not isinstance(calculation, dict) or set(calculation) != required_calculation:
        raise MeasurementModelError("runtime_plan calculation has invalid fields")
    categories = {"background_or_bridge", "ordinary_action", "relationship_or_measurement", "conflict_or_turning_point", "climax_or_ending"}
    if set(calculation["category_counts"]) != categories or set(calculation["weights"]) != categories:
        raise MeasurementModelError("runtime_plan calculation categories are incomplete")
    weighted = sum(calculation["category_counts"][key] * calculation["weights"][key] for key in categories)
    if abs(float(calculation["W"]) - weighted) > 1e-6:
        raise MeasurementModelError("runtime_plan W does not match category arithmetic")
    if calculation["Q"] != questionnaire_item_count or calculation["questionnaire_candidate"] != questionnaire_item_count + 1:
        raise MeasurementModelError("runtime_plan Q calculation is invalid")
    if not isinstance(calculation["L"], (int, float)) or not 1.5 <= calculation["L"] <= 3.0:
        raise MeasurementModelError("runtime_plan L must be in [1.5, 3.0]")
    if calculation["narrative_candidate"] != math.ceil(calculation["W"] / calculation["L"]):
        raise MeasurementModelError("runtime_plan narrative candidate is invalid")
    if not all(isinstance(calculation[key], int) and calculation[key] >= 0 for key in ("M", "B")) or calculation["R"] != calculation["M"] + calculation["B"]:
        raise MeasurementModelError("runtime_plan R must equal M+B")
    expected_total = max(calculation["questionnaire_candidate"], calculation["narrative_candidate"], calculation["R"])
    if calculation["total_rounds"] != expected_total or runtime_plan["total_rounds"] != expected_total:
        raise MeasurementModelError("runtime_plan total_rounds does not equal formula result")
    factors = {str(f["id"]): f for f in questionnaire.get("factors", [])}
    item_factor = {str(item["id"]): str(f["id"]) for f in questionnaire.get("factors", []) for item in f.get("items", [])}
    dimensions = design["dimension_designs"]
    if not isinstance(dimensions, list) or {str(row.get("factor_id")) for row in dimensions} != set(factors):
        raise MeasurementModelError("dimension_designs must cover every questionnaire factor exactly once")
    if len(dimensions) != len(factors):
        raise MeasurementModelError("dimension_designs contains duplicate factors")
    for row in dimensions:
        required = {"factor_id", "construct_definition", "behavioral_indicators", "eligible_contexts", "exclusion_conditions", "contamination_risks"}
        if not isinstance(row, dict) or not required <= set(row) or not all(isinstance(row[key], list) for key in required - {"factor_id", "construct_definition"}):
            raise MeasurementModelError("invalid dimension design")
        if not isinstance(row["construct_definition"], str) or not row["construct_definition"].strip() or not row["behavioral_indicators"]:
            raise MeasurementModelError("dimension design lacks construct semantics")
    world = index.get("world_line", {})
    event_ids = {str(x.get("event_id")) for x in world.get("events", [])} | {str(x.get("plot_event_id")) for x in world.get("plot_events", [])}
    character_ids = {str(x.get("character_id")) for x in index.get("character_profiles", [])}
    opportunity_ids: set[str] = set()
    mapped_items: set[str] = set()
    for row in design["opportunities"]:
        required = {"opportunity_id", "target_factor_ids", "source_item_ids", "linked_event_ids", "linked_character_ids", "observable_behavior", "elicitation_conditions", "exclusion_conditions", "contamination_risks", "evidence_ids", "source_spans", "confidence", "requires_review"}
        if not isinstance(row, dict) or not required <= set(row):
            raise MeasurementModelError("invalid measurement opportunity")
        oid = str(row["opportunity_id"])
        if not oid.startswith("MO_") or oid in opportunity_ids:
            raise MeasurementModelError("opportunity IDs must be unique MO_* values")
        opportunity_ids.add(oid)
        factor_ids, item_ids = {str(x) for x in row["target_factor_ids"]}, {str(x) for x in row["source_item_ids"]}
        if not factor_ids or not item_ids or not factor_ids <= set(factors) or not item_ids <= set(item_factor):
            raise MeasurementModelError("opportunity has unknown factor/item references")
        if any(item_factor[item] not in factor_ids for item in item_ids):
            raise MeasurementModelError("item is linked to the wrong factor")
        if len(item_ids) != 1:
            raise MeasurementModelError("each opportunity must measure exactly one source item")
        if not row["linked_event_ids"] or any(str(x) not in event_ids for x in row["linked_event_ids"]):
            raise MeasurementModelError("opportunity must cite known events")
        if any(str(x) not in character_ids for x in row["linked_character_ids"]):
            raise MeasurementModelError("opportunity cites unknown characters")
        if not row["evidence_ids"] and not row["source_spans"]:
            raise MeasurementModelError("opportunity has no source evidence")
        if not isinstance(row["confidence"], (int, float)) or not 0 <= row["confidence"] <= 1:
            raise MeasurementModelError("opportunity confidence must be in [0,1]")
        mapped_items |= item_ids
    missing_items = set(item_factor) - mapped_items
    if missing_items:
        raise MeasurementModelError(
            f"measurement opportunities must cover every questionnaire item; missing: {sorted(missing_items)}"
        )
    constraints = design["validity_constraints"]
    if not isinstance(constraints, dict) or not {"social_desirability", "reading_load", "game_skill", "narrative_familiarity", "consequence_transparency", "repeat_exposure"} <= set(constraints):
        raise MeasurementModelError("validity_constraints is incomplete")


def build_measurement_model(design: dict[str, Any], questionnaire: dict[str, Any]) -> dict[str, Any]:
    dimensions_by_id = {str(row["factor_id"]): row for row in design["dimension_designs"]}
    dimensions = []
    all_items: list[str] = []
    for factor in questionnaire["factors"]:
        factor_id = str(factor["id"])
        item_ids = [str(item["id"]) for item in factor["items"]]
        all_items.extend(item_ids)
        dimensions.append({
            "factor_id": factor_id, "factor_name": factor.get("name"), "source_item_ids": item_ids,
            **{key: dimensions_by_id[factor_id][key] for key in ("construct_definition", "behavioral_indicators", "eligible_contexts", "exclusion_conditions", "contamination_risks")},
        })
    mapped = {str(item) for row in design["opportunities"] for item in row["source_item_ids"]}
    factor_counts = Counter(str(factor) for row in design["opportunities"] for factor in row["target_factor_ids"])
    return {
        "schema_version": "measurement-model-1.0", "scale_id": questionnaire.get("id"), "scale_name": questionnaire.get("name"),
        "source_response_scale": questionnaire.get("response_scale", []), "dimensions": dimensions,
        # Keep an immutable questionnaire snapshot with the graph.  Critic must
        # score against the supplied instrument, including item wording and
        # reverse/scoring metadata, rather than reopening a hard-coded scale.
        "factors": [
            {
                "id": str(factor.get("id")), "name": factor.get("name"),
                "description": factor.get("description", ""),
                "items": [dict(item) for item in factor.get("items", [])],
            }
            for factor in questionnaire.get("factors", [])
        ],
        "items": [dict(item) for factor in questionnaire.get("factors", []) for item in factor.get("items", [])],
        "scoring": questionnaire.get("scoring", questionnaire.get("scoring_rules", {})),
        "opportunities": design["opportunities"],
        "coverage_plan": {
            "required_item_ids": all_items, "mapped_item_ids": sorted(mapped, key=lambda x: (0, int(x)) if x.isdigit() else (1, x)),
            "unmapped_item_ids": [item for item in all_items if item not in mapped],
            "factor_opportunity_counts": {factor["factor_id"]: factor_counts[factor["factor_id"]] for factor in dimensions},
            "coverage_complete": set(all_items) <= mapped,
        },
        "validity_constraints": design["validity_constraints"],
        "runtime_plan": {**design["runtime_plan"], "minimum_required_rounds": len(all_items) + 1, "decided_by": "designer_agent"},
        "runtime_contract": {
            "designer_role": "defines constructs and evidence-backed opportunities",
            "tree_role": "carries opportunity references without realizing questions",
            "controller_role": "semantically decides plot/measurement and realizes runtime stems/options",
            "prohibitions": ["do not expose source item text", "do not diagnose", "do not infer score from one choice"],
        },
    }

from __future__ import annotations

import unittest

from backend.designer import DesignerAgent
from backend.model_gateway import ModelResult
from backend.designer_input import DesignerInputAdapter
from backend import config
from backend.prompt_loader import PromptRepository


def nlp_fixture(novel: str, plot_count: int = 3) -> dict:
    events = []
    plots = []
    for index in range(plot_count):
        event_id = f"E{index + 1:05d}"
        start = min(index, len(novel) - 1)
        end = start + 1
        events.append({
            "event_id": event_id,
            "source_span": {"start": start, "end": end, "text": novel[start:end]},
            "time": {"temporal_context": {"relation_to_previous": "CONTINUES"}},
            "event": {"semantic_frames": [], "coreference": {}},
        })
        plots.append({
            "plot_event_id": f"P{index + 1:05d}",
            "sequence": index,
            "member_world_event_ids": [event_id],
            "raw_text": novel[start:end],
            "source_spans": [{"start": start, "end": end, "text": novel[start:end]}],
            "participants": [],
            "locations": [],
            "triggers": [],
        })
    return {
        "schema_version": "nlp-index-0.1",
        "source": {"character_count": len(novel)},
        "world_profile": {},
        "world_line": {
            "events": events,
            "plot_events": plots,
            "semantic_summary": {"worldview_assertions": [], "ecpe_candidates": []},
            "affective_summary": {},
        },
        "character_profiles": [],
        "character_resolution": {},
    }


QUESTIONNAIRE = {
    "id": "MSSMHS",
    "factors": [{"id": "f1", "name": "factor", "items": [{"id": 1, "text": "item"}]}],
}


def measurement_design():
    return {
        "runtime_plan": {"total_rounds": 7, "rationale": "根据公式计算。", "calculation": {
            "Q": 1,
            "category_counts": {"background_or_bridge": 0, "ordinary_action": 10, "relationship_or_measurement": 0, "conflict_or_turning_point": 0, "climax_or_ending": 0},
            "weights": {"background_or_bridge": 0.5, "ordinary_action": 1.0, "relationship_or_measurement": 1.25, "conflict_or_turning_point": 1.5, "climax_or_ending": 2.0},
            "W": 10.0, "L": 1.5, "M": 1, "B": 1, "R": 2, "questionnaire_candidate": 2, "narrative_candidate": 7, "total_rounds": 7,
        }},
        "dimension_designs": [{
            "factor_id": "f1", "construct_definition": "stable construct semantics",
            "behavioral_indicators": ["observable choice pattern"], "eligible_contexts": ["event context"],
            "exclusion_conditions": ["forced choice"], "contamination_risks": ["social desirability"],
        }],
        "opportunities": [{
            "opportunity_id": "MO_001", "target_factor_ids": ["f1"], "source_item_ids": [1],
            "linked_event_ids": ["P00001"], "linked_character_ids": [],
            "observable_behavior": ["approach or avoidance"], "elicitation_conditions": {"uncertainty": True},
            "exclusion_conditions": [], "contamination_risks": ["consequence transparency"],
            "evidence_ids": ["P00001"], "source_spans": [], "confidence": .8, "requires_review": True,
        }],
        "validity_constraints": {
            "social_desirability": [], "reading_load": [], "game_skill": [],
            "narrative_familiarity": [], "consequence_transparency": [], "repeat_exposure": [],
        },
    }


class DesignerInputAdapterTests(unittest.TestCase):
    def test_measurement_generation_is_batched_by_factor_and_merged(self) -> None:
        questionnaire = {"id": "scale", "factors": [
            {"id": "a", "name": "A", "items": [{"id": 1, "text": "a"}]},
            {"id": "b", "name": "B", "items": [{"id": 2, "text": "b"}]},
        ]}
        index = nlp_fixture("abcdef")
        bundle = DesignerInputAdapter().prepare("abcdef", index, questionnaire)
        calls = []

        class Gateway:
            def generate_json(self, _system, payload):
                factor = payload["source_bundle"]["questionnaire"]["factors"][0]
                calls.append(factor["id"])
                design = measurement_design()
                design["runtime_plan"]["calculation"]["category_counts"] = {
                    "background_or_bridge": 0, "ordinary_action": len(bundle["plot_evidence"]),
                    "relationship_or_measurement": 0, "conflict_or_turning_point": 0,
                    "climax_or_ending": 0,
                }
                design["dimension_designs"][0]["factor_id"] = factor["id"]
                design["opportunities"][0]["target_factor_ids"] = [factor["id"]]
                design["opportunities"][0]["source_item_ids"] = [factor["items"][0]["id"]]
                return ModelResult({"measurement_design": design})

        result, errors = DesignerAgent(Gateway())._generate_measurement_batches(
            "prompt", bundle, questionnaire, index
        )
        self.assertEqual(errors, [])
        self.assertEqual(calls, ["a", "b"])
        design = result["measurement_design"]
        self.assertEqual({row["factor_id"] for row in design["dimension_designs"]}, {"a", "b"})
        self.assertEqual([row["opportunity_id"] for row in design["opportunities"]], ["MO_001", "MO_002"])
        self.assertEqual({str(item) for row in design["opportunities"] for item in row["source_item_ids"]}, {"1", "2"})

    def test_large_factor_is_adaptively_split_by_items(self) -> None:
        questionnaire = {"id": "scale", "factors": [{
            "id": "pressure", "name": "Pressure",
            "items": [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}],
        }]}
        index = nlp_fixture("abcdef")
        bundle = DesignerInputAdapter().prepare("abcdef", index, questionnaire)
        call_sizes = []

        class Gateway:
            def generate_json(self, _system, payload):
                factor = payload["source_bundle"]["questionnaire"]["factors"][0]
                call_sizes.append(len(factor["items"]))
                if len(factor["items"]) > 1:
                    return ModelResult(None, error="model output truncated at token limit (12000 tokens)")
                design = measurement_design()
                design["runtime_plan"]["calculation"]["category_counts"] = {
                    "background_or_bridge": 0, "ordinary_action": len(bundle["plot_evidence"]),
                    "relationship_or_measurement": 0, "conflict_or_turning_point": 0,
                    "climax_or_ending": 0,
                }
                design["dimension_designs"][0]["factor_id"] = factor["id"]
                design["opportunities"][0]["target_factor_ids"] = [factor["id"]]
                design["opportunities"][0]["source_item_ids"] = [factor["items"][0]["id"]]
                return ModelResult({"measurement_design": design})

        result, errors = DesignerAgent(Gateway())._generate_measurement_batches(
            "prompt", bundle, questionnaire, index
        )
        self.assertEqual(errors, [])
        self.assertEqual(call_sizes, [2, 1, 1])
        design = result["measurement_design"]
        self.assertEqual(len(design["dimension_designs"]), 1)
        self.assertEqual({str(item) for row in design["opportunities"] for item in row["source_item_ids"]}, {"1", "2"})

    def test_narrative_refinement_is_batched_and_deduplicated(self) -> None:
        index = nlp_fixture("abcdefghijklmnopqrst", plot_count=5)
        bundle = DesignerInputAdapter(max_plot_events=5).prepare(
            "abcdefghijklmnopqrst", index, QUESTIONNAIRE
        )
        calls = []

        class Gateway:
            def generate_json(self, _system, payload):
                calls.append(payload)
                target = payload["source_bundle"]["plot_evidence"][0]["plot_event_id"]
                shared = {"evidence_ids": [target], "source_spans": [], "rationale": "有原文证据", "boundary": "不改变事实"}
                return ModelResult({
                    "status": "reviewed",
                    "revision_log": [],
                    "adaptation_contract": {
                        "immutable": [shared, shared], "compressible": [],
                        "reorderable": [], "extensible": [],
                    },
                })

        agent = DesignerAgent(Gateway())
        result, errors = agent._generate_narrative_batches(
            "prompt", bundle, agent.refinement_contract(), index, batch_size=2
        )
        self.assertEqual(errors, [])
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(call["stage"] == "designer_narrative" for call in calls))
        self.assertEqual(len(result["adaptation_contract"]["immutable"]), 3)

    def test_narrative_batches_adapt_to_output_truncation(self) -> None:
        index = nlp_fixture("abcdefghijklmnopqrst", plot_count=4)
        bundle = DesignerInputAdapter(max_plot_events=4).prepare(
            "abcdefghijklmnopqrst", index, QUESTIONNAIRE
        )
        calls = []
        progress = []

        class Gateway:
            def generate_json(self, _system, payload):
                batch = payload["source_bundle"]["plot_evidence"]
                calls.append([row["plot_event_id"] for row in batch])
                if len(batch) > 1:
                    return ModelResult(None, error="model output truncated at token limit (8000 tokens)")
                target = batch[0]["plot_event_id"]
                row = {"evidence_ids": [target], "source_spans": [], "rationale": "source", "boundary": "facts"}
                return ModelResult({
                    "status": "reviewed", "revision_log": [],
                    "adaptation_contract": {
                        "immutable": [row, row], "compressible": [],
                        "reorderable": [], "extensible": [],
                    },
                })

        agent = DesignerAgent(Gateway(), lambda stage, done, total: progress.append((stage, done, total)))
        result, errors = agent._generate_narrative_batches(
            "prompt", bundle, agent.refinement_contract(), index, batch_size=4
        )

        self.assertEqual(errors, [])
        self.assertEqual(calls.count(["P00001", "P00002", "P00003", "P00004"]), 1)
        self.assertCountEqual(
            [batch[0] for batch in calls if len(batch) == 1],
            ["P00001", "P00002", "P00003", "P00004"],
        )
        self.assertEqual(len(result["adaptation_contract"]["immutable"]), 4)
        self.assertEqual(agent._narrative_unit_count, 4)
        self.assertEqual(progress[-1][1:], (4, 5))

    def test_schema_failure_followed_by_truncation_still_splits(self) -> None:
        index = nlp_fixture("abcdefgh", plot_count=2)
        bundle = DesignerInputAdapter(max_plot_events=2).prepare("abcdefgh", index, QUESTIONNAIRE)
        calls = []

        class Gateway:
            def generate_json(self, _system, payload):
                batch = payload["source_bundle"]["plot_evidence"]
                calls.append(len(batch))
                if len(batch) > 1 and len(calls) == 1:
                    return ModelResult({"status": "invalid", "revision_log": [], "adaptation_contract": {"immutable": []}})
                if len(batch) > 1:
                    return ModelResult(None, error="model output truncated at token limit (8000 tokens)")
                return ModelResult({
                    "status": "reviewed", "revision_log": [],
                    "adaptation_contract": {
                        "immutable": [], "compressible": [], "reorderable": [], "extensible": [],
                    },
                })

        result, errors = DesignerAgent(Gateway())._generate_narrative_batches(
            "prompt", bundle, DesignerAgent.refinement_contract(), index, batch_size=2
        )
        self.assertIsNotNone(result)
        self.assertEqual(errors, [])
        self.assertEqual(calls, [2, 2, 1, 1])

    def test_designer_prompt_is_readable_utf8(self) -> None:
        prompt = PromptRepository(config.PROMPT_DIR).load("designer")
        self.assertIn("双索引知识图谱", prompt)
        self.assertNotIn("銆", prompt)

    def test_prepare_preserves_source_hash_and_evidence(self) -> None:
        novel = "abcdef"
        bundle = DesignerInputAdapter().prepare(novel, nlp_fixture(novel), QUESTIONNAIRE)
        self.assertEqual(bundle["source_provenance"]["character_count"], len(novel))
        self.assertEqual(len(bundle["source_provenance"]["sha256"]), 64)
        self.assertEqual(bundle["plot_evidence"][0]["source_excerpts"][0]["text"], "a")

    def test_invalid_source_span_is_rejected(self) -> None:
        novel = "abcdef"
        index = nlp_fixture(novel)
        index["world_line"]["events"][0]["source_span"]["text"] = "wrong"
        with self.assertRaisesRegex(ValueError, "does not match"):
            DesignerInputAdapter().prepare(novel, index, QUESTIONNAIRE)

    def test_plot_selection_is_stratified_and_keeps_last_event(self) -> None:
        novel = "abcdefghij"
        bundle = DesignerInputAdapter(max_plot_events=4).prepare(
            novel, nlp_fixture(novel, plot_count=10), QUESTIONNAIRE
        )
        ids = [item["plot_event_id"] for item in bundle["plot_evidence"]]
        self.assertEqual(ids[0], "P00001")
        self.assertEqual(ids[-1], "P00010")
        self.assertEqual(len(ids), 4)

    def test_refinement_plan_is_namespaced_and_preserves_source_evidence(self) -> None:
        novel = "abcdef"
        index = nlp_fixture(novel)
        plan = {"status": "reviewed", "adaptation_contract": {"immutable": []}, "revision_log": [{
            "target_type": "event", "target_id": "E00001", "operation": "complete",
            "patch": {"narrative_function": "setup"}, "evidence_ids": ["E00001"],
            "source_spans": [{"start": 0, "end": 1, "text": "a"}],
            "fill_mode": "infer", "confidence": 0.7, "requires_review": True, "rationale": "context",
        }]}
        self.assertTrue(DesignerAgent.validate_refinement_plan(plan, index))
        optimized = DesignerAgent.apply_refinement_plan(index, plan)
        event = optimized["world_line"]["events"][0]
        self.assertEqual(event["source_span"]["text"], "a")
        self.assertEqual(event["designer_fields"]["narrative_function"], "setup")

    def test_measurement_model_is_materialized_and_traceable(self) -> None:
        index = nlp_fixture("abcdef")
        plan = {"status": "reviewed", "adaptation_contract": {"immutable": []}, "revision_log": [],
                "measurement_design": measurement_design()}
        self.assertTrue(DesignerAgent.validate_refinement_plan(plan, index, QUESTIONNAIRE))
        optimized = DesignerAgent.apply_refinement_plan(index, plan, QUESTIONNAIRE)
        model = optimized["measurement_model"]
        self.assertEqual(model["dimensions"][0]["source_item_ids"], ["1"])
        self.assertEqual(model["opportunities"][0]["linked_event_ids"], ["P00001"])
        self.assertTrue(model["coverage_plan"]["coverage_complete"])

    def test_measurement_item_cannot_cross_factor_boundary(self) -> None:
        index = nlp_fixture("abcdef")
        questionnaire = {"id": "x", "factors": [
            {"id": "a", "name": "A", "items": [{"id": 1, "text": "a"}]},
            {"id": "b", "name": "B", "items": [{"id": 2, "text": "b"}]},
        ]}
        design = measurement_design()
        design["dimension_designs"].append({**design["dimension_designs"][0], "factor_id": "b"})
        design["dimension_designs"][0]["factor_id"] = "a"
        design["opportunities"][0]["target_factor_ids"] = ["b"]
        plan = {"status": "reviewed", "adaptation_contract": {}, "revision_log": [], "measurement_design": design}
        self.assertFalse(DesignerAgent.validate_refinement_plan(plan, index, questionnaire))

    def test_designer_round_count_must_exceed_questionnaire_items(self) -> None:
        index = nlp_fixture("abcdef")
        design = measurement_design()
        design["runtime_plan"]["total_rounds"] = 1
        plan = {"status": "reviewed", "adaptation_contract": {}, "revision_log": [], "measurement_design": design}
        self.assertFalse(DesignerAgent.validate_refinement_plan(plan, index, QUESTIONNAIRE))


if __name__ == "__main__":
    unittest.main()

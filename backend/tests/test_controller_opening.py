from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.model_gateway import ModelResult
from controller import ControllerAgent, GameDatabase
from plot_tree import SearchConfig

VALID_OPENING = "你生活在一座临河的小城，家人和熟悉的邻居构成了你日常生活的边界。" * 12


class OpeningGateway:
    def __init__(self):
        self.opening_calls = 0

    def require_enabled(self):
        return None

    def generate_json(self, _prompt, payload):
        stage = payload["stage"]
        if stage == "propose":
            cursor = payload["state_node"]["state"]["plot_cursor"]
            return ModelResult({"candidates": [{
                "choice": {"label": "继续阅读", "intent": "推进情节"},
                "preconditions": [],
                "state_delta": {"plot_cursor": cursor + 1},
                "delayed_effects": [],
                "source_evidence_ids": [payload["evidence_window"][0]["plot_event_id"]],
                "source_spans": [],
                "adaptation_mode": "extract",
                "measurement_opportunity_ids": [],
            }]})
        if stage == "evaluate":
            scores = {key: .9 for key in (
                "source_fidelity", "causal_validity", "state_consistency", "player_agency",
                "narrative_continuity", "measurement_validity", "branch_diversity",
            )}
            return ModelResult({"evaluations": [{
                "node_id": row["child_node"]["node_id"],
                "scores": scores,
                "hard_constraints_passed": True,
                "rationale": "通过",
            } for row in payload["candidates"]]})
        if stage == "opening":
            self.opening_calls += 1
            return ModelResult({"opening": VALID_OPENING, "entity_mentions": [], "introduced_entities": []})
        raise AssertionError(stage)


def graph():
    return {
        "designer_refinement": {"prompt_version": 5},
        "experimental_condition": "nlp_agent",
        "pipeline_provenance": {"condition": "nlp_agent"},
        "world_profile": {"fixed_facts": []},
        "character_profiles": [{"character_id": "CHAR_001", "name": "主角"}],
        "character_lines": [{"character_id": "CHAR_001", "items": [{"world_event_id": "EV1"}]}],
        "measurement_model": {"opportunities": []},
        "world_line": {
            "designer_semantic_summary": {"adaptation_contract": {}},
            "events": [{"event_id": "EV1"}],
            "plot_events": [{"plot_event_id": "P1", "member_world_event_ids": ["EV1"], "raw_text": "开篇证据"}],
        },
    }


class ControllerOpeningTests(unittest.TestCase):
    def test_opening_repair_errors_are_structured_and_candidate_must_change(self):
        class RepairGateway:
            def __init__(self):
                self.payloads = []

            def generate_json(self, _prompt, payload):
                self.payloads.append(payload)
                if len(self.payloads) == 1:
                    return ModelResult({
                        "opening": "你来到门前，乔布正在屋里等你。",
                        "entity_mentions": [{
                            "name": "乔布", "entity_type": "person", "status": "introduced",
                            "introduction_span": "乔布正在屋里等你", "identity_claim": "主人",
                            "source_quote": "the Browns and their farmhouse",
                        }],
                        "introduced_entities": ["乔布"],
                    })
                return ModelResult({
                    "opening": "你来到农舍门前，屋里没有人回应。",
                    "entity_mentions": [], "introduced_entities": [],
                })

        with tempfile.TemporaryDirectory() as temp_dir:
            database = GameDatabase(Path(temp_dir) / "game.sqlite3")
            gateway = RepairGateway()
            agent = ControllerAgent(database, gateway)
            try:
                result = agent._generate_player_copy("opening", {})
                self.assertEqual(result["introduced_entities"], [])
                repair = gateway.payloads[1]["player_copy_repair"]
                self.assertIsInstance(repair["previous_errors"], list)
                self.assertTrue(all(isinstance(error, str) for error in repair["previous_errors"]))
                self.assertIn("returning previous_candidate unchanged is forbidden", repair["targeted_repair_contract"])
            finally:
                database.close()

    def test_opening_length_is_a_budget_not_a_hard_minimum(self):
        opening = "你来到熟悉的门前，屋里的谈话声刚刚停下，庭院里只剩风吹树叶的轻响。" * 4
        self.assertLess(len(opening), 280)
        self.assertEqual(ControllerAgent._player_copy_errors("opening", {
            "opening": opening, "entity_mentions": [], "introduced_entities": [],
        }), [])

    def test_opening_rejects_person_not_supported_by_source_quote(self):
        result = {
            "opening": "你来到布朗家的农舍，主人乔布却不在屋里。",
            "entity_mentions": [{
                "name": "乔布", "entity_type": "person", "status": "introduced",
                "introduction_span": "主人乔布却不在屋里", "identity_claim": "主人",
                "source_quote": "the Browns and their farmhouse",
            }],
            "introduced_entities": ["乔布"],
        }
        errors = ControllerAgent._player_copy_errors("opening", result)
        self.assertTrue(any("does not support" in error for error in errors))

    def test_opening_normalizes_interrupted_entity_span_to_visible_sentence(self):
        result = {
            "opening": "你——汤姆——正随母亲走向农舍。屋里十分安静。",
            "entity_mentions": [{
                "name": "母亲", "entity_type": "person", "status": "introduced",
                "introduction_span": "你正随母亲走向农舍", "identity_claim": "母亲",
                "source_quote": "Tom went with his mother",
            }],
            "introduced_entities": ["母亲"],
        }
        normalized = ControllerAgent._normalize_player_copy("opening", result)
        self.assertEqual(normalized["entity_mentions"][0]["introduction_span"], "你——汤姆——正随母亲走向农舍。")
        self.assertEqual(ControllerAgent._player_copy_errors("opening", normalized), [])

    def test_opening_rejects_visible_person_missing_from_entity_ledger(self):
        result = {
            "opening": "你走到农舍门前，父亲交给你的硬币仍在口袋里。",
            "entity_mentions": [], "introduced_entities": [],
        }
        errors = ControllerAgent._player_copy_errors("opening", result)
        self.assertTrue(any("missing from entity_mentions" in error for error in errors))

    def test_opening_role_substring_is_covered_by_declared_person(self):
        result = {
            "opening": "你来到农舍，农舍女主人正在院子里忙碌。",
            "entity_mentions": [{
                "name": "农舍女主人", "entity_type": "person", "status": "introduced",
                "introduction_span": "农舍女主人正在院子里忙碌",
                "identity_claim": "农舍女主人", "source_quote": "the farmer's wife",
            }],
            "introduced_entities": ["农舍女主人"],
        }
        self.assertEqual(ControllerAgent._player_copy_errors("opening", result), [])

    def test_opening_ledger_completes_only_directly_grounded_relationship(self):
        result = {
            "opening": "母亲希望你去农舍。父亲交给你的硬币仍在口袋里。",
            "entity_mentions": [], "introduced_entities": [],
        }
        completed = ControllerAgent._complete_grounded_opening_people(result, [{
            "raw_text": "by his mother's wish, Tom went to drink whey",
        }])
        self.assertEqual([row["name"] for row in completed["entity_mentions"]], ["母亲"])
        errors = ControllerAgent._player_copy_errors("opening", completed)
        self.assertTrue(any("父亲" in error and "missing" in error for error in errors))

    def test_opening_ledger_restores_grounded_role_with_registry_id(self):
        result = {
            "opening": "查丽蒂是农舍女主人的侄女，你跟着她走进院子。",
            "entity_mentions": [], "introduced_entities": [],
        }
        registry = {
            "entities": [{
                "entity_id": "ROLE_WIFE", "canonical_name": "农舍女主人",
                "allowed_surface_forms": ["农舍女主人"], "ambiguous_forms": [],
                "forbidden_forms": [],
            }],
            "surface_index": {"农舍女主人": ["ROLE_WIFE"]},
        }
        completed = ControllerAgent._complete_grounded_opening_people(result, [{
            "source_context": "Charity was the niece of the farmer's wife.",
        }], registry)
        self.assertEqual(completed["entity_mentions"][0]["entity_id"], "ROLE_WIFE")
        self.assertEqual(completed["introduced_entities"], ["农舍女主人"])

    def test_opening_role_evidence_may_come_from_decision_context(self):
        result = {
            "opening": "农舍的女主人正在奶房里忙碌。",
            "entity_mentions": [], "introduced_entities": [],
        }
        completed = ControllerAgent._complete_grounded_opening_people(result, [{
            "decision_context": "Charity was the niece of the farmer's wife.",
        }], {"entities": [], "surface_index": {}})
        self.assertEqual(completed["entity_mentions"][0]["name"], "农舍的女主人")
        self.assertTrue(completed["entity_mentions"][0]["entity_id"].startswith("SOURCE_ROLE_"))

    def test_opening_role_resolves_existing_english_registry_role(self):
        result = {
            "opening": "母亲嘱咐你每天去喝乳清。",
            "entity_mentions": [{
                "name": "母亲", "entity_type": "person", "status": "introduced",
                "identity_claim": "母亲", "introduction_span": "母亲嘱咐你每天去喝乳清。",
                "source_quote": "by his mother's wish",
            }],
            "introduced_entities": ["母亲"],
        }
        registry = {
            "entities": [{
                "entity_id": "ROLE_006", "canonical_name": "mother",
                "allowed_surface_forms": [], "ambiguous_forms": ["mother"],
            }],
            "surface_index": {"mother": ["ROLE_006"]},
        }
        completed = ControllerAgent._complete_grounded_opening_people(result, [], registry)
        self.assertEqual(completed["entity_mentions"][0]["entity_id"], "ROLE_006")

    def test_opening_role_gets_stable_source_id_when_nlp_registry_omits_it(self):
        context = [{"source_context": "Charity was the niece of the farmer's wife."}]
        first = ControllerAgent._complete_grounded_opening_people({
            "opening": "农舍女主人是查丽蒂的姑母。", "entity_mentions": [], "introduced_entities": [],
        }, context, {"entities": [], "surface_index": {}})
        second = ControllerAgent._complete_grounded_opening_people({
            "opening": "农舍女主人站在院门前。", "entity_mentions": [], "introduced_entities": [],
        }, context, {"entities": [], "surface_index": {}})
        self.assertTrue(first["entity_mentions"][0]["entity_id"].startswith("SOURCE_ROLE_"))
        self.assertEqual(first["entity_mentions"][0]["entity_id"], second["entity_mentions"][0]["entity_id"])

    def test_option_must_be_grounded_in_current_stem(self):
        result = {
            "stem": "父亲站在门边，说有件事要和你谈谈。",
            "mode": "plot",
            "options": [{
                "edge_id": "E1",
                "label": "向父亲询问学校情况",
                "intent": "提前询问学校",
                "grounding_span": "学校",
                "grounding_spans": ["学校"],
            }],
        }
        errors = ControllerAgent._player_copy_errors("realize_round", result)
        self.assertTrue(any("grounding_span" in error for error in errors))

    def test_every_option_concept_requires_current_stem_evidence(self):
        result = {
            "stem": "母亲说明了今天出门的缘由，随后等你作出决定。",
            "mode": "plot",
            "options": [{
                "edge_id": "E1",
                "label": "仔细查看那件衣服",
                "intent": "检查突然出现的物件",
                "grounding_span": "母亲",
                "grounding_spans": ["母亲", "衣服"],
            }],
        }
        errors = ControllerAgent._player_copy_errors("realize_round", result)
        self.assertTrue(any("逐项依据" in error for error in errors))

    def test_opening_is_persisted_on_root_and_reused(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database = GameDatabase(Path(temp_dir) / "game.sqlite3")
            gateway = OpeningGateway()
            agent = ControllerAgent(
                database,
                gateway,
                SearchConfig(max_depth=2, initial_depth=1, branch_factor=1, beam_width=1),
            )
            try:
                tree = agent.plan_tree(graph(), "CHAR_001")
                self.assertEqual(tree["nodes"][0]["opening"], VALID_OPENING)
                self.assertEqual(tree["nodes"][0]["source_plot_event_ids"], ["P1"])
                started = agent.start_session(graph(), tree, "CHAR_001")
                self.assertEqual(started["opening"], tree["nodes"][0]["opening"])
                self.assertEqual(gateway.opening_calls, 1)
            finally:
                database.close()

    def test_opening_evidence_stops_before_distant_protagonist_event(self):
        value = graph()
        value["character_lines"][0]["items"] = [
            {"world_event_id": "EV1"}, {"world_event_id": "EV2"}, {"world_event_id": "EV3"},
        ]
        value["world_line"]["plot_events"] = [
            {"plot_event_id": "PLOT_0046", "member_world_event_ids": ["EV1"], "raw_text": "开场"},
            {"plot_event_id": "PLOT_0048", "member_world_event_ids": ["EV2"], "raw_text": "同一场景"},
            {"plot_event_id": "PLOT_0110", "member_world_event_ids": ["EV3"], "raw_text": "远处的后续情节"},
        ]
        rows = ControllerAgent._opening_evidence(value, "CHAR_001")
        self.assertEqual([row["plot_event_id"] for row in rows], ["PLOT_0046", "PLOT_0048"])


if __name__ == "__main__":
    unittest.main()

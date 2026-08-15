from __future__ import annotations
import unittest
from agent_only.designer import AgentOnlyDesigner

QUESTIONNAIRE = {"id": "Q", "factors": [{"id": "f", "name": "维度", "items": [{"id": 1, "text": "题目"}]}]}

def design():
    return {"dimension_designs": [{"factor_id": "f", "construct_definition": "构念", "behavioral_indicators": ["行为"], "eligible_contexts": ["情境"], "exclusion_conditions": [], "contamination_risks": []}],
        "opportunities": [{"opportunity_id": "MO_1", "target_factor_ids": ["f"], "source_item_ids": [1], "linked_event_ids": ["P1"], "linked_character_ids": ["C1"], "observable_behavior": ["行为"], "elicitation_conditions": {}, "exclusion_conditions": [], "contamination_risks": [], "evidence_ids": ["P1"], "source_spans": [{"start": 0, "end": 2, "text": "你好"}], "confidence": .8, "requires_review": True}],
        "validity_constraints": {"social_desirability": [], "reading_load": [], "game_skill": [], "narrative_familiarity": [], "consequence_transparency": [], "repeat_exposure": []}}

class AgentOnlyDesignerTests(unittest.TestCase):
    def test_normalizes_to_shared_contract_without_nlp(self):
        output = {"schema_version": "dual-index-designer-1.0", "world_profile": {}, "world_line": {"events": [{"event_id": "E1", "source_span": {"start": 0, "end": 2, "text": "你好"}}], "plot_events": [{"plot_event_id": "P1", "member_world_event_ids": ["E1"]}], "semantic_summary": {}, "affective_summary": {}}, "character_profiles": [{"character_id": "C1"}], "character_lines": [], "knowledge_graph": {}, "measurement_design": design()}
        result = AgentOnlyDesigner.validate_and_normalize(output, "你好", QUESTIONNAIRE)
        self.assertEqual(result["experimental_condition"], "agent_only")
        self.assertFalse(result["designer_refinement"]["uses_nlp_index"])
        self.assertEqual(result["measurement_model"]["opportunities"][0]["opportunity_id"], "MO_1")

    def test_rejects_bad_source_span(self):
        output = {"schema_version": "x", "world_profile": {}, "world_line": {"events": [{"event_id": "E1", "source_span": {"start": 0, "end": 2, "text": "错误"}}], "plot_events": [{"plot_event_id": "P1", "member_world_event_ids": ["E1"]}]}, "character_profiles": [], "character_lines": [], "knowledge_graph": {}, "measurement_design": design()}
        with self.assertRaises(ValueError): AgentOnlyDesigner.validate_and_normalize(output, "你好", QUESTIONNAIRE)

if __name__ == "__main__": unittest.main()

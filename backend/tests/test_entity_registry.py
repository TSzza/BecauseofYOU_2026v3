from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.designer import DesignerAgent
from controller.agent import ControllerAgent
from controller.database import GameDatabase
from narrative_nlp.entity_registry import build_entity_registry, resolve_source_quote, resolve_surface


class EntityRegistryTests(unittest.TestCase):
    def fixture(self):
        return {
            "character_profiles": [
                {"character_id": "CHAR_001", "name": "农舍女主人", "surface_forms": ["农舍女主人"], "source_spans": []},
                {"character_id": "CHAR_002", "name": "学校主人", "surface_forms": ["学校主人"], "source_spans": []},
            ],
            "character_resolution": {
                "canonical_alias_groups": [],
                "alias_candidates": [],
                "title_alias_candidates": [
                    {"character_ids": ["CHAR_001", "CHAR_002"], "title": "主人"},
                    {"character_id": "CHAR_001", "title": "农妇"},
                ],
                "unnamed_role_chains": [],
            },
        }

    def test_ambiguous_title_does_not_resolve(self):
        registry = build_entity_registry(self.fixture())
        self.assertIsNone(resolve_surface(registry, "主人"))
        self.assertIsNone(resolve_surface(registry, "农妇"))
        self.assertEqual(resolve_surface(registry, "农舍女主人"), "CHAR_001")

    def test_source_quote_resolution_requires_one_exact_entity(self):
        registry = build_entity_registry(self.fixture())
        registry["entities"].append({
            "entity_id": "SRC_1", "canonical_name": "Charity",
            "allowed_surface_forms": ["Charity"], "ambiguous_forms": [], "forbidden_forms": [],
        })
        self.assertEqual(resolve_source_quote(registry, "Charity escorted her charge"), "SRC_1")
        self.assertIsNone(resolve_source_quote(registry, "the woman escorted her charge"))

    def test_designer_confirmation_materializes_alias(self):
        index = self.fixture()
        index["entity_registry"] = build_entity_registry(index)
        index["world_line"] = {"events": [], "plot_events": [], "semantic_summary": {"worldview_assertions": []}}
        plan = {
            "status": "reviewed", "adaptation_contract": {},
            "revision_log": [{
                "target_type": "alias_relation", "target_id": "CHAR_001", "operation": "correct",
                "patch": {
                    "entity_id": "CHAR_001", "canonical_name": "农舍女主人",
                    "allowed_surface_forms": ["农舍女主人", "农妇"], "ambiguous_forms": ["主人"],
                    "forbidden_forms": ["奶奶", "布朗太太"],
                    "contextual_forms": {"first_introduction": "农舍的女主人", "subsequent_reference": "农妇"},
                    "resolution_status": "confirmed",
                },
                "evidence_ids": [], "source_spans": [{"text": "the farmer's wife"}],
                "fill_mode": "extract", "confidence": 0.95, "requires_review": False, "rationale": "explicit",
            }],
        }
        self.assertTrue(DesignerAgent.validate_refinement_plan(plan, index))
        optimized = DesignerAgent.apply_refinement_plan(index, plan)
        self.assertEqual(resolve_surface(optimized["entity_registry"], "农妇"), "CHAR_001")
        self.assertIsNone(resolve_surface(optimized["entity_registry"], "主人"))

    def test_runtime_entity_state_is_id_first_and_rewinds(self):
        registry = build_entity_registry(self.fixture())
        state = ControllerAgent._register_entity_mentions({}, [{
            "entity_id": "CHAR_001", "surface_form": "农舍女主人", "entity_type": "person",
            "status": "introduced",
        }], registry)
        state = ControllerAgent._register_entity_mentions(state, [{
            "entity_id": "CHAR_001", "surface_form": "农妇", "entity_type": "person", "status": "known",
        }], registry)
        self.assertEqual(state["known_entity_ids"], ["CHAR_001"])
        self.assertEqual(state["entity_display_history"]["CHAR_001"], ["农舍女主人", "农妇"])

        with tempfile.TemporaryDirectory() as directory:
            db = GameDatabase(Path(directory) / "game.sqlite3")
            try:
                tree = {"root_node_id": "N0", "nodes": [], "edges": []}
                sid = db.create_session("nlp_agent", "hash", tree, {})
                rid = db.record_round(sid, 1, "N0", "题干", "plot", [], {}, [])
                db.record_response(sid, rid, "E1", None, None, None, state, state, "N1", {}, [])
                db.rewind_to_round(sid, rid)
                self.assertNotIn("known_entity_ids", db.session_state(sid))
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()

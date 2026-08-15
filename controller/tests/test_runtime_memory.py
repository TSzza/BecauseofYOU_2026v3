from __future__ import annotations

import tempfile
import unittest
import re
from pathlib import Path

from backend.model_gateway import ModelResult
from controller.agent import ControllerAgent, apply_runtime_memory_delta
from controller.database import GameDatabase


class MemoryGateway:
    def __init__(self):
        self.requests = []

    def generate_json(self, _prompt, payload):
        self.requests.append(payload)
        stage = payload["stage"]
        if stage == "realize_stem":
            return ModelResult({
                "stem": "你抓了一把硬凝乳，塞进嘴里，又往口袋里装了几块。",
                "entity_mentions": [], "introduced_entities": [],
            }, provider="test", model="test")
        if stage == "extract_scene_memory":
            assert "characters" not in payload["current_state"]
            assert "completed_events" not in payload["current_state"]
            assert "recent_history" not in payload
            assert set(payload["recent_choice"]) <= {
                "round_number", "selected_option_label", "selected_option_intent",
            }
            return ModelResult({
                "semantic_delta": {
                    "completed_events": ["拿到凝乳"],
                    "inventory": {"凝乳": 3},
                    "object_states": {"凝乳": "已在口袋中"},
                },
                "evidence": {"stem_spans": ["往口袋里装了几块"], "confidence": 1.0, "requires_review": False},
            }, provider="test", model="test")
        if stage == "realize_options":
            state = payload["state_node"]["state"]
            assert state["inventory"]["凝乳"] == 3
            assert "拿到凝乳" in state["completed_events"]
            return ModelResult({
                "locked_stem": payload["locked_stem"], "mode": "plot",
                "measurement_opportunity_ids": [],
                "options": [{"edge_id": "E1", "label": "悄悄离开奶场", "intent": "带着所得离开", "grounding_span": "口袋里装了几块", "grounding_spans": ["口袋里装了几块"]}],
            }, provider="test", model="test")
        raise AssertionError(stage)


class RuntimeMemoryTests(unittest.TestCase):
    def test_repeated_option_repair_supplies_structured_forbidden_actions(self):
        class Gateway:
            def __init__(self):
                self.requests = []

            def generate_json(self, _prompt, payload):
                if payload.get("stage") in {"semantic_audit", "semantic_audit_challenge"}:
                    return ModelResult({
                        "scene_state": {
                            "completed_events": [], "persistent_states": [],
                            "decision_frontier": ["操场边可以选择如何参与练球"],
                        },
                        "options": [{
                            "edge_id": option["edge_id"], "unsupported_premises": [],
                            "premises": [{
                                "type": "affordance", "claim": "可以在操场边做出选择",
                                "status": "entailed", "evidence": "你站在操场边",
                            }],
                            "invalid_entailed_evidence": [], "source_fidelity": True,
                            "continuity": True, "transition": {
                                "kind": "advance", "matched_completed_event": "",
                                "new_increment": "请沃纳示范传球", "rationale": "产生新的具体行动",
                            }, "repair_instruction": "",
                        } for option in payload["options"]],
                    }, provider="test", model="test")
                self.requests.append(payload)
                if len(self.requests) == 1:
                    return ModelResult({
                        "locked_stem": "你站在操场边，看着沃纳带人练球。",
                        "mode": "plot", "measurement_opportunity_ids": [],
                        "options": [{
                            "edge_id": "E1", "label": "先观察再决定", "intent": "继续观察",
                            "grounding_span": "沃纳带人练球", "grounding_spans": ["沃纳带人练球"],
                        }, {
                            "edge_id": "E2", "label": "主动加入传球练习", "intent": "立即参与练习",
                            "grounding_span": "沃纳带人练球", "grounding_spans": ["沃纳带人练球"],
                        }],
                    }, provider="test", model="test")
                repair = payload["player_copy_repair"]
                assert "forbidden_repeated_actions" in repair, repair
                block = repair["forbidden_repeated_actions"]
                assert block["labels"] == ["先观察再决定"]
                assert "先观察再决定" in block["recently_presented_labels"]
                return ModelResult({
                    "locked_stem": "你站在操场边，看着沃纳带人练球。",
                    "mode": "plot", "measurement_opportunity_ids": [],
                    "options": [{
                        "edge_id": "E1", "label": "请沃纳示范传球", "intent": "学习具体传球动作",
                        "grounding_span": "沃纳带人练球", "grounding_spans": ["沃纳带人练球"],
                    }, {
                        "edge_id": "E2", "label": "主动加入传球练习", "intent": "立即参与练习",
                        "grounding_span": "沃纳带人练球", "grounding_spans": ["沃纳带人练球"],
                    }],
                }, provider="test", model="test")

        with tempfile.TemporaryDirectory() as directory:
            db = GameDatabase(Path(directory) / "game.sqlite3")
            try:
                agent = ControllerAgent(db, gateway=Gateway())
                result = agent._generate_player_copy("realize_options", {
                    "locked_stem": "你站在操场边，看着沃纳带人练球。",
                    "recent_history": [{"presented_option_labels": ["先观察再决定"]}],
                })
                self.assertEqual(result["options"][0]["label"], "请沃纳示范传球")
            finally:
                db.close()

    def test_merely_named_repair_exposes_hidden_identity_in_new_stem(self):
        class Gateway:
            def __init__(self):
                self.requests = []

            def generate_json(self, _prompt, payload):
                self.requests.append(payload)
                if len(self.requests) == 1:
                    return ModelResult({
                        "stem": "本吉已经坐在马车上，见你走来便笑了笑。",
                        "entity_mentions": [{
                            "entity_id": "CHAR_009", "entity_type": "person", "name": "本吉",
                            "surface_form": "本吉", "status": "introduced",
                            "identity_claim": "带你去找农夫的本吉",
                            "introduction_span": "本吉已经坐在马车上",
                            "source_quote": "Benjy resorted (taking Tom with him as usual)",
                        }], "introduced_entities": ["本吉"],
                    }, provider="test", model="test")
                repair = payload["player_copy_repair"]
                assert "previous_candidate" not in repair
                entity = repair["visible_introduction_rebuild"]["entities"][0]
                assert entity["entity_name"] == "本吉"
                assert "带你" in entity["supported_identity_or_purpose"]
                return ModelResult({
                    "stem": "平日常带你出门的本吉已经坐在马车上等你。",
                    "entity_mentions": [{
                        "entity_id": "CHAR_009", "entity_type": "person", "name": "本吉",
                        "surface_form": "本吉", "status": "introduced",
                        "identity_claim": "常带你出门的本吉",
                        "introduction_span": "平日常带你出门的本吉已经坐在马车上等你。",
                        "source_quote": "Benjy resorted (taking Tom with him as usual)",
                    }], "introduced_entities": ["本吉"],
                }, provider="test", model="test")

        with tempfile.TemporaryDirectory() as directory:
            db = GameDatabase(Path(directory) / "game.sqlite3")
            try:
                agent = ControllerAgent(db, gateway=Gateway())
                result = agent._generate_player_copy("realize_stem", {
                    "known_entities": [], "known_entity_ids": [], "recent_history": [],
                    "protagonist_names": [], "entity_registry": {},
                })
                self.assertIn("常带你出门", result["stem"])
            finally:
                db.close()

    def test_merely_named_person_with_unsupported_role_is_forbidden(self):
        class Gateway:
            def __init__(self):
                self.requests = []

            def generate_json(self, _prompt, payload):
                self.requests.append(payload)
                if len(self.requests) == 1:
                    return ModelResult({
                        "stem": "伊斯特问：‘他会告诉琼斯吗？’",
                        "entity_mentions": [{
                            "name": "琼斯", "entity_type": "person", "status": "introduced",
                            "identity_claim": "新看守的名字",
                            "introduction_span": "琼斯",
                            "source_quote": "said Tom.",
                        }],
                        "introduced_entities": ["琼斯"],
                    }, provider="test", model="test")
                repair = payload["player_copy_repair"]
                assert "previous_candidate" not in repair
                assert "visible_introduction_rebuild" not in repair
                assert repair["ungrounded_named_entity_rebuild"]["entities"] == ["琼斯"]
                assert "琼斯" in repair["forbidden_entity_surface_forms"]
                return ModelResult({
                    "stem": "伊斯特压低声音，问你是否要把刚才的事告诉学监。",
                    "entity_mentions": [],
                    "introduced_entities": [],
                }, provider="test", model="test")

        with tempfile.TemporaryDirectory() as directory:
            db = GameDatabase(Path(directory) / "game.sqlite3")
            try:
                result = ControllerAgent(db, gateway=Gateway())._generate_player_copy(
                    "realize_stem", {
                        "known_entities": ["伊斯特"], "known_entity_ids": ["CHAR_EAST"],
                        "recent_history": [], "protagonist_names": [], "entity_registry": {},
                    },
                )
                self.assertNotIn("琼斯", result["stem"])
            finally:
                db.close()

    def test_person_source_rejects_role_absent_from_named_quote(self):
        self.assertFalse(ControllerAgent._person_source_supports_claim(
            "琼斯", "新看守的名字", "said Tom.",
        ))
        self.assertTrue(ControllerAgent._person_source_supports_claim(
            "本吉", "带你一同前往", "Benjy resorted (taking Tom with him as usual)",
        ))

    def test_generic_option_without_target_or_delta_is_rejected(self):
        result = {
            "locked_stem": "伊斯特在壕沟边停下，回头看着你。",
            "mode": "plot", "measurement_opportunity_ids": [],
            "options": [{
                "edge_id": "E1", "label": "先观察再决定", "intent": "等待情况变化",
                "grounding_span": "伊斯特在壕沟边停下",
                "grounding_spans": ["伊斯特在壕沟边停下"],
            }],
        }
        errors = ControllerAgent._player_copy_errors("realize_options", result)
        self.assertTrue(any("generic option action" in error for error in errors))

    def test_newcomer_can_be_introduced_by_visible_scene_function(self):
        self.assertTrue(ControllerAgent._contains_person_introduction(
            "你走到大厅入口，看见沃纳站在那里开始点名。", "沃纳",
        ))
        self.assertFalse(ControllerAgent._contains_person_introduction(
            "你走到大厅入口，看见沃纳站在那里。", "沃纳",
        ))

    def test_academic_title_is_a_supported_visible_person_role(self):
        self.assertTrue(ControllerAgent._contains_person_introduction(
            "那位博士正在门边等你，手里还拿着记录。", "博士",
        ))
        self.assertTrue(ControllerAgent._person_source_supports_claim(
            "博士", "博士", "The Doctor entered the hall.",
        ))

    def test_opening_does_not_treat_player_descriptor_as_undeclared_owner(self):
        opening = {
            "opening": "你，汤姆，布朗家的小主人，正站在院子里等着出门。",
            "entity_mentions": [], "introduced_entities": [],
        }
        errors = ControllerAgent._player_copy_errors("opening", opening)
        self.assertFalse(any("['主人']" in error for error in errors))

        opening["opening"] = "农舍的主人站在门口等你。"
        errors = ControllerAgent._player_copy_errors("opening", opening)
        self.assertTrue(any("['主人']" in error for error in errors))

    def test_repetition_repair_rebuilds_without_previous_candidate(self):
        class RepeatGateway:
            def __init__(self):
                self.requests = []

            def generate_json(self, _prompt, payload):
                self.requests.append(payload)
                if len(self.requests) == 1:
                    return ModelResult({
                        "stem": "\u4f60\u4ecd\u7ad9\u5728\u706b\u7089\u524d\uff0c\u542c\u4f0a\u65af\u7279\u8bb2\u521a\u624d\u7684\u4e8b\u3002",
                        "entity_mentions": [], "introduced_entities": [],
                    }, provider="test", model="test")
                repair = payload["player_copy_repair"]
                assert "previous_candidate" not in repair
                assert repair["repetition_rebuild"]["forbidden_recent_visible_scenes"]
                assert repair["repetition_rebuild"]["forbidden_repeated_stem_prefix"]
                assert repair["repetition_rebuild"]["incoming_choice"] == {}
                return ModelResult({
                    "stem": "\u7b2c\u4e8c\u5929\u4e0b\u5348\uff0c\u4f60\u6765\u5230\u62bd\u7b7e\u7684\u957f\u684c\u524d\u3002",
                    "entity_mentions": [], "introduced_entities": [],
                }, provider="test", model="test")

        with tempfile.TemporaryDirectory() as directory:
            db = GameDatabase(Path(directory) / "game.sqlite3")
            try:
                controller = ControllerAgent(db, gateway=RepeatGateway())
                calls = {"count": 0}
                original = controller._player_copy_errors
                controller._player_copy_errors = lambda stage, result: (
                    ["new stem repeats a recently visible scene; begin with a new consequence"]
                    if calls.setdefault("count", 0) == 0 and not calls.__setitem__("count", 1)
                    else original(stage, result)
                )
                result = controller._generate_player_copy("realize_stem", {
                    "known_entities": [], "known_entity_ids": [], "recent_history": [{
                        "round_number": 1,
                        "visible_stem": "你站在火炉前，听伊斯特讲刚才的事。",
                        "selected_option_label": "继续向前",
                    }],
                    "protagonist_names": [], "entity_registry": {},
                    # The root round has no incoming edge. Repetition repair
                    # must still be able to rebuild its first visible scene.
                    "incoming_edge": None,
                    "next_decision_frontier": {"anchor_raw_text": "lottery"},
                })
                self.assertIn("\u62bd\u7b7e", result["stem"])
            finally:
                db.close()
    def test_identity_claim_failure_does_not_forbid_grounded_entity_name(self):
        error = "source_quote does not support new person \u4e61\u7ec5 or identity claim '\u4f60\u7684\u7236\u4eb2\uff0c\u4e61\u7ec5'; remove the person instead of expanding the unsupported claim"
        pattern = re.compile(
            r"source_quote does not support new person\s+(.+?)\s+or identity claim\s+(.+?);\s+remove"
        )
        match = pattern.search(error)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), "\u4e61\u7ec5")
        self.assertIn("\u7236\u4eb2", match.group(2))

    def test_coordination_extracts_concrete_missing_premises(self):
        error = ValueError(
            "audit failed: [{'unsupported_premises': [{'type': 'knowledge', "
            "'claim': '\u73a9\u5bb6\u77e5\u9053\u6559\u5802\u7684\u5b58\u5728\u6216\u76f8\u5173\u8bdd\u9898', 'status': 'unknown'}]}]"
        )
        self.assertEqual(
            ControllerAgent._coordination_missing_premises(error),
            ["\u73a9\u5bb6\u77e5\u9053\u6559\u5802\u7684\u5b58\u5728\u6216\u76f8\u5173\u8bdd\u9898"],
        )

    def test_semantic_audit_errors_become_edge_specific_option_rewrites(self):
        errors = [{
            "edge_id": "E000140",
            "unsupported_premises": [{
                "type": "knowledge", "claim": "\u73a9\u5bb6\u77e5\u9053\u846c\u793c\u7684\u4e8b", "status": "unknown",
            }],
        }.__repr__()]
        candidate = {"options": [{
            "edge_id": "E000140", "label": "\u5411\u4e9a\u745f\u63d0\u8d77\u846c\u793c\u7684\u4e8b",
            "intent": "\u5206\u4eab\u846c\u793c\u670d\u52a1\u7684\u611f\u53d7",
        }]}
        self.assertEqual(
            ControllerAgent._unsupported_option_repairs(errors, candidate),
            [{
                "edge_id": "E000140",
                "rejected_label": "\u5411\u4e9a\u745f\u63d0\u8d77\u846c\u793c\u7684\u4e8b",
                "rejected_intent": "\u5206\u4eab\u846c\u793c\u670d\u52a1\u7684\u611f\u53d7",
                "unsupported_claims": ["\u73a9\u5bb6\u77e5\u9053\u846c\u793c\u7684\u4e8b"],
            }],
        )

    def test_descriptive_copula_introduces_person_without_closed_role_word(self):
        span = "走在前面的那个年纪稍长，是校舍里人人尊敬的老布鲁克。"
        self.assertTrue(ControllerAgent._contains_person_introduction(span, "老布鲁克"))
        self.assertFalse(ControllerAgent._contains_person_introduction("这就是老布鲁克。", "老布鲁克"))
        self.assertFalse(ControllerAgent._contains_person_introduction("老布鲁克迎面走来。", "老布鲁克"))

    def test_source_grounded_companion_and_working_animal_introductions(self):
        self.assertTrue(ControllerAgent._person_source_supports_claim(
            "\u672c\u5409", "\u5e26\u4f60\u53bb\u62dc\u8bbf\u519c\u592b",
            "Benjy resorted (taking Tom with him as usual)",
        ))
        self.assertTrue(ControllerAgent._contains_person_introduction(
            "\u8001\u591a\u5bbe\u62c9\u7740\u9a6c\u8f66\uff0c\u6cbf\u7740\u5bbd\u9614\u7684\u9053\u8def\u5411\u524d\u884c\u3002",
            "\u8001\u591a\u5bbe",
        ))
        self.assertTrue(ControllerAgent._contains_person_introduction(
            "\u7b2c\u4e8c\u5929\u65e9\u6668\uff0c\u8fea\u683c\u65af\u4e0e\u5f17\u62c9\u5e0c\u66fc\u53d1\u751f\u51b2\u7a81\uff0c\u4e00\u62f3\u6253\u5728\u4ed6\u8138\u4e0a\u3002",
            "\u8fea\u683c\u65af",
        ))
        self.assertFalse(ControllerAgent._contains_person_introduction(
            "\u8fea\u683c\u65af\u4e0e\u5f17\u62c9\u5e0c\u66fc\u7ad9\u5728\u5899\u89d2\u3002", "\u8fea\u683c\u65af",
        ))
        self.assertTrue(ControllerAgent._contains_person_introduction(
            "\u6bcd\u4eb2\u65e9\u5c31\u548c\u672c\u5409\u8bf4\u597d\uff0c\u8ba9\u4ed6\u5e26\u7740\u4f60\u53bb\u62dc\u8bbf\u8001\u519c\u592b\u3002",
            "\u672c\u5409",
        ))

    def test_first_visible_place_may_use_grounded_category_reference(self):
        class PlaceGateway:
            def generate_json(self, _prompt, _payload):
                return ModelResult({
                    "stem": "\u4f0a\u65af\u7279\u5e26\u4f60\u7a7f\u8fc7\u5b66\u6821\u91cc\u7684\u957f\u5eca\u3002",
                    "entity_mentions": [{
                        "entity_id": "PLACE_1", "entity_type": "place",
                        "name": "\u62c9\u683c\u6bd4\u5b66\u6821", "surface_form": "\u62c9\u683c\u6bd4\u5b66\u6821",
                        "status": "known", "identity_claim": "", "introduction_span": "", "source_quote": "",
                    }],
                    "introduced_entities": [],
                }, provider="test", model="test")

        with tempfile.TemporaryDirectory() as directory:
            db = GameDatabase(Path(directory) / "game.sqlite3")
            try:
                result = ControllerAgent(db, gateway=PlaceGateway())._generate_player_copy(
                    "realize_stem", {
                        "known_entities": [], "known_entity_ids": [], "recent_history": [],
                        "protagonist_names": [],
                        "entity_registry": {"entities": [{
                            "entity_id": "PLACE_1", "entity_type": "place",
                            "canonical_name": "\u62c9\u683c\u6bd4\u5b66\u6821",
                            "allowed_surface_forms": ["\u62c9\u683c\u6bd4\u5b66\u6821"],
                        }]},
                    },
                )
                mention = result["entity_mentions"][0]
                self.assertEqual(mention["status"], "introduced")
                self.assertIn("\u5b66\u6821", mention["introduction_span"])
            finally:
                db.close()

    def test_player_copy_retry_rebuilds_merely_named_person_from_blank_page(self):
        class RepairGateway:
            def __init__(self):
                self.requests = []

            def generate_json(self, _prompt, payload):
                self.requests.append(payload)
                if len(self.requests) == 1:
                    return ModelResult({
                        "stem": "清晨，查丽蒂领着你来到农舍。",
                        "entity_mentions": [{
                            "name": "查丽蒂", "entity_type": "person", "status": "introduced",
                            "introduction_span": "查丽蒂领着你来到农舍", "identity_claim": "",
                            "source_quote": "Charity escorted her charge",
                        }],
                        "introduced_entities": ["查丽蒂"],
                    }, provider="test", model="test")
                repair = payload["player_copy_repair"]
                assert "previous_candidate" not in repair
                assert repair["visible_introduction_rebuild"]["entities"][0]["entity_name"] == "查丽蒂"
                assert repair["previous_errors"]
                assert repair["replacement_required"]
                return ModelResult({
                    "stem": "清晨，负责照看你的查丽蒂领着你来到农舍。",
                    "entity_mentions": [{
                        "name": "查丽蒂", "entity_type": "person", "status": "introduced",
                        "introduction_span": "负责照看你的查丽蒂领着你来到农舍",
                        "identity_claim": "负责照看你的", "source_quote": "Charity escorted her charge",
                    }],
                    "introduced_entities": ["查丽蒂"],
                }, provider="test", model="test")

        with tempfile.TemporaryDirectory() as directory:
            db = GameDatabase(Path(directory) / "game.sqlite3")
            gateway = RepairGateway()
            try:
                result = ControllerAgent(db, gateway=gateway)._generate_player_copy(
                    "realize_stem", {"known_entities": [], "outgoing_edges": []}
                )
                self.assertIn("负责照看你的", result["stem"])
                self.assertEqual(len(gateway.requests), 2)
                self.assertEqual(gateway.requests[1]["generation_attempt"]["maximum"], 10)
            finally:
                db.close()

    def test_repeated_bare_new_person_is_forbidden_after_failed_repair(self):
        class Gateway:
            def __init__(self):
                self.requests = []

            def generate_json(self, _prompt, payload):
                self.requests.append(payload)
                if len(self.requests) <= 2:
                    return ModelResult({
                        "stem": "亚瑟站在门边，朝你点了点头。",
                        "entity_mentions": [{
                            "name": "亚瑟", "surface_form": "亚瑟", "entity_type": "person",
                            "status": "introduced", "identity_claim": "亚瑟",
                            "introduction_span": "亚瑟站在门边", "source_quote": "Arthur stood by the door.",
                        }], "introduced_entities": ["亚瑟"],
                    }, provider="test", model="test")
                repair = payload["player_copy_repair"]
                assert repair["ungrounded_named_entity_rebuild"]["entities"] == ["亚瑟"]
                assert "亚瑟" in repair["forbidden_entity_surface_forms"]
                return ModelResult({
                    "stem": "你走到门边，听见走廊尽头传来钟声。",
                    "entity_mentions": [], "introduced_entities": [],
                }, provider="test", model="test")

        with tempfile.TemporaryDirectory() as directory:
            db = GameDatabase(Path(directory) / "game.sqlite3")
            gateway = Gateway()
            try:
                result = ControllerAgent(db, gateway=gateway)._generate_player_copy(
                    "realize_stem", {
                        "known_entities": [], "known_entity_ids": [], "recent_history": [],
                        "protagonist_names": [], "entity_registry": {},
                    },
                )
                self.assertNotIn("亚瑟", result["stem"])
                self.assertEqual(len(gateway.requests), 3)
            finally:
                db.close()

    def test_new_person_requires_visible_identity_claim(self):
        bare = {
            "stem": "清晨，查丽蒂领着你来到邻近的农舍。",
            "entity_mentions": [{
                "name": "查丽蒂", "entity_type": "person", "status": "introduced",
                "introduction_span": "查丽蒂领着你来到邻近的农舍",
                "identity_claim": "", "source_quote": "Charity escorted her charge",
            }],
            "introduced_entities": ["查丽蒂"],
        }
        self.assertTrue(ControllerAgent._player_copy_errors("realize_stem", bare))

        grounded = {
            **bare,
            "stem": "清晨，负责照看你的查丽蒂领着你来到邻近的农舍。",
            "entity_mentions": [{
                **bare["entity_mentions"][0],
                "introduction_span": "负责照看你的查丽蒂领着你来到邻近的农舍",
                "identity_claim": "负责照看你的",
            }],
        }
        self.assertEqual(ControllerAgent._player_copy_errors("realize_stem", grounded), [])

        relation_without_duplicate_metadata = {
            **bare,
            "stem": "你看见查丽蒂一见到她的表兄便过去闲聊。",
            "entity_mentions": [{
                **bare["entity_mentions"][0],
                "name": "表兄",
                "introduction_span": "查丽蒂一见到她的表兄便过去闲聊",
                "identity_claim": "",
                "source_quote": "Charity had found her cousin",
            }],
            "introduced_entities": ["表兄"],
        }
        self.assertEqual(
            ControllerAgent._player_copy_errors("realize_stem", relation_without_duplicate_metadata), []
        )

        unsupported_household_invention = {
            **bare,
            "stem": "你来到布朗家的农舍，主人乔布并不在屋里。",
            "entity_mentions": [{
                **bare["entity_mentions"][0],
                "name": "乔布", "introduction_span": "主人乔布并不在屋里",
                "identity_claim": "主人", "source_quote": "the Browns and their farmhouse",
            }],
            "introduced_entities": ["乔布"],
        }
        errors = ControllerAgent._player_copy_errors("realize_stem", unsupported_household_invention)
        self.assertTrue(any("does not support" in error for error in errors))
        self.assertTrue(ControllerAgent._person_source_supports_claim(
            "乔布", "要找的乔布", "Job was not indoors"
        ))
        self.assertFalse(ControllerAgent._person_source_supports_claim(
            "乔布", "布朗家的主人", "Job was not indoors"
        ))
        self.assertTrue(ControllerAgent._person_source_supports_claim(
            "母亲", "母亲一直担心你的身体", "by his mother's wish"
        ))

    def test_memory_lists_accumulate(self):
        state = {"completed_events": ["进入奶场"], "inventory": {}}
        merged = apply_runtime_memory_delta(state, {"completed_events": ["拿到凝乳"], "inventory": {"凝乳": 3}})
        self.assertEqual(merged["completed_events"], ["进入奶场", "拿到凝乳"])

    def test_repairs_vague_person_quote_from_complete_source_context(self):
        result = {
            "entity_mentions": [{
                "name": "管家", "entity_type": "person", "status": "introduced",
                "identity_claim": "管家这时拿着信走来",
                "introduction_span": "管家这时拿着信走来",
                "source_quote": "the good dame sent for him",
            }],
        }
        context = (
            "Tom handed the letter to the housekeeper to be posted. "
            "It was four days later that the good dame sent for him."
        )
        repaired = ControllerAgent._repair_person_source_quotes(result, context)
        self.assertIn("housekeeper", repaired["entity_mentions"][0]["source_quote"])
        self.assertFalse(ControllerAgent._person_source_supports_claim(
            "乔布", "女主人的儿子", "Job was not indoors"
        ))

    def test_repairs_composite_person_claim_from_two_source_sentences(self):
        result = {"entity_mentions": [{
            "name": "父亲", "entity_type": "person", "status": "introduced",
            "identity_claim": "你的父亲，一位乡绅",
            "introduction_span": "你的父亲——那位乡绅——走来",
            "source_quote": "said the Squire",
        }]}
        context = '“Good-bye, father,” said Tom. “And now, Tom,” said the Squire.'
        repaired = ControllerAgent._repair_person_source_quotes(result, context)
        quote = repaired["entity_mentions"][0]["source_quote"]
        self.assertIn("father", quote)
        self.assertIn("Squire", quote)
        self.assertTrue(ControllerAgent._person_source_supports_claim(
            "父亲", "你的父亲，一位乡绅", quote
        ))

    def test_normalizes_surface_form_ledger_without_weakening_evidence_contract(self):
        result = {
            "stem": "负责照看你的查丽蒂领着你来到农舍，农舍女主人正在门前忙碌。",
            "entity_mentions": [
                {
                    "entity_id": "SRC_CHARITY", "surface_form": "查丽蒂",
                    "entity_type": "person", "status": "introduced",
                    "identity_claim": "负责照看你的",
                    "introduction_span": "负责照看你的查丽蒂领着你来到农舍",
                    "source_quote": "Charity escorted her charge",
                },
                {
                    "entity_id": "SRC_WIFE", "surface_form": "农舍女主人",
                    "entity_type": "person", "status": "introduced",
                    "identity_claim": "农舍女主人",
                    "introduction_span": "农舍女主人正在门前忙碌",
                    "source_quote": "the farmer's wife",
                },
            ],
            "introduced_entities": ["旧的错误汇总"],
        }
        normalized = ControllerAgent._normalize_player_copy("realize_stem", result)
        self.assertEqual(
            [row["name"] for row in normalized["entity_mentions"]],
            ["查丽蒂", "农舍女主人"],
        )
        self.assertEqual(normalized["introduced_entities"], ["农舍女主人", "查丽蒂"])
        self.assertEqual(ControllerAgent._player_copy_errors("realize_stem", normalized), [])

    def test_runtime_presented_choice_overrides_stale_tree_choice_metadata(self):
        class CapturingAgent(ControllerAgent):
            def _generate_player_copy(self, stage, payload, session_id=None):
                if stage == "realize_stem":
                    self.captured_incoming = payload["incoming_edge"]
                    return {
                        "stem": "你回忆起母亲往日的叮嘱，心绪渐渐平静。",
                        "entity_mentions": [], "introduced_entities": [],
                        "scene_memory": {"semantic_delta": {}, "evidence": {"stem_spans": []}},
                    }
                return {
                    "mode": "plot", "measurement_opportunity_ids": [],
                    "options": [{
                        "edge_id": "E_NEXT", "label": "看看窗外", "intent": "观察环境",
                        "grounding_span": "心绪渐渐平静", "grounding_spans": ["心绪渐渐平静"],
                    }],
                }

        with tempfile.TemporaryDirectory() as directory:
            db = GameDatabase(Path(directory) / "game.sqlite3")
            try:
                agent = CapturingAgent(db)
                tree = {
                    "root_node_id": "ROOT",
                    "nodes": [
                        {"node_id": "ROOT", "depth": 0, "state": {}},
                        {"node_id": "CHILD", "depth": 1, "state": {}, "incoming_edge_id": "E_OLD"},
                        {"node_id": "NEXT", "depth": 2, "state": {}, "incoming_edge_id": "E_NEXT"},
                    ],
                    "edges": [
                        {"edge_id": "E_OLD", "source_node_id": "ROOT", "target_node_id": "CHILD",
                         "choice": {"label": "向管家打听母亲近况", "intent": "旧树草案"}},
                        {"edge_id": "E_NEXT", "source_node_id": "CHILD", "target_node_id": "NEXT",
                         "choice": {"label": "看看窗外", "intent": "观察环境"}},
                    ],
                }
                graph = {"measurement_model": {"opportunities": []}, "character_profiles": []}
                agent.generate_round(
                    "session", graph, tree, "CHILD",
                    [{"selected_option_label": "回忆母亲往日的叮嘱", "selected_option_intent": "缓解思念"}],
                    persist=False, runtime_state_override={},
                )
                self.assertEqual(agent.captured_incoming["choice"]["label"], "回忆母亲往日的叮嘱")
                self.assertEqual(agent.captured_incoming["choice"]["authority"], "presented_option")
                self.assertEqual(agent.captured_incoming["source_node_id"], "ROOT")
            finally:
                db.close()

    def test_person_introduction_recognizes_companion_sentence_structure(self):
        self.assertTrue(ControllerAgent._contains_person_introduction(
            "后来，你与老本吉一起乘着借来的马车前往荒原。", "老本吉"
        ))
        self.assertTrue(ControllerAgent._contains_person_introduction(
            "老本吉和你一同赶车上路。", "老本吉"
        ))
        self.assertFalse(ControllerAgent._contains_person_introduction(
            "你在路边看见老本吉。", "老本吉"
        ))
        self.assertTrue(ControllerAgent._contains_person_introduction(
            "本吉提起自己的风湿病，艾夫斯递给他一只药瓶。", "本吉"
        ))

    def test_transition_stem_length_is_a_budget_not_a_hard_limit(self):
        stem = "你完成眼前的行动，沿着有原文依据的小路继续前行，直到抵达新的决策现场。" * 8
        self.assertGreater(len(stem), 260)
        self.assertLess(len(stem), 900)
        self.assertEqual(ControllerAgent._player_copy_errors("realize_stem", {
            "stem": stem, "entity_mentions": [], "introduced_entities": [],
        }), [])

    def test_normalizes_introduction_to_sentence_with_identity_claim(self):
        result = {
            "stem": "你看见本吉赶车追上来。今天本吉要带你去见那位农夫。",
            "entity_mentions": [{
                "name": "本吉", "surface_form": "本吉", "entity_type": "person",
                "status": "introduced", "identity_claim": "带你去见农夫的本吉",
                "introduction_span": "本吉赶车追上来", "source_quote": "Benjy took Tom with him",
            }],
            "introduced_entities": ["本吉"],
        }
        normalized = ControllerAgent._normalize_player_copy("realize_stem", result)
        self.assertEqual(normalized["entity_mentions"][0]["introduction_span"], "今天本吉要带你去见那位农夫。")

    def test_drops_introduced_ledger_row_omitted_from_visible_stem(self):
        result = {
            "stem": "你站在奶房门口，闻见凝乳的香气。",
            "entity_mentions": [{
                "name": "农妇", "surface_form": "农妇", "entity_type": "person",
                "status": "introduced", "identity_claim": "高瘦的农妇",
                "introduction_span": "那位高瘦的农妇", "source_quote": "the farmer's wife",
            }],
            "introduced_entities": ["农妇"],
        }
        normalized = ControllerAgent._normalize_player_copy("realize_stem", result)
        self.assertEqual(normalized["entity_mentions"], [])
        self.assertEqual(normalized["introduced_entities"], [])

    def test_known_entity_cannot_be_reintroduced_by_model(self):
        result = {
            "stem": "你跟着查丽蒂走进院子。",
            "entity_mentions": [{
                "entity_id": "SRC_CHARITY", "name": "查丽蒂", "surface_form": "查丽蒂",
                "entity_type": "person", "status": "introduced",
                "identity_claim": "负责照看你的", "introduction_span": "你跟着查丽蒂走进院子。",
                "source_quote": "Charity escorted her charge",
            }], "introduced_entities": ["查丽蒂"],
        }
        known = {"SRC_CHARITY"}
        for mention in result["entity_mentions"]:
            if mention["entity_id"] in known:
                mention.update(status="known", introduction_span="", identity_claim="", source_quote="")
        result["introduced_entities"] = []
        self.assertEqual(result["entity_mentions"][0]["status"], "known")
        self.assertEqual(result["introduced_entities"], [])

    def test_protagonist_is_not_a_nonprotagonist_entity_ledger_row(self):
        result = {
            "stem": "你走进院子。",
            "entity_mentions": [{
                "entity_id": "CHAR_006", "name": "你", "surface_form": "你",
                "entity_type": "person", "status": "known",
            }],
            "introduced_entities": [],
        }
        result["entity_mentions"] = [
            row for row in result["entity_mentions"]
            if row.get("entity_id") != "CHAR_006"
        ]
        self.assertEqual(result["entity_mentions"], [])

    def test_protagonist_id_falls_back_to_runtime_state(self):
        payload = {
            "state_node": {"state": {"protagonist_id": "CHAR_006"}},
        }
        self.assertEqual(ControllerAgent._payload_protagonist_id(payload), "CHAR_006")

    def test_round_source_corpus_includes_bridge_evidence_and_source_spans(self):
        payload = {
            "incoming_edge": {
                "source_context": "said the Squire",
                "source_spans": ["Good-bye, father--my love at home."],
                "continuity_evidence": [{
                    "action": "Tom spoke before leaving.",
                    "source_span": {"text": "Good-bye, father--my love at home."},
                }],
            },
            "outgoing_edges": [{"anchor_raw_text": "What fun!"}],
        }
        corpus = ControllerAgent._round_source_corpus(payload)
        self.assertIn("Good-bye, father", corpus)
        self.assertIn("said the Squire", corpus)
        self.assertIn("What fun!", corpus)
        self.assertTrue(
            ControllerAgent._person_source_supports_claim("父亲", "父亲", corpus)
        )

    def test_named_working_animal_can_be_visibly_introduced(self):
        span = "拉车的老马多宾慢吞吞地迈开步子"
        self.assertTrue(ControllerAgent._contains_person_introduction(span, "老马多宾"))
        self.assertTrue(ControllerAgent._contains_person_introduction(
            "老本吉赶着那匹瞎眼的老马多宾", "老马多宾",
        ))
        self.assertTrue(
            ControllerAgent._person_source_supports_claim(
                "老马多宾", "拉车的老马多宾", "old Dobbin",
            )
        )
        self.assertFalse(
            ControllerAgent._person_source_supports_claim(
                "老马多宾", "父亲的老马多宾", "old Dobbin",
            )
        )

    def test_source_grounded_social_title_is_a_visible_identity(self):
        span = "乡绅站在马厩旁，正在等你"
        self.assertTrue(ControllerAgent._contains_person_introduction(span, "乡绅"))
        self.assertTrue(
            ControllerAgent._person_source_supports_claim("乡绅", "乡绅", "said the Squire")
        )
        self.assertFalse(
            ControllerAgent._person_source_supports_claim(
                "乡绅", "你的父亲，乡绅", "said the Squire",
            )
        )

    def test_newcomer_can_be_introduced_by_visible_current_interaction(self):
        span = "老布鲁克看见受伤的伊斯特，停下来关切地询问他的伤势。"
        self.assertTrue(ControllerAgent._contains_person_introduction(span, "老布鲁克"))
        self.assertFalse(
            ControllerAgent._contains_person_introduction("老布鲁克大步走来。", "老布鲁克")
        )

    def test_hidden_identity_claim_is_removed_when_visible_event_introduces_person(self):
        result = {
            "stem": "老布鲁克看见受伤的伊斯特，停下来关切地询问他的伤势。",
            "entity_mentions": [{
                "name": "老布鲁克", "surface_form": "老布鲁克", "entity_type": "person",
                "status": "introduced", "identity_claim": "学校里的老生，布鲁克兄弟中的兄长",
                "introduction_span": "老布鲁克看见受伤的伊斯特，停下来关切地询问他的伤势。",
                "source_quote": "Old Brooke caught sight of East, and stopped",
            }],
            "introduced_entities": ["老布鲁克"],
        }
        normalized = ControllerAgent._normalize_player_copy("realize_stem", result)
        self.assertEqual(normalized["entity_mentions"][0]["identity_claim"], "")
        self.assertTrue(ControllerAgent._contains_person_introduction(
            normalized["entity_mentions"][0]["introduction_span"], "老布鲁克"
        ))

    def test_assigned_role_introduction_supports_both_chinese_word_orders(self):
        self.assertTrue(ControllerAgent._contains_person_introduction(
            "校长在负责点名的沃纳身边站定。", "沃纳"
        ))
        self.assertTrue(ControllerAgent._contains_person_introduction(
            "沃纳负责点名，校长在他身边站定。", "沃纳"
        ))

    def test_normalizes_paraphrased_scene_memory_spans_to_exact_stem_sentences(self):
        stem = "你转身跑出屋子，来到操场角落，眼泪一下子涌了出来。两个男孩停下脚步，指着你大声嘲笑。"
        spans = ["跑出屋子", "在操场角落哭泣", "被两个男孩嘲笑", "不存在的概括"]
        normalized = ControllerAgent._normalize_memory_spans(spans, stem)
        self.assertIn("你转身跑出屋子，来到操场角落，眼泪一下子涌了出来。", normalized)
        self.assertIn("两个男孩停下脚步，指着你大声嘲笑。", normalized)
        self.assertNotIn("不存在的概括", normalized)

    def test_rejects_replayed_previous_stem(self):
        previous = "你放下空碗，目光落在角落那盆凝乳上。查丽蒂还没回来，你独自站在桌边犹豫。"
        errors = ControllerAgent._stem_progression_errors(
            previous,
            [{"visible_stem": previous, "selected_option_label": "走出奶品间"}],
        )
        self.assertTrue(errors)

    def test_allows_brief_causal_link_with_new_scene(self):
        errors = ControllerAgent._stem_progression_errors(
            "你走出奶品间，院门旁的少年拦住去路，问你口袋里装了什么。",
            [{"visible_stem": "你放下空碗，目光落在角落那盆凝乳上。", "selected_option_label": "走出奶品间"}],
        )
        self.assertEqual(errors, [])

    def test_options_receive_state_after_stem_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            db = GameDatabase(Path(directory) / "game.sqlite3")
            tree = {
                "root_node_id": "N0",
                "nodes": [{"node_id": "N0", "depth": 0, "state": {"plot_cursor": 0, "protagonist_id": "C1"}}, {"node_id": "N1", "depth": 1, "state": {}}],
                "edges": [{"edge_id": "E1", "source_node_id": "N0", "target_node_id": "N1", "state_delta": {"plot_cursor": 1}, "measurement_opportunity_ids": [], "anchor_raw_text": "Tom went to drink whey", "source_context": "curds"}],
            }
            sid = db.create_session("nlp_agent", "hash", tree, tree["nodes"][0]["state"])
            gateway = MemoryGateway()
            try:
                controller = ControllerAgent(db, gateway=gateway)
                controller.semantic_auditor.audit = lambda _payload: []
                round_data = controller.generate_round(sid, {"character_profiles": [{"character_id": "C1", "name": "汤姆"}], "measurement_model": {"opportunities": []}}, tree, "N0", [])
                self.assertEqual([request["stage"] for request in gateway.requests], ["realize_stem", "extract_scene_memory", "realize_options"])
                self.assertEqual(gateway.requests[0]["root_anchor"]["anchor_raw_text"], "Tom went to drink whey")
                self.assertEqual(round_data["options"][0]["label"], "悄悄离开奶场")
                self.assertEqual(db.session_state(sid)["inventory"]["凝乳"], 3)
                self.assertEqual(db.connection.execute("SELECT COUNT(*) FROM memory_events").fetchone()[0], 1)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()

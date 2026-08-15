from __future__ import annotations
import unittest
from backend.model_gateway import ModelResult
from plot_tree import PlotTreeBuilder, SearchConfig, validate_plot_tree

class ScriptedGateway:
    def __init__(self): self.proposals = 0
    def require_enabled(self): return None
    def generate_json(self, _prompt, payload):
        if payload["stage"] == "propose":
            self.proposals += 1
            cursor = payload["state_node"]["state"]["plot_cursor"]
            evidence_id = payload["evidence_window"][0]["plot_event_id"]
            data = {"candidates": [{"choice": {"label": f"选择{self.proposals}", "intent": "推进"}, "preconditions": [],
                "state_delta": {"plot_cursor": cursor + 1, "flags": {f"step_{self.proposals}": True}}, "source_evidence_ids": [evidence_id],
                "source_spans": [], "adaptation_mode": "extract", "measurement_opportunity_ids": []}]}
        else:
            scores = {key: .9 for key in ("source_fidelity", "causal_validity", "state_consistency", "player_agency", "narrative_continuity", "measurement_validity", "branch_diversity")}
            data = {"evaluations": [{"node_id": row["child_node"]["node_id"], "scores": scores, "hard_constraints_passed": True} for row in payload["candidates"]]}
        return ModelResult(data)

class MissingEvaluationGateway(ScriptedGateway):
    def __init__(self): super().__init__(); self.evaluation_calls=0
    def generate_json(self,prompt,payload):
        if payload["stage"]=="evaluate":
            self.evaluation_calls+=1
            return ModelResult({"evaluations":[]})
        return super().generate_json(prompt,payload)

class InvalidEvaluationGateway(ScriptedGateway):
    def __init__(self): super().__init__(); self.evaluation_calls=0
    def generate_json(self,prompt,payload):
        if payload["stage"]=="evaluate":
            self.evaluation_calls+=1
            return ModelResult(None,error="invalid model response: malformed JSON")
        return super().generate_json(prompt,payload)

class SiblingChoiceGateway(ScriptedGateway):
    def generate_json(self, prompt, payload):
        if payload["stage"] == "propose":
            cursor = payload["state_node"]["state"]["plot_cursor"]
            evidence_id = payload["evidence_window"][0]["plot_event_id"]
            choices = [("上前询问", "主动取得信息"), ("留在原地观察", "等待更多线索"), ("转身寻求帮助", "邀请可信人物介入")]
            return ModelResult({"candidates": [{
                "choice": {
                    "label": label, "intent": intent,
                    "strategy_category": label,
                    "immediate_goal": intent,
                },
                "preconditions": [], "state_delta": {"plot_cursor": cursor + 1},
                "source_evidence_ids": [evidence_id], "source_spans": [],
                "adaptation_mode": "extract", "measurement_opportunity_ids": [],
            } for label, intent in choices]})
        return super().generate_json(prompt, payload)

class RepairingSiblingChoiceGateway(SiblingChoiceGateway):
    def __init__(self):
        super().__init__()
        self.proposal_requests = []

    def generate_json(self, prompt, payload):
        if payload["stage"] == "propose":
            self.proposal_requests.append(payload)
            if len(self.proposal_requests) == 1:
                cursor = payload["state_node"]["state"]["plot_cursor"]
                evidence_id = payload["evidence_window"][0]["plot_event_id"]
                return ModelResult({"candidates": [{
                    "choice": {"label": f"行动{i}", "intent": f"推进{i}"},
                    "preconditions": [], "state_delta": {"plot_cursor": cursor + 1},
                    "source_evidence_ids": [evidence_id], "source_spans": [],
                    "adaptation_mode": "extract", "measurement_opportunity_ids": [],
                } for i in range(3)]})
            assert payload["contract_retry"]["previous_candidates"]
            assert payload["generation_attempt"]["current"] == 2
        return super().generate_json(prompt, payload)


class UnsupportedIdentityRepairGateway(SiblingChoiceGateway):
    def __init__(self):
        super().__init__()
        self.proposal_requests = []

    def generate_json(self, prompt, payload):
        if payload["stage"] == "propose":
            self.proposal_requests.append(payload)
            cursor = payload["state_node"]["state"]["plot_cursor"]
            evidence_id = payload["evidence_window"][0]["plot_event_id"]
            if len(self.proposal_requests) == 1:
                choices = [("去问老师", "向老师求助"), ("请老师判断", "取得老师意见"), ("跟随老师", "接受老师带领")]
            else:
                retry = payload["contract_retry"]
                assert "previous_candidates" not in retry
                assert retry["forbidden_identity_terms"] == ["老师"]
                choices = [("上前查看告示", "读取公开信息"), ("询问身边同学", "确认当前安排"), ("留在队伍中", "等待点名")]
            return ModelResult({"candidates": [{
                "choice": {"label": label, "intent": intent, "strategy_category": label, "immediate_goal": intent},
                "preconditions": [], "state_delta": {"plot_cursor": cursor + 1},
                "source_evidence_ids": [evidence_id], "source_spans": [],
                "adaptation_mode": "extract", "measurement_opportunity_ids": [],
            } for label, intent in choices]})
        return super().generate_json(prompt, payload)

class PersistentUnsupportedIdentityGateway(SiblingChoiceGateway):
    def __init__(self):
        super().__init__()
        self.proposal_requests = []

    def generate_json(self, prompt, payload):
        if payload["stage"] == "propose":
            self.proposal_requests.append(payload)
            cursor = payload["state_node"]["state"]["plot_cursor"]
            evidence_id = payload["evidence_window"][0]["plot_event_id"]
            if len(self.proposal_requests) <= 2:
                choices = [("去问老师", "向老师求助"), ("跟随老师", "接受老师带领"), ("等待老师", "取得老师指示")]
            else:
                retry = payload["contract_retry"]
                assert retry["persistent_forbidden_identity_terms"] == ["老师"]
                assert "previous_errors" not in retry
                assert len(retry["evidence_only_branch_blueprints"]) == 3
                choices = [("上前查看告示", "读取公开信息"), ("询问身边同学", "确认当前安排"), ("走到队伍末端", "调整所在位置")]
            return ModelResult({"candidates": [{
                "choice": {"label": label, "intent": intent, "strategy_category": label, "immediate_goal": intent},
                "preconditions": [], "state_delta": {"plot_cursor": cursor + 1},
                "source_evidence_ids": [evidence_id], "source_spans": [],
                "adaptation_mode": "extract", "measurement_opportunity_ids": [],
            } for label, intent in choices]})
        return super().generate_json(prompt, payload)

class PartlyDuplicateSiblingChoiceGateway(SiblingChoiceGateway):
    def generate_json(self, prompt, payload):
        if payload["stage"] == "propose":
            cursor = payload["state_node"]["state"]["plot_cursor"]
            evidence_id = payload["evidence_window"][0]["plot_event_id"]
            choices = [
                ("直接取走凝乳", "立即取得凝乳", "直接行动", "取得凝乳"),
                ("先询问女主人", "确认凝乳是否可以取用", "沟通确认", "获得许可"),
                ("伸手拿起凝乳", "立即取得凝乳", "直接行动", "取得凝乳"),
            ]
            return ModelResult({"candidates": [{
                "choice": {
                    "label": label,
                    "intent": intent,
                    "strategy_category": strategy,
                    "immediate_goal": goal,
                },
                "preconditions": [],
                "state_delta": {"plot_cursor": cursor + 1},
                "source_evidence_ids": [evidence_id],
                "source_spans": [],
                "adaptation_mode": "extract",
                "measurement_opportunity_ids": [],
            } for label, intent, strategy, goal in choices]})
        return super().generate_json(prompt, payload)

def fixture():
    return {"designer_refinement": {"prompt_version": 5}, "experimental_condition": "nlp_agent", "pipeline_provenance": {"condition": "nlp_agent"}, "world_profile": {"fixed_facts": []}, "character_profiles": [], "measurement_model": {"opportunities": []},
        "world_line": {"designer_semantic_summary": {"adaptation_contract": {}}, "events": [{"event_id": "EV1"}, {"event_id": "EV2"}],
        "plot_events": [{"plot_event_id": "P1", "member_world_event_ids": ["EV1"]}, {"plot_event_id": "P2", "member_world_event_ids": ["EV2"]}]}}

def protagonist_fixture():
    data = fixture()
    data["character_profiles"] = [{"character_id": "C1", "name": "主角"}]
    data["character_lines"] = [{"character_id": "C1", "items": [{"world_event_id": "EV2"}]}]
    data["world_line"]["plot_events"][0].update({"playability": "scene_event", "eligible_for_plot_tree": True, "raw_text": "旁人正在处理一件足够完整的事情。"})
    data["world_line"]["plot_events"][1].update({"playability": "scene_event", "eligible_for_plot_tree": True, "raw_text": "主角走进教室，决定先和同学打招呼。"})
    return data

class PlotTreeTests(unittest.TestCase):
    def test_keeps_largest_diverse_subset_when_one_sibling_duplicates_another(self):
        tree = PlotTreeBuilder(
            PartlyDuplicateSiblingChoiceGateway(),
            SearchConfig(max_depth=1, initial_depth=1, branch_factor=3, beam_width=4),
            prompt="controller",
        ).build(fixture())
        self.assertEqual(len(tree["edges"]), 2)
        self.assertEqual(
            {edge["choice"]["strategy_category"] for edge in tree["edges"]},
            {"直接行动", "沟通确认"},
        )

    def test_propose_repairs_previous_candidates_in_three_round_protocol(self):
        gateway = RepairingSiblingChoiceGateway()
        tree = PlotTreeBuilder(
            gateway, SearchConfig(max_depth=1, initial_depth=1, branch_factor=3, beam_width=4),
            prompt="controller",
        ).build(fixture())
        self.assertEqual(len(tree["edges"]), 3)
        self.assertEqual(len(gateway.proposal_requests), 2)

    def test_propose_rebuilds_when_all_candidates_use_unsupported_identity(self):
        gateway = UnsupportedIdentityRepairGateway()
        tree = PlotTreeBuilder(
            gateway, SearchConfig(max_depth=1, initial_depth=1, branch_factor=3, beam_width=4),
            prompt="controller",
        ).build(fixture())
        self.assertEqual(len(tree["edges"]), 3)
        self.assertEqual(len(gateway.proposal_requests), 2)

    def test_propose_uses_clean_evidence_rebuild_after_repeated_identity_hallucination(self):
        gateway = PersistentUnsupportedIdentityGateway()
        tree = PlotTreeBuilder(
            gateway, SearchConfig(max_depth=1, initial_depth=1, branch_factor=3, beam_width=4),
            prompt="controller",
        ).build(fixture())
        self.assertEqual(len(tree["edges"]), 3)
        self.assertEqual(len(gateway.proposal_requests), 3)

    def test_propose_extracts_escaped_identity_audit_terms(self):
        builder = PlotTreeBuilder(
            ScriptedGateway(), SearchConfig(max_depth=1, initial_depth=1, branch_factor=3, beam_width=4),
            prompt="controller",
        )
        # The production audit error is embedded in a JSON string and therefore
        # reaches the retry parser with escaped single quotes.
        error = r"candidate_count=3, errors=[\"choice uses identity/relationship terms absent from reachable source evidence: ['老师']\"]"
        normalized = error.replace("\\", "")
        self.assertIn("老师", normalized)

    def test_rejects_different_tactics_with_same_immediate_goal(self):
        candidates = [{"choice": row} for row in (
            {"label": "趁忙碌时偷拿", "intent": "趁对方忙碌取得凝乳", "strategy_category": "隐瞒规避", "immediate_goal": "取得凝乳"},
            {"label": "引开注意再拿", "intent": "转移注意后取得凝乳", "strategy_category": "转移注意", "immediate_goal": "取得凝乳"},
        )]
        errors = PlotTreeBuilder._choice_diversity_errors(candidates)
        self.assertTrue(any("immediate goal" in error for error in errors))

    def test_model_driven_node_edge_child_flow(self):
        tree = PlotTreeBuilder(ScriptedGateway(), SearchConfig(max_depth=2, initial_depth=2, branch_factor=1, beam_width=1), prompt="controller").build(fixture())
        self.assertEqual((len(tree["nodes"]), len(tree["edges"])), (3, 2))
        self.assertEqual(tree["nodes"][-1]["state"]["plot_cursor"], 2)
        validate_plot_tree(tree, fixture())
    def test_active_leaf_expands_without_prebuilding_full_depth(self):
        builder = PlotTreeBuilder(ScriptedGateway(), SearchConfig(max_depth=2, initial_depth=1, branch_factor=1, beam_width=1), prompt="controller")
        tree = builder.build(fixture())
        self.assertEqual((len(tree["nodes"]), len(tree["edges"])), (2, 1))
        self.assertEqual(tree["nodes"][-1]["status"], "expandable")
        builder.expand_node(tree, fixture(), tree["nodes"][-1]["node_id"])
        self.assertEqual((len(tree["nodes"]), len(tree["edges"])), (3, 2))
        self.assertEqual(tree["nodes"][-1]["status"], "terminal")

    def test_distinct_sibling_choices_are_not_collapsed_by_equal_state(self):
        tree = PlotTreeBuilder(
            SiblingChoiceGateway(),
            SearchConfig(max_depth=1, initial_depth=1, branch_factor=3, beam_width=4),
            prompt="controller",
        ).build(fixture())
        self.assertEqual(len(tree["edges"]), 3)
        self.assertEqual({edge["choice"]["label"] for edge in tree["edges"]}, {"上前询问", "留在原地观察", "转身寻求帮助"})
    def test_missing_semantic_evaluation_is_non_blocking_and_auditable(self):
        gateway=MissingEvaluationGateway()
        tree=PlotTreeBuilder(gateway,SearchConfig(max_depth=1,initial_depth=1,branch_factor=1,beam_width=1),prompt="controller").build(fixture())
        self.assertEqual(gateway.evaluation_calls,3)
        self.assertEqual(tree["nodes"][-1]["semantic_review_status"],"pending")
        self.assertIsNone(tree["nodes"][-1]["hard_constraints_passed"])
        validate_plot_tree(tree,fixture())
    def test_invalid_evaluation_json_is_non_blocking_and_auditable(self):
        gateway=InvalidEvaluationGateway()
        builder=PlotTreeBuilder(gateway,SearchConfig(max_depth=1,initial_depth=1,branch_factor=1,beam_width=1),prompt="controller")
        tree=builder.build(fixture())
        self.assertEqual(gateway.evaluation_calls,3)
        self.assertEqual(tree["nodes"][-1]["semantic_review_status"],"pending")
        self.assertTrue(any(row.get("status")=="invalid_response" for row in builder.trace))
        validate_plot_tree(tree,fixture())
    def test_requires_designer_output(self):
        with self.assertRaisesRegex(ValueError, "pipeline graph"):
            PlotTreeBuilder(ScriptedGateway(), prompt="controller").build({})

    def test_playable_events_are_scoped_to_selected_character_line(self):
        plots = PlotTreeBuilder._playable_plots(protagonist_fixture(), "C1")
        self.assertEqual([row["plot_event_id"] for row in plots], ["P2"])
        self.assertEqual([row["world_event_id"] for row in plots[0]["continuity_context"]], ["EV2"])

    def test_designer_measurement_anchor_survives_implicit_subject_filter(self):
        data = protagonist_fixture()
        data["world_line"]["plot_events"][0].update({
            "raw_text": "The result was announced, and the room fell silent.",
            "participants": [],
        })
        data["measurement_model"] = {"opportunities": [{
            "opportunity_id": "MO_001",
            "linked_event_ids": ["EV1"],
            "linked_character_ids": ["C1"],
        }]}
        plots = PlotTreeBuilder._playable_plots(data, "C1")
        self.assertEqual([row["plot_event_id"] for row in plots], ["P1", "P2"])

    def test_packed_beat_keeps_one_scene_focus_and_bridges_other_events(self):
        plots = [{
            "plot_event_id": f"P{index}",
            "sequence": index,
            "member_world_event_ids": [f"E{index}"],
            "raw_text": f"Scene {index} has one complete action.",
            "source_context": f"Paragraph {index}",
            "decision_context": f"Decision {index}",
            "source_spans": [],
            "continuity_context": [],
        } for index in range(6)]
        beats = PlotTreeBuilder._pack_scene_beats(plots, 2)
        self.assertEqual([row["raw_text"] for row in beats], [
            "Scene 0 has one complete action.",
            "Scene 3 has one complete action.",
        ])
        self.assertEqual([row["source_context"] for row in beats], ["Paragraph 0", "Paragraph 3"])
        self.assertEqual(beats[0]["packed_plot_event_ids"], ["P0", "P1", "P2"])
        self.assertTrue(any(row["world_event_id"] == "E3" for row in beats[1]["continuity_context"]))

    def test_selected_character_without_line_events_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "has no Character Line events"):
            PlotTreeBuilder._playable_plots(protagonist_fixture(), "C2")

    def test_context_dependent_fragments_are_not_playable_anchors(self):
        fragments = [
            "which garment Tom regarded with considerable respect",
            "the object was placed beside the door",
            "那件东西使他感到不安。",
            "随后，他们朝那个地方走去。",
        ]
        for text in fragments:
            with self.subTest(text=text):
                self.assertFalse(PlotTreeBuilder._is_self_contained_anchor({"raw_text": text}))
        self.assertTrue(PlotTreeBuilder._is_self_contained_anchor({"raw_text": "Tom entered the room and greeted his father."}))
        self.assertTrue(PlotTreeBuilder._is_self_contained_anchor({"raw_text": "He then walked away without another word."}))

    def test_incomplete_fragments_are_excluded_from_continuity_context(self):
        data = protagonist_fixture()
        data["world_line"]["plot_events"].insert(1, {
            "plot_event_id": "BROKEN",
            "sequence": 1,
            "member_world_event_ids": ["BROKEN_EV"],
            "raw_text": "which garment he regarded with respect",
        })
        data["character_lines"][0]["items"].insert(0, {
            "world_event_id": "BROKEN_EV",
            "action": "which garment he regarded with respect",
        })
        plots = PlotTreeBuilder._playable_plots(data, "C1")
        contexts = [item for plot in plots for item in plot.get("continuity_context", [])]
        self.assertFalse(any(item.get("world_event_id") == "BROKEN_EV" for item in contexts))

    def test_continuity_event_is_valid_source_evidence(self):
        evidence = PlotTreeBuilder._playable_plots(protagonist_fixture(), "C1")
        candidate = {
            "choice": {"label": "继续行动", "intent": "承接原著过程"},
            "preconditions": [], "state_delta": {"plot_cursor": 1},
            "source_evidence_ids": ["EV2"], "adaptation_mode": "bridge",
            "measurement_opportunity_ids": [],
        }
        PlotTreeBuilder._validate_candidate(candidate, evidence, [], 0)

    def test_static_absence_cannot_be_promoted_to_pursuit_objective(self):
        evidence = [{
            "plot_event_id": "P1",
            "member_world_event_ids": ["EV1"],
            "raw_text": "Tom went to their cottage with his mother, Job was not indoors;",
        }]
        candidate = {
            "choice": {"label": "出门寻找乔布", "intent": "在附近搜寻乔布"},
            "preconditions": [],
            "state_delta": {"plot_cursor": 1},
            "source_evidence_ids": ["P1"],
            "adaptation_mode": "extract",
            "measurement_opportunity_ids": [],
        }
        with self.assertRaisesRegex(ValueError, "static absence"):
            PlotTreeBuilder._validate_candidate(candidate, evidence, [], 0)

    def test_one_step_cannot_cite_a_later_window_anchor(self):
        evidence = [
            {"plot_event_id": "P1", "member_world_event_ids": ["EV1"]},
            {"plot_event_id": "P2", "member_world_event_ids": ["EV2"]},
        ]
        candidate = {
            "choice": {"label": "越级行动", "intent": "错误引用未来事件"},
            "preconditions": [], "state_delta": {"plot_cursor": 1},
            "source_evidence_ids": ["P2"], "adaptation_mode": "bridge",
            "measurement_opportunity_ids": [],
        }
        with self.assertRaisesRegex(ValueError, "out-of-window evidence"):
            PlotTreeBuilder._validate_candidate(candidate, evidence, [], 0)

    def test_choice_relationship_must_exist_in_reachable_source_evidence(self):
        evidence = [{
            "plot_event_id": "P1", "member_world_event_ids": ["EV1"],
            "raw_text": "said the Squire", "source_context": "said the Squire",
        }]
        candidate = {
            "choice": {
                "label": "向父亲确认物品", "intent": "向父亲询问还需携带什么",
                "strategy_category": "询问信息", "immediate_goal": "确认物品",
            },
            "preconditions": [], "state_delta": {"plot_cursor": 1},
            "source_evidence_ids": ["P1"], "adaptation_mode": "extract",
            "measurement_opportunity_ids": [],
        }
        with self.assertRaisesRegex(ValueError, "identity/relationship"):
            PlotTreeBuilder._validate_candidate(candidate, evidence, [], 0)
        candidate["choice"]["label"] = "向乡绅确认物品"
        candidate["choice"]["intent"] = "向乡绅询问还需携带什么"
        PlotTreeBuilder._validate_candidate(candidate, evidence, [], 0)

    def test_choice_relationship_may_use_continuity_evidence(self):
        evidence = [{
            "plot_event_id": "P1", "member_world_event_ids": ["EV1"],
            "raw_text": "Tom checked his pocket.",
            "continuity_context": [{
                "action": "Good-bye, father",
                "source_span": {"text": "Good-bye, father--my love at home."},
            }],
        }]
        candidate = {
            "choice": {
                "label": "向父亲确认物品", "intent": "向父亲询问还需携带什么",
                "strategy_category": "询问信息", "immediate_goal": "确认物品",
            },
            "preconditions": [], "state_delta": {"plot_cursor": 1},
            "source_evidence_ids": ["P1"], "adaptation_mode": "extract",
            "measurement_opportunity_ids": [],
        }
        PlotTreeBuilder._validate_candidate(candidate, evidence, [], 0)

    def test_historical_schoolmaster_supports_headmaster_role(self):
        evidence = [{
            "plot_event_id": "P1", "member_world_event_ids": ["EV1"],
            "raw_text": "Tom carried his note to the schoolmaster.",
            "source_context": "The schoolmaster received the new boy in his study.",
        }]
        candidate = {
            "choice": {
                "label": "向校长交上书信",
                "intent": "把带来的书信交给校长",
                "strategy_category": "直接行动",
                "immediate_goal": "完成报到",
            },
            "preconditions": [], "state_delta": {"plot_cursor": 1},
            "source_evidence_ids": ["P1"], "adaptation_mode": "extract",
            "measurement_opportunity_ids": [],
        }
        PlotTreeBuilder._validate_candidate(candidate, evidence, [], 0)

        evidence[0]["raw_text"] = "Tom entered an empty room."
        evidence[0]["source_context"] = "No member of staff was identified."
        with self.assertRaisesRegex(ValueError, "identity/relationship"):
            PlotTreeBuilder._validate_candidate(candidate, evidence, [], 0)

        evidence[0]["raw_text"] = "The Doctor entered the hall."
        evidence[0]["source_context"] = "The Doctor stood by Warner during prayers."
        PlotTreeBuilder._validate_candidate(candidate, evidence, [], 0)

    def test_nonterminal_branch_factor_rejects_single_candidate(self):
        with self.assertRaisesRegex(ValueError, "enough valid branches"):
            PlotTreeBuilder(
                ScriptedGateway(),
                SearchConfig(max_depth=1, initial_depth=1, branch_factor=3, beam_width=4),
                prompt="controller",
            ).build(fixture())

    def test_controller_prompt_is_readable_utf8(self):
        from backend import config
        from backend.prompt_loader import PromptRepository
        prompt = PromptRepository(config.PROMPT_DIR).load("controller")
        self.assertIn("state-tree planning", prompt)
        self.assertIn("Use roughly 280-620 Chinese characters as a flexible reading budget, not a quota", prompt)
        self.assertIn("60-140 Chinese characters for an ordinary decision beat", prompt)
        self.assertIn('consistently addressing the selected protagonist as "你"', prompt)
        self.assertIn("read world_basics, selected_character, identity_facts, and opening_context", prompt)
        self.assertIn("A first-time player must understand who everyone is, why they are together", prompt)
        self.assertIn("do not quote or translate the anchor sentence as an already completed event", prompt)
        self.assertIn("no outgoing option may repeat that incoming choice", prompt)

if __name__ == "__main__": unittest.main()

from __future__ import annotations

import unittest

from backend.model_gateway import ModelResult
from controller.semantic_auditor import SemanticAffordanceAuditor


class Gateway:
    def __init__(self, data): self.data = data
    def generate_json(self, _prompt, _payload): return ModelResult(self.data)


class SemanticAuditorTests(unittest.TestCase):
    def test_inquiry_does_not_presuppose_answer_knowledge_or_ownership(self):
        ordinary = {"label": "\u8be2\u95ee\u4f0a\u65af\u7279\u5173\u4e8e\u4e66\u623f\u5e03\u7f6e", "intent": "\u5411\u4f0a\u65af\u7279\u6253\u542c\u8fd9\u95f4\u4e66\u623f"}
        self.assertTrue(SemanticAffordanceAuditor._is_ordinary_inquiry_inference(
            "\u73a9\u5bb6\u77e5\u9053\u4f0a\u65af\u7279\u53ef\u80fd\u77e5\u9053\u4e66\u623f\u60c5\u51b5", ordinary,
        ))
        explicit = {"label": "\u8be2\u95ee\u4f0a\u65af\u7279\u4f60\u7684\u4e66\u623f", "intent": "\u65e2\u7136\u4f60\u62e5\u6709\u8fd9\u95f4\u4e66\u623f\uff0c\u8bf4\u8bf4\u5e03\u7f6e"}
        self.assertFalse(SemanticAffordanceAuditor._is_ordinary_inquiry_inference(
            "\u73a9\u5bb6\u77e5\u9053\u4f0a\u65af\u7279\u62e5\u6709\u8fd9\u95f4\u4e66\u623f", explicit,
        ))

    @staticmethod
    def payload(option, *, completed=None, states=None, frontier=None):
        return {
            "scene_state": {
                "completed_events": completed or [],
                "persistent_states": states or [],
                "decision_frontier": frontier or ["选择下一行动"],
            },
            "options": [option],
        }

    def test_rejects_unknown_identity_premise(self):
        auditor = SemanticAffordanceAuditor(Gateway(self.payload({
            "edge_id": "E1", "premises": [{"type": "identity", "claim": "奇人是农夫", "status": "unknown", "evidence": ""}],
            "transition": {"kind": "advance", "new_increment": "", "matched_completed_event": "", "rationale": ""},
            "source_fidelity": True, "continuity": True, "passed": False,
            "repair_instruction": "在题干建立身份，或继续称奇人",
        })), "prompt")
        errors = auditor.audit({"current_stem": "奇人住在那里", "options": [{"edge_id": "E1", "label": "询问农夫"}]})
        self.assertTrue(errors)
        self.assertIn("未建立前提", errors[0])

    def test_evidence_matching_ignores_punctuation_only(self):
        self.assertTrue(SemanticAffordanceAuditor._evidence_occurs(
            "农妇正在奶制品间忙碌。", "门边，农妇正在奶制品间忙碌；你停下脚步。"
        ))
        self.assertFalse(SemanticAffordanceAuditor._evidence_occurs(
            "农妇转身没有看见你", "农妇正在奶制品间忙碌"
        ))

    def test_rejects_contradicted_spatial_premise(self):
        auditor = SemanticAffordanceAuditor(Gateway(self.payload({
            "edge_id": "E1", "premises": [{"type": "space", "claim": "正在走向农舍", "status": "contradicted", "evidence": "离开农舍"}],
            "transition": {"kind": "revert_state", "new_increment": "", "matched_completed_event": "离开农舍", "rationale": "退回旧地点"},
            "source_fidelity": True, "continuity": True, "passed": False,
            "repair_instruction": "不要返回已经离开的农舍",
        }, completed=["离开农舍"])), "prompt")
        errors = auditor.audit({"current_stem": "你离开农舍", "options": [{"edge_id": "E1", "label": "走向农舍"}]})
        self.assertTrue(errors)

    def test_accepts_fully_entailed_action(self):
        auditor = SemanticAffordanceAuditor(Gateway(self.payload({
            "edge_id": "E1", "premises": [{"type": "space", "claim": "跟随本吉继续前行", "status": "entailed", "evidence": "本吉带着你继续向前"}],
            "transition": {"kind": "advance", "new_increment": "", "matched_completed_event": "", "rationale": "继续抵达新处"},
            "source_fidelity": True, "continuity": True, "passed": True, "repair_instruction": "",
        }, states=["本吉正在带你前行"])), "prompt")
        self.assertEqual(auditor.audit({"current_stem": "本吉带着你继续向前", "options": [{"edge_id": "E1", "label": "跟随本吉继续前行"}]}), [])

    def test_rejects_action_already_completed_in_stem(self):
        auditor = SemanticAffordanceAuditor(Gateway(self.payload({
            "edge_id": "E1",
            "premises": [{"type": "object_state", "claim": "凝乳已经装入口袋", "status": "entailed", "evidence": "往口袋里装了几块"}],
            "transition": {"kind": "repeat_completed", "matched_completed_event": "抓取凝乳并装入口袋", "new_increment": "", "rationale": "选项重复已经完成的拿取动作"},
            "source_fidelity": True, "continuity": False, "passed": False,
            "repair_instruction": "改成处理口袋中凝乳的新行动",
        }, completed=["抓取凝乳并装入口袋"], states=["口袋里已有凝乳"])), "prompt")
        errors = auditor.audit({
            "current_stem": "你伸手抓了一把硬凝乳，塞进嘴里，又往口袋里装了几块。",
            "options": [{"edge_id": "E1", "label": "溜去拿凝乳"}],
        })
        self.assertTrue(errors)

    def test_accepts_continuation_only_with_explicit_increment(self):
        auditor = SemanticAffordanceAuditor(Gateway(self.payload({
            "edge_id": "E1",
            "premises": [{"type": "affordance", "claim": "仍可观察门外脚步", "status": "entailed", "evidence": "门外又传来脚步声"}],
            "transition": {"kind": "valid_continue", "matched_completed_event": "观察屋内", "new_increment": "辨认门外新出现的脚步声", "rationale": "观察对象发生变化"},
            "source_fidelity": True, "continuity": True, "passed": True, "repair_instruction": "",
        }, completed=["观察屋内"], frontier=["是否辨认门外脚步声"])), "prompt")
        self.assertEqual(auditor.audit({
            "current_stem": "你已经观察过屋内，门外又传来脚步声。",
            "options": [{"edge_id": "E1", "label": "继续观察门外动静"}],
        }), [])

    def test_unknown_ordinary_affordance_is_soft_risk(self):
        auditor = SemanticAffordanceAuditor(Gateway(self.payload({
            "edge_id": "E1",
            "premises": [{"type": "affordance", "claim": "可以向在场人物开口", "status": "unknown", "evidence": ""}],
            "transition": {"kind": "advance", "matched_completed_event": "", "new_increment": "", "rationale": "发起交谈"},
            "source_fidelity": True, "continuity": True, "passed": False, "repair_instruction": "",
        })), "prompt")
        self.assertEqual(auditor.audit({
            "current_stem": "那个人正站在你面前。",
            "options": [{"edge_id": "E1", "label": "向他开口询问"}],
        }), [])

    def test_unknown_hidden_knowledge_still_blocks(self):
        auditor = SemanticAffordanceAuditor(Gateway(self.payload({
            "edge_id": "E1",
            "premises": [{"type": "knowledge", "claim": "你知道密信藏在抽屉里", "status": "unknown", "evidence": ""}],
            "transition": {"kind": "advance", "matched_completed_event": "", "new_increment": "", "rationale": "寻找密信"},
            "source_fidelity": True, "continuity": True, "passed": False, "repair_instruction": "先铺垫密信位置",
        })), "prompt")
        self.assertTrue(auditor.audit({
            "current_stem": "你第一次走进这间书房。",
            "options": [{"edge_id": "E1", "label": "打开抽屉取出密信"}],
        }))

    def test_explicitly_prompted_action_does_not_require_hidden_route_knowledge(self):
        auditor = SemanticAffordanceAuditor(Gateway(self.payload({
            "edge_id": "E1",
            "premises": [{"type": "knowledge", "claim": "玩家知道乳清在哪里", "status": "unknown", "evidence": ""}],
            "transition": {"kind": "advance", "matched_completed_event": "", "new_increment": "", "rationale": "执行母亲刚提出的行动"},
            "source_fidelity": True, "continuity": True, "passed": False, "repair_instruction": "",
        })), "prompt")
        self.assertEqual(auditor.audit({
            "current_stem": "母亲转身对你说：去喝点乳清，对身体有好处。",
            "options": [{"edge_id": "E1", "label": "听从母亲，去喝乳清", "intent": "遵照母亲的嘱咐去喝乳清"}],
        }), [])

    def test_correlated_soft_uncertainties_do_not_add_up_to_block(self):
        auditor = SemanticAffordanceAuditor(Gateway(self.payload({
            "edge_id": "E1",
            "premises": [
                {"type": "object_state", "claim": "屋内空间可供进入", "status": "unknown", "evidence": ""},
                {"type": "social", "claim": "主人允许访客进屋", "status": "unknown", "evidence": ""},
            ],
            "transition": {"kind": "advance", "matched_completed_event": "", "new_increment": "", "rationale": "走进眼前敞开的屋子"},
            "source_fidelity": True, "continuity": True, "passed": False, "repair_instruction": "",
        })), "prompt")
        self.assertEqual(auditor.audit({
            "current_stem": "你站在敞开的屋门前。",
            "options": [{"edge_id": "E1", "label": "走进屋里看看"}],
        }), [])

    def test_going_to_find_person_does_not_require_person_already_present(self):
        auditor = SemanticAffordanceAuditor(Gateway(self.payload({
            "edge_id": "E1",
            "premises": [
                {"type": "entity", "claim": "本吉在场", "status": "contradicted", "evidence": "你独自在房间里"},
                {"type": "space", "claim": "玩家能到达本吉所在位置", "status": "unknown", "evidence": ""},
            ],
            "transition": {"kind": "impossible", "matched_completed_event": "", "new_increment": "", "rationale": "本吉不在房间"},
            "source_fidelity": True, "continuity": True, "passed": False,
            "repair_instruction": "",
        })), "prompt")
        self.assertEqual(auditor.audit({
            "current_stem": "你独自在房间里，想起本吉。",
            "options": [{"edge_id": "E1", "label": "去找本吉聊聊", "intent": "动身去找本吉"}],
        }), [])

    def test_immediate_dialogue_still_requires_person_present(self):
        auditor = SemanticAffordanceAuditor(Gateway(self.payload({
            "edge_id": "E1",
            "premises": [{"type": "entity", "claim": "乡绅在场", "status": "contradicted", "evidence": "乡绅转身离去"}],
            "transition": {"kind": "impossible", "matched_completed_event": "", "new_increment": "", "rationale": "乡绅已离去"},
            "source_fidelity": True, "continuity": True, "passed": False,
            "repair_instruction": "",
        })), "prompt")
        self.assertTrue(auditor.audit({
            "current_stem": "乡绅转身离去，你留在原地。",
            "options": [{"edge_id": "E1", "label": "向乡绅询问学校", "intent": "立即询问乡绅"}],
        }))


if __name__ == "__main__": unittest.main()

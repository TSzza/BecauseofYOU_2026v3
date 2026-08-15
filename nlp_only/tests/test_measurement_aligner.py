from __future__ import annotations
import unittest
from nlp_only import AlignmentConfig, NLPOnlyMeasurementAligner

QUESTIONNAIRE = {"id": "Q", "name": "scale", "factors": [{"id": "anxiety", "name": "焦虑", "items": [
    {"id": 1, "text": "我经常感到紧张"}, {"id": 2, "text": "我容易担心事情出问题"}
]}]}

def index_fixture():
    return {"world_line": {"events": [{"event_id": "EV1", "time": {}, "event": {"semantic_frames": [
        {"frame_type": "behavior", "text": "等待考试成绩时反复确认，担心出现问题"}], "affect": {"expressions": ["紧张"]}}}],
        "plot_events": [{"plot_event_id": "PE1", "member_world_event_ids": ["EV1"], "raw_text": "等待成绩时，他紧张地反复确认。", "participants": ["C1"], "locations": [], "triggers": ["确认"], "source_spans": [{"start": 0, "end": 4, "text": "等待成绩"}]}]},
        "character_profiles": [{"character_id": "C1"}]}

class NLPOnlyAlignerTests(unittest.TestCase):
    def test_aligns_without_model_and_keeps_provenance(self):
        model = NLPOnlyMeasurementAligner(AlignmentConfig(minimum_score=0.0)).align(index_fixture(), QUESTIONNAIRE)
        self.assertFalse(model["alignment_provenance"]["uses_llm"])
        self.assertEqual(model["opportunities"][0]["linked_event_ids"], ["PE1"])
        self.assertEqual(model["opportunities"][0]["target_factor_ids"], ["anxiety"])

    def test_attach_preserves_graph_and_marks_condition(self):
        result = NLPOnlyMeasurementAligner(AlignmentConfig(minimum_score=0.0)).attach(index_fixture(), QUESTIONNAIRE)
        self.assertIn("world_line", result)
        self.assertEqual(result["experimental_condition"], "nlp_only")

    def test_weights_must_sum_to_one(self):
        with self.assertRaisesRegex(ValueError, "weights"):
            AlignmentConfig(semantic_weight=.9)

if __name__ == "__main__": unittest.main()

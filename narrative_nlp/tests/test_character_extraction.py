import unittest

from narrative_nlp.pipeline import NovelIndexer


class CharacterExtractionTests(unittest.TestCase):
    def profiles(self, text: str) -> set[str]:
        result = NovelIndexer(source_id="test").index_text(text)
        return {item["name"] for item in result["character_profiles"]}

    def test_title_match_does_not_absorb_sentence_prefix(self) -> None:
        names = self.profiles("大哥说，今天请何先生来，给你诊一诊。何先生随后离开。")
        self.assertIn("何", names)
        self.assertNotIn("天请何", names)

    def test_multi_character_name_before_title(self) -> None:
        names = self.profiles("我踩了古久先生的账簿。古久先生很不高兴。")
        self.assertIn("古久", names)

    def test_traditional_name_with_relational_context(self) -> None:
        names = self.profiles("趙貴翁的眼色便怪。我同趙貴翁有什麼仇？")
        self.assertIn("趙貴翁", names)

    def test_common_words_are_not_confirmed_characters(self) -> None:
        names = self.profiles("方法写得明白，因此后来大家都写着同样的话。他也胡涂过去，随后高声喝道。")
        self.assertFalse({"方法", "明白", "都写", "胡涂", "高声喝"} & names)

    def test_surname_question_is_not_a_person(self) -> None:
        names = self.profiles("问他姓什么，姓名籍贯有无凭据？")
        self.assertFalse({"什么", "名籍贯有"} & names)

    def test_gutenberg_offsets_reference_original_source_and_notes_are_excluded(self) -> None:
        raw = "header\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n趙貴翁说道。趙貴翁离开。\n注釋\n齊莊公说道。\n*** END OF THE PROJECT GUTENBERG EBOOK X ***"
        result = NovelIndexer(source_id="test").index_text(raw)
        names = {item["name"] for item in result["character_profiles"]}
        self.assertIn("趙貴翁", names)
        self.assertNotIn("齊莊公", names)
        span = next(item for item in result["indexes"]["entity_mentions"] if item["text"] == "趙貴翁")
        self.assertEqual(raw[span["start"]:span["end"]], "趙貴翁")

    def test_candidates_do_not_create_character_lines(self) -> None:
        result = NovelIndexer(source_id="test").index_text("易子而食。易子而食。后来有人说道此事。")
        candidate_names = {item["surface"] for item in result["indexes"]["character_candidates"]}
        profile_names = {item["name"] for item in result["character_profiles"]}
        self.assertIn("易子而", candidate_names)
        self.assertNotIn("易子而", profile_names)
        self.assertNotIn("易子而", {line["character_id"] for line in result["character_lines"]})

    def test_mixed_chinese_latin_name_is_supported(self) -> None:
        self.assertIn("阿Q", self.profiles("阿Q说完便走。后来阿Q又回来了。"))
        self.assertIn("阿Ｑ", self.profiles("阿Ｑ说完便走。后来阿Ｑ又回来了。"))

    def test_adjacent_actions_merge_into_traceable_plot_event(self) -> None:
        result = NovelIndexer(source_id="test").index_text("阿Q说他要走。阿Q转身离开。第二天，阿Q回来了。")
        plot_events = result["world_line"]["plot_events"]
        merged = next(item for item in plot_events if len(item["member_world_event_ids"]) == 2)
        self.assertEqual(merged["raw_text"], "阿Q说他要走。阿Q转身离开。")
        self.assertEqual(len(merged["source_spans"]), 2)

    def test_unnamed_role_chain_remains_document_local_candidate(self) -> None:
        result = NovelIndexer(source_id="test").index_text("大哥说要出门。后来大哥回来了。")
        roles = result["character_resolution"]["unnamed_role_chains"]
        role = next(item for item in roles if item["surface"] == "大哥")
        self.assertEqual(role["scope"], "document_local")
        self.assertEqual(role["status"], "coreference_candidate")

    def test_short_surname_alias_is_candidate_not_automatic_merge(self) -> None:
        result = NovelIndexer(source_id="test").index_text("曹操说道此事。那位老爷本姓曹。曹操随后离开。")
        aliases = result["character_resolution"]["alias_candidates"]
        self.assertTrue(any(item["status"] == "candidate" for item in aliases))
        self.assertEqual(result["character_resolution"]["canonical_alias_groups"], [])

    def test_world_event_affect_keeps_source_evidence(self) -> None:
        result = NovelIndexer(source_id="test").index_text("阿Q非常害怕，手也发抖。阿Q随后离开。")
        event = next(item for item in result["world_line"]["events"] if item["event"]["affect"]["evidence_count"])
        evidence = event["event"]["affect"]["expressions"]
        self.assertTrue(any(item["emotion"] == "fear" for item in evidence))
        self.assertTrue(all(item["source_span"]["text"] in event["event"]["raw_text"] for item in evidence))

    def test_negation_changes_only_its_own_affect_evidence(self) -> None:
        result = NovelIndexer(source_id="test").index_text("阿Q并不高兴。后来阿Q终于高兴起来。")
        values = [
            evidence["vad"]["valence"]
            for event in result["world_line"]["events"]
            for evidence in event["event"]["affect"]["expressions"]
            if evidence["text"] == "高兴"
        ]
        self.assertEqual(len(values), 2)
        self.assertLess(values[0], 0.5)
        self.assertGreater(values[1], 0.5)

    def test_character_line_contains_continuous_affect_transition(self) -> None:
        result = NovelIndexer(source_id="test").index_text("阿Q很开心地大笑。随后阿Q害怕得发抖。")
        route = next(line for line in result["character_lines"] if line["items"])
        first, second = route["items"][:2]
        self.assertEqual(second["psychology"]["affect"]["before"], first["psychology"]["affect"]["after"])
        self.assertIn("affective_summary", route)

    def test_english_sentence_boundaries_create_separate_events(self) -> None:
        result = NovelIndexer(source_id="test").index_text("John remembered Mary. John left. Mary cried.")
        self.assertGreaterEqual(len(result["world_line"]["events"]), 3)

    def test_memory_sentence_contains_nested_semantic_frame(self) -> None:
        result = NovelIndexer(source_id="test").index_text("John remembered years ago he met Mary. John left.")
        event = result["world_line"]["events"][0]
        frames = event["event"]["semantic_frames"]
        self.assertEqual(frames[0]["frame_type"], "mental_access")
        self.assertTrue(any(frame["layer"] == "embedded_memory" for frame in frames))
        self.assertEqual(event["time"]["temporal_context"]["relation_to_previous"], "FLASHBACK")

    def test_worldview_assertions_are_evidence_anchored(self) -> None:
        result = NovelIndexer(source_id="test").index_text("The law forbade the family to sell their land. John said this.")
        assertions = result["world_line"]["semantic_summary"]["worldview_assertions"]
        self.assertTrue({item["category"] for item in assertions} & {"institution", "taboo", "resource"})
        self.assertTrue(all(item["event_id"] for item in assertions))

    def test_ecpe_distinguishes_explicit_and_background_candidates(self) -> None:
        result = NovelIndexer(source_id="test").index_text("John left. Because Mary learned this, Mary cried.")
        pairs = result["world_line"]["semantic_summary"]["ecpe_candidates"]
        self.assertTrue(any(item["relation_type"] == "cause" for item in pairs))

    def test_chinese_memory_and_flashback_rules_are_not_encoding_corrupted(self) -> None:
        text = "\u738b\u660e\u60f3\u8d77\u591a\u5e74\u524d\u5728\u6865\u8fb9\u9047\u89c1\u5979\u7684\u90a3\u4e00\u5929\u3002"
        result = NovelIndexer(source_id="test").index_text(text)
        event = result["world_line"]["events"][0]
        self.assertTrue(any(frame["layer"] == "embedded_memory" for frame in event["event"]["semantic_frames"]))
        self.assertEqual(event["time"]["temporal_context"]["relation_to_previous"], "FLASHBACK")

    def test_chinese_implicit_affect_is_candidate_not_fact(self) -> None:
        text = "\u738b\u660e\u9ed8\u7136\u4f4e\u5934\uff0c\u968f\u540e\u8f6c\u8eab\u79bb\u5f00\u3002"
        result = NovelIndexer(source_id="test").index_text(text)
        candidates = result["world_line"]["events"][0]["event"]["affect"]["implicit_candidates"]
        self.assertTrue(candidates)
        self.assertTrue(all(item["fill_mode"] == "infer" and item["requires_review"] for item in candidates))

    def test_chinese_worldview_categories_keep_source_evidence(self) -> None:
        text = "\u671d\u5ef7\u547d\u4ee4\u5b97\u65cf\u4e0d\u5f97\u53d8\u5356\u571f\u5730\uff0c\u5a5a\u793c\u5fc5\u987b\u9075\u5b88\u5bb6\u6cd5\u3002"
        result = NovelIndexer(source_id="test").index_text(text)
        assertions = result["world_line"]["semantic_summary"]["worldview_assertions"]
        categories = {item["category"] for item in assertions}
        self.assertTrue({"institution", "power", "ritual", "taboo", "resource"} <= categories)



if __name__ == "__main__":
    unittest.main()

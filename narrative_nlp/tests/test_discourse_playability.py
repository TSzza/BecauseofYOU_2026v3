from __future__ import annotations

import unittest

from narrative_nlp.pipeline import NovelIndexer


class DiscoursePlayabilityTests(unittest.TestCase):
    def test_narrator_catalogue_is_not_a_playable_event(self):
        text = (
            "the stories of the old farmhouses, the place where the last skirmish "
            "was fought in the civil wars, where the parish butts stood, where the "
            "last highwayman turned to bay, they're gone out of date altogether."
        )
        discourse_type, eligible = NovelIndexer._classify_event_discourse(text, [], [])
        self.assertEqual(discourse_type, "narrator_commentary")
        self.assertFalse(eligible)

    def test_current_character_action_remains_playable(self):
        discourse_type, eligible = NovelIndexer._classify_event_discourse(
            "Tom opened the letter and called East over to read it.", ["CHAR_001", "CHAR_002"], []
        )
        self.assertEqual(discourse_type, "current_scene")
        self.assertTrue(eligible)


if __name__ == "__main__":
    unittest.main()

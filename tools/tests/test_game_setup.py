from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.game_setup import GameSetupManager


class _Indexer:
    def __init__(self, _document_id: str, *, result=None, error=None) -> None:
        self.result = result
        self.error = error

    def index_text(self, _content: str):
        if self.error:
            raise self.error
        return self.result


class GameSetupManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "game_design" / "questionnaires").mkdir(parents=True)
        (self.root / "game_design" / "questionnaires" / "scale.json").write_text(
            json.dumps({"title": "测试量表", "factors": [{"items": [{"id": "Q1"}]}]}, ensure_ascii=False),
            encoding="utf-8",
        )
        self.manager = GameSetupManager(self.root, self.root / "output")

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def _text() -> str:
        return "张明走进教室，李华向他点头。" * 40

    def test_upload_adds_catalog_entry_with_characters(self) -> None:
        graph = {"character_profiles": [{"character_id": "C1", "name": "张明", "mention_count": 12}]}
        with patch("narrative_nlp.pipeline.NovelIndexer", lambda doc: _Indexer(doc, result=graph)):
            entry = self.manager.add_novel("新故事.txt", self._text())
        self.assertEqual(entry["language"], "用户添加")
        self.assertEqual(entry["characters"][0]["name"], "张明")
        self.assertTrue((self.root / entry["id"]).exists())
        self.assertTrue((self.root / entry["index_path"]).exists())

    def test_upload_without_characters_leaves_no_artifacts(self) -> None:
        with patch("narrative_nlp.pipeline.NovelIndexer", lambda doc: _Indexer(doc, result={"character_profiles": []})):
            with self.assertRaisesRegex(ValueError, "可选人物"):
                self.manager.add_novel("空人物.txt", self._text())
        self.assertEqual(list((self.root / "narrative_novels_uploaded").glob("*")), [])
        self.assertEqual(list((self.root / "narrative_nlp" / "uploaded_v5").glob("*")), [])

    def test_index_failure_leaves_no_artifacts(self) -> None:
        with patch("narrative_nlp.pipeline.NovelIndexer", lambda doc: _Indexer(doc, error=RuntimeError("index failed"))):
            with self.assertRaisesRegex(RuntimeError, "index failed"):
                self.manager.add_novel("失败.txt", self._text())
        self.assertEqual(list((self.root / "narrative_novels_uploaded").glob("*")), [])
        self.assertEqual(list((self.root / "narrative_nlp" / "uploaded_v5").glob("*")), [])

    def test_start_rejects_unknown_selection(self) -> None:
        with self.assertRaisesRegex(ValueError, "有效的小说"):
            self.manager.start({"novel_id": "missing", "questionnaire_id": "missing", "character_id": "missing"})


if __name__ == "__main__":
    unittest.main()

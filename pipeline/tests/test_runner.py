from __future__ import annotations
import json, tempfile, unittest
from pathlib import Path
from pipeline import PipelineConfig, PipelineRunner

class Stub:
    def __init__(self, condition): self.condition, self.calls = condition, 0
    def refine_index_from_files(self, *_): self.calls += 1; return graph(self.condition)
    def design_from_files(self, *_): self.calls += 1; return graph(self.condition)
    def attach(self, *_): self.calls += 1; return graph(self.condition)

def graph(condition):
    return {"experimental_condition": condition, "measurement_model": {"opportunities": []}, "world_line": {"events": [], "plot_events": []}}

class PipelineRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); root = Path(self.temp.name)
        self.novel = root / "novel.txt"; self.novel.write_text("novel", encoding="utf-8")
        self.scale = root / "scale.json"; self.scale.write_text(json.dumps({"factors": []}), encoding="utf-8")
        self.index = root / "index.json"; self.index.write_text(json.dumps({"world_line": {"plot_events": []}}), encoding="utf-8")
        self.out = root / "out"
    def tearDown(self): self.temp.cleanup()
    def test_each_condition_routes_exclusively(self):
        for condition in ("nlp_agent", "nlp_only", "agent_only"):
            agents = {name: Stub(name) for name in ("nlp_agent", "nlp_only", "agent_only")}
            runner = PipelineRunner(agents["nlp_agent"], agents["nlp_only"], agents["agent_only"])
            cfg = PipelineConfig(condition=condition, novel_path=self.novel, questionnaire_path=self.scale, output_dir=self.out / condition, nlp_index_path=self.index, build_tree=False)
            result = runner.run(cfg)
            self.assertEqual(result["graph"]["pipeline_provenance"]["condition"], condition)
            self.assertEqual({name: stub.calls for name, stub in agents.items()}, {name: int(name == condition) for name in agents})
    def test_nlp_only_requires_index(self):
        with self.assertRaisesRegex(ValueError, "nlp_index_path"):
            PipelineConfig("nlp_only", self.novel, self.scale, self.out).validate()

if __name__ == "__main__": unittest.main()

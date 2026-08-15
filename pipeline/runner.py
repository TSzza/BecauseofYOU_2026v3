from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Any
from agent_only import AgentOnlyDesigner
from backend.designer import DesignerAgent
from nlp_only import AlignmentConfig, NLPOnlyMeasurementAligner
from plot_tree import SearchConfig
from controller import ControllerAgent, GameDatabase
from .config import PipelineConfig

class PipelineRunner:
    def __init__(self, nlp_agent=None, nlp_only=None, agent_only=None, controller_factory=None, progress_callback=None) -> None:
        self.nlp_agent = nlp_agent or DesignerAgent(progress_callback=progress_callback)
        self.nlp_only = nlp_only
        self.agent_only = agent_only or AgentOnlyDesigner()
        self.controller_factory = controller_factory or (lambda db, search: ControllerAgent(db, search=search))

    def run(self, config: PipelineConfig) -> dict[str, Any]:
        config.validate(); config.output_dir.mkdir(parents=True, exist_ok=True)
        questionnaire = json.loads(config.questionnaire_path.read_text(encoding="utf-8"))
        if config.condition == "nlp_agent":
            graph = self.nlp_agent.refine_index_from_files(
                config.novel_path, config.questionnaire_path, config.nlp_index_path, config.protagonist_id
            )
        elif config.condition == "nlp_only":
            index = json.loads(config.nlp_index_path.read_text(encoding="utf-8"))
            settings = {"minimum_score": .08, "opportunities_per_factor": 8, **config.nlp_only}
            aligner = self.nlp_only or NLPOnlyMeasurementAligner(AlignmentConfig(**settings))
            graph = aligner.attach(index, questionnaire)
        else:
            graph = self.agent_only.design_from_files(config.novel_path, config.questionnaire_path)
        graph["experimental_condition"] = config.condition
        graph["pipeline_provenance"] = self._provenance(config)
        graph_path = config.output_dir / "graph.json"
        result = {"condition": config.condition, "graph": graph, "graph_path": str(graph_path), "tree": None, "tree_path": None}
        if config.build_tree and not config.protagonist_id:
            result["character_selection"] = ControllerAgent.available_protagonists(graph)
            result["tree_status"] = "awaiting_protagonist_selection"
        elif config.build_tree:
            runtime_plan = graph.get("measurement_model", {}).get("runtime_plan", {})
            total_rounds = runtime_plan.get("total_rounds")
            item_count = len(graph.get("measurement_model", {}).get("coverage_plan", {}).get("required_item_ids", []))
            if not isinstance(total_rounds, int) or isinstance(total_rounds, bool) or total_rounds <= item_count:
                raise ValueError("Designer graph requires total_rounds greater than the source questionnaire item count")
            from plot_tree.builder import PlotTreeBuilder
            playable = PlotTreeBuilder._playable_plots(graph, config.protagonist_id, pack=False)
            if total_rounds > len(playable):
                raise ValueError(f"Designer planned {total_rounds} rounds but selected protagonist has only {len(playable)} playable anchors")
            playable_ids = {event_id for row in playable for event_id in [row.get("plot_event_id"), *row.get("member_world_event_ids", []), *row.get("packed_plot_event_ids", [])] if event_id}
            opportunities = graph.get("measurement_model", {}).get("opportunities", [])
            reachable_items = {str(item_id) for row in opportunities if set(row.get("linked_event_ids", [])) & playable_ids for item_id in row.get("source_item_ids", [])}
            required_items = {str(item_id) for item_id in graph.get("measurement_model", {}).get("coverage_plan", {}).get("required_item_ids", [])}
            # Opportunities remain globally source-grounded. A selected character
            # may perceive an event through the ordered world line even when NLP
            # did not assign that implicit subject a character_id; Controller's
            # viewpoint filter handles this at runtime. Keep the reachability
            # diagnostic in provenance instead of making it an impossible gate.
            graph.setdefault("runtime_diagnostics", {})["selected_protagonist_measurement_reachability"] = {
                "reachable_items": len(reachable_items), "required_items": len(required_items),
                "complete": reachable_items == required_items,
            }
            settings = {"max_depth": total_rounds, "initial_depth": 1, "branch_factor": 3, "beam_width": 4, **config.tree}
            settings["max_depth"] = total_rounds
            db = GameDatabase(config.output_dir / "game.sqlite3")
            controller = self.controller_factory(db, SearchConfig(**settings))
            tree = controller.plan_tree(graph, config.protagonist_id)
            tree_path = config.output_dir / "plot_tree.json"
            tree_path.write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")
            result.update(tree=tree, tree_path=str(tree_path), database_path=str(config.output_dir / "game.sqlite3"), tree_status="planned_for_selected_protagonist")
        graph_path.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    @staticmethod
    def _provenance(config: PipelineConfig) -> dict[str, Any]:
        novel = config.novel_path.read_bytes(); questionnaire = config.questionnaire_path.read_bytes()
        return {"schema_version": "pipeline-provenance-1.0", "condition": config.condition,
            "novel_sha256": hashlib.sha256(novel).hexdigest(), "questionnaire_sha256": hashlib.sha256(questionnaire).hexdigest(),
            "nlp_index_sha256": hashlib.sha256(config.nlp_index_path.read_bytes()).hexdigest() if config.nlp_index_path else None,
            "build_tree": config.build_tree}

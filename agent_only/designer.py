from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from backend import config
from backend.measurement_model import validate_measurement_design, build_measurement_model
from backend.model_gateway import ModelGateway
from backend.prompt_loader import PromptRepository


class AgentOnlyDesigner:
    """Build the same graph contract directly from novel + questionnaire, without NLP input."""

    def __init__(self, gateway: ModelGateway | None = None) -> None:
        self.gateway = gateway or ModelGateway()
        self.prompt = PromptRepository(config.PROMPT_DIR).load("agent_only_designer")
        self.last_model_result = None

    def design_from_files(self, novel_path: Path, questionnaire_path: Path) -> dict[str, Any]:
        novel_path, questionnaire_path = novel_path.resolve(), questionnaire_path.resolve()
        novel = novel_path.read_text(encoding="utf-8")
        questionnaire = json.loads(questionnaire_path.read_text(encoding="utf-8"))
        payload = {
            "condition": "agent_only", "source_provenance": {
                "source_name": novel_path.name, "sha256": hashlib.sha256(novel.encode("utf-8")).hexdigest(),
                "character_count": len(novel),
            }, "novel": novel, "questionnaire": questionnaire,
            "output_contract": self.output_contract(),
        }
        self.gateway.require_enabled()
        self.last_model_result = self.gateway.generate_json(self.prompt, payload)
        if not self.last_model_result.ok or not self.last_model_result.data:
            raise RuntimeError(f"agent-only Designer failed: {self.last_model_result.error}")
        return self.validate_and_normalize(self.last_model_result.data, novel, questionnaire)

    @staticmethod
    def output_contract() -> dict[str, Any]:
        return {
            "schema_version": "dual-index-designer-1.0", "world_profile": {},
            "world_line": {"events": [], "plot_events": [], "semantic_summary": {}, "affective_summary": {}},
            "character_profiles": [], "character_lines": [], "knowledge_graph": {},
            "measurement_design": {"dimension_designs": [], "opportunities": [], "validity_constraints": {}},
            "provenance": {"evidence_policy": "every event and opportunity cites source_spans"},
        }

    @classmethod
    def validate_and_normalize(cls, output: dict[str, Any], novel: str, questionnaire: dict[str, Any]) -> dict[str, Any]:
        required = {"schema_version", "world_profile", "world_line", "character_profiles", "character_lines", "knowledge_graph", "measurement_design"}
        if not isinstance(output, dict) or not required <= set(output):
            raise ValueError("agent-only output is missing graph contract fields")
        world = output["world_line"]
        if not isinstance(world.get("events"), list) or not isinstance(world.get("plot_events"), list) or not world["plot_events"]:
            raise ValueError("agent-only output must contain world and plot events")
        event_ids = {str(row.get("event_id")) for row in world["events"]}
        plot_ids = {str(row.get("plot_event_id")) for row in world["plot_events"]}
        if None in event_ids or None in plot_ids or len(event_ids) != len(world["events"]) or len(plot_ids) != len(world["plot_events"]):
            raise ValueError("event IDs must be unique")
        for row in world["events"]:
            span = row.get("source_span", {})
            if not isinstance(span.get("start"), int) or not isinstance(span.get("end"), int) or novel[span["start"]:span["end"]] != span.get("text"):
                raise ValueError(f"invalid event source span: {row.get('event_id')}")
        validate_measurement_design(output["measurement_design"], questionnaire, output)
        result = copy.deepcopy(output)
        result["measurement_model"] = build_measurement_model(output["measurement_design"], questionnaire)
        result["designer_refinement"] = {
            "prompt_version": 1, "status": "reviewed", "generator": "agent-only-designer",
            "fidelity_mode": "limited_adaptation", "source_sha256": hashlib.sha256(novel.encode("utf-8")).hexdigest(),
            "uses_nlp_index": False, "evidence_policy": "Agent output is accepted only with source spans and IDs.",
        }
        result["experimental_condition"] = "agent_only"
        return result

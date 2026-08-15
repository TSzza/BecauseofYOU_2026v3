from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from narrative_nlp.pipeline import NovelIndexer


class DesignerInputAdapter:
    """Build a bounded, evidence-preserving Designer input from novel + NLP + scale."""

    def __init__(self, max_plot_events: int = 220, max_characters: int = 48) -> None:
        self.max_plot_events = max_plot_events
        self.max_characters = max_characters

    def from_files(
        self,
        novel_path: Path,
        questionnaire_path: Path,
        nlp_index_path: Path | None = None,
    ) -> dict[str, Any]:
        novel_path = novel_path.resolve()
        questionnaire_path = questionnaire_path.resolve()
        novel = novel_path.read_text(encoding="utf-8")
        questionnaire = json.loads(questionnaire_path.read_text(encoding="utf-8"))
        if nlp_index_path:
            nlp_index = json.loads(nlp_index_path.resolve().read_text(encoding="utf-8"))
        else:
            nlp_index = NovelIndexer(source_id=novel_path.stem).index_text(novel)
        return self.prepare(
            novel=novel,
            nlp_index=nlp_index,
            questionnaire=questionnaire,
            source_name=novel_path.name,
            source_path=str(novel_path),
            nlp_index_path=str(nlp_index_path.resolve()) if nlp_index_path else None,
            questionnaire_path=str(questionnaire_path),
        )

    def prepare(
        self,
        novel: str,
        nlp_index: dict[str, Any],
        questionnaire: dict[str, Any],
        source_name: str = "novel.txt",
        source_path: str | None = None,
        nlp_index_path: str | None = None,
        questionnaire_path: str | None = None,
    ) -> dict[str, Any]:
        self._validate(novel, nlp_index, questionnaire)
        world_line = nlp_index["world_line"]
        events = world_line["events"]
        event_by_id = {event["event_id"]: event for event in events}
        selected_plots = self._select_plot_events(world_line.get("plot_events", []))
        plot_evidence = [self._plot_evidence(plot, event_by_id, novel) for plot in selected_plots]
        characters = sorted(
            nlp_index.get("character_profiles", []),
            key=lambda row: (-int(row.get("mention_count", 0)), str(row.get("character_id", ""))),
        )[: self.max_characters]
        semantic = world_line.get("semantic_summary", {})
        resolution = nlp_index.get("character_resolution", {})
        items = self._questionnaire_items(questionnaire)
        digest = hashlib.sha256(novel.encode("utf-8")).hexdigest()
        return {
            "input_contract": {
                "pipeline": "novel -> narrative_nlp v5 -> designer evidence revision -> limited adaptation",
                "novel_is_primary_authority": True,
                "nlp_is_candidate_evidence_not_ground_truth": True,
                "questionnaire_is_measurement_authority": True,
                "designer_may": [
                    "correct NLP candidates when contradicted by cited source text",
                    "complete missing semantic fields with cited evidence or explicit inference",
                    "compress, bridge, and lightly transpose source material for interaction",
                ],
                "designer_must_not": [
                    "change core character identity, motivation, relationship, causality, or theme without evidence",
                    "present an inference or adaptation as an extracted source fact",
                    "rewrite questionnaire construct meaning",
                    "invent major conflicts merely to carry measurement items",
                ],
            },
            "source_provenance": {
                "source_name": source_name,
                "source_path": source_path,
                "sha256": digest,
                "character_count": len(novel),
                "indexed_character_count": nlp_index.get("source", {}).get("character_count"),
                "nlp_schema_version": nlp_index.get("schema_version"),
                "nlp_index_path": nlp_index_path,
                "questionnaire_path": questionnaire_path,
            },
            "nlp_inventory": {
                "world_event_count": len(events),
                "plot_event_count": len(world_line.get("plot_events", [])),
                "character_count": len(nlp_index.get("character_profiles", [])),
                "selected_plot_event_count": len(plot_evidence),
                "selection_policy": "all when within budget; otherwise include endpoints and evenly stratified events",
            },
            "world_profile": nlp_index.get("world_profile", {}),
            "characters": characters,
            "character_resolution": {
                "canonical_alias_groups": resolution.get("canonical_alias_groups", []),
                "alias_candidates": resolution.get("alias_candidates", [])[:120],
                "title_alias_candidates": resolution.get("title_alias_candidates", [])[:120],
                "unnamed_role_chains": resolution.get("unnamed_role_chains", [])[:80],
            },
            "entity_registry": nlp_index.get("entity_registry", {}),
            "plot_evidence": plot_evidence,
            "semantic_candidates": {
                "worldview_assertions": semantic.get("worldview_assertions", [])[:160],
                "ecpe_candidates": semantic.get("ecpe_candidates", [])[:160],
            },
            "affective_summary": world_line.get("affective_summary", {}),
            "questionnaire": questionnaire,
            "measurement_inventory": {
                "item_count": len(items),
                "factor_count": len(questionnaire.get("factors", [])),
                "items": items,
            },
        }

    @staticmethod
    def _questionnaire_items(questionnaire: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "factor_id": factor.get("id"),
                "factor_name": factor.get("name"),
                "item_id": item.get("id"),
                "item_text": item.get("text"),
            }
            for factor in questionnaire.get("factors", [])
            for item in factor.get("items", [])
        ]

    def _select_plot_events(self, plots: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(plots) <= self.max_plot_events:
            return plots
        count = self.max_plot_events
        indices = {0, len(plots) - 1}
        indices.update(round(i * (len(plots) - 1) / (count - 1)) for i in range(count))
        return [plots[index] for index in sorted(indices)[:count]]

    @staticmethod
    def _plot_evidence(plot: dict[str, Any], event_by_id: dict[str, dict[str, Any]], novel: str) -> dict[str, Any]:
        members = [event_by_id[event_id] for event_id in plot.get("member_world_event_ids", []) if event_id in event_by_id]
        source_spans = plot.get("source_spans", [])
        excerpts = []
        for span in source_spans[:4]:
            start, end = int(span.get("start", 0)), int(span.get("end", 0))
            if 0 <= start < end <= len(novel):
                excerpts.append({"start": start, "end": end, "text": novel[start:end]})
        return {
            "plot_event_id": plot.get("plot_event_id"),
            "sequence": plot.get("sequence"),
            "member_world_event_ids": plot.get("member_world_event_ids", []),
            "raw_text": plot.get("raw_text", ""),
            "participants": plot.get("participants", []),
            "locations": plot.get("locations", []),
            "triggers": plot.get("triggers", []),
            "discourse_types": plot.get("discourse_types", []),
            "playability": plot.get("playability"),
            "eligible_for_plot_tree": plot.get("eligible_for_plot_tree"),
            "character_knowledge": plot.get("character_knowledge", []),
            "confidence": plot.get("confidence"),
            "llm_review_required": plot.get("llm_review_required"),
            "affective_context": plot.get("affective_context"),
            "source_excerpts": excerpts,
            "semantic_frames": [frame for event in members for frame in event.get("event", {}).get("semantic_frames", [])],
            "temporal_contexts": [event.get("time", {}).get("temporal_context", {}) for event in members],
            "coreference_candidates": [event.get("event", {}).get("coreference", {}) for event in members],
        }

    @staticmethod
    def _validate(novel: str, nlp_index: dict[str, Any], questionnaire: dict[str, Any]) -> None:
        if not novel.strip():
            raise ValueError("novel text is empty")
        world_line = nlp_index.get("world_line", {})
        if not isinstance(world_line.get("events"), list):
            raise ValueError("NLP index must contain world_line.events")
        semantic = world_line.get("semantic_summary", {})
        if not isinstance(semantic, dict) or not {"worldview_assertions", "ecpe_candidates"}.issubset(semantic):
            raise ValueError("NLP index is older than v5: semantic_summary worldview/ECPE fields are required")
        if world_line["events"] and "semantic_frames" not in world_line["events"][0].get("event", {}):
            raise ValueError("NLP index is older than v5: semantic event frames are required")
        spans = [event.get("source_span", {}) for event in nlp_index["world_line"]["events"]]
        for span in spans:
            start, end = span.get("start"), span.get("end")
            text = span.get("text")
            if not isinstance(start, int) or not isinstance(end, int) or not (0 <= start <= end <= len(novel)):
                raise ValueError("NLP index contains a source span outside the supplied novel")
            if novel[start:end] != text:
                raise ValueError("NLP index source span does not match the supplied novel")
        if not DesignerInputAdapter._questionnaire_items(questionnaire):
            raise ValueError("questionnaire contains no factor items")

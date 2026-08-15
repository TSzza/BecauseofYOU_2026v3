from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

from backend import config
from backend.designer_input import DesignerInputAdapter
from backend.model_gateway import ModelGateway
from backend.prompt_loader import PromptRepository
from backend.measurement_model import build_measurement_model, validate_measurement_design


QUESTIONNAIRE_PATH = config.DESIGN_DIR / "questionnaires" / "mssmhs.json"


class DesignerAgent:
    """Optimize a narrative_nlp v5 dual-index graph with cited LLM revisions."""

    def __init__(self, gateway: ModelGateway | None = None, progress_callback: Callable[[str, int, int], None] | None = None) -> None:
        self.gateway = gateway or ModelGateway()
        self.progress_callback = progress_callback
        self._narrative_unit_count = 0
        self.prompts = PromptRepository(config.PROMPT_DIR)
        self.last_model_result = None
        self.checkpoint_dir = config.DESIGN_DIR / "designer_checkpoints"

    def refine_index_from_files(
        self,
        novel_path: Path,
        questionnaire_path: Path = QUESTIONNAIRE_PATH,
        nlp_index_path: Path | None = None,
        protagonist_id: str | None = None,
    ) -> dict[str, Any]:
        novel_path = novel_path.resolve()
        questionnaire_path = questionnaire_path.resolve()
        novel = novel_path.read_text(encoding="utf-8")
        questionnaire = json.loads(questionnaire_path.read_text(encoding="utf-8"))
        if nlp_index_path:
            index_path = nlp_index_path.resolve()
            index = json.loads(index_path.read_text(encoding="utf-8"))
        else:
            index_path = None
            from narrative_nlp.pipeline import NovelIndexer
            index = NovelIndexer(novel_path.stem).index_text(novel)
        if not index.get("entity_registry"):
            from narrative_nlp.entity_registry import build_entity_registry
            index["entity_registry"] = build_entity_registry(index)
        from narrative_nlp.entity_registry import add_source_name_candidates
        index["entity_registry"] = add_source_name_candidates(index["entity_registry"], novel)
        # Keep the LLM review bounded; the complete NLP graph remains in the output.
        # A stratified evidence sample is enough to review discourse/playability
        # without producing a response too large for the model's JSON budget.
        bundle = DesignerInputAdapter(max_plot_events=80).prepare(
            novel, index, questionnaire,
            source_name=novel_path.name,
            source_path=str(novel_path),
            nlp_index_path=str(index_path) if index_path else None,
            questionnaire_path=str(questionnaire_path),
        )
        if protagonist_id:
            selected = next((row for row in index.get("character_profiles", []) if row.get("character_id") == protagonist_id), None)
            if not selected:
                raise ValueError(f"selected protagonist is absent from NLP index: {protagonist_id}")
            bundle["selected_protagonist"] = selected
            bundle["plot_evidence"] = self._protagonist_plot_evidence(index, novel, protagonist_id, 80)
            bundle["nlp_inventory"]["selected_plot_event_count"] = len(bundle["plot_evidence"])
            bundle["nlp_inventory"]["selection_policy"] = (
                "evenly stratified complete playable events from the selected protagonist line"
            )
        if config.MODEL_PROVIDER == "mock":
            return self._attach_metadata(index, bundle, "needs_llm_review", [])
        self.gateway.require_enabled()
        system_prompt = self.prompts.load("designer")
        narrative_contract = {key: value for key, value in self.refinement_contract().items() if key != "measurement_design"}
        narrative, narrative_errors = self._generate_narrative_batches(
            system_prompt, bundle, narrative_contract, index
        )
        if not narrative: raise RuntimeError(f"Designer narrative refinement failed after 3 attempts: {narrative_errors}")
        measurement, measurement_errors = self._generate_measurement_batches(
            system_prompt, bundle, questionnaire, index, protagonist_id
        )
        if not measurement: raise RuntimeError(f"Designer measurement design failed after 3 attempts: {measurement_errors}")
        if self.progress_callback:
            self.progress_callback("量表适配", self._narrative_unit_count + 1, self._narrative_unit_count + 1)
        plan = {**narrative,"measurement_design":measurement["measurement_design"]}
        optimized = self.apply_refinement_plan(index, plan, questionnaire)
        return self._attach_metadata(optimized, bundle, plan["status"], plan["revision_log"])

    def _generate_measurement_batches(
        self, system_prompt: str, bundle: dict[str, Any], questionnaire: dict[str, Any], index: dict[str, Any], protagonist_id: str | None = None
    ) -> tuple[dict[str, Any] | None, list[str]]:
        """Generate one complete construct at a time, then validate the merged scale."""
        factors = list(questionnaire.get("factors", []))
        if not factors:
            return None, ["questionnaire contains no factors"]
        merged_dimensions: list[dict[str, Any]] = []
        merged_opportunities: list[dict[str, Any]] = []
        merged_constraints = {key: [] for key in (
            "social_desirability", "reading_load", "game_skill", "narrative_familiarity",
            "consequence_transparency", "repeat_exposure",
        )}
        calculations: list[dict[str, Any]] = []
        all_errors: list[str] = []
        base_units = self._narrative_unit_count
        queue = [(factor_index, copy.deepcopy(factor)) for factor_index, factor in enumerate(factors, start=1)]
        total_batches = len(queue)
        completed_batches = 0
        self._narrative_unit_count = base_units + total_batches
        while queue:
            factor_index, factor = queue.pop(0)
            partial_questionnaire = {**questionnaire, "factors": [factor]}
            payload = {
                "stage": "designer_measurement", "mode": "design_measurement_model",
                "batch": {"factor_index": factor_index, "factor_count": len(factors), "factor_id": factor.get("id")},
                "source_bundle": {
                    "plot_evidence": bundle["plot_evidence"], "characters": bundle["characters"],
                    "questionnaire": partial_questionnaire,
                    "measurement_inventory": {
                        "item_count": len(factor.get("items", [])),
                        "factor_count": 1,
                    },
                    "round_planning_formula": self.round_planning_formula(
                        index, partial_questionnaire, len(bundle["plot_evidence"])
                    ),
                    "opportunity_budget": {
                        "required_item_ids": [item.get("id") for item in factor.get("items", [])],
                        "maximum_opportunities": len(factor.get("items", [])),
                        "rule": "Create exactly one independent opportunity for each source item. Never group multiple source items into one opportunity.",
                    },
                    "selected_protagonist": bundle.get("selected_protagonist"),
                    "protagonist_measurement_rule": (
                        "Every opportunity must be playable from the selected protagonist's viewpoint. Include the selected "
                        "character_id in linked_character_ids and cite only supplied events the protagonist can perceive or join."
                    ) if protagonist_id else None,
                },
                "output_contract": {"measurement_design": self.refinement_contract()["measurement_design"]},
            }
            result, errors = self._generate_validated(
                system_prompt, payload,
                lambda data, q=partial_questionnaire: self._valid_measurement_wrapper(
                    data, q, index, len(bundle["plot_evidence"]), protagonist_id,
                    self._evidence_ids(bundle["plot_evidence"]),
                ),
            )
            if result is None:
                items = list(factor.get("items", []))
                if self._is_output_length_error(errors) and len(items) > 1:
                    midpoint = len(items) // 2
                    left = {**copy.deepcopy(factor), "items": items[:midpoint]}
                    right = {**copy.deepcopy(factor), "items": items[midpoint:]}
                    queue[0:0] = [(factor_index, left), (factor_index, right)]
                    total_batches += 1
                    self._narrative_unit_count = base_units + total_batches
                    continue
                all_errors.extend(f"factor {factor.get('id')}: {error}" for error in errors)
                return None, all_errors
            design = result["measurement_design"]
            merged_dimensions.extend(design["dimension_designs"])
            merged_opportunities.extend(design["opportunities"])
            calculations.append(design["runtime_plan"]["calculation"])
            for key in merged_constraints:
                merged_constraints[key].extend(design["validity_constraints"].get(key, []))
            completed_batches += 1
            if self.progress_callback:
                self.progress_callback(
                    "量表因子适配", base_units + completed_batches,
                    self._narrative_unit_count + 1,
                )

        merged_dimensions = self._deduplicate_by_key(merged_dimensions, "factor_id")
        for number, opportunity in enumerate(merged_opportunities, start=1):
            opportunity["opportunity_id"] = f"MO_{number:03d}"
        calculation = copy.deepcopy(calculations[0])
        calculation["M"] = sum(len(factor.get("items", [])) for factor in factors)
        calculation["B"] = max(int(row.get("B", 0)) for row in calculations)
        merged_design = {
            "runtime_plan": {"total_rounds": 0, "rationale": "", "calculation": calculation},
            "dimension_designs": merged_dimensions,
            "opportunities": merged_opportunities,
            "validity_constraints": {key: self._deduplicate_records(rows) for key, rows in merged_constraints.items()},
        }
        try:
            self._materialize_round_formula(merged_design, questionnaire)
            validate_measurement_design(merged_design, questionnaire, index)
        except (TypeError, ValueError) as error:
            return None, [f"merged measurement design invalid: {error}"]
        return {"measurement_design": merged_design}, all_errors

    @staticmethod
    def _evidence_ids(rows: list[dict[str, Any]]) -> set[str]:
        return {
            str(value)
            for row in rows
            for value in [row.get("plot_event_id"), *row.get("member_world_event_ids", [])]
            if value
        }

    @staticmethod
    def _protagonist_plot_evidence(
        index: dict[str, Any], novel: str, protagonist_id: str, maximum: int
    ) -> list[dict[str, Any]]:
        from plot_tree.builder import PlotTreeBuilder

        playable = PlotTreeBuilder._playable_plots(index, protagonist_id, pack=False)
        if len(playable) < 2:
            raise ValueError(f"selected protagonist {protagonist_id} has insufficient playable evidence")
        adapter = DesignerInputAdapter(max_plot_events=maximum)
        selected = adapter._select_plot_events(playable)
        event_by_id = {
            row["event_id"]: row for row in index.get("world_line", {}).get("events", [])
            if row.get("event_id")
        }
        return [adapter._plot_evidence(row, event_by_id, novel) for row in selected]

    @staticmethod
    def _deduplicate_by_key(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
        seen: set[str] = set()
        result: list[dict[str, Any]] = []
        for row in rows:
            marker = str(row.get(key))
            if marker not in seen:
                seen.add(marker)
                result.append(row)
        return result

    def _generate_narrative_batches(
        self, system_prompt: str, bundle: dict[str, Any], contract: dict[str, Any], index: dict[str, Any],
        batch_size: int = 8,
    ) -> tuple[dict[str, Any] | None, list[str]]:
        """Review bounded narrative windows and merge their cited patches locally."""
        evidence = list(bundle.get("plot_evidence", []))
        batches = [evidence[offset : offset + batch_size] for offset in range(0, len(evidence), batch_size)] or [[]]
        queue = list(batches)
        completed_units = 0
        total_units = len(queue)
        self._narrative_unit_count = total_units
        merged = {
            "status": "reviewed", "revision_log": [],
            "adaptation_contract": {key: [] for key in ("immutable", "compressible", "reorderable", "extensible")},
        }
        all_errors: list[str] = []
        while queue:
            plot_batch = queue.pop(0)
            batch_index = completed_units + 1
            batch_bundle = {
                key: value for key, value in bundle.items()
                if key not in {"plot_evidence", "questionnaire", "measurement_inventory"}
            }
            batch_bundle["plot_evidence"] = plot_batch
            self._scope_batch_entities(batch_bundle, plot_batch)
            payload = {
                "stage": "designer_narrative", "mode": "refine_narrative_index",
                "batch": {"index": batch_index, "count": total_units, "independent_output": True},
                "source_bundle": batch_bundle, "output_contract": contract,
            }
            result, errors = self._generate_validated(
                system_prompt, payload, lambda data: self._validate_narrative_batch(data, index)
            )
            if result is None:
                if self._should_split_failed_batch(errors) and len(plot_batch) > 1:
                    midpoint = len(plot_batch) // 2
                    queue[0:0] = [plot_batch[:midpoint], plot_batch[midpoint:]]
                    total_units += 1
                    self._narrative_unit_count = total_units
                    continue
                all_errors.extend(f"batch {batch_index}/{total_units}: {error}" for error in errors)
                return None, all_errors
            completed_units += 1
            if self.progress_callback:
                self.progress_callback("叙事语义批次", completed_units, total_units + 1)
            if result.get("status") == "needs_review":
                merged["status"] = "needs_review"
            merged["revision_log"].extend(result.get("revision_log", []))
            for key in merged["adaptation_contract"]:
                merged["adaptation_contract"][key].extend(result.get("adaptation_contract", {}).get(key, []))
        merged["revision_log"] = self._deduplicate_records(merged["revision_log"])
        for key, rows in merged["adaptation_contract"].items():
            merged["adaptation_contract"][key] = self._deduplicate_records(rows)
        return merged, all_errors

    @staticmethod
    def _validate_narrative_batch(data: dict[str, Any], index: dict[str, Any]) -> bool:
        """Ignore evidence-free suggestions; retain strict validation for sourced patches."""
        if isinstance(data, dict) and isinstance(data.get("revision_log"), list):
            data["revision_log"] = [
                item for item in data["revision_log"]
                if not isinstance(item, dict) or item.get("evidence_ids") or item.get("source_spans")
            ]
        return DesignerAgent.require_valid_refinement_plan(data, index, None)

    @staticmethod
    def _scope_batch_entities(batch_bundle: dict[str, Any], plot_batch: list[dict[str, Any]]) -> None:
        """Send only entities evidenced by this narrative window."""
        text = "\n".join(
            str(value)
            for row in plot_batch
            for value in [row.get("raw_text", ""), *[x.get("text", "") for x in row.get("source_excerpts", [])]]
        )
        participant_ids = {
            str(value) for row in plot_batch for value in row.get("participants", []) if value
        }
        registry = batch_bundle.get("entity_registry", {})
        scoped_entities = []
        scoped_ids = set(participant_ids)
        for entity in registry.get("entities", []):
            forms = [entity.get("canonical_name"), *entity.get("allowed_surface_forms", []), *entity.get("ambiguous_forms", [])]
            if entity.get("entity_id") in participant_ids or any(
                isinstance(form, str) and len(form) >= 3 and re.search(rf"(?<![A-Za-z]){re.escape(form)}(?![A-Za-z])", text, re.I)
                for form in forms
            ):
                scoped_entities.append(entity)
                scoped_ids.add(str(entity.get("entity_id")))
        batch_bundle["entity_registry"] = {
            **registry,
            "entities": scoped_entities,
            "surface_index": {
                form: [entity_id for entity_id in ids if entity_id in scoped_ids]
                for form, ids in registry.get("surface_index", {}).items()
                if any(entity_id in scoped_ids for entity_id in ids)
            },
        }
        resolution = batch_bundle.get("character_resolution", {})
        batch_bundle["character_resolution"] = {
            key: [row for row in resolution.get(key, []) if DesignerAgent._resolution_row_relevant(row, scoped_ids, text)]
            for key in ("canonical_alias_groups", "alias_candidates", "title_alias_candidates", "unnamed_role_chains")
        }

    @staticmethod
    def _resolution_row_relevant(row: dict[str, Any], entity_ids: set[str], text: str) -> bool:
        if any(str(value) in entity_ids for key, value in row.items() if key.endswith("_id") and value):
            return True
        forms = [row.get(key) for key in ("surface", "alias", "title", "role", "name")]
        return any(isinstance(form, str) and len(form) >= 3 and form.lower() in text.lower() for form in forms)

    @staticmethod
    def _is_output_length_error(errors: list[str]) -> bool:
        # A repair attempt may first report malformed/incomplete JSON and then
        # hit the same deterministic output ceiling. The final truncation is
        # sufficient evidence that this payload must be subdivided.
        return bool(errors) and "truncated at token limit" in errors[-1]

    @staticmethod
    def _should_split_failed_batch(errors: list[str]) -> bool:
        """Treat repeated near-ceiling malformed JSON as implicit truncation."""
        if DesignerAgent._is_output_length_error(errors):
            return True
        if len(errors) < 3:
            return False
        positions = []
        for error in errors[-3:]:
            match = re.search(r"char (\d+)", error)
            if "invalid model response" not in error or not match:
                return False
            positions.append(int(match.group(1)))
        return min(positions) >= 40000 and max(positions) - min(positions) <= 8000

    @staticmethod
    def _deduplicate_records(rows: list[Any]) -> list[Any]:
        seen: set[str] = set()
        result: list[Any] = []
        for row in rows:
            marker = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if marker not in seen:
                seen.add(marker)
                result.append(row)
        return result

    def _generate_validated(self, system_prompt: str, payload: dict[str, Any], validator) -> tuple[dict[str, Any] | None,list[str]]:
        cache_key = hashlib.sha256(json.dumps(
            {"prompt": system_prompt, "payload": payload}, ensure_ascii=False,
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        checkpoint = self.checkpoint_dir / f"{cache_key}.json"
        use_checkpoint = isinstance(self.gateway, ModelGateway)
        if use_checkpoint and checkpoint.exists():
            try:
                cached = json.loads(checkpoint.read_text(encoding="utf-8"))
                if validator(cached):
                    return cached, []
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                pass
        errors=[]
        for attempt in range(1,4):
            request=dict(payload)
            if errors: request["repair"]={"attempt":attempt,"previous_errors":errors[-1:],"instruction":"Regenerate the complete JSON object for this mode only. Fix syntax and contract violations. No prose."}
            self.last_model_result=self.gateway.generate_json(system_prompt,request)
            if self.last_model_result.data:
                try:
                    if validator(self.last_model_result.data):
                        if use_checkpoint:
                            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                        else:
                            return self.last_model_result.data, errors
                        temporary = checkpoint.with_suffix(".tmp")
                        temporary.write_text(json.dumps(self.last_model_result.data, ensure_ascii=False), encoding="utf-8")
                        temporary.replace(checkpoint)
                        return self.last_model_result.data,errors
                    errors.append(f"{payload.get('mode')} schema validation failed; returned root fields: {sorted(self.last_model_result.data)}")
                except (TypeError,ValueError) as error:
                    errors.append(f"{payload.get('mode')} validation error: {type(error).__name__}: {error}; returned root fields: {sorted(self.last_model_result.data)}")
            else:
                errors.append(self.last_model_result.error or "model returned no JSON object")
                if self._is_output_length_error(errors[-1:]):
                    break
        return None,errors

    @staticmethod
    def _valid_measurement_wrapper(data: dict[str,Any], questionnaire: dict[str,Any], index: dict[str,Any], planning_anchor_count: int | None = None, protagonist_id: str | None = None, allowed_evidence_ids: set[str] | None = None) -> bool:
        if set(data)!={"measurement_design"}: raise ValueError("root must contain only measurement_design")
        DesignerAgent._materialize_round_formula(data["measurement_design"], questionnaire)
        design = data["measurement_design"]
        validate_measurement_design(design,questionnaire,index)
        item_ids = {str(item["id"]) for factor in questionnaire.get("factors", []) for item in factor.get("items", [])}
        if len(design.get("opportunities", [])) > len(item_ids):
            raise ValueError("measurement batch exceeds one opportunity per source item")
        if len(design.get("opportunities", [])) != len(item_ids):
            raise ValueError("measurement batch must create exactly one opportunity per source item")
        if any(len(row.get("source_item_ids", [])) != 1 for row in design.get("opportunities", [])):
            raise ValueError("each measurement opportunity must carry exactly one source item")
        if protagonist_id:
            for row in design.get("opportunities", []):
                if protagonist_id not in {str(value) for value in row.get("linked_character_ids", [])}:
                    raise ValueError("measurement opportunity is not linked to the selected protagonist")
                cited = {str(value) for value in row.get("linked_event_ids", [])}
                if not cited or allowed_evidence_ids is None or not cited <= allowed_evidence_ids:
                    raise ValueError("measurement opportunity cites evidence outside the selected protagonist input")
        mapped = [str(item) for row in design.get("opportunities", []) for item in row.get("source_item_ids", [])]
        if set(mapped) != item_ids or len(mapped) != len(set(mapped)):
            raise ValueError("each source item must be mapped exactly once within its measurement batch")
        eligible_count = planning_anchor_count
        if eligible_count is None:
            eligible_count = sum(design.get("runtime_plan", {}).get("calculation", {}).get("category_counts", {}).values())
        counts = design.get("runtime_plan", {}).get("calculation", {}).get("category_counts", {})
        if sum(counts.values()) != eligible_count:
            raise ValueError(
                f"category_counts must classify exactly the {eligible_count} eligible plot anchors; got {sum(counts.values())}"
            )
        return True

    @staticmethod
    def _materialize_round_formula(design: dict[str, Any], questionnaire: dict[str, Any]) -> None:
        """Execute deterministic arithmetic after Designer semantic judgments."""
        plan = design.get("runtime_plan", {})
        calculation = plan.get("calculation", {})
        counts = calculation.get("category_counts", {})
        weights = {
            "background_or_bridge": 0.5,
            "ordinary_action": 1.0,
            "relationship_or_measurement": 1.25,
            "conflict_or_turning_point": 1.5,
            "climax_or_ending": 2.0,
        }
        if set(counts) != set(weights) or any(not isinstance(value, int) or value < 0 for value in counts.values()):
            raise ValueError("Designer must provide non-negative integer category_counts")
        load = calculation.get("L")
        measurement_rounds = calculation.get("M")
        bridge_rounds = calculation.get("B")
        if not isinstance(load, (int, float)) or not 1.5 <= load <= 3.0 or not all(isinstance(value, int) and value >= 0 for value in (measurement_rounds, bridge_rounds)):
            raise ValueError("Designer must provide valid L, M, and B")
        reach = measurement_rounds + bridge_rounds
        question_count = sum(len(row.get("items", [])) for row in questionnaire.get("factors", []))
        weighted = sum(counts[key] * weights[key] for key in weights)
        questionnaire_candidate = question_count + 1
        narrative_candidate = math.ceil(weighted / load)
        total = max(questionnaire_candidate, narrative_candidate, reach)
        calculation.update({
            "Q": question_count, "weights": weights, "W": weighted, "R": reach,
            "questionnaire_candidate": questionnaire_candidate,
            "narrative_candidate": narrative_candidate, "total_rounds": total,
        })
        plan["total_rounds"] = total
        plan["rationale"] = (
            f"Designer将可玩锚点互斥分类为{counts}，固定权重为{weights}，"
            f"得到W={weighted}；Designer依据当前小说语义密度选择L={load}，"
            f"因此ceil(W/L)={narrative_candidate}。原问卷Q={question_count}，Q+1={questionnaire_candidate}；"
            f"Designer规划独立测量轮M={measurement_rounds}、纯叙事间隔轮B={bridge_rounds}，R=M+B={reach}。"
            f"代入total_rounds=max({questionnaire_candidate}, {narrative_candidate}, {reach})={total}。"
        )

    @staticmethod
    def refinement_contract() -> dict[str, Any]:
        return {
            "status": "reviewed|needs_review",
            "revision_log": [{
                "target_type": "event|plot_event|character|character_line|worldview|ecpe|measurement_opportunity|entity_registry|alias_relation|role_coreference",
                "target_id": "existing id or NEW_*",
                "operation": "correct|complete|link|annotate|adapt",
                "patch": {}, "evidence_ids": [], "source_spans": [],
                "fill_mode": "extract|summarize|infer|adapt|unresolved",
                "confidence": 0.0, "requires_review": True, "rationale": "",
            }],
            "adaptation_contract": {"immutable": [], "compressible": [], "reorderable": [], "extensible": []},
            "measurement_design": {
                "runtime_plan": {"total_rounds": "Designer formula result", "rationale": "novel-specific calculation explanation", "calculation": {"Q": 0, "category_counts": {}, "weights": {}, "W": 0.0, "L": 0.0, "M": 0, "B": 0, "R": 0, "questionnaire_candidate": 0, "narrative_candidate": 0, "total_rounds": 0}},
                "dimension_designs": [{
                    "factor_id": "questionnaire factor ID", "construct_definition": "semantic construct",
                    "behavioral_indicators": [], "eligible_contexts": [], "exclusion_conditions": [], "contamination_risks": [],
                }],
                "opportunities": [{
                    "opportunity_id": "MO_*", "target_factor_ids": [], "source_item_ids": [],
                    "linked_event_ids": [], "linked_character_ids": [], "observable_behavior": [],
                    "elicitation_conditions": {}, "exclusion_conditions": [], "contamination_risks": [],
                    "evidence_ids": [], "source_spans": [], "confidence": 0.0, "requires_review": True,
                }],
                "validity_constraints": {
                    "social_desirability": [], "reading_load": [], "game_skill": [], "narrative_familiarity": [],
                    "consequence_transparency": [], "repeat_exposure": [],
                },
            },
        }

    @staticmethod
    def round_planning_formula(index: dict[str, Any], questionnaire: dict[str, Any], planning_anchor_count: int | None = None) -> dict[str, Any]:
        plots = index.get("world_line", {}).get("plot_events", [])
        eligible = [row for row in plots if row.get("eligible_for_plot_tree", True) and row.get("playability", "scene_event") != "context_only"]
        question_count = sum(len(row.get("items", [])) for row in questionnaire.get("factors", []))
        return {
            "formula": "total_rounds = max(Q + 1, ceil(W / L), R)",
            "Q": question_count,
            "eligible_anchor_count": planning_anchor_count if planning_anchor_count is not None else len(eligible),
            "anchor_scope": "the stratified plot_event evidence set supplied to this Designer run; classify each supplied anchor exactly once",
            "W_instruction": "Classify every eligible anchor by narrative function and sum weights: background_or_bridge=0.5, ordinary_action=1.0, relationship_or_measurement=1.25, conflict_or_turning_point=1.5, climax_or_ending=2.0.",
            "L_instruction": "Choose L from 1.5 to 3.0 as the maximum weighted load one round can carry without merging setup, consequence, and the next decision incoherently. Justify L from this novel's prose density and scene complexity.",
            "R_instruction": "Calculate R=M+B. M is the minimum number of independently elicited measurement decision rounds needed for all questionnaire items; B is the minimum count of pure-narrative separator rounds needed to prevent back-to-back measurement contamination. Raw source-anchor position is never a round count because Controller packs the complete timeline into the chosen rounds.",
            "output_rule": "Designer must compute W, choose and justify L, compute R, substitute all values into the formula, and state the arithmetic in runtime_plan.rationale. Never copy a fixed round interval or a developer-provided final number.",
        }

    @staticmethod
    def validate_refinement_plan(plan: dict[str, Any], index: dict[str, Any], questionnaire: dict[str, Any] | None = None) -> bool:
        try:
            DesignerAgent.require_valid_refinement_plan(plan, index, questionnaire)
            return True
        except (TypeError, ValueError):
            return False

    @staticmethod
    def require_valid_refinement_plan(plan: dict[str, Any], index: dict[str, Any], questionnaire: dict[str, Any] | None = None) -> bool:
        if plan.get("status") not in {"reviewed", "needs_review"} or not isinstance(plan.get("revision_log"), list):
            raise ValueError("root.status or root.revision_log is invalid")
        ids = {row.get("event_id") for row in index.get("world_line", {}).get("events", [])}
        ids |= {row.get("plot_event_id") for row in index.get("world_line", {}).get("plot_events", [])}
        ids |= {row.get("character_id") for row in index.get("character_profiles", [])}
        ids |= {row.get("assertion_id") for row in index.get("world_line", {}).get("semantic_summary", {}).get("worldview_assertions", [])}
        ids |= {row.get("entity_id") for row in index.get("entity_registry", {}).get("entities", [])}
        resolution = index.get("character_resolution", {})
        ids |= {row.get("local_entity_id") for row in resolution.get("unnamed_role_chains", [])}
        for rows in (resolution.get("alias_candidates", []), resolution.get("title_alias_candidates", [])):
            for row in rows:
                for key in ("character_id", "canonical_character_id", "entity_id", "left_id", "right_id"):
                    if row.get(key):
                        ids.add(row[key])
        for position, item in enumerate(plan["revision_log"]):
            path = f"revision_log[{position}]"
            if not isinstance(item, dict) or not isinstance(item.get("patch"), dict):
                raise ValueError(f"{path}.patch must be an object")
            if not str(item.get("target_id", "")).startswith("NEW_") and item.get("target_id") not in ids:
                raise ValueError(f"{path}.target_id {item.get('target_id')!r} is not an existing ID or NEW_*")
            if item.get("fill_mode") not in {"extract", "summarize", "infer", "adapt", "unresolved"}:
                raise ValueError(f"{path}.fill_mode is invalid")
            if not isinstance(item.get("evidence_ids"), list) or not isinstance(item.get("source_spans"), list):
                raise ValueError(f"{path}.evidence_ids and source_spans must be arrays")
            confidence = item.get("confidence")
            if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
                raise ValueError(f"{path}.confidence must be in [0,1]")
            if item["fill_mode"] in {"infer", "adapt", "unresolved"} and item.get("requires_review") is not True:
                raise ValueError(f"{path}.requires_review must be true for {item['fill_mode']}")
            if not item["evidence_ids"] and not item["source_spans"]:
                raise ValueError(f"{path} must cite evidence_ids or source_spans")
        if not isinstance(plan.get("adaptation_contract"), dict):
            raise ValueError("adaptation_contract must be an object")
        if questionnaire is not None:
            try:
                validate_measurement_design(plan.get("measurement_design"), questionnaire, index)
            except (TypeError, ValueError):
                raise
        return True

    @staticmethod
    def apply_refinement_plan(index: dict[str, Any], plan: dict[str, Any], questionnaire: dict[str, Any] | None = None) -> dict[str, Any]:
        result = copy.deepcopy(index)
        from narrative_nlp.entity_registry import apply_entity_revisions, build_entity_registry
        registry = result.get("entity_registry") or build_entity_registry(result)
        result["entity_registry"] = apply_entity_revisions(registry, plan.get("revision_log", []))
        targets: dict[str, dict[str, Any]] = {}
        for rows in (
            result.get("world_line", {}).get("events", []),
            result.get("world_line", {}).get("plot_events", []),
            result.get("character_profiles", []),
            result.get("world_line", {}).get("semantic_summary", {}).get("worldview_assertions", []),
        ):
            for row in rows:
                key = row.get("event_id") or row.get("plot_event_id") or row.get("character_id") or row.get("assertion_id")
                if key:
                    targets[key] = row
        new_candidates = []
        for item in plan["revision_log"]:
            target = targets.get(item["target_id"])
            revision = {key: item.get(key) for key in ("operation", "patch", "evidence_ids", "source_spans", "fill_mode", "confidence", "requires_review", "rationale")}
            if target is None:
                new_candidates.append({"candidate_id": item["target_id"], "target_type": item.get("target_type"), **revision})
                continue
            target.setdefault("designer_revision", []).append(revision)
            target.setdefault("designer_fields", {}).update(item["patch"])
            for field in ("discourse_type", "playability", "eligible_for_plot_tree", "character_knowledge"):
                if field in item["patch"]:
                    target[field] = copy.deepcopy(item["patch"][field])
        summary = result.setdefault("world_line", {}).setdefault("designer_semantic_summary", {})
        summary["adaptation_contract"] = plan["adaptation_contract"]
        summary["new_candidates"] = new_candidates
        if questionnaire is not None:
            result["measurement_model"] = build_measurement_model(plan["measurement_design"], questionnaire)
        return result

    @staticmethod
    def _attach_metadata(index: dict[str, Any], bundle: dict[str, Any], status: str, revisions: list[dict[str, Any]]) -> dict[str, Any]:
        result = copy.deepcopy(index)
        result["designer_refinement"] = {
            "prompt_version": 5,
            "status": status,
            "generator": "designer-agent-llm" if config.MODEL_PROVIDER != "mock" else "designer-agent-pending",
            "source_sha256": bundle["source_provenance"]["sha256"],
            "revision_count": len(revisions),
            "revision_log": revisions,
            "fidelity_mode": "limited_adaptation",
            "evidence_policy": "Designer fields are namespaced and cited; original NLP evidence is retained.",
        }
        result.setdefault("world_line", {}).setdefault("designer_semantic_summary", {})["measurement_item_count"] = bundle["measurement_inventory"]["item_count"]
        return result

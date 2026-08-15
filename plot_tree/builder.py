from __future__ import annotations
import copy
import itertools
import json
from difflib import SequenceMatcher
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import re
from backend.model_gateway import ModelGateway
from .models import apply_state_delta, state_signature
from .validation import validate_plot_tree

SCORES = ("source_fidelity", "causal_validity", "state_consistency", "player_agency", "narrative_continuity", "measurement_validity", "branch_diversity")
HARD_SCORES = ("source_fidelity", "causal_validity", "state_consistency")

@dataclass(frozen=True)
class SearchConfig:
    max_depth: int = 3
    initial_depth: int = 1
    branch_factor: int = 3
    beam_width: int = 4
    evidence_window: int = 5
    minimum_hard_score: float = .7
    defer_semantic_evaluation: bool = False
    def __post_init__(self) -> None:
        if min(self.max_depth, self.initial_depth, self.branch_factor, self.beam_width, self.evidence_window) < 1: raise ValueError("search settings must be positive")
        if self.initial_depth > self.max_depth: raise ValueError("initial_depth cannot exceed max_depth")
        if not 0 <= self.minimum_hard_score <= 1: raise ValueError("minimum_hard_score must be in [0,1]")

class PlotTreeBuilder:
    """Shared ToT search over any normalized experimental-condition graph."""
    def __init__(self, gateway: ModelGateway | None = None, search: SearchConfig | None = None, prompt: str | None = None) -> None:
        self.gateway, self.search = gateway or ModelGateway(), search or SearchConfig()
        if not prompt: raise ValueError("structural search requires the Controller prompt")
        self.prompt = prompt
        self.trace: list[dict[str, Any]] = []

    def build(self, index: dict[str, Any], protagonist_id: str | None = None) -> dict[str, Any]:
        provenance = index.get("pipeline_provenance")
        condition = index.get("experimental_condition")
        if condition not in {"nlp_agent", "nlp_only", "agent_only"} or not isinstance(provenance, dict) or provenance.get("condition") != condition:
            raise ValueError("normalized pipeline graph with matching condition provenance required")
        if not isinstance(index.get("measurement_model"), dict): raise ValueError("normalized graph requires measurement_model")
        self.gateway.require_enabled()
        root = self._node("N000000", None, None, 0, self._root_state(index, protagonist_id), [], "frontier")
        nodes, edges, frontier, ni, ei = [root], [], [root], 1, 1
        plots = self._playable_plots(index, protagonist_id)
        measurement_opportunities = index.get("measurement_model", {}).get("opportunities", [])
        for depth in range(self.search.initial_depth):
            candidates = []
            for parent in frontier:
                evidence = copy.deepcopy(plots[parent["state"].get("plot_cursor", 0):][:1])
                evidence_ids = {x.get("plot_event_id") for x in evidence} | {eid for x in evidence for eid in x.get("member_world_event_ids", [])} | {eid for x in evidence for eid in x.get("packed_plot_event_ids", [])}
                relevant_measurements = [row for row in measurement_opportunities if set(row.get("linked_event_ids", [])) & evidence_ids]
                proposal_payload = {"state_node": self._model_state_node(parent), "evidence_window": evidence, "branch_factor": self.search.branch_factor,
                    "plot_cursor_contract": {"current": parent["state"].get("plot_cursor", 0), "allowed_next": [parent["state"].get("plot_cursor", 0) + 1], "unit": "playable_anchor_array_offset"},
                    "measurement_opportunities": relevant_measurements,
                    "adaptation_contract": index.get("world_line", {}).get("designer_semantic_summary", {}).get("adaptation_contract", {})}
                proposed = self._propose_candidates(proposal_payload, evidence, relevant_measurements,
                    parent["state"].get("plot_cursor", 0), parent.get("source_plot_event_ids", []))
                for item in proposed:
                    self._validate_candidate(item, evidence, relevant_measurements, parent["state"].get("plot_cursor", 0), parent.get("source_plot_event_ids", []))
                    eid, nid = f"E{ei:06d}", f"N{ni:06d}"; ei += 1; ni += 1
                    edge = {"edge_id": eid, "source_node_id": parent["node_id"], "target_node_id": nid, "choice": item["choice"],
                        "preconditions": item["preconditions"], "state_delta": item["state_delta"], "delayed_effects": item.get("delayed_effects", []),
                        "source_evidence_ids": item["source_evidence_ids"], "source_spans": item.get("source_spans", []),
                        "continuity_evidence": self._continuity_evidence(item, evidence),
                        "anchor_raw_text": evidence[0].get("raw_text", "") if evidence else "",
                        "source_context": evidence[0].get("source_context", "") if evidence else "",
                        "decision_context": evidence[0].get("decision_context", "") if evidence else "",
                        "adaptation_mode": item["adaptation_mode"], "measurement_opportunity_ids": item.get("measurement_opportunity_ids", [])}
                    child = self._node(nid, parent["node_id"], eid, depth + 1, apply_state_delta(parent["state"], item["state_delta"]), item["source_evidence_ids"], "candidate")
                    candidates.append((edge, child))
            if not candidates: break
            by_node = self._evaluate_candidates(depth + 1, candidates)
            for _, child in candidates:
                score = self._score(by_node.get(child["node_id"]), child["node_id"], self.search.minimum_hard_score)
                child.update(score)
            selected = []
            for edge, child in sorted(candidates, key=lambda x: x[1]["score"], reverse=True):
                if child["semantic_review_status"] == "rejected": continue
                child["status"] = "expandable" if depth + 1 < self.search.max_depth else "terminal"; selected.append((edge, child))
                if len(selected) >= self.search.beam_width: break
            minimum = min(2, self.search.branch_factor, len(candidates))
            if len(selected) < minimum:
                already = {child["node_id"] for _, child in selected}
                for edge, child in sorted(candidates, key=lambda x: x[1]["score"], reverse=True):
                    if child["node_id"] in already:
                        continue
                    child["semantic_review_status"] = "pending"
                    child["hard_constraints_passed"] = None
                    child["selection_override"] = "minimum_playable_branching"
                    child["status"] = "expandable" if depth + 1 < self.search.max_depth else "terminal"
                    selected.append((edge, child)); already.add(child["node_id"])
                    if len(selected) >= minimum:
                        break
            self.trace.append({"depth": depth + 1, "candidate_node_ids": [n["node_id"] for _, n in candidates], "selected_node_ids": [n["node_id"] for _, n in selected]})
            if not selected: break
            edges.extend(e for e, _ in selected); nodes.extend(n for _, n in selected); frontier = [n for _, n in selected]
        tree = {"schema_version": "plot-tree-1.0", "generator": "llm-tot-tree-builder", "source_condition": condition,
            "source_designer_prompt_version": index.get("designer_refinement", {}).get("prompt_version"),
            "root_node_id": root["node_id"], "nodes": nodes, "edges": edges, "search": {**self.search.__dict__, "strategy": "propose-evaluate-greedy-beam"}, "search_trace": self.trace}
        validate_plot_tree(tree, index); return tree

    def expand_node(self, tree: dict[str, Any], index: dict[str, Any], node_id: str) -> dict[str, Any]:
        """Expand only the active play path by one level."""
        parent = next((n for n in tree.get("nodes", []) if n.get("node_id") == node_id), None)
        if parent is None: raise ValueError("unknown expansion node")
        if any(e.get("source_node_id") == node_id for e in tree.get("edges", [])): return tree
        if parent.get("depth", 0) >= self.search.max_depth:
            parent["status"] = "terminal"; return tree
        protagonist_id = parent.get("state", {}).get("protagonist_id")
        plots = self._playable_plots(index, protagonist_id)
        cursor = parent["state"].get("plot_cursor", 0)
        evidence = copy.deepcopy(plots[cursor:][:1])
        if not evidence: parent["status"] = "terminal"; return tree
        evidence_ids = {x.get("plot_event_id") for x in evidence} | {eid for x in evidence for eid in x.get("member_world_event_ids", [])} | {eid for x in evidence for eid in x.get("packed_plot_event_ids", [])}
        measurements = [row for row in index.get("measurement_model", {}).get("opportunities", []) if set(row.get("linked_event_ids", [])) & evidence_ids]
        proposal_payload = {"state_node": self._model_state_node(parent), "evidence_window": evidence, "branch_factor": self.search.branch_factor,
            "plot_cursor_contract": {"current": cursor, "allowed_next": [cursor + 1], "unit": "playable_anchor_array_offset"},
            "measurement_opportunities": measurements, "adaptation_contract": index.get("world_line", {}).get("designer_semantic_summary", {}).get("adaptation_contract", {})}
        proposed = self._propose_candidates(proposal_payload, evidence, measurements, cursor, parent.get("source_plot_event_ids", []))
        next_node = max((int(n["node_id"][1:]) for n in tree["nodes"]), default=-1) + 1
        next_edge = max((int(e["edge_id"][1:]) for e in tree["edges"]), default=0) + 1
        candidates = []
        for item in proposed:
            self._validate_candidate(item, evidence, measurements, cursor, parent.get("source_plot_event_ids", []))
            eid, nid = f"E{next_edge:06d}", f"N{next_node:06d}"; next_edge += 1; next_node += 1
            edge = {"edge_id":eid,"source_node_id":node_id,"target_node_id":nid,"choice":item["choice"],"preconditions":item["preconditions"],
                "state_delta":item["state_delta"],"delayed_effects":item.get("delayed_effects",[]),"source_evidence_ids":item["source_evidence_ids"],
                "source_spans":item.get("source_spans",[]),"continuity_evidence":self._continuity_evidence(item,evidence),
                "anchor_raw_text":evidence[0].get("raw_text","") if evidence else "",
                "source_context":evidence[0].get("source_context","") if evidence else "",
                "decision_context":evidence[0].get("decision_context","") if evidence else "",
                "adaptation_mode":item["adaptation_mode"],"measurement_opportunity_ids":item.get("measurement_opportunity_ids",[])}
            child = self._node(nid,node_id,eid,parent["depth"]+1,apply_state_delta(parent["state"],item["state_delta"]),item["source_evidence_ids"],"candidate")
            candidates.append((edge,child))
        by_node = {} if self.search.defer_semantic_evaluation else self._evaluate_candidates(parent["depth"]+1,candidates)
        selected=[]
        for edge,child in candidates:
            child.update(self._score(by_node.get(child["node_id"]),child["node_id"],self.search.minimum_hard_score))
            if child["semantic_review_status"] != "rejected": selected.append((edge,child))
        selected=sorted(selected,key=lambda x:x[1]["score"],reverse=True)[:self.search.beam_width]
        minimum = min(2, self.search.branch_factor, len(candidates))
        if len(selected) < minimum:
            already = {child["node_id"] for _, child in selected}
            for edge, child in sorted(candidates, key=lambda x:x[1]["score"], reverse=True):
                if child["node_id"] in already:
                    continue
                child["semantic_review_status"] = "pending"
                child["hard_constraints_passed"] = None
                child["selection_override"] = "minimum_playable_branching"
                selected.append((edge, child)); already.add(child["node_id"])
                if len(selected) >= minimum:
                    break
        if not selected: raise ValueError("Controller rejected every expansion candidate")
        final_depth=parent["depth"]+1
        for _,child in selected: child["status"]="terminal" if final_depth >= self.search.max_depth else "expandable"
        parent["status"]="expanded"; tree["edges"].extend(e for e,_ in selected); tree["nodes"].extend(n for _,n in selected)
        tree.setdefault("search_trace",[]).append({"depth":final_depth,"expanded_from":node_id,"candidate_node_ids":[n["node_id"] for _,n in candidates],"selected_node_ids":[n["node_id"] for _,n in selected]})
        validate_plot_tree(tree,index); return tree

    def _call(self, stage: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = {"stage": stage, **payload}
        attempts = 3 if stage == "propose" else 1
        last_error = None
        for attempt in range(1, attempts + 1):
            if attempt > 1:
                request["repair"] = {"instruction": "上一次响应不是合法 JSON。只返回完整 JSON，不要 Markdown，不要解释，确保所有字符串和数组闭合。"}
            result = self.gateway.generate_json(self.prompt, request)
            if result.ok and result.data:
                return result.data
            last_error = result.error
        raise RuntimeError(f"plot-tree {stage} failed: {last_error}")

    def _evaluate_candidates(self, depth: int, candidates: list[tuple[dict[str,Any],dict[str,Any]]]) -> dict[str,dict[str,Any]]:
        required={node["node_id"] for _,node in candidates}; by_node={}
        for attempt in range(1,4):
            missing=required-set(by_node)
            payload={"depth":depth,"candidates":[{"edge":self._model_edge(edge),"child_node":self._model_state_node(node)} for edge,node in candidates if node["node_id"] in missing],"score_dimensions":list(SCORES),"hard_constraints":list(HARD_SCORES)}
            if attempt>1: payload["repair"]={"missing_node_ids":sorted(missing),"instruction":"Return one complete evaluation for every listed node_id with all seven score dimensions."}
            try:
                result=self._call("evaluate",payload)
            except RuntimeError as error:
                self.trace.append({
                    "depth": depth,
                    "stage": "evaluate",
                    "attempt": attempt,
                    "status": "invalid_response",
                    "error": str(error),
                    "missing_node_ids": sorted(missing),
                })
                continue
            for item in result.get("evaluations",[]):
                node_id=item.get("node_id") if isinstance(item,dict) else None
                if node_id in required and self._valid_evaluation(item,node_id): by_node[node_id]=item
            if required<=set(by_node): break
        return by_node

    def _propose_candidates(self, payload: dict[str, Any], evidence: list[dict[str, Any]], measurements: list[dict[str, Any]], cursor: int, current_evidence_ids: list[str]) -> list[dict[str, Any]]:
        minimum = min(2, self.search.branch_factor)
        errors = []
        previous_candidates: list[dict[str, Any]] | None = None
        valid_pool: list[dict[str, Any]] = []
        for attempt in range(1, 6):
            request = copy.deepcopy(payload)
            request["generation_attempt"] = {
                "current": attempt,
                "maximum": 5,
                "mode": "initial" if attempt == 1 else "targeted_repair",
            }
            if errors:
                forbidden_identity_terms = sorted({
                    term
                    for error in errors
                    for normalized_error in (str(error).replace("\\\\", ""),)
                    for block in re.findall(
                        r"identity/relationship terms absent from reachable source evidence:\s*\[([^\]]*)\]",
                        normalized_error,
                    )
                    for term in re.findall(r"['\"]([^'\"]+)['\"]", block)
                    if term.strip()
                })
                request["contract_retry"] = {
                    "attempt": attempt,
                    "previous_candidates": previous_candidates,
                    "previous_errors": errors[-1:],
                    "instruction": (
                        f"Repair previous_candidates instead of restarting. Return exactly {self.search.branch_factor} "
                        f"complete candidates and preserve candidates that already satisfy the contract. At least {minimum} "
                        "valid candidates are required. Every choice must contain non-empty label, intent, "
                        "strategy_category, and immediate_goal. Sibling strategy_category values and immediate_goal "
                        "values must each be distinct. Fix every listed validation error and return the complete JSON."
                    ),
                    "required_candidate_shape": {
                        "choice": {
                            "label": "简体中文具体行动",
                            "intent": "简体中文行动意图",
                            "strategy_category": "简体中文策略类别",
                            "immediate_goal": "简体中文即时状态目标",
                        },
                        "preconditions": [],
                        "state_delta": {"plot_cursor": cursor + 1},
                        "delayed_effects": [],
                        "source_evidence_ids": ["必须使用请求中提供的真实证据ID"],
                        "source_spans": [],
                        "adaptation_mode": "extract|compress|reorder|bridge 四选一",
                        "measurement_opportunity_ids": [],
                    },
                    "missing_field_rule": (
                        "Do not return a candidate until its choice object contains all four keys: label, intent, "
                        "strategy_category, immediate_goal. These are required even when previous_candidates omitted "
                        "them. Copy every other valid field, insert the missing semantic fields, and re-check sibling "
                        "uniqueness before returning the complete candidates array."
                    ),
                }
                if forbidden_identity_terms:
                    request["contract_retry"].pop("previous_candidates", None)
                    request["contract_retry"]["forbidden_identity_terms"] = forbidden_identity_terms
                    request["contract_retry"]["identity_evidence_rebuild"] = (
                        "Discard every previous candidate and rebuild all branches from a blank page. Each listed "
                        "identity or relationship term must occur zero times in choices, preconditions, state_delta, "
                        "source spans, and metadata. Do not paraphrase it or invent a substitute role. Use only people, "
                        "roles, relationships, objects, and actions explicitly present in evidence_window and the "
                        "current state. Preserve the required number of distinct, concrete strategies."
                    )
                    repeated_terms = [
                        term for term in forbidden_identity_terms
                        if sum(term in str(error) for error in errors) >= 2
                    ]
                    if repeated_terms:
                        # Repeating rejected prose makes the hallucinated role more salient.
                        # Switch to a clean evidence-only rebuild with structural strategy seeds.
                        request["contract_retry"].pop("previous_errors", None)
                        request["contract_retry"]["persistent_forbidden_identity_terms"] = repeated_terms
                        request["contract_retry"]["evidence_only_branch_blueprints"] = [
                            "A concrete action on an object or event explicitly named in evidence_window.",
                            "A concrete interaction with an exact person name visible in evidence_window; if none, use a visible object or location instead.",
                            "A self-directed concrete movement, response, or timing decision grounded in the current visible conflict/event.",
                        ]
                        request["contract_retry"]["persistent_hallucination_rebuild"] = (
                            f"Return exactly {self.search.branch_factor} complete candidates from a blank page. "
                            "Use one evidence_only_branch_blueprint per candidate. Every noun needed by a choice must "
                            "appear literally in evidence_window or current state; do not add occupations, kinship, "
                            "titles, institutions, helpers, or unnamed authorities. The forbidden terms and all role "
                            "synonyms must occur zero times. Labels and intents must be natural Simplified Chinese, "
                            "concrete, immediately executable, and lead to distinct immediate goals."
                        )
                if "static absence" in str(errors[-1]):
                    request["contract_retry"]["semantic_repair"] = (
                        "The anchor's absence is setup, not the decision moment. Read decision_context, "
                        "narrate its immediate consequence first, then branch from that resulting state. "
                        "Do not search for, investigate, question about, or wait for the absent entity."
                    )
                if any("invalid adaptation mode" in str(error) for error in errors):
                    request["contract_retry"]["adaptation_mode_repair"] = {
                        "allowed_values": ["extract", "compress", "reorder", "bridge"],
                        "instruction": (
                            "Every candidate adaptation_mode must be exactly one of the four ASCII machine values "
                            "extract, compress, reorder, bridge. Do not translate them, add punctuation, use Chinese, "
                            "or invent another value. Rewrite every invalid candidate and recheck before returning."
                        ),
                    }
            proposal = self._call("propose", request)
            proposed = proposal.get("candidates", [])
            previous_candidates = copy.deepcopy(proposed) if isinstance(proposed, list) else None
            if not isinstance(proposed, list) or len(proposed) > self.search.branch_factor:
                errors.append("candidates must be an array within branch_factor")
                continue
            candidate_errors = []
            valid_candidates = []
            for item in proposed:
                try:
                    self._validate_candidate(item, evidence, measurements, cursor, current_evidence_ids)
                except ValueError as error:
                    candidate_errors.append(str(error))
                else:
                    valid_candidates.append(item)
            seen_choices = {
                (
                    str(row.get("choice", {}).get("label", "")),
                    str(row.get("choice", {}).get("intent", "")),
                    str(row.get("choice", {}).get("strategy_category", "")),
                    str(row.get("choice", {}).get("immediate_goal", "")),
                )
                for row in valid_pool
            }
            for candidate in valid_candidates:
                signature = (
                    str(candidate.get("choice", {}).get("label", "")),
                    str(candidate.get("choice", {}).get("intent", "")),
                    str(candidate.get("choice", {}).get("strategy_category", "")),
                    str(candidate.get("choice", {}).get("immediate_goal", "")),
                )
                if signature not in seen_choices:
                    valid_pool.append(candidate)
                    seen_choices.add(signature)
            diverse_candidates = self._largest_diverse_subset(valid_pool)
            diversity_errors = self._choice_diversity_errors(valid_pool)
            if len(diverse_candidates) >= minimum:
                return diverse_candidates[:self.search.branch_factor]
            errors.append(f"candidate_count={len(proposed)}, errors={candidate_errors + diversity_errors}")
        raise ValueError(f"Controller could not produce enough valid branches: {errors[-1:]}")

    @classmethod
    def _largest_diverse_subset(cls, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep the largest valid set instead of rejecting good siblings with one duplicate."""
        for size in range(len(candidates), 0, -1):
            for subset in itertools.combinations(candidates, size):
                if not cls._choice_diversity_errors(list(subset)):
                    return list(subset)
        return []

    @staticmethod
    def _root_state(index: dict[str, Any], protagonist_id: str | None) -> dict[str, Any]:
        chars = {x["character_id"]: {"status": "initial"} for x in index.get("character_profiles", []) if x.get("character_id")}
        return {"plot_cursor": 0, "temporal_anchor": None, "world": copy.deepcopy(index.get("world_profile", {}).get("fixed_facts", [])),
            "protagonist_id": protagonist_id, "characters": chars, "relationships": {}, "flags": {}, "inventory": [], "measurement_coverage": {}, "narrative_context": []}

    @staticmethod
    def _playable_plots(index: dict[str, Any], protagonist_id: str | None = None, pack: bool = True) -> list[dict[str, Any]]:
        plots = index.get("world_line", {}).get("plot_events", [])
        eligible = [
            plot for plot in plots
            if plot.get("eligible_for_plot_tree", True) is True
            and plot.get("playability", "scene_event") != "context_only"
            and PlotTreeBuilder._is_self_contained_anchor(plot)
        ]
        if not protagonist_id:
            return eligible

        line_items = [
            item
            for line in index.get("character_lines", [])
            if line.get("character_id") == protagonist_id
            for item in line.get("items", [])
            if item.get("world_event_id")
        ]
        line_event_ids = {item["world_event_id"] for item in line_items}
        if not line_event_ids:
            raise ValueError(f"selected protagonist {protagonist_id} has no Character Line events")
        protagonist = next(
            (row for row in index.get("character_profiles", []) if row.get("character_id") == protagonist_id),
            {},
        )
        names = [name for name in [protagonist.get("name"), *protagonist.get("surface_forms", [])] if isinstance(name, str) and name]
        # Measurement opportunities may point to a source plot whose NLP
        # participant tag is empty (a common consequence of implicit subjects).
        # Keep those source-grounded anchors when the opportunity explicitly
        # names the selected protagonist; otherwise measurement can silently
        # disappear from the playable line.
        measurement_event_ids = {
            event_id
            for opportunity in index.get("measurement_model", {}).get("opportunities", [])
            if protagonist_id in opportunity.get("linked_character_ids", [])
            for event_id in opportunity.get("linked_event_ids", [])
        }
        def plot_evidence_ids(plot: dict[str, Any]) -> set[str]:
            return {
                str(value)
                for value in [
                    plot.get("plot_event_id"),
                    *plot.get("member_world_event_ids", []),
                    *plot.get("packed_plot_event_ids", []),
                ]
                if value
            }

        scoped = [
            plot for plot in eligible
            if line_event_ids.intersection(plot_evidence_ids(plot))
            or measurement_event_ids.intersection(plot_evidence_ids(plot))
            or PlotTreeBuilder._paragraph_mentions_protagonist(plot, names)
        ]
        # A Designer opportunity is an explicit semantic assertion that the
        # selected protagonist can perceive or participate in the cited event.
        # Do not discard such anchors because NLP left the subject implicit;
        # the surface-name viewpoint heuristic is only a fallback for ordinary
        # narrative anchors.
        scoped = [
            plot for plot in scoped
            if measurement_event_ids.intersection(plot_evidence_ids(plot))
            or PlotTreeBuilder._is_viewpoint_action(plot, names)
        ]
        complete = scoped
        if not complete:
            raise ValueError(f"selected protagonist {protagonist_id} has no complete playable scenes")
        line_position = {item["world_event_id"]: offset for offset, item in enumerate(line_items)}
        previous_position = -1
        previous_plot_sequence = None
        enriched = []
        for plot in complete:
            positions = [line_position[event_id] for event_id in plot.get("member_world_event_ids", []) if event_id in line_position]
            if positions:
                current_position = max(positions)
                transition = line_items[previous_position + 1:current_position + 1]
            else:
                # Recover a source-grounded bridge for implicit-subject
                # measurement anchors. Without this context, metaphors such as
                # "invaders" can be mistaken for literal new threats.
                current_position = previous_position
                current_sequence = plot.get("sequence", 0)
                bridge_plots = [
                    candidate for candidate in plots
                    if (previous_plot_sequence is None or candidate.get("sequence", 0) > previous_plot_sequence)
                    and candidate.get("sequence", 0) <= current_sequence
                    and (
                        line_event_ids.intersection(candidate.get("member_world_event_ids", []))
                        or any(name.lower() in str(candidate.get("raw_text", "")).lower() for name in names)
                    )
                ]
                transition = [{
                    "world_event_id": (candidate.get("member_world_event_ids") or [candidate.get("plot_event_id")])[0],
                    "sequence": candidate.get("sequence"),
                    "role": "source_bridge",
                    "action": candidate.get("raw_text", ""),
                    "source_span": (candidate.get("source_spans") or [{}])[0],
                    "knowledge_gained": [],
                    "discourse_note": "Preserve literal scene context; military labels may be narrator metaphor or play language.",
                } for candidate in bridge_plots[-8:] if PlotTreeBuilder._is_self_contained_anchor(candidate)]
            row = copy.deepcopy(plot)
            row["source_context"] = PlotTreeBuilder._source_paragraph_context(row)
            row["decision_context"] = PlotTreeBuilder._decision_context(row)
            usable_transition = [
                item for item in transition
                if PlotTreeBuilder._is_self_contained_anchor({"raw_text": item.get("action", "")})
            ]
            row["continuity_context"] = [PlotTreeBuilder._compact_line_item(item) for item in usable_transition[-8:]]
            row["continuity_context_truncated"] = len(transition) > 8
            enriched.append(row)
            if positions:
                previous_position = current_position
            previous_plot_sequence = plot.get("sequence", previous_plot_sequence)
        if not pack:
            return enriched
        total_rounds = int(index.get("measurement_model", {}).get("runtime_plan", {}).get("total_rounds", 0) or 0)
        return PlotTreeBuilder._pack_scene_beats(enriched, total_rounds)

    @staticmethod
    def _pack_scene_beats(plots: list[dict[str, Any]], total_rounds: int) -> list[dict[str, Any]]:
        """Compress a dense line while keeping one unambiguous scene per beat."""
        if total_rounds < 1 or len(plots) <= total_rounds:
            return plots
        beats: list[dict[str, Any]] = []
        focal_indices = [index * len(plots) // total_rounds for index in range(total_rounds)]
        for index, start in enumerate(focal_indices):
            end = focal_indices[index + 1] if index + 1 < len(focal_indices) else len(plots)
            group = plots[start:end]
            focus = group[0]
            beat = copy.deepcopy(focus)
            beat["beat_id"] = f"BEAT_{index + 1:04d}"
            beat["plot_event_id"] = focus.get("plot_event_id")
            beat["packed_plot_event_ids"] = [row.get("plot_event_id") for row in group if row.get("plot_event_id")]
            beat["member_world_event_ids"] = list(dict.fromkeys(
                event_id for row in group for event_id in row.get("member_world_event_ids", [])
            ))
            beat["source_spans"] = [span for row in group for span in row.get("source_spans", [])]
            # The current scene is the focus only. Other events in the bin are
            # provenance/coverage, never parallel current-scene prose.
            beat["raw_text"] = focus.get("raw_text", "")
            beat["source_context"] = focus.get("source_context", "")
            beat["decision_context"] = focus.get("decision_context", "")
            previous_focus = focal_indices[index - 1] if index else 0
            transition_plots = plots[previous_focus + 1:start + 1] if index else [focus]
            boundary_context = [
                {
                    "world_event_id": (row.get("member_world_event_ids") or [row.get("plot_event_id")])[0],
                    "sequence": row.get("sequence"),
                    "role": "packed_source_bridge",
                    "action": row.get("raw_text", ""),
                    "source_span": (row.get("source_spans") or [{}])[0],
                    "knowledge_gained": [],
                    "affect": copy.deepcopy(row.get("affective_context", {})),
                }
                for row in transition_plots
                if row.get("raw_text") and PlotTreeBuilder._is_self_contained_anchor(row)
            ]
            trailing_context = list(focus.get("continuity_context", []))
            continuity_context = []
            seen_context_ids = set()
            for item in [*boundary_context[-12:], *trailing_context[-8:]]:
                marker = item.get("world_event_id") or json.dumps(item, ensure_ascii=False, sort_keys=True)
                if marker not in seen_context_ids:
                    seen_context_ids.add(marker)
                    continuity_context.append(item)
            beat["continuity_context"] = continuity_context
            beat["packed_sequence_range"] = [group[0].get("sequence"), group[-1].get("sequence")]
            beats.append(beat)
        return beats

    @staticmethod
    def _paragraph_mentions_protagonist(plot: dict[str, Any], names: list[str]) -> bool:
        """Recover sentence events missed by sentence-level coreference."""
        context = PlotTreeBuilder._source_paragraph_context(plot)
        if not context:
            return False
        return any(PlotTreeBuilder._context_contains_name(context, name) for name in names if len(name.strip()) >= 2)

    @staticmethod
    def _context_contains_name(context: str, name: str) -> bool:
        if re.search(r"[A-Za-z]", name):
            return re.search(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", context, re.I) is not None
        return name in context

    @staticmethod
    def _is_viewpoint_action(plot: dict[str, Any], names: list[str]) -> bool:
        """Separate author/background discourse from a playable scene beat."""
        raw = str(plot.get("raw_text", "")).strip()
        context = PlotTreeBuilder._source_paragraph_context(plot)
        lowered = context.casefold()
        named = any(PlotTreeBuilder._context_contains_name(context, name) for name in names if len(name.strip()) >= 2)
        if not named and len(re.findall(r"\b(?:i|my|me|we|our)\b", lowered, re.I)) >= 2:
            return False
        background_patterns = (
            r"\bas (?:has|had) been (?:already )?said\b",
            r"\bwas (?:a|an) [^.;]{0,80}(?:urchin|boy|girl|man|woman)\b",
            r"\bhad been accustomed\b",
            r"\bit (?:is|was) (?:well known|said|believed)\b",
        )
        if any(re.search(pattern, raw, re.I) for pattern in background_patterns):
            return False
        protagonist_in_raw = any(PlotTreeBuilder._context_contains_name(raw, name) for name in names)
        if not protagonist_in_raw and re.match(r"^[A-Z][A-Za-z'-]+\s+(?:loved|liked|disliked|was|were|had been|knew|believed)\b", raw):
            return False
        return True

    @staticmethod
    def _source_paragraph_context(plot: dict[str, Any]) -> str:
        """Recover the authoritative paragraph around a sentence anchor."""
        span = next((row for row in plot.get("source_spans", []) if isinstance(row, dict)), None)
        if not span or not isinstance(span.get("start"), int):
            return ""
        source_id = str(span.get("source_id") or "")
        source_dir = Path(__file__).resolve().parents[1] / "narrative_novels"
        matches = list(source_dir.glob(f"{source_id}.*"))
        if not matches:
            return ""
        text = matches[0].read_text(encoding="utf-8", errors="replace")
        start = max(0, min(span["start"], len(text)))
        end = max(start, min(int(span.get("end", start)), len(text)))
        left = text.rfind("\n\n", 0, start)
        right = text.find("\n\n", end)
        left = 0 if left < 0 else left + 2
        right = len(text) if right < 0 else right
        return " ".join(text[left:right].split())[:1800]

    @staticmethod
    def _decision_context(plot: dict[str, Any]) -> str:
        """Return the immediate source consequence after the sentence anchor."""
        context = str(plot.get("source_context", ""))
        anchor = str(plot.get("raw_text", "")).strip()
        if not context or not anchor:
            return ""
        position = context.find(anchor)
        if position < 0:
            return ""
        return context[position + len(anchor):].lstrip(" ;,.:-")[:700]

    @staticmethod
    def _is_self_contained_anchor(plot: dict[str, Any]) -> bool:
        text = str(plot.get("raw_text", "")).strip()
        if not text:
            return True
        # A playable anchor must be understandable without an omitted clause.
        dependent_english_start = re.compile(
            r"^(?:and|but|or|nor|so|yet|because|although|though|unless|until|"
            r"which|that|who|whom|whose|where|when|while|as|"
            r"in|on|at|with|without|to|of|for|from|by|after|before|during|"
            r"this|these|those|such|the former|the latter)\b",
            re.I,
        )
        dependent_chinese_start = re.compile(
            r"^(?:而|但|但是|然而|于是|因此|所以|因为|由于|至于|随后|接着|"
            r"这|那|其|此|前者|后者|其中|对此|为此)"
        )
        if dependent_english_start.match(text) or dependent_chinese_start.match(text):
            return False
        if re.match(r"^[a-z]", text):
            return False
        return True

    @staticmethod
    def _choice_diversity_errors(candidates: list[dict[str, Any]]) -> list[str]:
        texts = [f"{row.get('choice', {}).get('label', '')}|{row.get('choice', {}).get('intent', '')}" for row in candidates]
        def shingles(text: str, width: int = 2) -> set[str]:
            value = re.sub(r"[^\u4e00-\u9fff0-9A-Za-z]", "", text).lower()
            return {value[index:index + width] for index in range(max(0, len(value) - width + 1))}
        errors = []
        if len(candidates) > 1:
            strategies = [row.get("choice", {}).get("strategy_category") for row in candidates]
            goals = [row.get("choice", {}).get("immediate_goal") for row in candidates]
            if any(not isinstance(value, str) or not value.strip() for value in strategies + goals):
                errors.append("every sibling choice must declare strategy_category and immediate_goal")
            duplicate_strategies = {value for value in strategies if value and strategies.count(value) > 1}
            duplicate_goals = {value for value in goals if value and goals.count(value) > 1}
            if duplicate_strategies:
                errors.append(f"sibling choices repeat strategy categories: {sorted(duplicate_strategies)}")
            if duplicate_goals:
                errors.append(f"sibling choices repeat the same immediate goal: {sorted(duplicate_goals)}")
        for left in range(len(texts)):
            for right in range(left + 1, len(texts)):
                ratio = SequenceMatcher(None, texts[left], texts[right]).ratio()
                left_set, right_set = shingles(texts[left]), shingles(texts[right])
                overlap = len(left_set & right_set) / min(len(left_set), len(right_set)) if left_set and right_set else 0.0
                if ratio >= .62 or overlap >= .68:
                    errors.append(
                        f"choices {left + 1} and {right + 1} express the same core strategy "
                        f"(sequence={ratio:.2f}, overlap={overlap:.2f})"
                    )
        return errors

    @staticmethod
    def _is_complete_protagonist_scene(plot: dict[str, Any], names: list[str]) -> bool:
        """Reject sentence fragments and commentary before they reach LLM planning."""
        text = str(plot.get("raw_text") or "").strip()
        if len(text) < 12 or "\ufffd" in text or not names:
            return False
        if not any(name in text for name in names):
            return False
        # A scene may begin with dialogue, but source fragments beginning mid-clause
        # have neither a stable actor nor enough local context for a player choice.
        return any(text.startswith(name) for name in names)

    @staticmethod
    def _compact_line_item(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "world_event_id": item.get("world_event_id"),
            "sequence": item.get("sequence"),
            "role": item.get("role"),
            "action": item.get("action"),
            "source_span": copy.deepcopy(item.get("source_span")),
            "knowledge_gained": copy.deepcopy(item.get("perception", {}).get("knowledge_gained", [])),
            "affect": copy.deepcopy(item.get("psychology", {}).get("affect", {})),
        }

    @staticmethod
    def _continuity_evidence(candidate: dict[str, Any], evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cited = set(candidate.get("source_evidence_ids", []))
        rows = []
        seen = set()
        for plot in evidence:
            plot_ids = {plot.get("plot_event_id"), *plot.get("member_world_event_ids", []), *plot.get("packed_plot_event_ids", [])}
            if not cited.intersection(plot_ids):
                continue
            for item in plot.get("continuity_context", []):
                event_id = item.get("world_event_id")
                if event_id and event_id not in seen:
                    seen.add(event_id)
                    rows.append(copy.deepcopy(item))
        return rows

    @staticmethod
    def _model_state_node(node: dict[str, Any]) -> dict[str, Any]:
        compact = {key: copy.deepcopy(node.get(key)) for key in ("node_id", "parent_id", "depth", "status", "source_plot_event_ids")}
        state = node.get("state", {})
        compact["state"] = {key: copy.deepcopy(state.get(key)) for key in (
            "plot_cursor", "protagonist_id", "temporal_anchor", "flags", "relationships", "measurement_coverage")}
        return compact

    @staticmethod
    def _model_edge(edge: dict[str, Any]) -> dict[str, Any]:
        return {key: copy.deepcopy(edge.get(key)) for key in (
            "edge_id", "source_node_id", "target_node_id", "choice", "preconditions",
            "state_delta", "delayed_effects", "adaptation_mode", "source_evidence_ids",
            "source_spans", "continuity_evidence", "anchor_raw_text", "source_context", "decision_context", "measurement_opportunity_ids")}

    @staticmethod
    def _node(nid: str, parent: str | None, edge: str | None, depth: int, state: dict[str, Any], evidence: list[str], status: str) -> dict[str, Any]:
        return {"node_id": nid, "parent_id": parent, "incoming_edge_id": edge, "depth": depth, "state": state, "source_plot_event_ids": evidence,
            "status": status, "state_signature": state_signature(state), "score": None, "score_dimensions": {}, "hard_constraints_passed": None}

    @staticmethod
    def _validate_candidate(item: dict[str, Any], evidence: list[dict[str, Any]], measurements: list[dict[str, Any]], cursor: int, current_evidence_ids: list[str] | None = None) -> None:
        required = {"choice", "preconditions", "state_delta", "source_evidence_ids", "adaptation_mode"}
        if not isinstance(item, dict) or not required <= set(item) or not isinstance(item["choice"], dict) or not item["choice"].get("label") or not isinstance(item["state_delta"], dict): raise ValueError("invalid proposal contract")
        if not isinstance(item["preconditions"], list) or any(not isinstance(x, dict) for x in item["preconditions"]): raise ValueError("invalid preconditions")
        next_cursor = item["state_delta"].get("plot_cursor")
        if not isinstance(next_cursor, int) or isinstance(next_cursor, bool) or next_cursor != cursor + 1 or not evidence:
            raise ValueError("plot_cursor must advance by exactly one playable anchor")
        advance = next_cursor - cursor
        reachable_evidence = evidence[:advance]
        ids = (
            {x.get("plot_event_id") for x in reachable_evidence}
            | {eid for x in reachable_evidence for eid in x.get("member_world_event_ids", [])}
            | {eid for x in reachable_evidence for eid in x.get("packed_plot_event_ids", [])}
            | {
                item.get("world_event_id")
                for x in reachable_evidence
                for item in x.get("continuity_context", [])
                if item.get("world_event_id")
            }
            | set(current_evidence_ids or [])
        )
        invalid_evidence = [value for value in item["source_evidence_ids"] if value not in ids]
        if not item["source_evidence_ids"] or invalid_evidence:
            anchors = [row.get("plot_event_id") for row in reachable_evidence]
            raise ValueError(
                f"proposal cites out-of-window evidence: invalid={invalid_evidence}, "
                f"cursor={cursor}, anchors={anchors}"
            )
        measurement_ids = {x.get("opportunity_id") for x in measurements}
        if any(x not in measurement_ids for x in item.get("measurement_opportunity_ids", [])): raise ValueError("proposal cites unavailable measurement opportunity")
        if measurement_ids:
            item["measurement_opportunity_ids"] = sorted(measurement_ids)
        if item["adaptation_mode"] not in {"extract", "compress", "reorder", "bridge"}: raise ValueError("invalid adaptation mode")
        evidence_parts: list[str] = []
        for row in reachable_evidence:
            for key in ("raw_text", "source_context", "decision_context"):
                value = row.get(key)
                if isinstance(value, str):
                    evidence_parts.append(value)
            for bridge in row.get("continuity_context", []):
                if not isinstance(bridge, dict):
                    continue
                evidence_parts.append(str(bridge.get("action", "")))
                span = bridge.get("source_span", {})
                if isinstance(span, dict):
                    evidence_parts.append(str(span.get("text", "")))
        evidence_text = " ".join(evidence_parts).lower()
        choice_text = f"{item['choice'].get('label', '')} {item['choice'].get('intent', '')}".lower()
        role_markers = {
            "父亲": ("father",), "母亲": ("mother",),
            "祖父": ("grandfather",), "祖母": ("grandmother",),
            "哥哥": ("brother",), "姐姐": ("sister",),
            "弟弟": ("brother",), "妹妹": ("sister",),
            "表兄": ("cousin",), "表弟": ("cousin",),
            "表姐": ("cousin",), "表妹": ("cousin",),
            "丈夫": ("husband", "spouse"), "妻子": ("wife", "spouse"),
            "乡绅": ("squire",), "农夫": ("farmer",),
            "医生": ("doctor", "physician"), "老师": ("teacher", "schoolmaster"),
            # In this historical school context the head of the school is
            # addressed as "the Doctor"; accept that source-grounded title
            # without treating every doctor as a headmaster.
            "校长": ("headmaster", "head master", "schoolmaster", "school master", "the doctor", "doctor"), "管家": ("housekeeper", "steward"),
        }
        unsupported_roles = [
            marker for marker, source_terms in role_markers.items()
            if marker in choice_text and not any(term in evidence_text for term in source_terms)
        ]
        if unsupported_roles:
            raise ValueError(
                "choice uses identity/relationship terms absent from reachable source evidence: "
                f"{unsupported_roles}"
            )
        static_absence = re.search(r"\b(?:not indoors|not at home|was absent|were absent|empty|closed)\b", evidence_text)
        unsupported_pursuit = re.search(r"寻找|搜寻|调查|追问|等候|等待.*(?:回来|出现)|find|search|investigate|wait for", choice_text)
        explicit_goal = re.search(r"asked to|must find|needed to find|went to find", evidence_text)
        if static_absence and unsupported_pursuit and not explicit_goal:
            raise ValueError("static absence does not authorize a pursuit objective")

    @staticmethod
    def _score(item: dict[str, Any] | None, nid: str, minimum_hard_score: float = .7) -> dict[str, Any]:
        if not PlotTreeBuilder._valid_evaluation(item,nid):
            values={key:.7 for key in SCORES}
            return {"score_dimensions":values,"score":.7,"hard_constraints_passed":None,"semantic_review_status":"pending"}
        values = item["scores"]
        passed=min(values[x] for x in HARD_SCORES)>=minimum_hard_score
        return {"score_dimensions":values,"score":round(sum(values.values())/len(values),6),"hard_constraints_passed":passed,"semantic_review_status":"approved" if passed else "rejected"}

    @staticmethod
    def _valid_evaluation(item: dict[str,Any] | None,nid: str) -> bool:
        if not isinstance(item,dict) or item.get("node_id")!=nid or set(item.get("scores",{}))!=set(SCORES): return False
        return all(isinstance(value,(int,float)) and not isinstance(value,bool) and 0<=value<=1 for value in item["scores"].values())

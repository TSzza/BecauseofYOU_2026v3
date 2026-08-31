from __future__ import annotations
import copy, hashlib, json, re, time
from typing import Any
from backend import config
from backend.model_gateway import ModelGateway
from backend.prompt_loader import PromptRepository
from plot_tree.builder import PlotTreeBuilder, SearchConfig
from plot_tree.models import apply_state_delta
from .database import GameDatabase
from .semantic_auditor import SemanticAffordanceAuditor
from narrative_nlp.entity_registry import build_entity_registry, resolve_source_quote, resolve_surface

def apply_runtime_memory_delta(state: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    """Merge extracted scene facts without forgetting earlier episodic memory."""
    result = copy.deepcopy(state)

    def merge(target: dict[str, Any], patch: dict[str, Any]) -> None:
        for key, value in patch.items():
            if value is None:
                target.pop(key, None)
            elif isinstance(value, dict) and isinstance(target.get(key), dict):
                merge(target[key], value)
            elif isinstance(value, list) and isinstance(target.get(key), list):
                for item in value:
                    if item not in target[key]:
                        target[key].append(copy.deepcopy(item))
            else:
                target[key] = copy.deepcopy(value)

    merge(result, delta)
    return result

class ControllerTreePlanner(PlotTreeBuilder):
    """Controller-owned structural search; no separate Tree Builder agent/prompt."""
    def __init__(self, gateway: ModelGateway, prompt: str, search: SearchConfig) -> None:
        self.gateway, self.search, self.prompt, self.trace = gateway, search, prompt, []

class ControllerAgent:
    def __init__(self, database: GameDatabase, gateway: ModelGateway | None = None, search: SearchConfig | None = None, progress_callback=None) -> None:
        self.database, self.gateway, self.search = database, gateway or ModelGateway(), search or SearchConfig()
        self.progress_callback = progress_callback
        self.prompt = PromptRepository(config.PROMPT_DIR).load("controller")
        self.semantic_auditor = SemanticAffordanceAuditor(
            self.gateway, PromptRepository(config.PROMPT_DIR).load("semantic_auditor"),
            experience_path=config.DESIGN_DIR / "semantic_audit_experience_candidates.json",
        )

    @staticmethod
    def available_protagonists(graph: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"character_id": row["character_id"], "name": row.get("name"), "surface_forms": row.get("surface_forms", []), "line_count": sum(1 for line in graph.get("character_lines", []) if line.get("character_id") == row.get("character_id"))} for row in graph.get("character_profiles", []) if row.get("character_id")]

    def plan_tree(self, graph: dict[str, Any], protagonist_id: str | None = None) -> dict[str, Any]:
        self._require_protagonist(graph, protagonist_id)
        planner=ControllerTreePlanner(self.gateway,self.prompt,self.search); tree=planner.build(graph,protagonist_id)
        root=self._nodes(tree)[tree["root_node_id"]]
        opening_evidence=self._opening_evidence(graph, protagonist_id)
        selected_character = next(row for row in graph.get("character_profiles", []) if row["character_id"] == protagonist_id)
        registry = graph.get("entity_registry") or build_entity_registry(graph)
        opening=self._generate_player_copy("opening",{
            "world_basics": self._opening_world_basics(graph.get("world_profile",{})),
            "selected_character": selected_character,
            "protagonist_id": protagonist_id,
            "identity_facts": self._opening_identity_facts(selected_character),
            "opening_context": [{"plot_event_id": row.get("plot_event_id"), "raw_text": row.get("raw_text"), "source_context": row.get("source_context"), "decision_context": row.get("decision_context"), "participants": row.get("participants"), "continuity_context": row.get("continuity_context", [])[:6]} for row in opening_evidence],
            "entity_registry": registry,
            "known_entity_ids": [protagonist_id],
        })
        root["opening"]=opening["opening"]
        root["opening_entity_mentions"] = opening.get("entity_mentions", [])
        root["source_plot_event_ids"]=[x["plot_event_id"] for x in opening_evidence[:1] if x.get("plot_event_id")]
        return tree

    def start_session(self, graph: dict[str, Any], tree: dict[str, Any] | None = None, protagonist_id: str | None = None) -> dict[str, Any]:
        self._require_protagonist(graph, protagonist_id)
        tree = tree or self.plan_tree(graph,protagonist_id); root = self._nodes(tree)[tree["root_node_id"]]
        graph_hash = hashlib.sha256(json.dumps(graph,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        initial_state = self._register_entity_mentions(
            root["state"], root.get("opening_entity_mentions", []),
            graph.get("entity_registry") or build_entity_registry(graph),
        )
        initial_state["protagonist_id"] = protagonist_id
        # Persist the questionnaire contract with the session so Critic can
        # remain questionnaire-agnostic without reopening the source files.
        measurement_model = graph.get("measurement_model", {})
        initial_state["questionnaire_model"] = {
            "questionnaire_id": graph.get("questionnaire_id") or measurement_model.get("scale_id") or graph.get("pipeline_provenance", {}).get("questionnaire_id"),
            "factors": measurement_model.get("factors", []),
            "items": measurement_model.get("items", []),
            "coverage_plan": measurement_model.get("coverage_plan", {}),
            "opportunities": measurement_model.get("opportunities", []),
            "scoring": measurement_model.get("scoring", measurement_model.get("scoring_rules", {})),
            "scale_name": measurement_model.get("scale_name"),
            "response_scale": measurement_model.get("source_response_scale", []),
        }
        initial_state["known_entity_ids"] = sorted({
            *initial_state.get("known_entity_ids", []), protagonist_id,
        })
        sid = self.database.create_session(graph["experimental_condition"],graph_hash,tree,initial_state)
        opening = root.get("opening")
        if not opening: raise ValueError("planned tree root is missing opening narration")
        rid = self.database.record_round(sid,0,root["node_id"],opening,"opening",[],initial_state,[])
        return {"session_id":sid,"round_id":rid,"node_id":root["node_id"],"opening":opening,"known_entities":self._known_display_forms(initial_state),"known_entity_ids":initial_state.get("known_entity_ids", []),"terminal":False}

    @staticmethod
    def _visible_opening_entities(opening: str, graph: dict[str, Any]) -> list[str]:
        candidates = {
            value
            for row in graph.get("character_profiles", [])
            for value in [row.get("name"), *row.get("surface_forms", [])]
            if isinstance(value, str) and value
        }
        candidates.update({"母亲", "父亲", "祖父", "祖母", "哥哥", "姐姐", "弟弟", "妹妹", "老师", "同学", "朋友"})
        return sorted(value for value in candidates if value in opening)

    def generate_round(self, session_id: str, graph: dict[str, Any], tree: dict[str, Any], node_id: str, history: list[dict[str, Any]], known_entities: list[str] | None = None, persist: bool = True, runtime_state_override: dict[str, Any] | None = None) -> dict[str, Any]:
        node, outgoing = self._nodes(tree)[node_id], [e for e in tree["edges"] if e["source_node_id"]==node_id]
        runtime_state = copy.deepcopy(runtime_state_override) if runtime_state_override is not None else self.database.session_state(session_id)
        runtime_node = copy.deepcopy(node)
        runtime_node["state"] = runtime_state
        if not outgoing and node.get("depth",0) < self.search.max_depth:
            ControllerTreePlanner(self.gateway,self.prompt,self.search).expand_node(tree,graph,node_id)
            self.database.update_session_tree(session_id,tree)
            outgoing=[e for e in tree["edges"] if e["source_node_id"]==node_id]
        if not outgoing:
            self.database.finish_session(session_id); return {"terminal":True,"node_id":node_id}
        opportunities = {x["opportunity_id"]:x for x in graph.get("measurement_model",{}).get("opportunities",[])}
        available = [opportunities[oid] for edge in outgoing for oid in edge.get("measurement_opportunity_ids",[]) if oid in opportunities]
        incoming = next((edge for edge in tree.get("edges", []) if edge.get("edge_id") == node.get("incoming_edge_id")), None)
        if incoming and history:
            latest = history[-1]
            selected_label = str(latest.get("selected_option_label") or "").strip()
            selected_intent = str(latest.get("selected_option_intent") or "").strip()
            if selected_label:
                incoming = copy.deepcopy(incoming)
                incoming["choice"] = {
                    "label": selected_label,
                    "intent": selected_intent or selected_label,
                    "immediate_goal": selected_intent or selected_label,
                    "strategy_category": "player_selected_runtime_choice",
                    "authority": "presented_option",
                }
        root_anchor = None
        if node.get("node_id") == tree.get("root_node_id"):
            root_anchor = outgoing[0] if outgoing else None
        next_frontier = None
        if outgoing:
            representative = outgoing[0]
            next_frontier = {
                "anchor_raw_text": representative.get("anchor_raw_text", ""),
                "source_context": representative.get("source_context", ""),
                "decision_context": representative.get("decision_context", ""),
                "continuity_evidence": representative.get("continuity_evidence", []),
                "required_outcome": (
                    "After realizing the incoming choice, visibly bridge time, location, companions, and purpose "
                    "using only this evidence until the outgoing choices are executable. The final paragraph must "
                    "be at this next decision frontier. Do not stop in the previous scene."
                ),
            }
        player_payload = {
            "protagonist_id": str(
                runtime_state.get("protagonist_id")
                or node.get("state", {}).get("protagonist_id")
                or ""
            ),
            "state_node": self._runtime_state_node(runtime_node),
            "incoming_edge": incoming,
            "root_anchor": root_anchor,
            "next_decision_frontier": next_frontier,
            "outgoing_edges": outgoing,
            "measurement_opportunities": available,
            "recent_history": history[-5:],
            "known_entities": sorted(set(known_entities or [])),
            "known_entity_ids": runtime_state.get("known_entity_ids", []),
            "visible_entity_forms": runtime_state.get("entity_display_history", {}),
            "entity_registry": graph.get("entity_registry") or build_entity_registry(graph),
            "decision_frontier_contract": {
                "required_executable_actions": [
                    {
                        "edge_id": edge.get("edge_id"),
                        "label": edge.get("choice", {}).get("label", ""),
                        "intent": edge.get("choice", {}).get("intent", ""),
                    }
                    for edge in outgoing
                ],
                "instruction": (
                    "Before ending the stem, visibly establish the current location, present people, objects, "
                    "knowledge, and immediate purpose needed for every listed action. The actions themselves must "
                    "remain unperformed. If this frontier differs from the incoming scene, narrate the complete "
                    "source-grounded bridge first. Do not stop at an earlier attractive decision point. "
                    "Do not narrate a required participant leaving, disappearing, or becoming unreachable before "
                    "an outgoing action that addresses that participant; otherwise rewrite that edge's action to "
                    "match the participant's evidenced departure."
                ),
            },
            "protagonist_names": [
                value for row in graph.get("character_profiles", [])
                if row.get("character_id") == node.get("state", {}).get("protagonist_id")
                for value in [row.get("name"), *row.get("surface_forms", [])]
                if isinstance(value, str) and value
            ],
            "mandatory_output_contract": {
                "required_root_fields": ["stem", "mode", "measurement_opportunity_ids", "options", "entity_mentions", "introduced_entities"],
                "entity_mentions_schema": [{
                    "entity_id": "entity_registry 中的稳定 ID；人物必填",
                    "surface_form": "当前中文正文实际使用的称呼",
                    "entity_type": "person | place | object | group",
                    "identity_claim": "for a newly introduced person: exact phrase inside introduction_span explaining relationship, role, or reason for being present; otherwise empty",
                    "name": "当前题干中的人物或专名",
                    "status": "known 或 introduced",
                    "introduction_span": "introduced 时逐字复制题干里的身份、关系或当前目的介绍；known 时为空字符串",
                    "source_quote": "introduced 时逐字复制 outgoing_edges.source_context 中支持该介绍的最短英文原句；known 时为空字符串",
                }],
                "rule": "题干和选项里的每个非主角人物、专名地点和唯一物件都必须列出。known_entities 中没有的名字只能是 introduced。仅出现或缺席不算介绍。",
            },
            "new_person_first_appearance_contract": {
                "authoritative_known_entity_ids": runtime_state.get("known_entity_ids", []),
                "authoritative_known_surface_forms": sorted(set(known_entities or [])),
                "instruction": (
                    "Before drafting the stem, classify every non-player person you may name. A person absent from "
                    "both authoritative known lists is new to the player. In the same first visible sentence that "
                    "uses the person's name, explain one source-supported relationship, role, scene function, or "
                    "immediate reason for interacting with/accompanying the player. A bare proper name plus arrival, "
                    "speech, presence, or movement is not an introduction, and metadata is invisible to the player. "
                    "If supplied source evidence cannot support such a visible introduction, omit the name and every "
                    "dependent action, pronoun, motive, and option premise. Perform this classification before writing "
                    "the prose; do not rely on a later repair pass."
                ),
            },
        }
        coordination_error: Exception | None = None
        for coordination_attempt in range(1, 4):
            coordinated_payload = copy.deepcopy(player_payload)
            if coordination_error is not None:
                missing_premises = self._coordination_missing_premises(coordination_error)
                coordinated_payload["round_coordination_repair"] = {
                    "attempt": coordination_attempt,
                    "previous_option_audit_error": str(coordination_error),
                    "required_visible_premises": missing_premises,
                    "instruction": (
                        "Rebuild the current stem's decision frontier so every outgoing edge can be realized without "
                        "unstated people, objects, knowledge, locations, permissions, or completed actions. Introduce "
                        "each required_visible_premises item explicitly and naturally using only source-grounded "
                        "prerequisites. Do not mention options or copy their labels."
                    ),
                }
            stem_result = self._generate_player_copy("realize_stem", coordinated_payload, session_id)
            memory = stem_result.get("scene_memory")
            if not self._valid_scene_memory(memory, stem_result.get("stem", "")):
                memory = self._extract_scene_memory(session_id, stem_result.get("stem", ""), runtime_state, history)
            authoritative_state = apply_runtime_memory_delta(runtime_state, memory.get("semantic_delta", {}))
            authoritative_state = self._register_entity_mentions(
                authoritative_state, stem_result.get("entity_mentions", []), player_payload["entity_registry"]
            )
            try:
                options_result = self._generate_player_copy("realize_options", {
                    **player_payload,
                    "state_node": {**self._runtime_state_node(runtime_node), "state": authoritative_state},
                    "locked_stem": stem_result["stem"],
                    "scene_memory": memory,
                }, session_id)
                break
            except ValueError as error:
                coordination_error = error
                if coordination_attempt == 3:
                    raise
        result = {
            **options_result,
            "stem": stem_result["stem"],
            "entity_mentions": stem_result.get("entity_mentions", []),
            "introduced_entities": stem_result.get("introduced_entities", []),
        }
        structural_opportunity_ids = sorted({
            oid for edge in outgoing for oid in edge.get("measurement_opportunity_ids", [])
        })
        if structural_opportunity_ids:
            result["measurement_opportunity_ids"] = structural_opportunity_ids
            if result.get("mode") == "plot":
                result["mode"] = "mixed"
        result["scene_memory"] = memory
        result["authoritative_state"] = authoritative_state
        self._validate_realization(result,outgoing)
        number = node["depth"] + 1; opts=[]
        for i,opt in enumerate(result["options"]): opts.append({"option_id":f"{session_id}_R{number}_O{i+1}","edge_id":opt["edge_id"],"label":opt["label"],"intent":opt.get("intent")})
        opportunity_ids = result.get("measurement_opportunity_ids",[])
        rid = self.database.record_round_with_memory(
            session_id, number, node_id, result["stem"], result["mode"], opts,
            authoritative_state, opportunity_ids, memory.get("semantic_delta", {}), memory,
        ) if persist else None
        return {"session_id":session_id,"round_id":rid,"round_number":number,"node_id":node_id,"stem":result["stem"],"mode":result["mode"],"options":opts,"measurement_opportunity_ids":opportunity_ids,"entity_mentions":result.get("entity_mentions",[]),"introduced_entities":result.get("introduced_entities",[]),"scene_memory":memory,"authoritative_state":authoritative_state,"terminal":False}

    @staticmethod
    def _coordination_missing_premises(error: Exception) -> list[str]:
        text = str(error)
        claims = [
            match.strip()
            for match in re.findall(r"['\"]claim['\"]\s*:\s*['\"]([^'\"]+)['\"]", text)
            if match.strip()
        ]
        return list(dict.fromkeys(claims))[:12]

    @staticmethod
    def _unsupported_option_repairs(
        errors: list[Any], previous_candidate: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Turn semantic-audit prose into edge-specific rewrite constraints."""
        options = {
            str(row.get("edge_id") or ""): row
            for row in (previous_candidate or {}).get("options", [])
            if isinstance(row, dict) and row.get("edge_id")
        }
        repairs: list[dict[str, Any]] = []
        seen: set[str] = set()
        for error in errors:
            text = str(error)
            edge_match = re.search(r"['\"]edge_id['\"]\s*:\s*['\"]([^'\"]+)['\"]", text)
            claims = list(dict.fromkeys(
                match.strip()
                for match in re.findall(r"['\"]claim['\"]\s*:\s*['\"]([^'\"]+)['\"]", text)
                if match.strip()
            ))
            if not edge_match or not claims:
                continue
            edge_id = edge_match.group(1).strip()
            if not edge_id or edge_id in seen:
                continue
            rejected = options.get(edge_id, {})
            repairs.append({
                "edge_id": edge_id,
                "rejected_label": rejected.get("label", ""),
                "rejected_intent": rejected.get("intent", ""),
                "unsupported_claims": claims,
            })
            seen.add(edge_id)
        return repairs

    @staticmethod
    def _register_entity_mentions(state: dict[str, Any], mentions: list[dict[str, Any]], registry: dict[str, Any]) -> dict[str, Any]:
        result = copy.deepcopy(state)
        known = set(result.get("known_entity_ids", []))
        history = copy.deepcopy(result.get("entity_display_history", {}))
        for mention in mentions:
            if not isinstance(mention, dict):
                continue
            surface = str(mention.get("surface_form") or mention.get("name") or "").strip()
            entity_id = str(mention.get("entity_id") or "").strip() or resolve_surface(registry, surface)
            if not entity_id or not surface:
                continue
            mention["entity_id"] = entity_id
            mention["surface_form"] = surface
            known.add(entity_id)
            forms = history.setdefault(entity_id, [])
            if surface not in forms:
                forms.append(surface)
        result["known_entity_ids"] = sorted(known)
        result["entity_display_history"] = history
        return result

    @staticmethod
    def _known_display_forms(state: dict[str, Any]) -> list[str]:
        return sorted({form for forms in state.get("entity_display_history", {}).values() for form in forms})

    def persist_draft_round(self, draft: dict[str, Any], tree: dict[str, Any]) -> dict[str, Any]:
        """Commit only the speculative round on the branch the player selected."""
        if draft.get("round_id"):
            return draft
        node = self._nodes(tree)[draft["node_id"]]
        authoritative_state = draft.get("authoritative_state", node["state"])
        rid = self.database.record_round_with_memory(
            draft["session_id"], draft["round_number"], draft["node_id"], draft["stem"],
            draft["mode"], draft["options"], authoritative_state, draft.get("measurement_opportunity_ids", []),
            draft.get("scene_memory", {}).get("semantic_delta", {}), draft.get("scene_memory", {}),
        )
        return {**draft, "round_id": rid}

    def submit_response(self, session_id: str, round_id: str, graph: dict[str, Any], tree: dict[str, Any], node_id: str, option_id: str | None = None, edge_id: str | None = None, free_text: str | None = None, hesitation_ms: int | None = None) -> dict[str, Any]:
        outgoing=[e for e in tree["edges"] if e["source_node_id"]==node_id]
        if free_text:
            interpretation=self._generate("interpret_free_text",{"state_node":self._nodes(tree)[node_id],"outgoing_edges":outgoing,"free_text":free_text},session_id)
            edge_id=interpretation["matched_edge_id"]; behavior=interpretation
        else: behavior={"input_mode":"option","selected_option_id":option_id}
        edge=next((e for e in outgoing if e["edge_id"]==edge_id),None)
        if not edge: raise ValueError("response does not match an outgoing edge")
        target=self._nodes(tree)[edge["target_node_id"]]
        state_after=apply_state_delta(self.database.session_state(session_id),edge["state_delta"])
        measurements=self._measurement_observations(graph,edge,behavior)
        self.database.record_response(session_id,round_id,edge["edge_id"],option_id,free_text,hesitation_ms,edge["state_delta"],state_after,target["node_id"],behavior,measurements)
        terminal=target.get("depth",0) >= self.search.max_depth
        if terminal:self.database.finish_session(session_id)
        return {"node_id":target["node_id"],"state":state_after,"terminal":terminal}

    def _extract_scene_memory(self, session_id: str, stem: str, state: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        mutable_state_keys = (
            "persistent_states", "inventory", "object_states", "characters_present",
            "knowledge_gained", "active_goals", "unresolved_threads",
        )
        current_state = {
            key: copy.deepcopy(state.get(key))
            for key in mutable_state_keys
            if key in state
        }
        latest = history[-1] if history else {}
        recent_choice = {
            key: copy.deepcopy(latest.get(key))
            for key in ("round_number", "selected_option_label", "selected_option_intent")
            if latest.get(key) is not None
        }
        result = self._generate("extract_scene_memory", {
            "current_state": current_state,
            "recent_choice": recent_choice,
            "stem": stem,
            "output_contract": {
                "semantic_delta": {"completed_events": [], "persistent_states": [], "inventory": {}, "object_states": {}, "characters_present": [], "knowledge_gained": [], "active_goals": [], "unresolved_threads": []},
                "evidence": {"stem_spans": [], "confidence": 0.0, "requires_review": True},
            },
        }, session_id)
        if set(result) != {"semantic_delta", "evidence"} or not isinstance(result["semantic_delta"], dict) or not isinstance(result["evidence"], dict):
            raise ValueError("scene memory extractor returned invalid contract")
        spans = result["evidence"].get("stem_spans", [])
        result["evidence"]["stem_spans"] = self._normalize_memory_spans(spans, stem)
        return result

    @staticmethod
    def _normalize_memory_spans(spans: Any, stem: str) -> list[str]:
        """Keep evidence strictly grounded while repairing paraphrased model spans."""
        if not isinstance(spans, list) or not isinstance(stem, str):
            return []
        sentences = [part.strip() for part in re.split(r"(?<=[。！？!?])", stem) if part.strip()]
        normalized: list[str] = []
        for raw in spans:
            if not isinstance(raw, str) or not raw.strip():
                continue
            value = raw.strip()
            if value in stem:
                candidate = value
            else:
                tokens = [value[index:index + 2] for index in range(max(0, len(value) - 1))]
                matches = [
                    sentence for sentence in sentences
                    if sum(token in sentence for token in tokens) >= max(1, min(3, len(tokens)))
                ]
                if not matches:
                    continue
                candidate = min(matches, key=len)
            if candidate not in normalized:
                normalized.append(candidate)
        return normalized

    @staticmethod
    def _valid_scene_memory(memory: Any, stem: str) -> bool:
        if not isinstance(memory, dict) or set(memory) != {"semantic_delta", "evidence"}:
            return False
        if not isinstance(memory.get("semantic_delta"), dict) or not isinstance(memory.get("evidence"), dict):
            return False
        spans = memory["evidence"].get("stem_spans", [])
        return isinstance(spans, list) and all(isinstance(span, str) and span and span in stem for span in spans)

    def prepare_critic(self, session_id: str) -> str: return self.database.create_critic_job(session_id)

    def run_critic(self, session_id: str) -> dict[str, Any]:
        job_id = self.database.create_critic_job(session_id)
        payload = self.database.get_critic_job_input(job_id)
        critic_prompt = PromptRepository(config.PROMPT_DIR).load("critic")
        started = time.time()
        result = self.gateway.generate_json(critic_prompt, {"stage": "critic", "game_record": payload})
        self.database.record_model_call(session_id,"critic",result.provider,result.model,{"stage":"critic","job_id":job_id},result.data,result.error,started)
        if not result.ok or not result.data: raise RuntimeError(f"Critic failed: {result.error}")
        self._validate_critic_result(result.data, payload.get("questionnaire", {}), payload)
        self.database.complete_critic_job(job_id,result.data)
        return {"job_id":job_id,"status":"completed","result":result.data}

    @staticmethod
    def _validate_critic_result(data: dict[str, Any], questionnaire: dict[str, Any], payload: dict[str, Any]) -> None:
        """Validate the model contract before persisting a player-facing report."""
        required = {"session_summary", "questionnaire_summary", "factor_scores", "behavioral_evidence",
                    "narrative_quality", "measurement_quality", "validity_risks", "data_completeness",
                    "overall_assessment", "practical_suggestions"}
        if not isinstance(data, dict) or not required <= set(data):
            raise ValueError("Critic output is missing required report fields")
        allowed = {"completed_valid", "completed_with_risks", "insufficient_data"}
        if data.get("overall_assessment") not in allowed:
            raise ValueError("Critic overall_assessment is invalid")
        factors = questionnaire.get("factors", [])
        expected = {str(row.get("id")) for row in factors if row.get("id") is not None}
        scores = data.get("factor_scores")
        if not isinstance(scores, list):
            raise ValueError("Critic factor_scores must be an array")
        actual = {str(row.get("factor_id")) for row in scores if isinstance(row, dict)}
        if expected - actual:
            raise ValueError("Critic factor_scores do not cover the supplied questionnaire")
        for row in scores:
            if not isinstance(row, dict) or not isinstance(row.get("factor_id"), (str, int)):
                raise ValueError("Critic factor score has invalid factor_id")
            if row.get("score") is not None and not isinstance(row.get("score"), (int, float)):
                raise ValueError("Critic factor score must be numeric or null")
            confidence = row.get("confidence")
            if confidence is not None and (not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1):
                raise ValueError("Critic confidence must be between 0 and 1")
        if not isinstance(data.get("practical_suggestions"), list):
            raise ValueError("Critic practical_suggestions must be an array")

    def _generate(self,stage,payload,session_id=None):
        started=time.time()
        result=self.gateway.generate_json(self.prompt,{"stage":stage,**payload})
        self.database.record_model_call(session_id,stage,result.provider,result.model,{"stage":stage,**payload},result.data,result.error,started)
        if not result.ok or not result.data: raise RuntimeError(f"Controller {stage} failed: {result.error}")
        if self.progress_callback and stage in {"opening", "realize_stem", "extract_scene_memory", "realize_options"}:
            self.progress_callback(stage)
        return result.data

    def _generate_player_copy(self, stage, payload, session_id=None):
        protocol_error = None
        # Retries are strategy-changing, not blind repetition.  Four attempts
        # bound worst-case latency while still allowing protocol, premise,
        # context, and final minimal repairs to recover transient model errors.
        attempts = 4 if stage in {"opening", "realize_stem", "realize_options"} else 1
        repair_errors: list[str] = []
        previous_candidate: dict[str, Any] | None = None
        for attempt in range(1, attempts + 1):
            try:
                request_payload = copy.deepcopy(payload)
                request_payload["generation_attempt"] = {
                    "current": attempt,
                    "maximum": attempts,
                    "mode": "initial" if attempt == 1 else "targeted_repair",
                }
                if attempt >= 3:
                    # Long histories and full registries are useful for the
                    # first repair, but slow later retries. Keep only the
                    # decision-local tail and authoritative visible entities.
                    request_payload["recent_history"] = list(payload.get("recent_history", []))[-2:]
                    request_payload["entity_registry"] = {
                        "entities": list((payload.get("entity_registry") or {}).get("entities", []))[-80:],
                        "surface_index": (payload.get("entity_registry") or {}).get("surface_index", {}),
                    }
                if repair_errors:
                    latest_errors = repair_errors[-1]
                    unsupported_claims = [
                        {"entity_name": match.group(1).strip(), "forbidden_claim": match.group(2).strip(" '\"")}
                        for error in latest_errors
                        for match in re.finditer(
                            r"source_quote does not support new person\s+(.+?)\s+or (?:opening )?identity claim\s+(.+?);\s+remove",
                            str(error),
                        )
                        if match.group(1).strip() and match.group(2).strip()
                    ]
                    forbidden_people = sorted({
                        match.group(1).strip()
                        for error in latest_errors
                        for match in re.finditer(
                            r"source_quote does not support new person\s+(.+?)\s+or identity(?! claim)",
                            str(error),
                        )
                        if match.group(1).strip()
                    })
                    request_payload["player_copy_repair"] = {
                        "attempt": attempt,
                        "previous_candidate": previous_candidate,
                        "previous_errors": latest_errors,
                        "instruction": (
                            "Return one complete corrected current-round JSON and fix every listed violation together. "
                            "For each entity, independently verify known_entities; unknown names must be introduced "
                            "with a current-stem identity/purpose span of at least four characters and an exact "
                            "source_quote. If an option uses an identity, occupation, relationship, or place-category "
                            "word absent from the stem, either add a source-grounded sentence explicitly linking that "
                            "word to the already visible referent, or remove the new word from every option and keep "
                            "the same wording used by the stem. For example, 奇人 cannot become 农夫 unless the stem "
                            "first says 这位奇人就是老农夫艾夫斯. Do not repeat rejected wording or omit required fields."
                            " Reconstruct the final scene state. Every option must happen after the stem's completed "
                            "actions and produce a new state delta; never repeat the incoming choice or an action the "
                            "stem has already completed, even with synonyms."
                        ),
                    }
                    if stage == "realize_options":
                        request_payload["player_copy_repair"]["edge_coverage_contract"] = {
                            "required_edge_ids": [e.get("edge_id") for e in payload.get("outgoing_edges", [])],
                            "instruction": "输出 options 时必须逐一使用 required_edge_ids，每个 edge_id 恰好一次；不得遗漏、合并或新增 edge_id。即使动作相近，也要为每条边写独立且与该边 choice 对应的中文选项。",
                        }
                    if any("选项必须" in str(error) or "6-18" in str(error) or "具体行动" in str(error) for error in latest_errors):
                        request_payload["player_copy_repair"]["option_length_rebuild"] = {
                            "instruction": (
                                "Discard the entire previous options array and generate a completely new array. "
                                "Return exactly three distinct player actions, each written only in Chinese and "
                                "between 6 and 18 Chinese characters. Each must be a concrete executable action with "
                                "a different target or state change, and must directly follow the locked stem. Do not "
                                "use short fragments, labels, ellipses, English, or reuse any previous option."
                            ),
                            "required_count": 3,
                            "character_range": [6, 18],
                        }
                    latin_fragments = sorted({
                        fragment for error in latest_errors
                        for fragment in re.findall(r"[A-Za-z][A-Za-z0-9._'-]*", str(error))
                    })
                    if any("Latin" in str(error) or "拉丁" in str(error) for error in latest_errors):
                        request_payload["player_copy_repair"]["latin_text_rebuild"] = {
                            "forbidden_fragments": latin_fragments,
                            "instruction": (
                                "The previous stem contained Latin letters. Rewrite the entire player-visible stem "
                                "from a blank page in Chinese only. Do not transliterate or quote the English source; "
                                "translate names, places, occupations, dialogue and every other visible term into the "
                                "Chinese forms already present in the entity registry or source context. The output "
                                "must contain zero ASCII A-Z/a-z characters, including inside names, parentheses, "
                                "quotes, or source evidence. Keep source_quote separate from player-visible prose."
                            ),
                        }
                    repeated_scene = any(
                        "repeats a recently visible scene" in str(error)
                        for error in latest_errors
                    )
                    if repeated_scene:
                        rejected_stem = str((previous_candidate or {}).get("stem") or "")
                        recent_scene_boundaries = [
                            {
                                "round_number": row.get("round_number"),
                                "visible_stem": str(row.get("visible_stem") or "")[-500:],
                                "selected_action": row.get("selected_option_label", ""),
                            }
                            for row in payload.get("recent_history", [])[-3:]
                            if isinstance(row, dict) and row.get("visible_stem")
                        ]
                        request_payload["player_copy_repair"].pop("previous_candidate", None)
                        request_payload["player_copy_repair"]["repetition_rebuild"] = {
                            "forbidden_repeated_stem_prefix": rejected_stem[:160],
                            "forbidden_recent_visible_scenes": recent_scene_boundaries,
                            "already_completed_events": payload.get("state_node", {}).get("state", {}).get(
                                "completed_events", []
                            )[-12:],
                            "incoming_choice": (payload.get("incoming_edge") or {}).get("choice", {}),
                            "next_anchor": payload.get("next_decision_frontier", {}),
                            "instruction": (
                                "Generate from a blank page. Do not edit, paraphrase, summarize, or reuse the rejected "
                                "stem or any forbidden_recent_visible_scenes. Treat every listed scene and completed "
                                "event as irreversible past; none may be narrated again, even with synonyms. The first "
                                "sentence must state a concrete result caused by incoming_choice, not restate the choice. "
                                "Then visibly bridge forward in time/location to a source-grounded event that has not "
                                "appeared in those scenes, and stop at next_anchor's new decision frontier."
                            ),
                        }
                        repetition_failures = sum(
                            any("repeats a recently visible scene" in str(error) for error in batch)
                            for batch in repair_errors
                        )
                        if repetition_failures >= 1:
                            # Do not keep placing the rejected prose in the prompt after repeated failure;
                            # that makes the model imitate the very scene the audit rejected.
                            request_payload["player_copy_repair"].pop("previous_candidate", None)
                            request_payload["player_copy_repair"]["persistent_repetition_rebuild"] = {
                                "failed_attempts": repetition_failures,
                                "do_not_recap_rounds": [
                                    row.get("round_number") for row in payload.get("recent_history", [])[-3:]
                                    if isinstance(row, dict)
                                ],
                                "completed_events": payload.get("state_node", {}).get("state", {}).get(
                                    "completed_events", []
                                )[-16:],
                                "incoming_choice": (payload.get("incoming_edge") or {}).get("choice", {}),
                                "next_decision_frontier": payload.get("next_decision_frontier", {}),
                                "instruction": (
                                    "The previous two or more drafts repeated an already visible scene. Start from a "
                                    "blank page and do not summarize, paraphrase, or mention any prior dialogue, "
                                    "setting description, or completed action. First state only the immediate new "
                                    "consequence of incoming_choice, then move to the next_decision_frontier using "
                                    "its source evidence. Every sentence must add a new location, object state, "
                                    "relationship state, knowledge state, or executable purpose. Stop only when all "
                                    "outgoing actions are visibly possible."
                                ),
                            }
                    merely_named = sorted({
                        match.group(1).strip()
                        for error in latest_errors
                        for match in re.finditer(
                            r"new person\s+(.+?)\s+is merely named, not introduced",
                            str(error),
                        )
                        if match.group(1).strip()
                    })
                    if merely_named:
                        grounded_introductions = []
                        ungrounded_people = []
                        repeated_merely_named = {
                            person for person in merely_named
                            if sum(
                                person in error and "merely named, not introduced" in error
                                for batch in repair_errors for error in batch
                            ) >= 2
                        }
                        for mention in (previous_candidate or {}).get("entity_mentions", []):
                            if not isinstance(mention, dict) or mention.get("name") not in merely_named:
                                continue
                            if str(mention.get("name") or "").strip() in repeated_merely_named:
                                ungrounded_people.append(str(mention.get("name") or "").strip())
                                continue
                            introduction = {
                                "entity_name": mention.get("name"),
                                "supported_identity_or_purpose": mention.get("identity_claim", ""),
                                "source_quote": mention.get("source_quote", ""),
                            }
                            if self._person_source_supports_claim(
                                str(mention.get("name") or ""),
                                str(mention.get("identity_claim") or mention.get("introduction_span") or ""),
                                str(mention.get("source_quote") or ""),
                            ):
                                grounded_introductions.append(introduction)
                            else:
                                ungrounded_people.append(str(mention.get("name") or "").strip())
                        request_payload["player_copy_repair"].pop("previous_candidate", None)
                        if grounded_introductions:
                            request_payload["player_copy_repair"]["visible_introduction_rebuild"] = {
                                "entities": grounded_introductions,
                                "instruction": (
                                    "Generate the entire stem again from a blank page. For every listed entity, write a "
                                    "natural sentence in the visible stem that explicitly explains the source-supported "
                                    "relationship, role, or immediate reason for being with the player. A claim stored "
                                    "only in identity_claim is invisible to the player and does not count. Copy the exact "
                                    "visible sentence into introduction_span and ensure identity_claim is a substring of "
                                    "that sentence. When source_quote supports only a current interaction, introduce the "
                                    "person through that exact interaction without inventing an occupation, kinship, or "
                                    "prior familiarity. Do not reuse the rejected stem verbatim."
                                ),
                            }
                        if ungrounded_people:
                            forbidden_people = sorted(set(forbidden_people + ungrounded_people))
                            request_payload["player_copy_repair"]["ungrounded_named_entity_rebuild"] = {
                                "entities": ungrounded_people,
                                "instruction": (
                                    "Generate the entire stem again from a blank page. Source evidence does not support "
                                    "these entities or their claimed roles. Remove every listed surface form and every "
                                    "dialogue, action, motive, pronoun, option premise, and metadata record that depends "
                                    "on one of them. Do not invent an introduction and do not replace them with aliases."
                                ),
                            }
                        if repeated_merely_named:
                            request_payload["player_copy_repair"]["persistent_forbidden_entities"] = {
                                "entities": sorted(repeated_merely_named),
                                "instruction": (
                                    "These entities have failed visible-introduction validation repeatedly. They are "
                                    "now forbidden in this stem: remove every occurrence, alias, pronoun-dependent "
                                    "action, dialogue, relationship, and option premise that depends on them. Do not "
                                    "reintroduce them even if they exist in the static graph; only a later round may "
                                    "introduce one after a dedicated source-grounded sentence."
                                ),
                            }
                    repeated_action_labels = sorted({
                        label
                        for error in latest_errors
                        for block in re.findall(
                            r"options repeat recently presented actions:\s*\[([^\]]*)\]",
                            str(error),
                        )
                        for label in re.findall(r"['\"]([^'\"]+)['\"]", block)
                        if label.strip()
                    })
                    generic_action_labels = sorted({
                        match.group(1).strip()
                        for error in latest_errors
                        for match in re.finditer(
                            r"generic option action lacks a concrete target or state change:\s*(.+)$",
                            str(error),
                        )
                        if match.group(1).strip()
                    })
                    repeated_transition_edges = sorted({
                        match.group(1)
                        for error in latest_errors
                        for match in re.finditer(
                            r"['\"](E\d{4,})['\"].{0,500}?['\"]kind['\"]:\s*['\"]repeat_completed['\"]",
                            str(error), re.DOTALL,
                        )
                    })
                    action_labels_to_rewrite = sorted(set(repeated_action_labels + generic_action_labels))
                    if stage == "realize_options" and action_labels_to_rewrite:
                        repeated_edges = [
                            {
                                "edge_id": row.get("edge_id"),
                                "rejected_label": row.get("label"),
                                "rejected_intent": row.get("intent", ""),
                            }
                            for row in (previous_candidate or {}).get("options", [])
                            if isinstance(row, dict) and row.get("label") in action_labels_to_rewrite
                        ]
                        request_payload["player_copy_repair"].pop("previous_candidate", None)
                        request_payload["player_copy_repair"]["forbidden_repeated_actions"] = {
                            "labels": action_labels_to_rewrite,
                            "edges_to_rewrite": repeated_edges,
                            "recently_presented_labels": [
                                label
                                for row in payload.get("recent_history", [])
                                if isinstance(row, dict)
                                for label in row.get("presented_option_labels", [])
                                if isinstance(label, str) and label.strip()
                            ],
                            "instruction": (
                                "Keep locked_stem and every required edge_id, but regenerate the complete options "
                                "array. Every forbidden label must occur zero times, and its intent may not be "
                                "paraphrased. Replace it with a concrete action tied to a named visible person, "
                                "object, place, or event in locked_stem, with a genuinely different immediate goal "
                                "and state change. The outgoing edge's old choice label is not authoritative player "
                                "copy and must also be ignored for every edge_to_rewrite. Generic templates such as "
                                "先观察再决定 are not valid replacements."
                            ),
                        }
                    if stage == "realize_options" and generic_action_labels:
                        request_payload["player_copy_repair"].pop("previous_candidate", None)
                        request_payload["player_copy_repair"]["generic_action_rebuild"] = {
                            "forbidden_labels": generic_action_labels,
                            "instruction": (
                                "Discard the entire rejected options array and generate a fresh complete options array. "
                                "Every forbidden label and every synonym of its wait-and-see meaning must occur zero "
                                "times. Each replacement must name a visible person, object, place, or event from "
                                "locked_stem, use a concrete verb, and produce a distinct immediate state change. "
                                "Do not use 静观其变、先观察、等待时机、暂不行动、看看再说 or any equivalent passive template."
                            ),
                        }
                    if stage == "realize_options" and repeated_transition_edges:
                        request_payload["player_copy_repair"].pop("previous_candidate", None)
                        request_payload["player_copy_repair"]["completed_transition_rebuild"] = {
                            "edge_ids": repeated_transition_edges,
                            "instruction": (
                                "Discard and replace every listed edge. Its action has already happened in locked_stem "
                                "and must not be repeated or paraphrased. Create a new concrete action after the current "
                                "scene, tied to a visible person/object/place, with a genuinely new immediate goal and "
                                "state delta. Keep the edge_id but replace all player-facing text and intent."
                            ),
                        }
                    unsupported_option_repairs = self._unsupported_option_repairs(
                        latest_errors, previous_candidate
                    )
                    if stage == "realize_options" and unsupported_option_repairs:
                        request_payload["player_copy_repair"].pop("previous_candidate", None)
                        request_payload["player_copy_repair"]["unsupported_option_rebuilds"] = {
                            "options": unsupported_option_repairs,
                            "instruction": (
                                "For every listed edge_id, discard its rejected label and intent and write a new "
                                "concrete action whose complete premises are explicit in locked_stem. Keep the "
                                "edge_id only. The rejected label and every unsupported claim must occur zero times "
                                "in the replacement label and intent, including paraphrases that require the same "
                                "hidden knowledge. Ground the replacement in visible people, objects, dialogue, and "
                                "the current decision frontier; do not introduce a new topic."
                            ),
                        }
                        request_payload["player_copy_repair"]["semantic_premise_rebuild"] = (
                            "Discard every rejected edge label and intent listed above. Each unsupported claim and its "
                            "paraphrases must occur zero times. Replace the edge with a visibly executable action whose "
                            "premises are already explicit in locked_stem; do not infer skills, knowledge, permission, "
                            "relationships, or future events from another character's action."
                        )
                        all_option_repairs = [
                            repair
                            for batch in repair_errors
                            for repair in self._unsupported_option_repairs(batch, previous_candidate)
                        ]
                        persistent_claims = sorted({
                            claim
                            for repair in all_option_repairs
                            for claim in repair.get("unsupported_claims", [])
                            if sum(
                                claim in str(error)
                                for batch in repair_errors for error in batch
                            ) >= 2
                        })
                        if persistent_claims:
                            visible_forms = sorted({
                                str(value).strip()
                                for values in payload.get("visible_entity_forms", {}).values()
                                for value in (values if isinstance(values, list) else [])
                                if str(value).strip()
                            })
                            request_payload["player_copy_repair"]["persistent_option_premise_rebuild"] = {
                                "forbidden_claims": persistent_claims,
                                "visible_entity_forms": visible_forms,
                                "instruction": (
                                    "The same unsupported premise has survived multiple option repairs. Discard the "
                                    "entire rejected options array and generate every required edge again from a blank "
                                    "page. A person may be named only when their exact name or surface form appears in "
                                    "locked_stem or visible_entity_forms; do not infer that they are present from the "
                                    "plot graph. If no person is visible, use a concrete self-directed, object, or "
                                    "environmental action. The forbidden claims and all paraphrases must occur zero times. "
                                    "Every option must be executable immediately after locked_stem, use Simplified Chinese, "
                                    "and create a distinct new state change."
                                ),
                            }
                    if forbidden_people:
                        request_payload["player_copy_repair"]["forbidden_entity_surface_forms"] = forbidden_people
                        request_payload["player_copy_repair"]["forbidden_entity_enforcement"] = (
                            "Every listed surface form must occur zero times in the replacement stem, entity_mentions, "
                            "introduced_entities, options, and metadata. Delete all clauses and actions that depend on "
                            "those people. A source sentence saying someone is absent, not indoors, or not at home does "
                            "not establish a relationship, occupation, companion role, or pursuit objective. Continue "
                            "from the remaining visible people and material facts only. Do not substitute a synonym, "
                            "title, pronoun, or invented relative for a forbidden person."
                        )
                    if unsupported_claims:
                        request_payload["player_copy_repair"]["forbidden_identity_claims"] = unsupported_claims
                        request_payload["player_copy_repair"].pop("previous_candidate", None)
                        request_payload["player_copy_repair"]["identity_claim_repair"] = (
                            "Generate the complete stem from a blank page. The entity name may remain only if its "
                            "source_quote supports it, but every forbidden relationship or identity claim must occur "
                            "zero times in stem, identity_claim, introduction_span, scene_memory, options, and metadata. "
                            "Use only the narrowest role explicitly entailed by source_quote (for example, 乡绅), and "
                            "do not preserve a rejected sentence merely by paraphrasing it."
                        )
                    request_payload["player_copy_repair"]["targeted_repair_contract"] = (
                        "Use previous_candidate only as editable input. Preserve fields that are unrelated to the "
                        "listed violations, but replace every implicated sentence and metadata record. Return one "
                        "complete replacement JSON object; returning previous_candidate unchanged is forbidden. "
                        "A new person must be visibly introduced by a source-grounded relationship, role, or reason "
                        "for being present. Options must start after locked_stem, rely only on visible premises, use "
                        "distinct immediate goals and strategies, and create new state changes. All player-visible "
                        "text must be natural Chinese."
                    )
                    if stage == "opening" and any("unnamed cousin relationship" in str(error) for error in latest_errors):
                        request_payload["player_copy_repair"]["opening_forbidden_content"] = (
                            "开场正文不得出现未在 entity_mentions 登记的表哥、表姐、堂兄、表亲或类似亲属。"
                            "删除整句及其动作、代词、动机和后续依赖；不要只删除 entity_mentions 行。"
                        )
                    if stage == "opening":
                        persistent_unsupported_claims = [
                            claim for claim in unsupported_claims
                            if sum(str(claim) in str(error) for batch in repair_errors for error in batch) >= 2
                        ]
                        if persistent_unsupported_claims:
                            request_payload["player_copy_repair"]["opening_persistent_claim_rebuild"] = {
                                "claims": sorted(set(persistent_unsupported_claims)),
                                "instruction": (
                                    "The listed identity or kinship claims have failed source validation more than once. "
                                    "They are forbidden: remove each claim, its paraphrases, and every dependent pronoun or "
                                    "action from the opening and entity ledger. You may retain a person only with the "
                                    "narrowest source-supported current role or purpose; otherwise remove that person. "
                                    "Return a complete opening JSON from a blank page."
                                ),
                            }
                        missing_opening_people = sorted({
                            value.strip(" '\"")
                            for error in latest_errors
                            for block in re.findall(
                                r"opening contains person references missing from entity_mentions:\s*\[([^\]]*)\]",
                                str(error),
                            )
                            for value in re.findall(r"['\"]([^'\"]+)['\"]", block)
                            if value.strip()
                        })
                        if missing_opening_people or unsupported_claims:
                            request_payload["player_copy_repair"].pop("previous_candidate", None)
                            request_payload["player_copy_repair"]["opening_entity_contract"] = {
                                "must_register_visible_roles": missing_opening_people,
                                "forbidden_identity_claims": unsupported_claims,
                                "instruction": (
                                    "Rebuild the opening from a blank page. Every visible concrete person role must "
                                    "have an entity_mentions row with entity_type, source_quote, and a matching visible "
                                    "introduction_span. Every forbidden identity claim must occur zero times in opening, "
                                    "identity_claim, introduction_span, and metadata; use only the narrower relationship "
                                    "entailed by its source_quote. Do not delete a visible role without also removing "
                                    "the phrase that names it, and do not retain an unsupported family relationship."
                                ),
                            }
                    if any(marker in str(error) for error in latest_errors for marker in (
                        "repeats a recently visible scene", "merely named, not introduced",
                        "must declare entity_type", "marked known before visible introduction",
                        "source_quote does not support new person",
                        "person references missing from entity_mentions",
                        "retains an unnamed cousin relationship",
                        "false ownership wording",
                    )):
                        request_payload["player_copy_repair"]["replacement_required"] = (
                            "The rejected visible sentence is not valid text to preserve. Replace every sentence and "
                            "entity record implicated by the error. For a repeated scene, begin after the opening's "
                            "final state and add a new source-grounded event. For an invalid person, either introduce "
                            "the person with genuine source evidence or remove the name entirely."
                        )
                        request_payload["player_copy_repair"]["unsupported_person_rule"] = (
                            "When source_quote does not support a person, delete that person and every dependent "
                            "relationship from stem and entity_mentions. Do not rename or replace them with another "
                            "invented individual. The plural household expression Browns cannot produce Mr Brown, "
                            "Mrs Brown, Job, an owner, a host, a wife, or a husband. It supports only the Brown "
                            "family/household or their property unless another quoted sentence explicitly names a person."
                        )
                        request_payload["player_copy_repair"]["relationship_alignment_rule"] = (
                            "Align every Chinese relationship to the exact English relationship in source_quote. "
                            "wife means 妻子/女主人, never 奶奶、母亲 or another generation; charge means the person "
                            "being cared for, not a relative. A possessive pronoun such as her/his may be assigned to "
                            "a named person only when its antecedent is unambiguous inside the supplied source context. "
                            "If the antecedent is ambiguous, remove the owner-specific name and use a neutral sourced "
                            "description, or omit that person and dependent action entirely. Never convert 'her cousin' "
                            "into a specific character's cousin merely because that character appears nearby."
                        )
                        request_payload["player_copy_repair"]["dependency_and_ownership_rule"] = (
                            "Deleting an invalid entity_mentions row is insufficient: delete every prose clause, "
                            "pronoun relationship, action, motive, and option that depends on that entity. Do not "
                            "leave phrases such as 她的表哥 after removing the cousin entity. Distinguish supply from "
                            "ownership: 'a farmhouse which supplied the Browns' is 给布朗家供货的邻近农舍, never "
                            "布朗家的农舍、布朗家农场 or other Brown-owned property."
                        )
                result = self._generate(stage, request_payload, session_id)
                result = self._normalize_player_copy(stage, result)
                if stage in {"opening", "realize_stem"}:
                    protagonist_id = self._payload_protagonist_id(payload)
                    if protagonist_id:
                        result["entity_mentions"] = [
                            mention for mention in result.get("entity_mentions", [])
                            if not isinstance(mention, dict)
                            or str(mention.get("entity_id") or "").strip() != protagonist_id
                        ]
                    known_ids = set(payload.get("known_entity_ids", []))
                    visible_text = str(result.get("opening" if stage == "opening" else "stem") or "")
                    for mention in result.get("entity_mentions", []):
                        if not isinstance(mention, dict):
                            continue
                        if mention.get("entity_id") in known_ids:
                            mention["status"] = "known"
                            mention["introduction_span"] = ""
                            mention["identity_claim"] = ""
                            mention["source_quote"] = ""
                        elif mention.get("status") == "known":
                            surface = str(mention.get("surface_form") or mention.get("name") or "").strip()
                            sentences = [
                                part.strip() for part in re.split(r"(?<=[。！？!?])", visible_text)
                                if surface and surface in part
                            ]
                            if not sentences and mention.get("entity_type") == "place":
                                place_terms = [
                                    term for term in (
                                        "\u5b66\u6821", "\u6821\u56ed", "\u6821\u820d", "\u519c\u820d", "\u519c\u573a", "\u64cd\u573a",
                                        "\u6559\u5802", "\u793c\u5802", "\u5bbf\u820d", "\u4e66\u623f", "\u9662\u5b50", "\u6751\u5e84", "\u57ce\u9547",
                                    )
                                    if term in surface or term in visible_text
                                ]
                                sentences = [
                                    part.strip() for part in re.split(r"(?<=[������!?])", visible_text)
                                    if any(term in part for term in place_terms)
                                ]
                            if sentences:
                                mention["status"] = "introduced"
                                mention["introduction_span"] = min(sentences, key=len)
                                mention["identity_claim"] = (
                                    surface if surface in mention["introduction_span"] else "\u5f53\u524d\u573a\u666f\u5730\u70b9"
                                )
                    result["introduced_entities"] = sorted({
                        mention.get("name")
                        for mention in result.get("entity_mentions", [])
                        if isinstance(mention, dict)
                        and mention.get("status") == "introduced"
                        and isinstance(mention.get("name"), str)
                        and mention.get("name").strip()
                    })
                if stage in {"opening", "realize_stem"}:
                    source_context = self._round_source_corpus(payload)
                    result = self._repair_person_source_quotes(result, source_context)
                if stage in {"opening", "realize_stem"}:
                    registry = payload.get("entity_registry", {})
                    for row in result.get("entity_mentions", []):
                        if not isinstance(row, dict):
                            continue
                        surface = str(row.get("surface_form") or row.get("name") or "").strip()
                        entity_id = (
                            str(row.get("entity_id") or "").strip()
                            or resolve_surface(registry, surface)
                            or resolve_source_quote(registry, row.get("source_quote", ""))
                        )
                        if entity_id:
                            row["entity_id"], row["surface_form"] = entity_id, surface
                if stage == "opening":
                    result = self._complete_grounded_opening_people(
                        result,
                        payload.get("opening_context", []),
                        payload.get("entity_registry", {}),
                    )
                previous_candidate = copy.deepcopy(result)
                errors = self._player_copy_errors(stage, result)
                source_context = self._round_source_corpus(payload)
                if stage == "realize_stem":
                    errors.extend(self._protagonist_viewpoint_errors(
                        result.get("stem"), payload.get("protagonist_names", []),
                    ))
                    errors.extend(self._stem_progression_errors(
                        result.get("stem"), payload.get("recent_history", [])
                    ))
                    known_entities = set(payload.get("known_entities", []))
                    mentions = result.get("entity_mentions", [])
                    registry = payload.get("entity_registry", {})
                    registry_enabled = bool(registry.get("entities"))
                    known_ids = set(payload.get("known_entity_ids", []))
                    for row in mentions:
                        if not isinstance(row, dict):
                            continue
                        surface = str(row.get("surface_form") or row.get("name") or "").strip()
                        entity_id = str(row.get("entity_id") or "").strip() or resolve_surface(registry, surface)
                        if entity_id:
                            row["entity_id"] = entity_id
                            row["surface_form"] = surface
                        elif registry_enabled and row.get("entity_type") == "person":
                            errors.append(f"person surface form cannot be uniquely resolved to entity_id: {surface}")
                        if registry_enabled and row.get("status") == "known" and entity_id not in known_ids:
                            # Static graph identity does not imply runtime visibility. Downgrade the
                            # model's premature known label so the ordinary visible-introduction
                            # validator can either accept the current prose or request a repair.
                            row["status"] = "introduced"
                            row["introduction_span"] = str(row.get("introduction_span") or "")
                            row["identity_claim"] = str(row.get("identity_claim") or "")
                            row["source_quote"] = str(row.get("source_quote") or "")
                            result["introduced_entities"] = sorted({
                                item.get("name") for item in mentions
                                if isinstance(item, dict)
                                and item.get("status") == "introduced"
                                and isinstance(item.get("name"), str)
                                and item.get("name").strip()
                            })
                if stage == "opening" and payload.get("entity_registry", {}).get("entities"):
                    unresolved_people = [
                        str(row.get("surface_form") or row.get("name") or "")
                        for row in result.get("entity_mentions", [])
                        if isinstance(row, dict) and row.get("entity_type") == "person" and not row.get("entity_id")
                    ]
                    if unresolved_people:
                        errors.append(f"opening people must use entity_registry entity_id: {unresolved_people}")
                if stage == "realize_stem":
                    mention_names = {row.get("name") for row in mentions if isinstance(row, dict)}
                    if not registry_enabled:
                        falsely_known = [
                            row.get("name") for row in mentions
                            if isinstance(row, dict) and row.get("status") == "known" and row.get("name") not in known_entities
                        ]
                        if falsely_known:
                            errors.append(f"entities marked known before visible introduction: {falsely_known}")
                    # Source grounding is validated by exact quote membership.
                    introduced = {
                        row.get("name") for row in mentions
                        if isinstance(row, dict) and row.get("status") == "introduced"
                    }
                    if set(result.get("introduced_entities", [])) != introduced:
                        errors.append("introduced_entities does not match entity_mentions")
                    forbidden_people = request_payload.get("player_copy_repair", {}).get(
                        "forbidden_entity_surface_forms", []
                    )
                    supported_now = {
                        str(row.get("name") or row.get("surface_form") or "").strip()
                        for row in mentions
                        if isinstance(row, dict)
                        and row.get("status") == "introduced"
                        and self._person_source_supports_claim(
                            str(row.get("name") or ""),
                            str(row.get("identity_claim") or row.get("introduction_span") or ""),
                            str(row.get("source_quote") or ""),
                        )
                    }
                    forbidden_people = [name for name in forbidden_people if name not in supported_now]
                    serialized_result = json.dumps(result, ensure_ascii=False)
                    still_present = [name for name in forbidden_people if name and name in serialized_result]
                    if still_present:
                        errors.append(
                            f"forbidden unsupported people remain in replacement: {still_present}"
                        )
                if stage == "realize_options":
                    recent_labels = {
                        label
                        for turn in payload.get("recent_history", [])
                        for label in turn.get("presented_option_labels", [])
                        if isinstance(label, str) and label
                    }
                    repeated = [
                        option.get("label") for option in result.get("options", [])
                        if option.get("label") in recent_labels
                    ]
                    if repeated:
                        errors.append(f"options repeat recently presented actions: {repeated}")
                    stem = payload.get("locked_stem", "")
                    premature_roles = [
                        role for role in ("入侵者", "敌人", "凶手", "叛徒", "同伙")
                        if any(role in str(option.get("label", "")) for option in result.get("options", []))
                        and role not in stem
                    ]
                    if premature_roles:
                        errors.append(f"options assign identities not established in visible stem: {premature_roles}")
                    if not errors:
                        errors.extend(self.semantic_auditor.audit({
                            "current_stem": stem,
                            "options": [{
                                "edge_id": option.get("edge_id"),
                                "label": option.get("label"),
                                "intent": option.get("intent"),
                            } for option in result.get("options", [])],
                            "recent_history": payload.get("recent_history", [])[-3:],
                            "source_context": source_context,
                            "known_entities": payload.get("known_entities", []),
                        }))
                if not errors:
                    return result
                protocol_error = ValueError(f"Controller {stage} violated player-copy contract: {errors}")
                self.database.record_model_call(
                    session_id, f"{stage}_contract", "local", "player-copy-auditor",
                    {"stage": stage, "attempt": attempt}, result, str(protocol_error), time.time(),
                )
                repair_errors.append(errors)
            except RuntimeError as error:
                protocol_error = error
                repair_errors.append([str(error)])
        raise protocol_error or RuntimeError(f"Controller {stage} returned no valid response")

    @staticmethod
    def _normalize_player_copy(stage, result):
        """Normalize the compatible single-span model form before validation."""
        if not isinstance(result, dict):
            return result
        if stage in {"opening", "realize_stem"}:
            text_key = "opening" if stage == "opening" else "stem"
            text = result.get(text_key)
            mentions = result.get("entity_mentions")
            if isinstance(mentions, list):
                for mention in mentions:
                    if not isinstance(mention, dict):
                        continue
                    name = mention.get("name")
                    surface = mention.get("surface_form")
                    if (not isinstance(name, str) or not name.strip()) and isinstance(surface, str) and surface.strip():
                        mention["name"] = surface.strip()
                    elif (not isinstance(surface, str) or not surface.strip()) and isinstance(name, str) and name.strip():
                        mention["surface_form"] = name.strip()
            if isinstance(text, str):
                for mention in mentions or []:
                    if not isinstance(mention, dict) or mention.get("status") != "introduced":
                        continue
                    span, name = mention.get("introduction_span"), mention.get("name")
                    if not isinstance(name, str) or not name or name not in text:
                        continue
                    sentences = [part.strip() for part in re.split(r"(?<=[。！？!?])", text) if part.strip()]
                    containing = [sentence for sentence in sentences if name in sentence]
                    if containing:
                        claim = str(mention.get("identity_claim") or "").replace(name, "")
                        claim_terms = {
                            claim[index:index + width]
                            for width in (2, 3, 4)
                            for index in range(max(0, len(claim) - width + 1))
                            if claim[index:index + width].strip()
                        }
                        claim_matching = [
                            sentence for sentence in containing
                            if sum(term in sentence for term in claim_terms) >= 2
                        ]
                        if isinstance(span, str) and span in text and not claim_matching:
                            continue
                        mention["introduction_span"] = min(
                            claim_matching or containing,
                            key=len,
                        )
                        normalized_span = mention["introduction_span"]
                        raw_claim = str(mention.get("identity_claim") or "").strip()
                        if raw_claim and raw_claim not in normalized_span:
                            # Metadata cannot introduce a fact the player did not
                            # see. A visible current-purpose sentence may still be
                            # a valid introduction and will be checked below.
                            mention["identity_claim"] = ""
                # A model may return a ledger row copied from source context even
                # though the corresponding surface form was omitted from the
                # visible stem. Such a row cannot introduce anything to the
                # player and must not trigger a false identity failure.
                result["entity_mentions"] = [
                    mention for mention in (mentions or [])
                    if not isinstance(mention, dict)
                    or mention.get("status") != "introduced"
                    or str(mention.get("name") or mention.get("surface_form") or "").strip() in text
                ]
                mentions = result["entity_mentions"]
            if isinstance(mentions, list):
                result["introduced_entities"] = sorted({
                    mention.get("name")
                    for mention in mentions
                    if isinstance(mention, dict)
                    and mention.get("status") == "introduced"
                    and isinstance(mention.get("name"), str)
                    and mention.get("name").strip()
                })
            return result
        if stage != "realize_options":
            return result
        for option in result.get("options", []):
            if not isinstance(option, dict) or option.get("grounding_spans"):
                continue
            span = option.get("grounding_span")
            if isinstance(span, str) and span.strip():
                option["grounding_spans"] = [span]
        return result

    @staticmethod
    def _complete_grounded_opening_people(
        result: dict[str, Any],
        context: list[dict[str, Any]],
        registry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Fill omitted entity-ledger rows only when source text directly proves the relationship."""
        text = result.get("opening", "")
        mentions = result.get("entity_mentions")
        if not isinstance(text, str) or not isinstance(mentions, list):
            return result
        declared = {row.get("name") for row in mentions if isinstance(row, dict)}
        source_rows = [
            str(row.get(key, ""))
            for row in context if isinstance(row, dict)
            for key in ("raw_text", "source_context", "decision_context")
        ]
        direct_relations = {
            "\u519c\u820d\u5973\u4e3b\u4eba": ("farmer's wife", "farm mistress"),
            "\u519c\u573a\u5973\u4e3b\u4eba": ("farmer's wife", "farm mistress"),
            "\u519c\u820d\u7684\u5973\u4e3b\u4eba": ("farmer's wife", "farm mistress"),
            "\u519c\u573a\u7684\u5973\u4e3b\u4eba": ("farmer's wife", "farm mistress"),
            "母亲": ("mother",), "父亲": ("father",),
            "祖父": ("grandfather",), "祖母": ("grandmother",),
            "哥哥": ("brother",), "姐姐": ("sister",),
        }
        for mention in mentions:
            if not isinstance(mention, dict) or mention.get("entity_type") != "person" or mention.get("entity_id"):
                continue
            name = str(mention.get("name") or mention.get("surface_form") or "").strip()
            evidence_terms = direct_relations.get(name)
            quote = str(mention.get("source_quote") or "")
            if not evidence_terms or not any(term in quote.lower() for term in evidence_terms):
                continue
            mention["entity_id"] = ControllerAgent._grounded_role_entity_id(
                name, quote, evidence_terms, registry or {}
            )
            mention["surface_form"] = name
        for name, evidence_terms in sorted(direct_relations.items(), key=lambda item: len(item[0]), reverse=True):
            if name not in text or name in declared:
                continue
            quote = next((row for row in source_rows if any(term in row.lower() for term in evidence_terms)), "")
            if not quote:
                continue
            entity_id = ControllerAgent._grounded_role_entity_id(name, quote, evidence_terms, registry or {})
            sentences = [part.strip() for part in re.split(r"(?<=[。！？])", text) if name in part]
            if not sentences:
                continue
            mentions.append({
                "entity_id": entity_id or "",
                "name": name, "entity_type": "person", "status": "introduced",
                "surface_form": name,
                "introduction_span": min(sentences, key=len), "identity_claim": name,
                "source_quote": quote,
            })
            declared.add(name)
        result["introduced_entities"] = sorted({
            row.get("name") for row in mentions
            if isinstance(row, dict) and row.get("status") == "introduced" and row.get("name")
        })
        return result

    @staticmethod
    def _grounded_role_entity_id(
        chinese_role: str,
        source_quote: str,
        evidence_terms: tuple[str, ...],
        registry: dict[str, Any],
    ) -> str:
        """Resolve an explicit source role without treating a whole quote as a person name."""
        direct_id = resolve_surface(registry, chinese_role)
        if direct_id:
            return direct_id
        matching_ids = set()
        for entity in registry.get("entities", []):
            forms = [
                entity.get("canonical_name"),
                *entity.get("allowed_surface_forms", []),
                *entity.get("ambiguous_forms", []),
            ]
            if any(
                isinstance(form, str)
                and any(form.strip().lower() == term.lower() for term in evidence_terms)
                for form in forms
            ):
                matching_ids.add(str(entity.get("entity_id")))
        if len(matching_ids) == 1:
            return next(iter(matching_ids))
        fingerprint = f"{chinese_role}\n{source_quote.strip().lower()}"
        return "SOURCE_ROLE_" + hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()[:12].upper()

    @staticmethod
    def _protagonist_viewpoint_errors(stem: Any, protagonist_names: list[str]) -> list[str]:
        """Reject third-person scene sentences whose grammatical subject is the player."""
        if not isinstance(stem, str):
            return []
        names = [name for name in protagonist_names if isinstance(name, str) and len(name) >= 2]
        for sentence in re.split(r"(?<=[。！？!?])", stem):
            trimmed = sentence.lstrip(" \t\"'“‘")
            if any(trimmed.startswith(name) for name in names):
                return ["stem begins a scene sentence with the selected protagonist name; use second-person 你 instead"]
        return []

    @staticmethod
    def _stem_progression_errors(stem: Any, history: list[dict[str, Any]]) -> list[str]:
        """Reject a new round that restates a recently visible scene."""
        if not isinstance(stem, str) or not stem.strip():
            return []

        def shingles(text: str, width: int = 3) -> set[str]:
            value = re.sub(r"[^\u4e00-\u9fff0-9]", "", text)
            if len(value) < width:
                return {value} if value else set()
            return {value[index:index + width] for index in range(len(value) - width + 1)}

        current = shingles(stem)
        for turn in history[-3:]:
            previous_text = turn.get("visible_stem")
            if not isinstance(previous_text, str) or not previous_text.strip():
                continue
            previous = shingles(previous_text)
            union = current | previous
            similarity = len(current & previous) / len(union) if union else 0.0
            containment = len(current & previous) / min(len(current), len(previous)) if current and previous else 0.0
            if similarity >= 0.72 or containment >= 0.86:
                return [
                    "new stem repeats a recently visible scene; begin with only the selected action's new consequence, "
                    "then add a source-grounded state change and stop at a genuinely new decision frontier"
                ]
        return []

    @staticmethod
    def _player_copy_errors(stage, result):
        if stage == "opening":
            text = result.get("opening")
            if not isinstance(text, str) or not text.strip():
                return ["opening 必须是非空字符串"]
            errors = []
            # Length is a writing budget, not a correctness condition. Reject
            # only pathological responses that would break the reading view.
            if len(text) > 900:
                errors.append("opening 内容异常冗长")
            if "你" not in text:
                errors.append("opening 必须使用第二人称“你”")
            if re.search(r"[A-Za-z]", text):
                errors.append("opening contains Latin letters; translate every player-visible term into Chinese")
            mentions = result.get("entity_mentions")
            if not isinstance(mentions, list):
                errors.append("opening must return entity_mentions for every named person")
            else:
                introduced = set()
                declared_people = set()
                for mention in mentions:
                    if not isinstance(mention, dict) or mention.get("status") not in {"known", "introduced"}:
                        errors.append("opening entity_mentions contains an invalid record")
                        continue
                    if mention.get("status") != "introduced":
                        continue
                    introduced.add(mention.get("name"))
                    if mention.get("entity_type") == "person":
                        declared_people.add(mention.get("name"))
                    span = mention.get("introduction_span", "")
                    if not isinstance(span, str) or len(span.strip()) < 4 or span not in text:
                        errors.append(f"opening entity {mention.get('name')} lacks a visible introduction")
                    if mention.get("entity_type") == "person":
                        claim = mention.get("identity_claim", "")
                        if not ControllerAgent._person_source_supports_claim(
                            mention.get("name", ""), claim or span, mention.get("source_quote", "")
                        ):
                            errors.append(
                                f"source_quote does not support new person {mention.get('name')} or opening "
                                f"identity claim {claim!r}; remove the unsupported person"
                            )
                    if mention.get("entity_type") == "place":
                        quote = str(mention.get("source_quote", "")).lower()
                        chinese_claim = f"{mention.get('name', '')} {mention.get('identity_claim', '')}"
                        if re.search(r"suppl(?:y|ied|ies)\s+the\s+browns", quote) and re.search(
                            r"布朗家(?:的)?(?:农舍|农场|庄园|房子)", chinese_claim
                        ):
                            errors.append(
                                "source says the neighbouring place supplies the Brown family; it does not make "
                                "that place Brown-family property. Remove the false ownership wording."
                            )
                if "她的表哥" in text and not any(
                    isinstance(row, dict) and row.get("entity_type") == "person"
                    and row.get("name") in {"她的表哥", "查丽蒂的表哥"}
                    for row in mentions
                ):
                    errors.append(
                        "opening retains an unnamed cousin relationship after its entity record was removed; "
                        "remove the dependent person and action from the prose as well"
                    )
                # Kinships and stable social roles denote concrete people and
                # therefore require ledger rows. Descriptive common nouns such
                # as 姑娘、妇人、男孩 are intentionally excluded: when attached
                # to an already declared name they are attributes, not new
                # entities.
                role_terms = (
                        "母亲", "父亲", "祖父", "祖母", "哥哥", "姐姐", "弟弟", "妹妹",
                        "老师", "校长", "医生", "乡绅", "主人", "妻子", "丈夫",
                )
                explicit_people = {
                    term for term in role_terms
                    if (
                        re.search(r"(?<!小)主人(?!公|翁)", text)
                        if term == "主人"
                        else term in text
                    )
                }
                covered_role_terms = {
                    term for term in explicit_people
                    if any(
                        isinstance(row, dict) and row.get("entity_type") == "person"
                        and term in " ".join(str(row.get(key, "")) for key in (
                            "name", "identity_claim", "introduction_span"
                        ))
                        for row in mentions
                    )
                }
                undeclared = sorted(explicit_people - declared_people - covered_role_terms)
                if undeclared:
                    errors.append(
                        f"opening contains person references missing from entity_mentions: {undeclared}; "
                        "add source-grounded records or remove those references from opening"
                    )
                if set(result.get("introduced_entities", [])) != introduced:
                    errors.append("opening introduced_entities does not match entity_mentions")
            return errors
        if stage == "realize_stem":
            errors = []
            stem = result.get("stem")
            if not isinstance(stem, str) or not stem.strip():
                errors.append("stem 必须是非空字符串")
            elif len(stem) > 900:
                errors.append("stem 内容异常冗长")
            elif "你" not in stem:
                errors.append("stem 必须使用第二人称“你”")
            if isinstance(stem, str) and re.search(r"[A-Za-z]", stem):
                errors.append("stem contains Latin letters; translate every player-visible term into Chinese")
            mentions = result.get("entity_mentions")
            if not isinstance(mentions, list):
                errors.append("realize_stem 缺少 entity_mentions 实体认知账本")
            else:
                for mention in mentions:
                    if not isinstance(mention, dict) or not isinstance(mention.get("name"), str) or mention.get("status") not in {"known", "introduced"}:
                        errors.append("entity_mentions 含有无效实体记录")
                    elif mention.get("status") == "introduced":
                        span = mention.get("introduction_span")
                        minimum = 4 if mention.get("entity_type") == "person" else 2
                        if not isinstance(span, str) or len(span.strip()) < minimum or span not in stem:
                            errors.append(f"实体 {mention.get('name')} 缺少当前题干身份介绍")
                for mention in mentions:
                    if not isinstance(mention, dict) or mention.get("status") != "introduced":
                        continue
                    entity_type = mention.get("entity_type")
                    if entity_type not in {"person", "place", "object", "group"}:
                        errors.append(f"entity {mention.get('name')} must declare entity_type")
                    if entity_type == "person":
                        span = mention.get("introduction_span", "")
                        claim = mention.get("identity_claim")
                        claim_without_name = (
                            str(claim).replace(str(mention.get("name") or ""), "")
                            if isinstance(claim, str) else ""
                        )
                        explicit_claim = (
                            isinstance(claim, str)
                            and claim in span
                            and len(re.sub(r"[\s，。！？、的这那位个是就是]", "", claim_without_name)) >= 2
                        )
                        visible_relation = ControllerAgent._contains_person_introduction(
                            span, mention.get("name", "")
                        )
                        if not visible_relation and isinstance(stem, str):
                            # The model may put the name in one sentence and
                            # the immediately following pronoun/action in the
                            # next. Validate that local two-sentence window,
                            # while still rejecting a bare name elsewhere.
                            sentences = [
                                part.strip() for part in re.split(r"(?<=[。！？!?])", stem)
                                if part.strip()
                            ]
                            name = str(mention.get("name") or "")
                            for index, sentence in enumerate(sentences):
                                if name not in sentence:
                                    continue
                                window = "".join(sentences[max(0, index - 1): index + 2])
                                if name not in span and re.search(
                                    rf"{re.escape(name)}.{{0,32}}(?:领着你|带着你|陪你|照看你)", window
                                ):
                                    visible_relation = True
                                    break
                        if not explicit_claim and not visible_relation:
                            errors.append(
                                f"new person {mention.get('name')} is merely named, not introduced; "
                                "introduction_span must visibly explain their relationship, role, "
                                "or immediate reason for accompanying the player"
                            )
                        if not ControllerAgent._person_source_supports_claim(
                            mention.get("name", ""), claim or span, mention.get("source_quote", "")
                        ):
                            errors.append(
                                f"source_quote does not support new person {mention.get('name')} or identity "
                                f"claim {claim!r}; remove the person instead of expanding the unsupported claim"
                            )
            return errors
        if stage in {"realize_options", "realize_round"}:
            errors = []
            stem = result.get("locked_stem") or result.get("stem") or ""
            for index, option in enumerate(result.get("options", []), 1):
                label = option.get("label") if isinstance(option, dict) else None
                if not isinstance(label, str) or not 4 <= len(label) <= 24:
                    errors.append(f"第 {index} 个选项必须为 6-18 字的具体行动")
                if isinstance(label, str) and re.search(r"[A-Za-z]", label):
                    errors.append(f"option {index} contains Latin letters; use Chinese player-facing text only")
                if isinstance(label, str) and re.fullmatch(
                    r"(?:先|再|暂且|暂时)?(?:观察|看看|等待|沉默|不动|按兵不动|静观其变)"
                    r"(?:一下|片刻|一会儿|情况|动静|反应|变化|时机|再说|再决定|后再决定)?",
                    label.strip(),
                ):
                    errors.append(
                        f"generic option action lacks a concrete target or state change: {label.strip()}"
                    )
                grounding = option.get("grounding_span") if isinstance(option, dict) else None
                if not isinstance(grounding, str) or len(grounding.strip()) < 2:
                    errors.append(f"第 {index} 个选项缺少当前题干依据 grounding_span")
                elif isinstance(stem, str) and grounding not in stem:
                    errors.append(f"第 {index} 个选项的 grounding_span 不在当前题干中")
                grounding_spans = option.get("grounding_spans") if isinstance(option, dict) else None
                if not isinstance(grounding_spans, list) or not grounding_spans:
                    errors.append(f"第 {index} 个选项缺少逐项依据 grounding_spans")
                else:
                    invalid_spans = [
                        span for span in grounding_spans
                        if not isinstance(span, str) or len(span.strip()) < 2
                        or not isinstance(stem, str) or span not in stem
                    ]
                    if invalid_spans:
                        errors.append(f"第 {index} 个选项含有不在当前题干中的逐项依据")
                    if isinstance(grounding, str) and grounding_spans[0] != grounding:
                        errors.append(f"第 {index} 个选项的 grounding_span 必须是 grounding_spans 第一项")
            return errors
        return []

    @staticmethod
    def _contains_person_introduction(span: str, name: str) -> bool:
        """Recognize a player-visible relationship, role, or current-purpose anchor."""
        if not isinstance(span, str) or not isinstance(name, str) or not name or name not in span:
            return False
        escaped_name = re.escape(name)
        accompaniment_patterns = (
            rf"你(?:与|和|跟){escaped_name}(?:一起|一同|同行|结伴)",
            rf"{escaped_name}(?:与|和|跟)你(?:一起|一同|同行|结伴)",
        )
        if any(re.search(pattern, span) for pattern in accompaniment_patterns):
            return True
        arranged_companion_patterns = (
            rf"(?:\u548c|\u4e0e){escaped_name}.{{0,18}}(?:\u8bf4\u597d|\u7ea6\u5b9a|\u5b89\u6392).{{0,18}}(?:\u8ba9|\u7531)(?:\u4ed6|\u5979|{escaped_name}).{{0,12}}(?:\u5e26\u4f60|\u5e26\u7740\u4f60|\u966a\u4f60|\u9886\u4f60)",
            rf"{escaped_name}.{{0,36}}(?:\u8bf4\u597d|\u7ea6\u5b9a|\u5b89\u6392).{{0,18}}(?:\u5e26\u4f60|\u5e26\u7740\u4f60|\u966a\u4f60|\u9886\u4f60)",
        )
        if any(re.search(pattern, span) for pattern in arranged_companion_patterns):
            return True
        purpose_pattern = rf"{escaped_name}.{{0,24}}(?:提起|说明|诉说|询问|求治|求医|看病|请教|请求|寻找|拜访|带你|带着你)"
        if re.search(purpose_pattern, span):
            return True
        reverse_purpose_pattern = rf"(?:提起|说明|诉说|询问|求治|求医|看病|请教|请求|寻找|拜访|带你|带着你).{{0,24}}{escaped_name}"
        if re.search(reverse_purpose_pattern, span):
            return True
        assigned_role_patterns = (
            rf"(?:负责|担任|主持|管理|照看|带领).{{1,16}}的{escaped_name}",
            rf"{escaped_name}.{{0,8}}(?:负责|担任|主持|管理|照看|带领).{{1,16}}",
        )
        if any(re.search(pattern, span) for pattern in assigned_role_patterns):
            return True
        # Literary scenes often introduce a newcomer by the concrete function
        # they are visibly performing rather than by an occupation noun. The
        # action must itself explain why this person matters in the current
        # scene; bare movement or presence (for example, "沃纳走来") is not
        # enough.
        scene_function = (
            "点名|报幕|宣读|宣布|讲解|示范|带队|分发|检查|记录|主持|"
            "传话|引路|领路|计分|裁判|发令|敲钟|开门|守门"
        )
        functional_action_patterns = (
            rf"{escaped_name}.{{0,12}}(?:正在|开始|负责|继续)(?:{scene_function})",
            rf"(?:看见|发现|注意到).{{0,8}}{escaped_name}.{{0,12}}(?:正在|开始|负责|继续)(?:{scene_function})",
        )
        if any(re.search(pattern, span) for pattern in functional_action_patterns):
            return True
        # A copular description can introduce a person without a closed-list
        # occupation or kinship term. Require meaningful descriptive material
        # on the predicate side so bare naming ("这就是老布鲁克") still fails.
        descriptive_copula_patterns = (
            rf"(?:那个|这位|眼前的|走在前面的).{{0,18}}(?:是|就是).{{2,32}}{escaped_name}",
            rf"{escaped_name}.{{0,8}}(?:是|就是).{{2,32}}(?:的人|学生|少年|长者|成员|领袖|前辈)",
        )
        if any(re.search(pattern, span) for pattern in descriptive_copula_patterns):
            predicate = span.replace(name, "")
            if len(re.sub(r"[，。！？、\s这那位个的是就眼前走在前面]", "", predicate)) >= 4:
                return True
        # A classifier, a species word, and a concrete descriptor visibly
        # introduce a named animal even when the sentence describes its
        # driver rather than saying that the animal "pulls" the vehicle.
        # Source support is checked independently below, so this cannot turn
        # an unsupported human name into a valid entity.
        animal_species = "马|驹|驴|骡|牛|犬|狗|猫|骆驼"
        animal_descriptor_pattern = (
            rf"(?:这|那|一)?(?:匹|只|头|条|峰)"
            rf".{{0,10}}(?:{animal_species}).{{0,8}}{escaped_name}"
        )
        named_species_pattern = (
            rf"(?:这|那|一)?(?:匹|只|头|条|峰).{{1,14}}{escaped_name}"
        )
        if re.search(animal_descriptor_pattern, span) or (
            re.search(rf"(?:{animal_species})", name)
            and re.search(named_species_pattern, span)
        ):
            return True
        working_animal_pattern = rf"{escaped_name}.{{0,12}}(?:拉着|拉车|套着|驮着|牵着|驾着).{{0,8}}(?:车|马车|货物|行李)?"
        if re.search(working_animal_pattern, span):
            return True
        # Event-based introduction: the newcomer notices/approaches a visible
        # participant and immediately addresses, helps, questions, or checks on
        # them. A bare arrival or isolated action remains insufficient.
        encounter_pattern = rf"{escaped_name}.{{0,36}}(?:看见|认出|注意到|走到|来到).{{0,30}}(?:停下|招呼|询问|问道|关切|搀扶|帮助|提醒|叫住)"
        if re.search(encounter_pattern, span):
            return True
        interaction_pattern = rf"{escaped_name}.{{0,24}}(?:停下|走近|上前).{{0,30}}(?:拍了拍|招呼|询问|问道|关切|搀扶|帮助|提醒|叫住)"
        if re.search(interaction_pattern, span):
            return True
        # A newcomer can also be introduced through a concrete relationship-
        # changing event with another visible/named participant. This covers
        # literary introductions by conflict, rescue, warning, or agreement,
        # while a bare co-occurrence remains insufficient.
        relational_event_pattern = (
            rf"{escaped_name}.{{0,16}}(?:\u4e0e|\u5411|\u5bf9|\u66ff|\u5e2e).{{1,18}}"
            rf"(?:\u53d1\u751f\u51b2\u7a81|\u4e89\u6267|\u6253|\u63a8|\u62e6|\u6551|\u5e2e\u52a9|\u8b66\u544a|\u4fdd\u62a4|\u9053\u6b49|\u7ea6\u5b9a|\u6311\u6218|\u8d28\u95ee)"
        )
        if re.search(relational_event_pattern, span):
            return True
        relation_terms = (
            "母亲", "父亲", "祖父", "祖母", "哥哥", "姐姐", "弟弟", "妹妹",
            "表兄", "表弟", "表姐", "表妹", "堂兄", "堂弟", "堂姐", "堂妹",
            "叔叔", "伯父", "舅舅", "姑母", "姨母", "丈夫", "妻子", "儿子", "女儿",
            "老师", "同学", "同桌", "朋友", "邻居", "同伴", "主人", "仆人",
            "医生", "博士", "教授", "护士", "农妇", "农夫", "校长", "教练", "监护人", "照看你",
            "乡绅", "管家", "学监", "校医", "牧师",
            "照顾你", "陪你", "带你来", "来接你", "负责带你", "负责照看",
            # Named animals / working animals can be classified as person by
            # conservative NLP NER; their visible function still introduces them.
            "拉车", "驮着你", "驮你", "骑着", "坐在车上", "套车", "牵着",
        )
        return any(term in span for term in relation_terms)

    @staticmethod
    def _person_source_supports_claim(name: str, claim: str, source_quote: str) -> bool:
        """Reject role/name inventions that merely cite an unrelated source sentence."""
        if not isinstance(source_quote, str) or not source_quote.strip():
            return False
        source = source_quote.lower()
        role_evidence = {
            "管家": ("housekeeper", "steward"),
            "妻": ("wife", "spouse", "married"),
            "丈夫": ("husband", "spouse", "married"),
            "母": ("mother",), "父": ("father",), "表兄": ("cousin",),
            "表弟": ("cousin",), "表姐": ("cousin",), "表妹": ("cousin",),
            "主人": ("owner", "host", "master of", "mistress of"),
            "农妇": ("farmer's wife", "farm woman"), "农夫": ("farmer",),
            "乡绅": ("squire",),
            "老师": ("teacher", "master"), "医生": ("doctor", "physician"),
            "博士": ("doctor", "physician", "ph.d"), "教授": ("professor", "lecturer"),
            "看守": ("keeper", "guard", "caretaker", "warden"),
            "守卫": ("guard", "keeper", "warden"),
            "照看": ("escort", "charge", "care for", "look after"),
            "负责照看": ("escort", "charge", "care for", "look after"),
            "农场的女主人": ("farmer's wife", "farm mistress"),
            "农场女主人": ("farmer's wife", "farm mistress"),
            "农舍的女主人": ("farmer's wife", "farm mistress"),
            "农舍女主人": ("farmer's wife", "farm mistress"),
            "农妇": ("farmer's wife", "farm woman"),
        }
        # A named animal is valid only when both the source and the visible
        # claim establish its species/function. This does not authorize any
        # human relationship or occupation inference.
        if re.search(r"(?:马|狗|猫|牛|羊|骡|驴)", claim) and re.search(
            r"\b(?:old\s+)?(?:dobbin|horse|pony|dog|cat|ox|mule|donkey)\b", source,
        ):
            return bool(re.search(r"(?:拉车|驮着|驮你|骑着|套车|牵着|跟着)", claim))
        # A source predicate such as "resorted (taking Tom with him)"
        # grounds the companion's immediate purpose; nouns later in the
        # Chinese paraphrase (for example, "去拜访农夫") are objects of that
        # purpose, not assertions that the companion is a farmer.
        if re.search(
            "(?:\u5e26\u4f60|\u5e26\u7740|\u966a\u540c|\u966a\u4f60|"
            "\u9886\u7740|\u8ddf\u968f|\u4e00\u540c|\u540c\u884c|"
            "\u53bb\u62dc\u8bbf|\u524d\u5f80)",
            claim,
        ) and re.search(r"\b(?:taking|with|accompanied|escorted|led|followed|resorted)\b", source):
            return True
        checked_role = False
        unsupported_role = False
        # Match specific role phrases before their substrings (for example,
        # 农场的女主人 before 主人). Otherwise a valid farmer's-wife quote is
        # rejected by the broader owner/host rule before it reaches the exact
        # relationship rule.
        matched_markers: list[str] = []
        for marker, terms in sorted(role_evidence.items(), key=lambda item: len(item[0]), reverse=True):
            if marker in claim:
                if any(marker in longer for longer in matched_markers):
                    continue
                matched_markers.append(marker)
                checked_role = True
                if not any(term in source for term in terms):
                    unsupported_role = True
                    continue
        if checked_role and not unsupported_role:
            return True
        if checked_role:
            return False
        if name and not checked_role and re.search(r"[A-Za-z]", source_quote):
            human_markers = (" mr ", " mrs ", " miss ", " master ", " named ", " called ", " said ", " asked ")
            named_human_predicate = re.search(
                r"\b[A-Z][a-z]+\s+(?:was|is|had|has|went|came|stood|sat|looked|said|asked|replied|told|"
                r"escorted|accompanied|led|guided|brought|took|taking|followed|entered|left)\b"
                r"|\b[A-Z][a-z]+\s+resorted\b",
                source_quote,
            )
            if not any(marker in f" {source} " for marker in human_markers) and not named_human_predicate:
                return False
        return True

    @classmethod
    def _repair_person_source_quotes(cls, result: dict[str, Any], source_context: str) -> dict[str, Any]:
        """Recover a precise supporting sentence when the model selected a vague quote."""
        if not source_context:
            return result
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", source_context)
            if sentence.strip()
        ]
        for mention in result.get("entity_mentions", []):
            if (
                not isinstance(mention, dict)
                or mention.get("status") != "introduced"
                or mention.get("entity_type") != "person"
            ):
                continue
            name = str(mention.get("name") or mention.get("surface_form") or "")
            claim = str(mention.get("identity_claim") or mention.get("introduction_span") or "")
            quote = str(mention.get("source_quote") or "")
            if cls._person_source_supports_claim(name, claim, quote):
                continue
            replacements = [
                sentence for sentence in sentences
                if cls._person_source_supports_claim(name, claim, sentence)
            ]
            if replacements:
                mention["source_quote"] = min(replacements, key=len)
                continue
            combined = [
                f"{left} {right}"
                for index, left in enumerate(sentences)
                for right in sentences[index + 1:]
                if cls._person_source_supports_claim(name, claim, f"{left} {right}")
            ]
            if combined:
                mention["source_quote"] = min(combined, key=len)
        return result

    @staticmethod
    def _nodes(tree): return {n["node_id"]:n for n in tree["nodes"]}

    @staticmethod
    def _runtime_state_node(node):
        state = node.get("state", {})
        return {
            "node_id": node.get("node_id"),
            "depth": node.get("depth"),
            "source_plot_event_ids": node.get("source_plot_event_ids", []),
            # Runtime memory is authoritative. Do not silently discard semantic
            # fields merely because the static plot-tree schema did not know them.
            "state": copy.deepcopy(state),
        }

    @staticmethod
    def _payload_protagonist_id(payload: dict[str, Any]) -> str:
        """Resolve the selected viewpoint even when a caller omitted the top-level copy."""
        state_node = payload.get("state_node") if isinstance(payload, dict) else {}
        state = state_node.get("state", {}) if isinstance(state_node, dict) else {}
        return str(payload.get("protagonist_id") or state.get("protagonist_id") or "").strip()

    @staticmethod
    def _round_source_corpus(payload: dict[str, Any]) -> str:
        """Build the single source-evidence corpus used by repair and validation."""
        parts: list[str] = []

        def add(value: Any) -> None:
            if isinstance(value, str) and value.strip() and value.strip() not in parts:
                parts.append(value.strip())

        def add_edge(edge: Any) -> None:
            if not isinstance(edge, dict):
                return
            for key in ("source_context", "anchor_raw_text", "decision_context"):
                add(edge.get(key))
            for span in edge.get("source_spans", []):
                add(span)
            for item in edge.get("continuity_evidence", []):
                if not isinstance(item, dict):
                    continue
                add(item.get("action"))
                source_span = item.get("source_span", {})
                if isinstance(source_span, dict):
                    add(source_span.get("text"))

        add_edge(payload.get("incoming_edge"))
        add_edge(payload.get("root_anchor"))
        add_edge(payload.get("next_decision_frontier"))
        for edge in payload.get("outgoing_edges", []):
            add_edge(edge)
        return "\n".join(parts)

    @staticmethod
    def _opening_world_basics(world_profile):
        if not isinstance(world_profile, dict):
            return {}
        allowed = ("title", "era", "setting", "fixed_facts", "social_rules", "locations")
        basics = {key: world_profile[key] for key in allowed if key in world_profile}
        if isinstance(basics.get("fixed_facts"), list):
            basics["fixed_facts"] = basics["fixed_facts"][:8]
        if isinstance(basics.get("social_rules"), list):
            basics["social_rules"] = basics["social_rules"][:5]
        if isinstance(basics.get("locations"), list):
            basics["locations"] = basics["locations"][:5]
        return basics

    @staticmethod
    def _opening_identity_facts(character):
        if not isinstance(character, dict):
            return {}
        allowed = ("name", "age", "role", "occupation", "traits", "relationships")
        return {key: character[key] for key in allowed if key in character}

    @staticmethod
    def _opening_evidence(graph, protagonist_id):
        line_event_ids = {
            item.get("world_event_id")
            for line in graph.get("character_lines", [])
            if line.get("character_id") == protagonist_id
            for item in line.get("items", [])
            if item.get("world_event_id")
        }
        candidates = [
            copy.deepcopy(plot) for plot in graph.get("world_line", {}).get("plot_events", [])
            if line_event_ids.intersection(plot.get("member_world_event_ids", []))
            and plot.get("eligible_for_plot_tree", True)
            and plot.get("playability", "scene_event") != "context_only"
        ]
        if not candidates:
            return []

        # Opening generation reads the Designer graph directly, while tree
        # construction enriches only its private anchor copies.  Resolve the
        # authoritative source paragraph here as well so the Controller never
        # has to expand an isolated clause into a prologue from model priors.
        for plot in candidates:
            if not plot.get("source_context"):
                plot["source_context"] = PlotTreeBuilder._source_paragraph_context(plot)
            if not plot.get("decision_context"):
                plot["decision_context"] = PlotTreeBuilder._decision_context(plot)
            raw = str(plot.get("raw_text", "")).strip()
            context = str(plot.get("source_context", ""))
            if raw and raw in context:
                anchor_end = context.index(raw) + len(raw)
                plot["source_context"] = context[max(0, anchor_end - 1200):anchor_end]

        # An opening is one continuous scene, not a summary assembled from the
        # first several appearances of the protagonist across the whole book.
        cluster = [candidates[0]]
        previous_position = ControllerAgent._plot_position(candidates[0])
        for plot in candidates[1:]:
            position = ControllerAgent._plot_position(plot)
            if previous_position is None or position is None or position - previous_position > 3:
                break
            cluster.append(plot)
            previous_position = position
            if len(cluster) == 3:
                break
        return cluster

    @staticmethod
    def _plot_position(plot: dict[str, Any]) -> int | None:
        match = re.search(r"(\d+)$", str(plot.get("plot_event_id", "")))
        return int(match.group(1)) if match else None

    @staticmethod
    def _require_protagonist(graph: dict[str, Any], protagonist_id: str | None) -> None:
        if not protagonist_id:
            raise ValueError("protagonist_id is required: choose a character line before planning the opening")
        if protagonist_id not in {row.get("character_id") for row in graph.get("character_profiles", [])}:
            raise ValueError(f"unknown protagonist_id: {protagonist_id}")
    @staticmethod
    def _validate_realization(result,outgoing):
        if result.get("mode") not in {"plot","measurement","mixed"} or not result.get("stem") or not isinstance(result.get("options"),list): raise ValueError("invalid round realization")
        edge_ids={e["edge_id"] for e in outgoing}; realized=[o.get("edge_id") for o in result["options"]]
        if set(realized)!=edge_ids or len(realized)!=len(set(realized)): raise ValueError("options must realize every outgoing edge exactly once")
        allowed={oid for e in outgoing for oid in e.get("measurement_opportunity_ids",[])}
        if any(oid not in allowed for oid in result.get("measurement_opportunity_ids",[])): raise ValueError("round cites unavailable measurement opportunity")
        if allowed and set(result.get("measurement_opportunity_ids", [])) != allowed:
            raise ValueError("round must realize every measurement opportunity attached to the current anchor")
        if allowed and result.get("mode") not in {"measurement", "mixed"}:
            raise ValueError("round with measurement opportunities must use measurement or mixed mode")
    @staticmethod
    def _measurement_observations(graph,edge,behavior):
        lookup={x["opportunity_id"]:x for x in graph.get("measurement_model",{}).get("opportunities",[])}; rows=[]
        for oid in edge.get("measurement_opportunity_ids",[]):
            if oid in lookup:
                op=lookup[oid]; rows.append({"opportunity_id":oid,"factor_ids":op["target_factor_ids"],"item_ids":op["source_item_ids"],"behavioral_evidence":[behavior],"contamination_flags":[],"confidence":op.get("confidence")})
        return rows

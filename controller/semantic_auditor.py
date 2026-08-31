from __future__ import annotations

from typing import Any
import re
import json
import hashlib
from pathlib import Path
import time

from backend.model_gateway import ModelGateway


class SemanticAffordanceAuditor:
    """Model-based proposition extraction plus NLI for player-visible choices."""

    STATUSES = {"entailed", "contradicted", "unknown"}
    TRANSITIONS = {"advance", "valid_continue", "repeat_completed", "revert_state", "impossible"}
    BLOCK_THRESHOLD = 60
    # Higher weights represent facts that can make a branch logically impossible.
    # Ordinary interaction affordances stay below the blocking threshold.
    PREMISE_WEIGHTS = {
        "identity": 80,
        "reference": 80,
        "knowledge": 75,
        "time": 70,
        "causality": 65,
        "object_state": 65,
        "entity": 60,
        "space": 20,
        "social": 15,
        "affordance": 10,
        "other": 25,
    }
    TRANSITION_WEIGHTS = {
        "repeat_completed": 100,
        "revert_state": 100,
        "impossible": 100,
    }

    def __init__(self, gateway: ModelGateway, prompt: str, experience_path: Path | None = None) -> None:
        self.gateway = gateway
        self.prompt = prompt
        self.experience_path = experience_path
        self._experiences: list[dict[str, Any]] = self._load_experiences()

    def _load_experiences(self) -> list[dict[str, Any]]:
        if not self.experience_path or not self.experience_path.exists():
            return []
        try:
            value = json.loads(self.experience_path.read_text(encoding="utf-8"))
            return value.get("experiences", []) if isinstance(value, dict) else []
        except (OSError, json.JSONDecodeError):
            return []

    @staticmethod
    def _fingerprint(value: Any) -> str:
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]

    def record_learning_candidate(self, *, payload: dict[str, Any], errors: list[str], stage: str = "controller") -> dict[str, Any] | None:
        """Persist an auditable candidate; publication remains an explicit offline step."""
        if not errors:
            return None
        candidate = {
            "candidate_id": "audit_exp_" + self._fingerprint({"stage": stage, "errors": errors}),
            "schema_version": 1,
            "stage": stage,
            "scope": {"kind": "semantic_audit", "target": "controller_player_copy"},
            "experience_text": "；".join(str(error) for error in errors)[:2000],
            "evidence": {
                "current_stem": str(payload.get("current_stem", ""))[:1000],
                "option_ids": [row.get("edge_id") for row in payload.get("options", []) if isinstance(row, dict)],
            },
            "created_at": time.time(),
            "status": "candidate",
        }
        if self.experience_path:
            self.experience_path.parent.mkdir(parents=True, exist_ok=True)
            records = [item for item in self._load_experiences() if item.get("candidate_id") != candidate["candidate_id"]]
            records.append(candidate)
            self.experience_path.write_text(json.dumps({"schema_version": 1, "experiences": records}, ensure_ascii=False, indent=2), encoding="utf-8")
        return candidate

    def publish_experience(self, candidate_id: str) -> bool:
        """Publish only an explicitly reviewed candidate; never called by audit()."""
        records = self._load_experiences()
        changed = False
        for item in records:
            if item.get("candidate_id") == candidate_id and item.get("status") == "candidate":
                item["status"] = "published"
                changed = True
        if changed and self.experience_path:
            self.experience_path.write_text(json.dumps({"schema_version": 1, "experiences": records}, ensure_ascii=False, indent=2), encoding="utf-8")
            self._experiences = records
        return changed

    def audit(self, payload: dict[str, Any]) -> list[str]:
        first = self._run({"stage": "semantic_audit", **payload}, payload)
        if first[0]:
            return first[0]
        challenge_payload = {
            "stage": "semantic_audit_challenge",
            **payload,
            "first_audit": first[1],
            "challenge_contract": (
                "Act as an adversarial verifier. Assume the first audit may have mistakenly treated source knowledge "
                "or lexical overlap as visible setup. Search again for renamed entities, unproved identity equality, "
                "changed occupation/relationship, reversed spatial direction, inaccessible objects, future knowledge, "
                "unstated dialogue topics, and causal or temporal prerequisites. A new label for a referent is unknown "
                "unless the current stem explicitly links both labels. Independently reconstruct completed actions, "
                "persistent object states, the final decision frontier, and reject any option that repeats a completed "
                "action or returns to a superseded state without an explicit new increment. Do not invent a permission "
                "prerequisite for ordinary affordances: a player may speak to a visibly present person, approach or enter "
                "a visibly adjacent non-blocked place, and inspect a visible object. Reject these only when the stem states "
                "a concrete obstruction, absence, prohibition that makes execution impossible, or a hidden fact the option "
                "must already know. Return the same schema independently."
            ),
        }
        second = self._run(challenge_payload, payload)
        errors = second[0]
        self.record_learning_candidate(payload=payload, errors=errors)
        return errors

    def _run(self, request: dict[str, Any], payload: dict[str, Any]) -> tuple[list[str], dict[str, Any] | None]:
        result = self.gateway.generate_json(self.prompt, request)
        if not result.ok or not result.data:
            return [f"semantic audit failed: {result.error}"], None
        expected = {row.get("edge_id") for row in payload.get("options", [])}
        records = result.data.get("options", [])
        scene_state = result.data.get("scene_state")
        if not isinstance(scene_state, dict) or not all(
            isinstance(scene_state.get(key), list)
            for key in ("completed_events", "persistent_states", "decision_frontier")
        ):
            return ["semantic audit omitted structured scene_state"], result.data
        if not isinstance(records, list):
            return ["semantic audit returned no options array"], result.data
        by_edge = {row.get("edge_id"): row for row in records if isinstance(row, dict)}
        if set(by_edge) != expected:
            return [f"semantic audit edge coverage mismatch: expected={sorted(expected)}, actual={sorted(by_edge)}"], result.data
        errors: list[str] = []
        options_by_edge = {
            row.get("edge_id"): row for row in payload.get("options", []) if isinstance(row, dict)
        }
        for edge_id in sorted(expected):
            row = by_edge[edge_id]
            visible_option = options_by_edge.get(edge_id, {})
            is_person_seek = self._is_person_seek_action(visible_option)
            premises = row.get("premises")
            if not isinstance(premises, list) or not premises:
                errors.append(f"edge {edge_id} semantic audit omitted required premises")
                continue
            invalid = [item for item in premises if not isinstance(item, dict) or item.get("status") not in self.STATUSES]
            unsupported = [item for item in premises if isinstance(item, dict) and item.get("status") in {"unknown", "contradicted"}]
            bad_evidence = [
                item for item in premises if isinstance(item, dict) and item.get("status") == "entailed"
                and (not isinstance(item.get("evidence"), str) or not item.get("evidence")
                     or not self._evidence_occurs(item.get("evidence"), payload.get("current_stem", "")))
            ]
            transition = row.get("transition", {})
            transition_kind = transition.get("kind") if isinstance(transition, dict) else None
            valid_transition = transition_kind in {"advance", "valid_continue"}
            if transition_kind == "valid_continue" and not str(transition.get("new_increment", "")).strip():
                valid_transition = False
            risk_items: list[dict[str, Any]] = []
            blocking_signals: list[int] = []
            for item in unsupported:
                premise_type = item.get("type", "other")
                if is_person_seek and self._is_seek_location_premise(item):
                    # Absence from the current room is expected when the action
                    # itself is to go and find someone. Unknown destination or
                    # ordinary reachability is a soft execution detail.
                    weight = 20
                elif item.get("status") == "contradicted":
                    weight = 100
                else:
                    weight = self.PREMISE_WEIGHTS.get(premise_type, 25)
                    if premise_type == "knowledge" and self._is_ordinary_inquiry_inference(
                        item.get("claim", ""), visible_option
                    ):
                        # Asking or expressing something to a present person
                        # does not presuppose that person knows the answer or
                        # owns the topic object. Explicit ownership/knowledge
                        # assertions in the option remain hard premises.
                        weight = min(weight, 20)
                    # Unknown availability is not the same as a contradicted
                    # object state. It remains a soft risk unless hidden
                    # identity/knowledge or a missing entity is required.
                    if premise_type in {"object_state", "causality", "time"}:
                        weight = min(weight, 50)
                    if premise_type == "knowledge" and self._is_prompted_action_execution_detail(
                        item.get("claim", ""), payload.get("current_stem", ""), visible_option
                    ):
                        weight = min(weight, 35)
                risk_items.append({**item, "weight": weight})
                blocking_signals.append(weight)
            for item in bad_evidence:
                weight = min(40, self.PREMISE_WEIGHTS.get(item.get("type", "other"), 25))
                risk_items.append({**item, "risk": "invalid_evidence", "weight": weight})
                blocking_signals.append(weight)
            if invalid:
                blocking_signals.append(100)
            seek_only_frontier_issue = (
                is_person_seek
                and transition_kind == "impossible"
                and unsupported
                and all(self._is_seek_location_premise(item) for item in unsupported)
                and row.get("source_fidelity") is not False
                and row.get("continuity") is not False
            )
            if not valid_transition and not seek_only_frontier_issue:
                blocking_signals.append(self.TRANSITION_WEIGHTS.get(transition_kind, 70))
            if row.get("source_fidelity") is False:
                blocking_signals.append(90)
            if row.get("continuity") is False:
                blocking_signals.append(80)
            score = max(blocking_signals, default=0)
            # `passed` is the model's summary, not an independent veto. The
            # structured facts above are the authoritative weighted decision.
            # Correlated uncertainties are not independent evidence and must
            # never add up into a hard veto.
            if score >= self.BLOCK_THRESHOLD:
                instructions = [str(row.get("repair_instruction", "")).strip()]
                instructions.extend(
                    f"删除或改写依赖未建立前提“{item.get('claim', '')}”的行动；若该前提确有原文依据，先在题干中自然铺垫"
                    for item in unsupported
                )
                errors.append({
                    "edge_id": edge_id,
                    "risk_score": score,
                    "block_threshold": self.BLOCK_THRESHOLD,
                    "weighted_risks": risk_items,
                    "unsupported_premises": unsupported,
                    "invalid_entailed_evidence": bad_evidence,
                    "source_fidelity": row.get("source_fidelity"),
                    "continuity": row.get("continuity"),
                    "transition": transition,
                    "repair_instruction": "；".join(item for item in instructions if item),
                }.__repr__())
        return errors, result.data

    @staticmethod
    def _is_person_seek_action(option: dict[str, Any]) -> bool:
        text = f"{option.get('label', '')} {option.get('intent', '')}"
        return bool(re.search(r"(?:去找|寻找|前去找|动身找|拜访|去见|前往.{0,10}(?:找|见))", text))

    @staticmethod
    def _is_seek_location_premise(item: dict[str, Any]) -> bool:
        if item.get("type") not in {"entity", "space", "social", "affordance"}:
            return False
        claim = str(item.get("claim", ""))
        return bool(re.search(
            r"(?:在场|附近|所在位置|能到达|可以去找|可前往|可接近|距离|位置)", claim,
        ))

    @staticmethod
    def _evidence_occurs(evidence: str, stem: str) -> bool:
        """Allow punctuation variation, but never semantic paraphrase."""
        normalize = lambda value: re.sub(r"[^\u4e00-\u9fff0-9A-Za-z]", "", value or "")
        needle, haystack = normalize(evidence), normalize(stem)
        return bool(needle) and needle in haystack

    @staticmethod
    def _is_prompted_action_execution_detail(claim: str, stem: str, option: dict[str, Any]) -> bool:
        """A visible instruction entails ability to begin it, not hidden procedural knowledge."""
        if not all(isinstance(value, str) for value in (claim, stem)):
            return False
        if not re.search(r"玩家(?:是否)?知道.+(?:在哪里|在哪儿|怎么|如何)", claim):
            return False
        label = str(option.get("label", ""))
        intent = str(option.get("intent", ""))
        if not label:
            return False
        targets = re.findall(r"知道(.+?)(?:在哪里|在哪儿|怎么|如何)", claim)
        target = targets[0].strip("，。‘’“” ") if targets else ""
        if len(target) < 2 or target not in stem or target not in f"{label}{intent}":
            return False
        prompted = re.search(
            rf"(?:让|叫|请|要|催|劝|嘱咐|吩咐|告诉).{{0,16}}{re.escape(target)}|"
            rf"(?:去|来|拿|喝|看|问|找|进入|前往).{{0,8}}{re.escape(target)}",
            stem,
        )
        accepts = re.search(r"(?:听从|答应|照做|遵照|接受|去|前往|开始|尝试)", label + intent)
        return bool(prompted and accepts)

    @staticmethod
    def _is_ordinary_inquiry_inference(claim: str, option: dict[str, Any]) -> bool:
        text = f"{option.get('label', '')} {option.get('intent', '')}"
        if not re.search(
            "(?:\u8be2\u95ee|\u8bf7\u6559|\u95ee\u95ee|\u95ee\u9053|\u6253\u542c|\u4e86\u89e3|\u8868\u8fbe|\u8bf4\u51fa)",
            text,
        ):
            return False
        explicit_assertion = re.search(
            "(?:\u4f60\u7684|\u4f60\u62e5\u6709|\u4f60\u77e5\u9053|\u65e2\u7136\u4f60|\u5c5e\u4e8e\u4f60|\u662f\u4f60\u7684)",
            text,
        )
        if explicit_assertion:
            return False
        return bool(re.search(
            "(?:\u77e5\u9053|\u53ef\u80fd\u77e5\u9053|\u62e5\u6709|\u662f.{0,8}\u7684|\u5c5e\u4e8e)",
            str(claim),
        ))

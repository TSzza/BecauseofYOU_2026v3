from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from .models import EntityMention, EventItem


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


MENTAL_RE = _rx(r"(?:\u60f3\u8d77|\u56de\u5fc6|\u56de\u60f3|\u8bb0\u5f97|\u68a6\u89c1|thought of|remembered|recalled|dreamed of)")
PAST_RE = _rx(r"(?:\u591a\u5e74\u4ee5\u524d|\u591a\u5e74\u524d|\u5f53\u5e74|\u90a3\u5e74|\u66fe\u7ecf|\u6614\u65e5|\u5f80\u65e5|long ago|years ago|formerly)")
RETURN_RE = _rx(r"(?:\u56de\u5230\u73b0\u5b9e|\u56de\u5230\u5f53\u4e0b|\u6b64\u523b|\u5982\u4eca|\u73b0\u5728|back to the present|now)")
DISCOURSE_TIME_RE = _rx(r"(?:\u90a3\u65f6|\u5f7c\u65f6|\u5176\u65f6|\u6b64\u65f6|\u5f53\u65f6|then|at that time)")
SPEECH_RE = _rx(r"(?P<speaker>[\u4e00-\u9fffA-Za-z]{1,12})?(?:\u8bf4|\u8bb2|\u95ee|\u7b54|\u9053|said|asked|replied|told)")
PRONOUN_RE = _rx(r"(?:\u4ed6|\u5979|\u5b83|\u4ed6\u4eec|\u5979\u4eec|\u90a3\u4e2a\u4eba|\u6b64\u4eba|\u81ea\u5df1|he|she|they|him|her)")
ROLE_RE = _rx(r"(?:\u8001\u7237|\u516c\u5b50|\u592b\u4eba|\u592a\u592a|\u5c0f\u59d0|\u5927\u4eba|\u5c06\u519b|\u4e1e\u76f8|\u5148\u751f|\u59d1\u59d1|\u7236\u4eb2|\u6bcd\u4eb2|\u5e08\u7236|\u965b\u4e0b|master|mistress|lord|lady|captain|doctor|teacher)")

IMPLICIT_AFFECT = (
    (_rx(r"(?:\u6298\u597d|\u6298\u8d77|\u6536\u8d77|\u85cf\u8d77|\u653e\u8fdb|\u653e\u5165).{0,20}(?:\u518d\u4e5f|\u4e0d\u518d|\u4ece\u672a).{0,8}(?:\u6253\u5f00|\u9605\u8bfb)"), "avoidance_or_grief", -0.48, 0.38),
    (_rx(r"(?:\u9ed8\u7136|\u9ed8\u9ed8|\u65e0\u8a00|\u4e0d\u8bed|\u4f4e\u5934|\u907f\u5f00\u76ee\u5149)"), "suppressed_affect", -0.34, 0.33),
    (_rx(r"(?:\u5f3a\u7b11|\u52c9\u5f3a\u4e00\u7b11|\u7b11\u800c\u4e0d\u7b54|\u51b7\u7b11)"), "masked_or_negative_affect", -0.28, 0.54),
    (_rx(r"(?:\u62c2\u8896|\u6454\u676f|\u62cd\u6848|\u54ac\u7259|\u5207\u9f7f)"), "anger_or_resentment", -0.57, 0.77),
    (_rx(r"(?:\u957f\u591c\u4e0d\u5bd0|\u8f97\u8f6c\u53cd\u4fa7|\u6574\u591c\u672a\u7720|\u8f97\u8f6c\u96be\u7720)"), "anxiety_or_grief", -0.55, 0.66),
    (_rx(r"(?:\u5782\u6cea|\u6cea\u4e0b|\u6cea\u6d41|\u63a9\u9762|\u54fd\u54bd)"), "grief", -0.72, 0.61),
)

WORLDVIEW_PATTERNS = (
    ("institution", _rx(r"(?:\u671d\u5ef7|\u5b98\u5e9c|\u5b66\u6821|\u79d1\u4e3e|\u5b97\u65cf|\u5bb6\u6cd5|\u6cd5\u5f8b|\u519b\u961f|government|court|school|law|army)")),
    ("power", _rx(r"(?:\u547d\u4ee4|\u670d\u4ece|\u7edf\u6cbb|\u6743\u529b|\u81e3\u670d|\u9636\u7ea7|rule|obey|power|class)")),
    ("ritual", _rx(r"(?:\u793c\u4eea|\u5a5a\u793c|\u4e27\u793c|\u796d\u7940|\u8dea\u62dc|\u711a\u9999|ritual|ceremony|worship)")),
    ("religion", _rx(r"(?:\u795e\u4f5b|\u7960\u5b87|\u5bfa\u5e99|\u4f5b\u7956|\u4e0a\u5e1d|\u6559\u5802|religion|god|church|temple)")),
    ("taboo", _rx(r"(?:\u7981\u5fcc|\u4e0d\u5f97|\u4e0d\u53ef|\u72af\u8bb3|\u5fcc\u8bb3|taboo|forbidden|must not)")),
    ("resource", _rx(r"(?:\u94f6\u4e24|\u7cae\u98df|\u571f\u5730|\u8d22\u4ea7|\u8d21\u7a0e|\u4f9b\u517b|money|food|land|property)")),
    ("value", _rx(r"(?:\u5b5d\u9053|\u8282\u4e49|\u540d\u8282|\u4f53\u9762|\u8363\u8a89|\u5ec9\u803b|\u8d23\u4efb|duty|honour|honor|virtue)")),
    ("symbol", _rx(r"(?:\u8c61\u5f81|\u5f81\u5146|\u9884\u5146|\u68a6\u5146|\u5929\u5146|sign|symbol|omen)")),
)


class SemanticEnricher:
    """Deterministic semantic candidates; ambiguity is explicitly preserved."""

    def enrich(self, events: list[EventItem], entities: list[EntityMention]) -> dict[str, Any]:
        mentions = defaultdict(list)
        for item in entities:
            mentions[item.sentence_index].append(item)
        self._event_frames(events, mentions)
        self._temporal_layers(events)
        self._coreference(events, mentions)
        self._implicit_affect(events)
        ecpe = self._ecpe(events)
        return {"ecpe_candidates": ecpe, "worldview_assertions": self._worldview(events)}

    def _event_frames(self, events, mentions):
        for event in events:
            text = event.event["raw_text"]
            local = mentions.get(event.time["sentence_index"], [])
            actors = [m.entity_id for m in local if m.entity_type == "character"]
            locations = [m.entity_id for m in local if m.entity_type == "location"]
            frames = [{"frame_id": f"{event.event_id}_F0", "layer": "current", "frame_type": "surface_event", "actors": actors, "locations": locations, "triggers": event.event.get("triggers", []), "text": text, "confidence": 0.72, "epistemic_status": "explicit"}]
            mental = MENTAL_RE.search(text)
            if mental and text[mental.end():].strip(" ，,。.!！"):
                frames[0]["frame_type"] = "mental_access"
                frames.append({"frame_id": f"{event.event_id}_F1", "layer": "embedded_memory", "frame_type": "recalled_event", "actors": actors, "locations": locations, "triggers": event.event.get("triggers", []), "text": text[mental.end():].strip(), "confidence": 0.61, "epistemic_status": "reported_memory", "parent_frame_id": frames[0]["frame_id"]})
            event.event["semantic_frames"] = frames

    def _temporal_layers(self, events):
        stack = ["T0"]
        referents = {}
        for event in events:
            text = event.event["raw_text"]
            if MENTAL_RE.search(text) and PAST_RE.search(text):
                stack.append(f"T{len(stack)}"); relation = "FLASHBACK"
            elif RETURN_RE.search(text) and len(stack) > 1:
                stack.pop(); relation = "RETURN_TO_PARENT"
            elif DISCOURSE_TIME_RE.search(text):
                relation = "COREFERENCE_TO_TIME_CONTEXT"
            else:
                relation = "CONTINUES"
            layer = stack[-1]
            if PAST_RE.search(text): referents[layer] = PAST_RE.search(text).group(0)
            event.time["temporal_context"] = {"layer_id": layer, "depth": len(stack)-1, "relation_to_previous": relation, "discourse_time_referent": referents.get(layer), "reliability": "reported" if event.event["semantic_frames"][0]["frame_type"] == "mental_access" else "narrated", "requires_review": len(stack) > 2 or (bool(DISCOURSE_TIME_RE.search(text)) and layer not in referents)}

    def _coreference(self, events, mentions):
        salience = []; last_speaker = None
        for event in events:
            sentence = event.time["sentence_index"]; local = [m for m in mentions.get(sentence, []) if m.entity_type == "character"]
            for m in local:
                salience = [(eid, age+1, surface) for eid, age, surface in salience if eid != m.entity_id and age < 5]
                salience.insert(0, (m.entity_id, 0, m.text))
            text = event.event["raw_text"]; speech = SPEECH_RE.search(text)
            if speech and local: last_speaker = local[0].entity_id
            chains = []
            for match in PRONOUN_RE.finditer(text):
                candidates = [{"entity_id": eid, "surface": surface, "score": round(max(.05, .82-.12*age-.05*rank), 3)} for rank, (eid, age, surface) in enumerate(salience[:5])]
                resolved = candidates[0]["entity_id"] if len(candidates) == 1 or (len(candidates)>1 and candidates[0]["score"]-candidates[1]["score"] >= .22) else None
                chains.append({"mention": match.group(0), "offset": match.start(), "candidates": candidates[:3], "resolved_entity_id": resolved, "requires_review": resolved is None})
            event.event["coreference"] = {"mentions": chains, "role_mentions": [{"surface": m.group(0), "offset": m.start()} for m in ROLE_RE.finditer(text)], "speaker_candidate": last_speaker}

    def _implicit_affect(self, events):
        for event in events:
            candidates = []
            for pattern, label, valence, arousal in IMPLICIT_AFFECT:
                for match in pattern.finditer(event.event["raw_text"]):
                    candidates.append({"label": label, "evidence_text": match.group(0), "vad": {"valence": round((valence+1)/2, 3), "arousal": arousal, "dominance": .35}, "holder_candidates": event.participants, "confidence": .56, "fill_mode": "infer", "requires_review": True, "source_span": {"start": event.source_span.start+match.start(), "end": event.source_span.start+match.end(), "text": match.group(0)}})
            event.event["affect"]["implicit_candidates"] = candidates

    def _ecpe(self, events):
        pairs = []
        for index, emotion in enumerate(events):
            affect = emotion.event.get("affect", {})
            if not affect.get("expressions") and not affect.get("implicit_candidates"): continue
            for distance, cause in enumerate(reversed(events[max(0,index-8):index]), 1):
                shared = sorted(set(cause.participants) & set(emotion.participants)); explicit = bool(re.search(r"(?:\u56e0\u4e3a|\u7531\u4e8e|\u5f97\u77e5|\u770b\u5230|because|after)", emotion.event["raw_text"], re.I))
                if not shared and not explicit: continue
                relation = "cause" if explicit else ("background_condition" if distance > 3 else "candidate_cause")
                pair = {"cause_event_id": cause.event_id, "emotion_event_id": emotion.event_id, "relation_type": relation, "shared_character_ids": shared, "distance": distance, "confidence": round(min(.88,.42+(.25 if explicit else 0)+(.13 if shared else 0)-.025*distance),3), "requires_review": not explicit}
                pairs.append(pair); emotion.event.setdefault("semantic_cross_event_cause_candidates", []).append(pair)
        return pairs

    def _worldview(self, events):
        assertions=[]
        for event in events:
            text=event.event["raw_text"]
            for category, pattern in WORLDVIEW_PATTERNS:
                matches=sorted({m.group(0) for m in pattern.finditer(text)})
                if matches: assertions.append({"assertion_id": f"WV_{len(assertions)+1:05d}", "category": category, "evidence_terms": matches, "event_id": event.event_id, "text": text, "fill_mode": "extract", "confidence": .64, "requires_llm_interpretation": category in {"symbol","value"}})
        return assertions

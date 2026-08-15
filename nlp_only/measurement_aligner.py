from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from backend.measurement_model import build_measurement_model, validate_measurement_design


@dataclass(frozen=True)
class AlignmentConfig:
    minimum_score: float = 0.08
    opportunities_per_factor: int = 8
    items_per_opportunity: int = 3
    semantic_weight: float = .50
    behavior_weight: float = .20
    affect_weight: float = .20
    context_weight: float = .10

    def __post_init__(self) -> None:
        if not 0 <= self.minimum_score <= 1 or min(self.opportunities_per_factor, self.items_per_opportunity) < 1:
            raise ValueError("invalid alignment configuration")
        total = self.semantic_weight + self.behavior_weight + self.affect_weight + self.context_weight
        if not math.isclose(total, 1.0):
            raise ValueError("channel weights must sum to 1")


class NLPOnlyMeasurementAligner:
    """Deterministic multi-channel alignment from NLP plot events to scale constructs."""

    def __init__(self, config: AlignmentConfig | None = None) -> None:
        self.config = config or AlignmentConfig()

    def align(self, index: dict[str, Any], questionnaire: dict[str, Any]) -> dict[str, Any]:
        plots = index.get("world_line", {}).get("plot_events", [])
        events = {str(row.get("event_id")): row for row in index.get("world_line", {}).get("events", [])}
        if not plots:
            raise ValueError("NLP index has no plot events")
        factors = questionnaire.get("factors", [])
        if not factors:
            raise ValueError("questionnaire has no factors")
        event_docs = [self._event_channels(plot, events) for plot in plots]
        factor_docs = [self._factor_channels(factor) for factor in factors]
        idf = self._idf([channels[channel] for channels in event_docs + factor_docs for channel in ("semantic", "behavior", "affect", "context")])
        opportunities: list[dict[str, Any]] = []
        dimension_designs: list[dict[str, Any]] = []
        serial = 1
        for factor, factor_channels in zip(factors, factor_docs):
            ranked = []
            for plot, channels in zip(plots, event_docs):
                channel_scores = {name: self._cosine(factor_channels[name], channels[name], idf) for name in factor_channels}
                score = sum(channel_scores[name] * getattr(self.config, f"{name}_weight") for name in channel_scores)
                ranked.append((score, channel_scores, plot, channels))
            selected = [row for row in sorted(ranked, key=lambda row: row[0], reverse=True) if row[0] >= self.config.minimum_score][:self.config.opportunities_per_factor]
            salient = self._salient_terms(" ".join(str(item.get("text", "")) for item in factor.get("items", [])), idf, 10)
            dimension_designs.append({
                "factor_id": str(factor["id"]),
                "construct_definition": f"由原量表维度“{factor.get('name', factor['id'])}”及其题项形成的确定性文本原型。",
                "behavioral_indicators": salient or [str(factor.get("name", factor["id"]))],
                "eligible_contexts": [str(row[2].get("plot_event_id")) for row in selected[:3]],
                "exclusion_conditions": ["事件文本与维度原型低于配置阈值", "事件缺少可追溯原文证据"],
                "contamination_risks": ["词汇重合不等于心理构念一致", "文学隐喻和否定可能造成误配"],
            })
            item_vectors = [(item, self._tokens(str(item.get("text", "")))) for item in factor.get("items", [])]
            for score, channel_scores, plot, channels in selected:
                item_rank = sorted(((self._cosine(tokens, channels["semantic"], idf), item) for item, tokens in item_vectors), key=lambda row: row[0], reverse=True)
                source_items = [str(item["id"]) for item_score, item in item_rank[:self.config.items_per_opportunity] if item_score > 0]
                if not source_items:
                    continue
                plot_id = str(plot["plot_event_id"])
                opportunities.append({
                    "opportunity_id": f"MO_NLP_{serial:05d}", "target_factor_ids": [str(factor["id"])],
                    "source_item_ids": source_items, "linked_event_ids": [plot_id],
                    "linked_character_ids": [str(x) for x in plot.get("participants", [])],
                    "observable_behavior": self._salient_terms(" ".join(channels["behavior"]), idf, 8) or self._salient_terms(" ".join(channels["semantic"]), idf, 8),
                    "elicitation_conditions": {"alignment_score": round(score, 6), "channel_scores": {k: round(v, 6) for k, v in channel_scores.items()}},
                    "exclusion_conditions": ["运行时缺少真实选择空间", "行为由剧情强制产生"],
                    "contamination_risks": ["社会赞许", "阅读能力", "游戏技巧", "后果透明"],
                    "evidence_ids": [plot_id, *[str(x) for x in plot.get("member_world_event_ids", [])]],
                    "source_spans": plot.get("source_spans", []), "confidence": round(min(1.0, score), 6), "requires_review": True,
                })
                serial += 1
        design = {"dimension_designs": dimension_designs, "opportunities": opportunities, "validity_constraints": {
            "social_desirability": ["不得把更符合规范的选择写成明显正确答案"], "reading_load": ["控制选项长度差异"],
            "game_skill": ["避免把操作熟练度当作心理特征"], "narrative_familiarity": ["记录玩家是否熟悉原作"],
            "consequence_transparency": ["测量时不提前展示状态收益"], "repeat_exposure": ["同一机会避免重复使用"],
        }}
        validate_measurement_design(design, questionnaire, index)
        model = build_measurement_model(design, questionnaire)
        model["alignment_provenance"] = {
            "condition": "nlp_only", "method": "multichannel_tfidf_cosine_v1", "uses_llm": False,
            "weights": {name: getattr(self.config, f"{name}_weight") for name in ("semantic", "behavior", "affect", "context")},
            "minimum_score": self.config.minimum_score, "opportunities_per_factor": self.config.opportunities_per_factor,
            "input_quality": self._encoding_quality(index, questionnaire),
        }
        model["runtime_contract"]["designer_role"] = "not used in NLP-only condition"
        return model

    @staticmethod
    def _encoding_quality(index: dict[str, Any], questionnaire: dict[str, Any]) -> dict[str, Any]:
        source_texts = []
        for row in index.get("world_line", {}).get("plot_events", []):
            source_texts.append(str(row.get("raw_text", "")))
        texts = source_texts + [str(item.get("text", "")) for factor in questionnaire.get("factors", []) for item in factor.get("items", [])]
        markers = ("銆", "锛", "鐨", "浣", "璇", "鏄", "鍙", "�")
        hits = sum(sum(text.count(marker) for marker in markers) for text in texts)
        all_text = "".join(source_texts)
        chinese_ratio = sum("\u3400" <= char <= "\u9fff" for char in all_text) / max(1, len(all_text))
        questionnaire_text = "".join(texts[len(source_texts):])
        source_chars = {char for char in all_text if "\u3400" <= char <= "\u9fff"}
        scale_chars = {char for char in questionnaire_text if "\u3400" <= char <= "\u9fff"}
        vocabulary_overlap = len(source_chars & scale_chars) / max(1, len(scale_chars))
        suspicious = hits >= 3 or chinese_ratio < .05 or vocabulary_overlap < .01
        return {"status": "suspicious" if suspicious else "ok", "mojibake_marker_count": hits, "chinese_ratio": round(chinese_ratio, 6), "scale_vocabulary_overlap": round(vocabulary_overlap, 6),
                "warning": "NLP source contains likely encoding corruption or insufficient Chinese text; alignment scores are not semantically reliable." if suspicious else None}

    def attach(self, index: dict[str, Any], questionnaire: dict[str, Any]) -> dict[str, Any]:
        result = json.loads(json.dumps(index, ensure_ascii=False))
        result["measurement_model"] = self.align(index, questionnaire)
        result["experimental_condition"] = "nlp_only"
        return result

    def _event_channels(self, plot: dict[str, Any], events: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
        members = [events[str(eid)] for eid in plot.get("member_world_event_ids", []) if str(eid) in events]
        frames = [frame for event in members for frame in event.get("event", {}).get("semantic_frames", [])]
        affects = [event.get("event", {}).get("affect", {}) for event in members]
        semantic = " ".join([str(plot.get("raw_text", "")), *[str(frame.get("text", "")) for frame in frames]])
        behavior = " ".join([*[str(x) for x in plot.get("triggers", [])], *[str(frame.get("frame_type", "")) for frame in frames], *[str(frame.get("text", "")) for frame in frames]])
        affect = " ".join([json.dumps(plot.get("affective_context", {}), ensure_ascii=False), *[json.dumps(x, ensure_ascii=False) for x in affects]])
        context = " ".join([*[str(x) for x in plot.get("locations", [])], *[json.dumps(event.get("time", {}), ensure_ascii=False) for event in members]])
        return {"semantic": self._tokens(semantic), "behavior": self._tokens(behavior), "affect": self._tokens(affect), "context": self._tokens(context)}

    def _factor_channels(self, factor: dict[str, Any]) -> dict[str, list[str]]:
        text = " ".join([str(factor.get("name", "")), *[str(x.get("text", "")) for x in factor.get("items", [])]])
        tokens = self._tokens(text)
        return {"semantic": tokens, "behavior": tokens, "affect": tokens, "context": tokens}

    @staticmethod
    def _tokens(text: str) -> list[str]:
        normalized = re.sub(r"\s+", "", text.lower())
        chinese = re.findall(r"[\u3400-\u9fff]", normalized)
        ngrams = ["".join(chinese[i:i+n]) for n in (1, 2, 3) for i in range(max(0, len(chinese)-n+1))]
        latin = re.findall(r"[a-z0-9_]+", normalized)
        return ngrams + latin

    @staticmethod
    def _idf(documents: list[list[str]]) -> dict[str, float]:
        counts = Counter(token for doc in documents for token in set(doc)); total = max(1, len(documents))
        return {token: math.log((total + 1) / (count + 1)) + 1 for token, count in counts.items()}

    @staticmethod
    def _cosine(left: list[str], right: list[str], idf: dict[str, float]) -> float:
        a, b = Counter(left), Counter(right)
        if not a or not b: return 0.0
        dot = sum(a[t] * b.get(t, 0) * idf.get(t, 1) ** 2 for t in a)
        an = math.sqrt(sum(v*v*idf.get(t, 1)**2 for t, v in a.items())); bn = math.sqrt(sum(v*v*idf.get(t, 1)**2 for t, v in b.items()))
        return dot / (an * bn) if an and bn else 0.0

    def _salient_terms(self, text: str, idf: dict[str, float], limit: int) -> list[str]:
        scores = Counter(self._tokens(text))
        ranked = sorted(scores, key=lambda token: (scores[token] * idf.get(token, 1), len(token)), reverse=True)
        return [token for token in ranked if len(token) >= 2][:limit]

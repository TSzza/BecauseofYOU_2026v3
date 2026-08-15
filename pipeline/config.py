from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONDITIONS = {"nlp_agent", "nlp_only", "agent_only"}

@dataclass(frozen=True)
class PipelineConfig:
    condition: str
    novel_path: Path
    questionnaire_path: Path
    output_dir: Path
    database_path: Path | None = None
    nlp_index_path: Path | None = None
    build_tree: bool = True
    protagonist_id: str | None = None
    tree: dict[str, Any] = field(default_factory=lambda: {"initial_depth": 1, "branch_factor": 3, "beam_width": 4})
    nlp_only: dict[str, Any] = field(default_factory=lambda: {"minimum_score": .08, "opportunities_per_factor": 8})

    @classmethod
    def from_dict(cls, data: dict[str, Any], base: Path | None = None) -> "PipelineConfig":
        base = (base or Path.cwd()).resolve()
        def path(value: str | None) -> Path | None:
            if value is None: return None
            candidate = Path(value)
            return candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
        config = cls(condition=str(data.get("condition", "")), novel_path=path(data.get("novel_path")),
            questionnaire_path=path(data.get("questionnaire_path")), output_dir=path(data.get("output_dir")),
            nlp_index_path=path(data.get("nlp_index_path")), database_path=path(data.get("database_path")), build_tree=bool(data.get("build_tree", True)),
            protagonist_id=data.get("protagonist_id"), tree=dict(data.get("tree", {})) or {"initial_depth": 1, "branch_factor": 3, "beam_width": 4},
            nlp_only=dict(data.get("nlp_only", {})) or {"minimum_score": .08, "opportunities_per_factor": 8})
        config.validate(); return config

    def validate(self) -> None:
        if self.condition not in CONDITIONS: raise ValueError(f"condition must be one of {sorted(CONDITIONS)}")
        if not isinstance(self.novel_path, Path) or not isinstance(self.questionnaire_path, Path) or not isinstance(self.output_dir, Path): raise ValueError("pipeline paths are required")
        if self.condition == "nlp_only" and self.nlp_index_path is None: raise ValueError("nlp_only requires nlp_index_path")

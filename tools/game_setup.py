from __future__ import annotations

import json
import threading
import traceback
import re
import uuid
import time
import statistics
from pathlib import Path
from typing import Any

from controller import ControllerAgent, GameDatabase
from pipeline import PipelineConfig, PipelineRunner
from plot_tree import SearchConfig


class GameSetupManager:
    """Catalog and background orchestration for the complete playable pipeline."""

    def __init__(self, root: Path, output_dir: Path) -> None:
        self.root = root
        self.output_dir = output_dir
        self._lock = threading.RLock()
        self._status: dict[str, Any] = {"state": "idle", "stage": "", "message": "", "error": None, "progress": 0}
        self._run_token = 0

    def catalog(self) -> dict[str, Any]:
        novels = []
        pairs = (
            (self.root / "narrative_novels", self.root / "narrative_nlp" / "batch_results_en_v5", "英文原著"),
            (self.root / "narrative_novels_zh", self.root / "narrative_nlp" / "batch_results_zh_v5", "中文原著"),
            (self.root / "narrative_novels_uploaded", self.root / "narrative_nlp" / "uploaded_v5", "用户添加"),
        )
        for novel_dir, index_dir, language in pairs:
            for novel_path in sorted(novel_dir.glob("*.txt")):
                index_path = index_dir / f"{novel_path.stem}.json"
                if not index_path.exists():
                    continue
                index = json.loads(index_path.read_text(encoding="utf-8"))
                characters = sorted(index.get("character_profiles", []), key=lambda row: row.get("mention_count", 0), reverse=True)
                novels.append({
                    "id": str(novel_path.relative_to(self.root)).replace("\\", "/"),
                    "label": self._display_name(novel_path.stem),
                    "language": language,
                    "index_path": str(index_path.relative_to(self.root)).replace("\\", "/"),
                    "characters": [{
                        "id": row.get("character_id"), "name": row.get("name") or row.get("character_id"),
                        "mentions": row.get("mention_count", 0),
                    } for row in characters if row.get("character_id") and row.get("name")][:30],
                })
        questionnaires = []
        for path in sorted((self.root / "game_design" / "questionnaires").glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            questionnaires.append({
                "id": str(path.relative_to(self.root)).replace("\\", "/"),
                "label": data.get("title") or data.get("name") or path.stem.upper(),
                "items": sum(len(row.get("items", [])) for row in data.get("factors", [])),
            })
        return {"novels": novels, "questionnaires": questionnaires}

    def add_novel(self, filename: str, content: str) -> dict[str, Any]:
        if not isinstance(content, str) or len(content.strip()) < 500:
            raise ValueError("小说文本至少需要 500 个字符")
        if len(content.encode("utf-8")) > 15 * 1024 * 1024:
            raise ValueError("小说文件不能超过 15MB")
        original = Path(filename or "新小说.txt")
        if original.suffix.lower() != ".txt":
            raise ValueError("目前仅支持 UTF-8 TXT 小说")
        safe = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", original.stem).strip("_") or "novel"
        stem = f"{safe}_{uuid.uuid4().hex[:8]}"
        novel_dir = self.root / "narrative_novels_uploaded"
        index_dir = self.root / "narrative_nlp" / "uploaded_v5"
        novel_dir.mkdir(parents=True, exist_ok=True); index_dir.mkdir(parents=True, exist_ok=True)
        novel_path, index_path = novel_dir / f"{stem}.txt", index_dir / f"{stem}.json"
        novel_path.write_text(content, encoding="utf-8")
        try:
            from narrative_nlp.pipeline import NovelIndexer
            index = NovelIndexer(stem).index_text(content)
            playable_characters = [
                row for row in index.get("character_profiles", [])
                if row.get("character_id") and row.get("name")
            ]
            if not playable_characters:
                raise ValueError("未能从文本中识别出可选人物，请检查文本编码和小说内容")
            index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            novel_path.unlink(missing_ok=True)
            index_path.unlink(missing_ok=True)
            raise
        entry = next(row for row in self.catalog()["novels"] if row["id"] == str(novel_path.relative_to(self.root)).replace("\\", "/"))
        return entry

    def start(self, selection: dict[str, str]) -> None:
        with self._lock:
            if self._status["state"] == "running":
                raise RuntimeError("游戏仍在生成中")
            catalog = self.catalog()
            novel = next((row for row in catalog["novels"] if row["id"] == selection.get("novel_id")), None)
            questionnaire = next((row for row in catalog["questionnaires"] if row["id"] == selection.get("questionnaire_id")), None)
            character = next((row for row in (novel or {}).get("characters", []) if row["id"] == selection.get("character_id")), None)
            if not novel or not questionnaire or not character:
                raise ValueError("请选择有效的小说、问卷和人物")
            self._run_token += 1
            token = self._run_token
            now = time.time(); self._status = {"state": "running", "stage": "designer", "message": "正在生成游戏内容", "error": None, "selection": selection, "progress": 0, "started_at": now, "stage_started_at": now, "completed_units": 0, "total_units": None, "unit_samples": []}
        threading.Thread(target=self._run, args=(novel, questionnaire, character, token), daemon=True, name="game-setup").start()

    def status(self) -> dict[str, Any]:
        with self._lock:
            status = dict(self._status)
        if status.get("state") == "running":
            elapsed = max(0.1, time.time() - float(status.get("started_at", time.time())))
            completed, total = int(status.get("completed_units", 0)), status.get("total_units")
            samples = [float(value) for value in status.get("unit_samples", []) if float(value) > 0]
            if total and samples:
                average = statistics.median(samples[-5:])
                progress = min(completed, int(total)) / int(total) * 100
                since_last_unit = max(0.0, time.time() - float(status.get("last_unit_at", status.get("started_at", time.time()))))
                speed = 60.0 / average
            else:
                progress, speed = 0, None
            status.update({"progress": round(progress, 1), "elapsed_seconds": int(elapsed), "speed_units_per_minute": round(speed, 2) if speed else None})
        elif status.get("state") == "ready": status.update({"progress": 100})
        return status

    def reset(self) -> None:
        with self._lock:
            self._run_token += 1
            self._status = {"state": "idle", "stage": "", "message": "", "error": None, "progress": 0}

    def _active(self, token: int) -> bool:
        with self._lock:
            return token == self._run_token

    def _set(self, **values: Any) -> None:
        with self._lock:
            self._status.update(values)

    def _unit_progress(self, name: str, completed: int, designer_total: int) -> None:
        now = time.time()
        with self._lock:
            previous = float(self._status.get("last_unit_at", self._status.get("started_at", now)))
            samples = list(self._status.get("unit_samples", []))
            samples.append(max(0.1, now - previous))
            # Designer units plus initial tree, opening, first stem,
            # scene-memory extraction, and first options.
            total_units = designer_total + 5
            self._status.update({"completed_units": completed, "total_units": total_units, "unit_samples": samples, "last_unit_at": now, "message": f"已完成{name}"})

    def _complete_unit(self, name: str) -> None:
        now = time.time()
        with self._lock:
            previous = float(self._status.get("last_unit_at", self._status.get("started_at", now)))
            samples = list(self._status.get("unit_samples", [])); samples.append(max(0.1, now - previous))
            if self._status.get("total_units") is not None:
                self._status["total_units"] = max(
                    int(self._status["total_units"]),
                    int(self._status.get("completed_units", 0)) + 1,
                )
            self._status.update({"completed_units": int(self._status.get("completed_units", 0)) + 1, "unit_samples": samples, "last_unit_at": now, "message": f"已完成{name}"})

    def _run(self, novel: dict[str, Any], questionnaire: dict[str, Any], character: dict[str, Any], token: int) -> None:
        try:
            if not self._active(token): return
            self._clear_runtime_artifacts()
            config = PipelineConfig(
                condition="nlp_agent", novel_path=self.root / novel["id"],
                questionnaire_path=self.root / questionnaire["id"], output_dir=self.output_dir,
                nlp_index_path=self.root / novel["index_path"], build_tree=True,
                protagonist_id=character["id"], tree={"initial_depth": 1, "branch_factor": 3, "beam_width": 4},
            )
            self._set(stage="designer", message="正在生成游戏内容", progress=0, stage_started_at=time.time())
            result = PipelineRunner(progress_callback=lambda name, completed, total: self._unit_progress(name, completed, total) if self._active(token) else None).run(config)
            if not self._active(token): return
            graph, tree = result["graph"], result["tree"]
            self._complete_unit("剧情树规划")
            self._set(stage="opening", message="正在准备开场与第一轮剧情", stage_started_at=time.time())
            self._initialize_runtime(graph, tree, character["id"], token)
            if not self._active(token): return
            self._set(state="ready", stage="ready", message="游戏已经准备完成", error=None, progress=100, completed_at=time.time())
        except Exception as exc:
            if not self._active(token): return
            self._set(
                state="error", stage="error", message="生成没有完成，请稍后重试",
                error="游戏内容生成失败，请重新生成。",
                diagnostic_error=str(exc), traceback=traceback.format_exc()[-5000:],
            )

    def _clear_runtime_artifacts(self) -> None:
        """Give every setup run a fresh graph, tree, session, and database."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for name in ("graph.json", "plot_tree.json", "runtime.json", "game.sqlite3"):
            (self.output_dir / name).unlink(missing_ok=True)

    def _initialize_runtime(self, graph: dict[str, Any], tree: dict[str, Any], protagonist_id: str, token: int) -> None:
        root = next(node for node in tree["nodes"] if node["node_id"] == tree["root_node_id"])
        database = GameDatabase(self.output_dir / "game.sqlite3")
        total = int(graph["measurement_model"]["runtime_plan"]["total_rounds"])
        completed_stages: set[str] = set()
        def complete_stage(stage: str) -> None:
            if stage in completed_stages or not self._active(token):
                return
            completed_stages.add(stage)
            self._complete_unit({
                "opening": "开场", "realize_stem": "首轮题干",
                "extract_scene_memory": "状态抽取", "realize_options": "首组选项",
            }.get(stage, stage))
        controller = ControllerAgent(
            database,
            search=SearchConfig(max_depth=total, initial_depth=1, branch_factor=3, beam_width=4),
            progress_callback=complete_stage,
        )
        evidence = controller._opening_evidence(graph, protagonist_id)
        selected = next(row for row in graph["character_profiles"] if row["character_id"] == protagonist_id)
        opening_result = controller._generate_player_copy("opening", {
            "world_basics": controller._opening_world_basics(graph.get("world_profile", {})),
            "protagonist_id": protagonist_id, "selected_character": selected,
            "identity_facts": controller._opening_identity_facts(selected),
            "opening_context": [{"plot_event_id": row.get("plot_event_id"), "raw_text": row.get("raw_text"), "source_context": row.get("source_context"), "decision_context": row.get("decision_context"), "participants": row.get("participants"), "continuity_context": row.get("continuity_context", [])[:6]} for row in evidence[:8]],
            "entity_registry": graph.get("entity_registry", {}),
            "known_entity_ids": [protagonist_id],
        })
        opening = opening_result["opening"]
        root["opening"] = opening
        root["opening_entity_mentions"] = opening_result.get("entity_mentions", [])
        root["source_plot_event_ids"] = [row["plot_event_id"] for row in evidence[:1] if row.get("plot_event_id")]
        (self.output_dir / "plot_tree.json").write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")
        session = controller.start_session(graph, tree, protagonist_id)
        known = session.get("known_entities", [])
        opening_history = [{"kind": "opening", "visible_stem": opening, "presented_option_labels": []}]
        first = controller.generate_round(session["session_id"], graph, tree, session["node_id"], opening_history, known)
        authoritative = first.get("authoritative_state", {})
        runtime = {"session": session, "round": first, "history": [], "known_entities": controller._known_display_forms(authoritative), "known_entity_ids": authoritative.get("known_entity_ids", []), "entity_display_history": authoritative.get("entity_display_history", {}), "opening_entered": False}
        (self.output_dir / "runtime.json").write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
        database.close()

    @staticmethod
    def _display_name(stem: str) -> str:
        parts = stem.split("_")
        return " · ".join(parts[1:]) if parts and parts[0].isdigit() else stem.replace("_", " · ")

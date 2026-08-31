from __future__ import annotations

import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import os
import socket
import tempfile
import threading
import copy
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    """Prevent multiple Windows processes from silently sharing one game port."""
    allow_reuse_address = False

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

ROOT = Path(__file__).resolve().parents[1]
OUT = (
    Path(sys.argv[2]).resolve()
    if len(sys.argv) > 2
    else ROOT / "outputs" / "tom_brown_game"
)
sys.path.insert(0, str(ROOT))
from controller import ControllerAgent, GameDatabase
from controller.agent import ControllerTreePlanner
from plot_tree import SearchConfig
from plot_tree.models import apply_state_delta
from tools.game_setup import GameSetupManager

TREE_LOCK = threading.RLock()
PREFETCHING: set[str] = set()
NODE_EXPANSIONS: dict[str, threading.Event] = {}
ROUND_DRAFTS: dict[tuple[str, str], dict] = {}
DRAFT_EVENTS: dict[tuple[str, str], threading.Event] = {}
DRAFT_ERRORS: dict[tuple[str, str], str] = {}
SETUP = GameSetupManager(ROOT, OUT)
UI_STATE = {"view": "setup"}


def prefetch_current_choices(runtime: dict) -> None:
    """Keep tree expansion lazy: never generate unselected branches.

    The previous implementation launched a full Controller generation for every
    visible option.  That multiplied model calls while the player was idle and
    made the tree appear to be generated in one batch.  The selected edge is
    expanded synchronously by ``/api/choose`` instead.
    """
    return

    def prepare_option(option: dict, graph: dict, base_tree: dict, session_id: str, total: int) -> None:
        draft_key = (round_id, option.get("edge_id"))
        with TREE_LOCK:
            if draft_key in ROUND_DRAFTS or draft_key in DRAFT_EVENTS:
                return
            event = threading.Event()
            DRAFT_EVENTS[draft_key] = event
            DRAFT_ERRORS.pop(draft_key, None)
        db = GameDatabase(OUT / "game.sqlite3")
        try:
            tree = copy.deepcopy(base_tree)
            edge = next((row for row in tree.get("edges", []) if row.get("edge_id") == option.get("edge_id")), None)
            if not edge:
                raise ValueError(f"prefetch edge not found: {option.get('edge_id')}")
            target_id = edge["target_node_id"]
            before_nodes = {row["node_id"] for row in tree.get("nodes", [])}
            before_edges = {row["edge_id"] for row in tree.get("edges", [])}
            controller = ControllerAgent(db, search=SearchConfig(max_depth=max(1, total), defer_semantic_evaluation=True))
            if not any(row.get("source_node_id") == target_id for row in tree.get("edges", [])):
                ControllerTreePlanner(controller.gateway, controller.prompt, controller.search).expand_node(tree, graph, target_id)
            history = list(runtime.get("history", []))
            current = runtime.get("round", {})
            history.append({
                "round_number": current.get("round_number"), "visible_stem": current.get("stem", ""),
                "selected_option_label": option.get("label", ""), "selected_option_intent": option.get("intent", ""),
                "presented_option_labels": [row.get("label", "") for row in current.get("options", [])],
                "incoming_choice": {
                    "label": option.get("label", ""),
                    "intent": option.get("intent", ""),
                    "authority": "presented_option",
                },
            })
            draft = controller.generate_round(
                session_id, graph, tree, target_id, history[-8:],
                list(runtime.get("known_entities", [])), persist=False,
                runtime_state_override=apply_state_delta(db.session_state(session_id), edge.get("state_delta", {})),
            )
            package = {
                "round": draft,
                "nodes": [row for row in tree.get("nodes", []) if row["node_id"] not in before_nodes],
                "edges": [row for row in tree.get("edges", []) if row["edge_id"] not in before_edges],
            }
            with TREE_LOCK:
                ROUND_DRAFTS[draft_key] = package
        except Exception as exc:
            with TREE_LOCK:
                DRAFT_ERRORS[draft_key] = str(exc)
        finally:
            db.close()
            with TREE_LOCK:
                DRAFT_EVENTS.pop(draft_key, None)
                event.set()

    def work() -> None:
        try:
            graph = json.loads((OUT / "graph.json").read_text(encoding="utf-8"))
            total = int(graph.get("measurement_model", {}).get("runtime_plan", {}).get("total_rounds", 3))
            session_id = runtime.get("session", {}).get("session_id")
            with TREE_LOCK:
                base_tree = json.loads((OUT / "plot_tree.json").read_text(encoding="utf-8"))
            options = list(runtime.get("round", {}).get("options", []))
            with ThreadPoolExecutor(max_workers=max(1, len(options)), thread_name_prefix=f"draft-{round_id[:8]}") as pool:
                futures = [pool.submit(prepare_option, option, graph, base_tree, session_id, total) for option in options]
                for future in futures:
                    future.result()
        finally:
            with TREE_LOCK:
                PREFETCHING.discard(round_id)

    threading.Thread(target=work, name=f"prefetch-{round_id[:8]}", daemon=True).start()


def wait_for_prefetch(runtime: dict, timeout: float = 25.0) -> None:
    """Move the cold-start wait to page loading so choice clicks stay responsive."""
    round_id = runtime.get("round", {}).get("round_id")
    if not round_id:
        return
    keys = [(round_id, option.get("edge_id")) for option in runtime.get("round", {}).get("options", [])]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with TREE_LOCK:
            pending = [DRAFT_EVENTS[key] for key in keys if key in DRAFT_EVENTS]
            ready = sum(1 for key in keys if key in ROUND_DRAFTS or key in DRAFT_ERRORS)
        if ready >= len(keys):
            return
        # The coordinator thread may not have registered per-edge events yet.
        # Keep waiting while this round is marked as prefetching.
        with TREE_LOCK:
            coordinating = round_id in PREFETCHING
        if not pending and not coordinating:
            return
        remaining = max(0.05, deadline - time.monotonic())
        if pending:
            pending[0].wait(timeout=min(0.5, remaining))
        else:
            time.sleep(min(0.05, remaining))


def prefetch_status(runtime: dict) -> dict[str, str]:
    """Report speculative readiness independently for every visible choice."""
    round_id = runtime.get("round", {}).get("round_id")
    options = runtime.get("round", {}).get("options", [])
    if not round_id:
        return {}
    with TREE_LOCK:
        return {
            option.get("edge_id"): (
                "ready" if (round_id, option.get("edge_id")) in ROUND_DRAFTS
                else "failed" if (round_id, option.get("edge_id")) in DRAFT_ERRORS
                else "generating"
            )
            for option in options
        }


def atomic_json_write(path: Path, payload: dict) -> None:
    """Write runtime artifacts atomically so readers never observe partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        prefetch_enabled = parse_qs(parsed.query).get("prefetch", ["1"])[0] != "0"
        if path == "/api/setup/catalog":
            try: self._json(200, SETUP.catalog())
            except Exception as exc: self._json(500, {"error": str(exc)})
            return
        if path == "/api/setup/status":
            self._json(200, SETUP.status()); return
        if path == "/api/view":
            setup_status = SETUP.status()
            fallback_ready = (
                setup_status.get("state") in {"idle", "error"}
                and (OUT / "runtime.json").exists()
                and (OUT / "graph.json").exists()
                and (OUT / "plot_tree.json").exists()
            )
            # A preserved runtime may recover an interrupted/failed generation, but it
            # must never override an explicit return to the setup/catalog screen.
            use_fallback = fallback_ready and UI_STATE["view"] != "setup"
            view = "game" if use_fallback else UI_STATE["view"]
            self._json(200, {"view": view, "setup": setup_status, "using_last_successful_game": use_fallback}); return
        if path == "/api/current":
            try:
                runtime = json.loads((OUT / "runtime.json").read_text(encoding="utf-8"))
                if prefetch_enabled:
                    prefetch_current_choices(runtime)
                status = prefetch_status(runtime) if prefetch_enabled else {}
                self._json(200, {
                    **runtime,
                    "prefetch_status_by_edge": status,
                    "prefetch_ready": all(value != "generating" for value in status.values()),
                })
            except Exception as exc:
                self._json(500, {"error": str(exc)})
            return
        super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        prefetch_enabled = parse_qs(parsed.query).get("prefetch", ["1"])[0] != "0"
        if path == "/api/service/restart":
            self._json(202, {"state": "restarting"})
            executable = sys.executable
            script = str(Path(__file__).resolve())
            port = str(self.server.server_address[1])
            def restart_service():
                time.sleep(0.2)
                self.server.shutdown()
                self.server.server_close()
                subprocess.Popen(
                    [executable, script, port], cwd=str(ROOT),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            threading.Thread(target=restart_service, daemon=False, name="service-restart").start()
            return
        if path == "/api/setup/start":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                selection = json.loads(self.rfile.read(size).decode("utf-8"))
                SETUP.start(selection); UI_STATE["view"] = "loading"
                self._json(202, SETUP.status())
            except Exception as exc: self._json(400, {"error": str(exc)})
            return
        if path == "/api/setup/upload":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size > 16 * 1024 * 1024:
                    raise ValueError("上传内容过大")
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
                entry = SETUP.add_novel(payload.get("filename", ""), payload.get("content", ""))
                self._json(201, entry)
            except Exception as exc: self._json(400, {"error": str(exc)})
            return
        if path == "/api/setup/enter":
            if SETUP.status().get("state") != "ready":
                self._json(409, {"error": "游戏尚未准备完成"}); return
            UI_STATE["view"] = "game"; self._json(200, {"view": "game"}); return
        if path == "/api/setup/reset":
            try:
                SETUP.reset(); UI_STATE["view"] = "setup"
                self._json(200, {"view": "setup", "setup": SETUP.status()})
            except Exception as exc:
                self._json(409, {"error": str(exc)})
            return
        if path == "/api/opening/enter":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
                runtime = json.loads((OUT / "runtime.json").read_text(encoding="utf-8"))
                if payload.get("session_id") != runtime.get("session", {}).get("session_id"):
                    raise ValueError("游戏会话已经变化，请刷新页面")
                runtime["opening_entered"] = True
                atomic_json_write(OUT / "runtime.json", runtime)
                self._json(200, {"opening_entered": True})
            except Exception as exc:
                self._json(400, {"error": str(exc)})
            return
        if path == "/api/back":
            try:
                size = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
                runtime = json.loads((OUT / "runtime.json").read_text(encoding="utf-8"))
                previous = runtime.get("previous_runtime")
                if not previous or payload.get("session_id") != runtime.get("session", {}).get("session_id"):
                    raise ValueError("当前没有可以返回修改的上一题")
                previous = copy.deepcopy(previous)
                db = GameDatabase(OUT / "game.sqlite3")
                revision = db.rewind_to_round(payload["session_id"], previous["round"]["round_id"])
                db.close()
                previous["revision_pending"] = revision
                previous.pop("previous_runtime", None)
                with TREE_LOCK:
                    ROUND_DRAFTS.clear(); DRAFT_EVENTS.clear(); DRAFT_ERRORS.clear(); PREFETCHING.clear()
                atomic_json_write(OUT / "runtime.json", previous)
                self._json(200, previous)
                prefetch_current_choices(previous)
            except Exception as exc:
                self._json(400, {"error": str(exc)})
            return
        if path != "/api/choose":
            self._json(404, {"error": "not found"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            runtime = json.loads((OUT / "runtime.json").read_text(encoding="utf-8"))
            graph = json.loads((OUT / "graph.json").read_text(encoding="utf-8"))
            with TREE_LOCK:
                tree = json.loads((OUT / "plot_tree.json").read_text(encoding="utf-8"))
            session, current = runtime["session"], runtime["round"]
            previous_runtime = copy.deepcopy(runtime)
            previous_runtime.pop("previous_runtime", None)
            if payload.get("session_id") != session["session_id"] or payload.get("round_id") != current["round_id"]:
                raise ValueError("当前回合已更新，请刷新页面")
            db = GameDatabase(OUT / "game.sqlite3")
            total_rounds = graph.get("measurement_model", {}).get("runtime_plan", {}).get("total_rounds", 3)
            controller = ControllerAgent(db, search=SearchConfig(max_depth=max(1, int(total_rounds)), defer_semantic_evaluation=True))
            selected_edge = next((edge for edge in tree["edges"] if edge["edge_id"] == payload.get("edge_id") and edge["source_node_id"] == current["node_id"]), None)
            if not selected_edge:
                raise ValueError("选择不属于当前回合")
            selected_option = next((option for option in current.get("options", []) if option.get("option_id") == payload.get("option_id")), None)
            if not selected_option or selected_option.get("edge_id") != selected_edge["edge_id"]:
                raise ValueError("选项与剧情分支不匹配")
            history = list(runtime.get("history", []))
            history.append({
                "round_number": current.get("round_number"),
                "visible_stem": current.get("stem", ""),
                "selected_option_label": selected_option.get("label", ""),
                "selected_option_intent": selected_option.get("intent", ""),
                "presented_option_labels": [option.get("label", "") for option in current.get("options", [])],
                "incoming_choice": {
                    "label": selected_option.get("label", ""),
                    "intent": selected_option.get("intent", ""),
                    "authority": "presented_option",
                },
            })
            history = history[-8:]
            target = next(node for node in tree["nodes"] if node["node_id"] == selected_edge["target_node_id"])
            draft_key = (current["round_id"], selected_edge["edge_id"])
            with TREE_LOCK:
                pending_draft = DRAFT_EVENTS.get(draft_key)
            if pending_draft is not None:
                # Never start a duplicate foreground request while the same draft is in flight.
                pending_draft.wait()
            terminal = target.get("depth", 0) >= controller.search.max_depth
            if terminal:
                moved = controller.submit_response(session["session_id"], current["round_id"], graph, tree, current["node_id"], option_id=payload.get("option_id"), edge_id=payload.get("edge_id"))
                revision = runtime.get("revision_pending")
                if revision:
                    db.record_reselection(session["session_id"], current["round_id"], revision.get("old_edge_id"), revision.get("old_option_id"), payload.get("edge_id"), payload.get("option_id"))
                critic = controller.run_critic(session["session_id"])
                result = {"session": {**session, "terminal": True}, "round": {"terminal": True, "node_id": moved["node_id"]}, "history": history, "critic": critic, "previous_runtime": previous_runtime}
            else:
                known_entities = list(runtime.get("known_entities", []))
                with TREE_LOCK:
                    package = ROUND_DRAFTS.pop(draft_key, None)
                    draft_error = DRAFT_ERRORS.pop(draft_key, None)
                    if package:
                        existing_nodes = {row["node_id"] for row in tree.get("nodes", [])}
                        existing_edges = {row["edge_id"] for row in tree.get("edges", [])}
                        tree["nodes"].extend(row for row in package["nodes"] if row["node_id"] not in existing_nodes)
                        tree["edges"].extend(row for row in package["edges"] if row["edge_id"] not in existing_edges)
                # The chosen edge becomes authoritative before its child round.
                # Any prefetched child was generated from this same projected state.
                moved = controller.submit_response(session["session_id"], current["round_id"], graph, tree, current["node_id"], option_id=payload.get("option_id"), edge_id=payload.get("edge_id"))
                if package:
                    nxt = controller.persist_draft_round(package["round"], tree)
                else:
                    if draft_error:
                        print(f"prefetch failed for {draft_key}: {draft_error}", file=sys.stderr, flush=True)
                    nxt = controller.generate_round(session["session_id"], graph, tree, target["node_id"], history, known_entities)
                revision = runtime.get("revision_pending")
                if revision:
                    db.record_reselection(session["session_id"], current["round_id"], revision.get("old_edge_id"), revision.get("old_option_id"), payload.get("edge_id"), payload.get("option_id"))
                if nxt.get("terminal"):
                    critic = controller.run_critic(session["session_id"])
                    result = {"session": {**session, "node_id": moved["node_id"], "terminal": True}, "round": nxt, "history": history, "critic": critic}
                else:
                    authoritative = nxt.get("authoritative_state", {})
                    display_forms = sorted({
                        form for forms in authoritative.get("entity_display_history", {}).values() for form in forms
                    })
                    result = {"session": {**session, "node_id": moved["node_id"]}, "round": nxt, "history": history, "known_entities": display_forms or sorted(set(known_entities + nxt.get("introduced_entities", []))), "known_entity_ids": authoritative.get("known_entity_ids", []), "entity_display_history": authoritative.get("entity_display_history", {}), "previous_runtime": previous_runtime}
            atomic_json_write(OUT / "plot_tree.json", tree)
            atomic_json_write(OUT / "runtime.json", result)
            self._json(200, result)
            if prefetch_enabled:
                prefetch_current_choices(result)
        except Exception as exc:
            print(f"choose failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            internal = isinstance(exc, (RuntimeError, ValueError)) and (
                "Controller " in str(exc) or "semantic audit" in str(exc)
            )
            self._json(400, {
                "error": "后续剧情生成失败，请重试当前选择。" if internal else str(exc)
            })


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 4174
    ExclusiveThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

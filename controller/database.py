from __future__ import annotations
import json, sqlite3, time, uuid
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS sessions(session_id TEXT PRIMARY KEY, condition TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('active','finished','critic_ready','critic_completed')), current_node_id TEXT, current_round INTEGER NOT NULL DEFAULT 0, graph_sha256 TEXT NOT NULL, tree_json TEXT NOT NULL, state_json TEXT NOT NULL, started_at REAL NOT NULL, finished_at REAL);
CREATE TABLE IF NOT EXISTS rounds(round_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(session_id), round_number INTEGER NOT NULL, node_id TEXT NOT NULL, stem TEXT NOT NULL, mode TEXT NOT NULL CHECK(mode IN ('opening','plot','measurement','mixed')), presented_at REAL NOT NULL, answered_at REAL, response_time_ms INTEGER, hesitation_ms INTEGER, selected_edge_id TEXT, selected_option_id TEXT, free_text TEXT, state_before_json TEXT NOT NULL, state_delta_json TEXT, state_after_json TEXT, measurement_opportunity_ids_json TEXT NOT NULL, UNIQUE(session_id,round_number));
CREATE TABLE IF NOT EXISTS options(option_id TEXT PRIMARY KEY, round_id TEXT NOT NULL REFERENCES rounds(round_id), edge_id TEXT NOT NULL, position INTEGER NOT NULL, label TEXT NOT NULL, intent TEXT, presented_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS behavior_events(event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(session_id), round_id TEXT REFERENCES rounds(round_id), event_type TEXT NOT NULL, occurred_at REAL NOT NULL, duration_ms INTEGER, payload_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS state_snapshots(snapshot_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(session_id), round_number INTEGER NOT NULL, node_id TEXT NOT NULL, state_json TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS measurement_observations(observation_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(session_id), round_id TEXT NOT NULL REFERENCES rounds(round_id), opportunity_id TEXT NOT NULL, factor_ids_json TEXT NOT NULL, item_ids_json TEXT NOT NULL, behavioral_evidence_json TEXT NOT NULL, contamination_flags_json TEXT NOT NULL, confidence REAL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS model_calls(call_id TEXT PRIMARY KEY, session_id TEXT REFERENCES sessions(session_id), stage TEXT NOT NULL, provider TEXT, model TEXT, request_json TEXT NOT NULL, response_json TEXT, error TEXT, started_at REAL NOT NULL, completed_at REAL);
CREATE TABLE IF NOT EXISTS critic_jobs(job_id TEXT PRIMARY KEY, session_id TEXT NOT NULL UNIQUE REFERENCES sessions(session_id), status TEXT NOT NULL, input_json TEXT NOT NULL, output_json TEXT, created_at REAL NOT NULL, completed_at REAL);
CREATE TABLE IF NOT EXISTS response_revisions(revision_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(session_id), round_id TEXT NOT NULL, round_number INTEGER NOT NULL, old_edge_id TEXT, old_option_id TEXT, new_edge_id TEXT, new_option_id TEXT, action TEXT NOT NULL CHECK(action IN ('undo','reselect')), occurred_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS memory_events(memory_event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(session_id), round_id TEXT NOT NULL REFERENCES rounds(round_id), round_number INTEGER NOT NULL, semantic_delta_json TEXT NOT NULL, authoritative_state_json TEXT NOT NULL, evidence_json TEXT NOT NULL, created_at REAL NOT NULL);
"""

class GameDatabase:
    def __init__(self, path: Path) -> None:
        self.path = path; path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path); self.connection.row_factory = sqlite3.Row; self.connection.executescript(SCHEMA)

    def session_state(self, session_id: str) -> dict[str, Any]:
        row = self.connection.execute("SELECT state_json FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if not row:
            raise ValueError("unknown session")
        return json.loads(row["state_json"])

    def create_session(self, condition: str, graph_sha256: str, tree: dict[str, Any], state: dict[str, Any]) -> str:
        sid, now = uuid.uuid4().hex, time.time()
        self.connection.execute("INSERT INTO sessions VALUES(?,?,?,?,?,?,?,?,?,?)", (sid, condition, "active", tree["root_node_id"], 0, graph_sha256, self._json(tree), self._json(state), now, None))
        self._snapshot(sid, 0, tree["root_node_id"], state, now); self.connection.commit(); return sid

    def update_session_tree(self, session_id: str, tree: dict[str, Any]) -> None:
        self.connection.execute("UPDATE sessions SET tree_json=? WHERE session_id=? AND status='active'", (self._json(tree), session_id)); self.connection.commit()

    def record_round(self, session_id: str, number: int, node_id: str, stem: str, mode: str, options: list[dict[str, Any]], state: dict[str, Any], opportunities: list[str]) -> str:
        rid, now = uuid.uuid4().hex, time.time()
        self.connection.execute("INSERT INTO rounds(round_id,session_id,round_number,node_id,stem,mode,presented_at,state_before_json,measurement_opportunity_ids_json) VALUES(?,?,?,?,?,?,?,?,?)", (rid, session_id, number, node_id, stem, mode, now, self._json(state), self._json(opportunities)))
        for pos, option in enumerate(options):
            self.connection.execute("INSERT INTO options VALUES(?,?,?,?,?,?,?)", (option["option_id"], rid, option["edge_id"], pos, option["label"], option.get("intent"), now))
        self.connection.commit(); return rid

    def record_scene_memory(self, session_id: str, round_id: str, number: int, semantic_delta: dict[str, Any], authoritative_state: dict[str, Any], evidence: dict[str, Any]) -> None:
        now = time.time()
        self.connection.execute("INSERT INTO memory_events VALUES(?,?,?,?,?,?,?,?)", (uuid.uuid4().hex, session_id, round_id, number, self._json(semantic_delta), self._json(authoritative_state), self._json(evidence), now))
        self.connection.execute("UPDATE rounds SET state_before_json=? WHERE round_id=?", (self._json(authoritative_state), round_id))
        self.connection.execute("UPDATE sessions SET state_json=? WHERE session_id=?", (self._json(authoritative_state), session_id))
        self.connection.commit()

    def record_round_with_memory(self, session_id: str, number: int, node_id: str, stem: str, mode: str, options: list[dict[str, Any]], state: dict[str, Any], opportunities: list[str], semantic_delta: dict[str, Any], evidence: dict[str, Any]) -> str:
        """Atomically make a realized stem and its semantic state authoritative."""
        rid, now = uuid.uuid4().hex, time.time()
        try:
            self.connection.execute("BEGIN")
            self.connection.execute("INSERT INTO rounds(round_id,session_id,round_number,node_id,stem,mode,presented_at,state_before_json,measurement_opportunity_ids_json) VALUES(?,?,?,?,?,?,?,?,?)", (rid, session_id, number, node_id, stem, mode, now, self._json(state), self._json(opportunities)))
            for pos, option in enumerate(options):
                self.connection.execute("INSERT INTO options VALUES(?,?,?,?,?,?,?)", (option["option_id"], rid, option["edge_id"], pos, option["label"], option.get("intent"), now))
            self.connection.execute("INSERT INTO memory_events VALUES(?,?,?,?,?,?,?,?)", (uuid.uuid4().hex, session_id, rid, number, self._json(semantic_delta), self._json(state), self._json(evidence), now))
            self.connection.execute("UPDATE sessions SET state_json=? WHERE session_id=?", (self._json(state), session_id))
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise
        return rid

    def record_response(self, session_id: str, round_id: str, edge_id: str, option_id: str | None, free_text: str | None, hesitation_ms: int | None, state_delta: dict[str, Any], state_after: dict[str, Any], next_node_id: str, behavior: dict[str, Any], measurements: list[dict[str, Any]]) -> None:
        now = time.time(); row = self.connection.execute("SELECT presented_at,round_number FROM rounds WHERE round_id=? AND session_id=?", (round_id,session_id)).fetchone()
        if not row: raise ValueError("unknown round")
        response_ms = max(0, int((now-row["presented_at"])*1000))
        self.connection.execute("UPDATE rounds SET answered_at=?,response_time_ms=?,hesitation_ms=?,selected_edge_id=?,selected_option_id=?,free_text=?,state_delta_json=?,state_after_json=? WHERE round_id=?", (now,response_ms,hesitation_ms,edge_id,option_id,free_text,self._json(state_delta),self._json(state_after),round_id))
        self.connection.execute("UPDATE sessions SET current_node_id=?,current_round=?,state_json=? WHERE session_id=?", (next_node_id,row["round_number"],self._json(state_after),session_id))
        self._event(session_id, round_id, "player_response", now, response_ms, behavior); self._snapshot(session_id,row["round_number"],next_node_id,state_after,now)
        for item in measurements:
            self.connection.execute("INSERT INTO measurement_observations VALUES(?,?,?,?,?,?,?,?,?,?)", (uuid.uuid4().hex,session_id,round_id,item["opportunity_id"],self._json(item.get("factor_ids",[])),self._json(item.get("item_ids",[])),self._json(item.get("behavioral_evidence",[])),self._json(item.get("contamination_flags",[])),item.get("confidence"),now))
        self.connection.commit()

    def rewind_to_round(self, session_id: str, round_id: str) -> dict[str, Any]:
        """Restore one answered round and remove all state derived after its choice."""
        row = self.connection.execute(
            "SELECT * FROM rounds WHERE round_id=? AND session_id=?", (round_id, session_id)
        ).fetchone()
        if not row or row["answered_at"] is None:
            raise ValueError("round is not an answered round")
        number, now = row["round_number"], time.time()
        self.connection.execute(
            "INSERT INTO response_revisions VALUES(?,?,?,?,?,?,?,?,?,?)",
            (uuid.uuid4().hex, session_id, round_id, number, row["selected_edge_id"],
             row["selected_option_id"], None, None, "undo", now),
        )
        later_ids = [value[0] for value in self.connection.execute(
            "SELECT round_id FROM rounds WHERE session_id=? AND round_number>?", (session_id, number)
        )]
        for later_id in later_ids:
            self.connection.execute("DELETE FROM memory_events WHERE round_id=?", (later_id,))
            self.connection.execute("DELETE FROM measurement_observations WHERE round_id=?", (later_id,))
            self.connection.execute("DELETE FROM behavior_events WHERE round_id=?", (later_id,))
            self.connection.execute("DELETE FROM options WHERE round_id=?", (later_id,))
        self.connection.execute("DELETE FROM rounds WHERE session_id=? AND round_number>?", (session_id, number))
        self.connection.execute("DELETE FROM measurement_observations WHERE round_id=?", (round_id,))
        self.connection.execute("DELETE FROM state_snapshots WHERE session_id=? AND round_number>=?", (session_id, number))
        self.connection.execute(
            "UPDATE rounds SET answered_at=NULL,response_time_ms=NULL,hesitation_ms=NULL,selected_edge_id=NULL,selected_option_id=NULL,free_text=NULL,state_delta_json=NULL,state_after_json=NULL WHERE round_id=?",
            (round_id,),
        )
        state_before = json.loads(row["state_before_json"])
        self.connection.execute(
            "UPDATE sessions SET status='active',current_node_id=?,current_round=?,state_json=?,finished_at=NULL WHERE session_id=?",
            (row["node_id"], max(0, number - 1), self._json(state_before), session_id),
        )
        self._event(session_id, round_id, "response_undo", now, None, {
            "old_edge_id": row["selected_edge_id"], "old_option_id": row["selected_option_id"]
        })
        self.connection.commit()
        return {"round_number": number, "old_edge_id": row["selected_edge_id"], "old_option_id": row["selected_option_id"]}

    def record_reselection(self, session_id: str, round_id: str, old_edge_id: str | None, old_option_id: str | None, new_edge_id: str, new_option_id: str | None) -> None:
        row = self.connection.execute("SELECT round_number FROM rounds WHERE round_id=? AND session_id=?", (round_id, session_id)).fetchone()
        if not row: raise ValueError("unknown revised round")
        self.connection.execute(
            "INSERT INTO response_revisions VALUES(?,?,?,?,?,?,?,?,?,?)",
            (uuid.uuid4().hex, session_id, round_id, row["round_number"], old_edge_id,
             old_option_id, new_edge_id, new_option_id, "reselect", time.time()),
        )
        self.connection.commit()

    def finish_session(self, session_id: str) -> None:
        self.connection.execute("UPDATE sessions SET status='finished',finished_at=? WHERE session_id=? AND status='active'", (time.time(),session_id)); self.connection.commit()

    def create_critic_job(self, session_id: str) -> str:
        session = self.connection.execute("SELECT * FROM sessions WHERE session_id=?",(session_id,)).fetchone()
        if not session or session["status"] != "finished": raise RuntimeError("Critic input is available only after all rounds finish")
        payload = {
            "session": {key: session[key] for key in ("session_id","condition","status","current_round","started_at","finished_at")},
            "questionnaire": json.loads(session["state_json"]).get("questionnaire_model", {}),
            "rounds": [dict(x) for x in self.connection.execute("SELECT r.round_number,r.node_id,r.stem,r.mode,r.response_time_ms,r.hesitation_ms,r.free_text,r.measurement_opportunity_ids_json,o.label AS selected_label,o.intent AS selected_intent FROM rounds r LEFT JOIN options o ON o.option_id=r.selected_option_id WHERE r.session_id=? ORDER BY r.round_number",(session_id,))],
            "behaviors": [dict(x) for x in self.connection.execute("SELECT event_type,duration_ms,payload_json FROM behavior_events WHERE session_id=? ORDER BY occurred_at",(session_id,))],
            "measurements": [dict(x) for x in self.connection.execute("SELECT opportunity_id,factor_ids_json,item_ids_json,behavioral_evidence_json,contamination_flags_json,confidence FROM measurement_observations WHERE session_id=? ORDER BY created_at",(session_id,))],
            "revisions": [dict(x) for x in self.connection.execute("SELECT round_number,old_edge_id,old_option_id,new_edge_id,new_option_id,action,occurred_at FROM response_revisions WHERE session_id=? ORDER BY occurred_at",(session_id,))],
        }
        jid = uuid.uuid4().hex; self.connection.execute("INSERT INTO critic_jobs VALUES(?,?,?,?,?,?,?)",(jid,session_id,"pending",self._json(payload),None,time.time(),None)); self.connection.execute("UPDATE sessions SET status='critic_ready' WHERE session_id=?",(session_id,)); self.connection.commit(); return jid

    def get_critic_job_input(self, job_id: str) -> dict[str, Any]:
        row=self.connection.execute("SELECT input_json FROM critic_jobs WHERE job_id=?",(job_id,)).fetchone()
        if not row: raise ValueError("unknown critic job")
        return json.loads(row["input_json"])

    def complete_critic_job(self, job_id: str, output: dict[str, Any]) -> None:
        row=self.connection.execute("SELECT session_id FROM critic_jobs WHERE job_id=?",(job_id,)).fetchone()
        if not row: raise ValueError("unknown critic job")
        now=time.time();self.connection.execute("UPDATE critic_jobs SET status='completed',output_json=?,completed_at=? WHERE job_id=?",(self._json(output),now,job_id));self.connection.execute("UPDATE sessions SET status='critic_completed' WHERE session_id=?",(row["session_id"],));self.connection.commit()

    def record_model_call(self, session_id: str | None, stage: str, provider: str | None, model: str | None, request: dict[str, Any], response: dict[str, Any] | None, error: str | None, started_at: float) -> str:
        cid=uuid.uuid4().hex; self.connection.execute("INSERT INTO model_calls VALUES(?,?,?,?,?,?,?,?,?,?)",(cid,session_id,stage,provider,model,self._json(request),self._json(response) if response is not None else None,error,started_at,time.time())); self.connection.commit(); return cid

    def close(self) -> None: self.connection.close()

    def _event(self,sid,rid,kind,at,duration,payload): self.connection.execute("INSERT INTO behavior_events VALUES(?,?,?,?,?,?,?)",(uuid.uuid4().hex,sid,rid,kind,at,duration,self._json(payload)))
    def _snapshot(self,sid,number,node,state,at): self.connection.execute("INSERT INTO state_snapshots VALUES(?,?,?,?,?,?)",(uuid.uuid4().hex,sid,number,node,self._json(state),at))
    @staticmethod
    def _json(value): return json.dumps(value,ensure_ascii=False,sort_keys=True)

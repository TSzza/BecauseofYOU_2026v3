from __future__ import annotations
import json, tempfile, unittest
from pathlib import Path
from controller import GameDatabase

class GameDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.db=GameDatabase(Path(self.temp.name)/"game.sqlite3")
        self.tree={"root_node_id":"N0","nodes":[],"edges":[]}; self.state={"stress":10}
        self.sid=self.db.create_session("nlp_only","hash",self.tree,self.state)
    def tearDown(self): self.db.close(); self.temp.cleanup()
    def test_records_round_response_state_and_measurement(self):
        rid=self.db.record_round(self.sid,1,"N0","题干","measurement",[{"option_id":"O1","edge_id":"E1","label":"选择","intent":"行动"}],self.state,["MO1"])
        self.db.record_response(self.sid,rid,"E1","O1",None,420,{"stress":11},{"stress":11},"N1",{"input_mode":"option"},[{"opportunity_id":"MO1","factor_ids":["anxiety"],"item_ids":["19"],"behavioral_evidence":[],"contamination_flags":[],"confidence":.8}])
        row=self.db.connection.execute("SELECT * FROM rounds WHERE round_id=?",(rid,)).fetchone()
        self.assertEqual(row["hesitation_ms"],420); self.assertEqual(json.loads(row["state_after_json"])["stress"],11)
        self.assertEqual(self.db.connection.execute("SELECT COUNT(*) FROM measurement_observations").fetchone()[0],1)
    def test_critic_is_blocked_until_all_rounds_finish(self):
        with self.assertRaisesRegex(RuntimeError,"only after"):
            self.db.create_critic_job(self.sid)
        self.db.finish_session(self.sid); jid=self.db.create_critic_job(self.sid)
        self.assertTrue(jid); self.assertEqual(self.db.connection.execute("SELECT status FROM sessions WHERE session_id=?",(self.sid,)).fetchone()[0],"critic_ready")

    def test_round_and_scene_memory_are_committed_together(self):
        state = {"inventory": {"凝乳": 1}, "completed_events": ["拿到凝乳"]}
        rid = self.db.record_round_with_memory(
            self.sid, 1, "N0", "你把凝乳装进口袋。", "plot",
            [{"option_id": "O1", "edge_id": "E1", "label": "离开奶场", "intent": "离开"}],
            state, [], {"inventory": {"凝乳": 1}, "completed_events": ["拿到凝乳"]},
            {"semantic_delta": {"inventory": {"凝乳": 1}}, "evidence": {"stem_spans": ["把凝乳装进口袋"]}},
        )
        memory = self.db.connection.execute("SELECT * FROM memory_events WHERE round_id=?", (rid,)).fetchone()
        self.assertIsNotNone(memory)
        self.assertEqual(self.db.session_state(self.sid), state)

    def test_rewind_removes_later_memory_and_restores_current_stem_state(self):
        first_state = {"inventory": {"凝乳": 1}, "completed_events": ["拿到凝乳"]}
        first = self.db.record_round_with_memory(self.sid, 1, "N0", "你拿到凝乳。", "plot", [{"option_id": "O1", "edge_id": "E1", "label": "离开奶场"}], first_state, [], {"inventory": {"凝乳": 1}}, {})
        self.db.record_response(self.sid, first, "E1", "O1", None, None, {"location": "路上"}, {**first_state, "location": "路上"}, "N1", {"input_mode": "option"}, [])
        second_state = {**first_state, "location": "路上", "knowledge_gained": ["听见钟声"]}
        self.db.record_round_with_memory(self.sid, 2, "N1", "你听见钟声。", "plot", [{"option_id": "O2", "edge_id": "E2", "label": "循声查看"}], second_state, [], {"knowledge_gained": ["听见钟声"]}, {})
        self.db.rewind_to_round(self.sid, first)
        self.assertEqual(self.db.connection.execute("SELECT COUNT(*) FROM memory_events").fetchone()[0], 1)
        self.assertEqual(self.db.session_state(self.sid), first_state)

if __name__ == "__main__": unittest.main()

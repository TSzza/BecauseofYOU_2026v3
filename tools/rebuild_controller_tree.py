from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from controller import ControllerAgent,GameDatabase
from plot_tree import SearchConfig

def main():
    p=argparse.ArgumentParser();p.add_argument("graph",type=Path);p.add_argument("output",type=Path);p.add_argument("--database",type=Path);p.add_argument("--protagonist",required=True);p.add_argument("--max-depth",type=int,default=3);p.add_argument("--initial-depth",type=int,default=1);p.add_argument("--branch-factor",type=int,default=3);p.add_argument("--beam-width",type=int,default=4);a=p.parse_args()
    graph=json.loads(a.graph.read_text(encoding="utf-8"));db=GameDatabase(a.database or a.output.with_suffix(".sqlite3"))
    try:tree=ControllerAgent(db,search=SearchConfig(max_depth=a.max_depth,initial_depth=a.initial_depth,branch_factor=a.branch_factor,beam_width=a.beam_width)).plan_tree(graph,a.protagonist)
    finally:db.close()
    a.output.write_text(json.dumps(tree,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps({"nodes":len(tree["nodes"]),"edges":len(tree["edges"]),"output":str(a.output)},ensure_ascii=False))
if __name__=="__main__":main()

from __future__ import annotations
from typing import Any
from .models import apply_state_delta, state_signature

class PlotTreeValidationError(ValueError): pass

def validate_plot_tree(tree: dict[str, Any], source_index: dict[str, Any] | None = None) -> None:
    if tree.get("schema_version") != "plot-tree-1.0": raise PlotTreeValidationError("unsupported schema")
    nodes, edges = tree.get("nodes"), tree.get("edges")
    if not isinstance(nodes, list) or not nodes or not isinstance(edges, list): raise PlotTreeValidationError("invalid nodes/edges")
    node_map = {n.get("node_id"): n for n in nodes}
    if None in node_map or len(node_map) != len(nodes): raise PlotTreeValidationError("duplicate node ID")
    root = tree.get("root_node_id")
    if root not in node_map or node_map[root].get("parent_id") is not None: raise PlotTreeValidationError("invalid root")
    incoming = {node_id: 0 for node_id in node_map}; children = {node_id: [] for node_id in node_map}; edge_ids = set()
    valid_evidence = _source_ids(source_index) if source_index else None
    for edge in edges:
        eid, src, dst = edge.get("edge_id"), edge.get("source_node_id"), edge.get("target_node_id")
        if not eid or eid in edge_ids or src not in node_map or dst not in node_map: raise PlotTreeValidationError("invalid edge")
        edge_ids.add(eid); incoming[dst] += 1; children[src].append(dst)
        if node_map[dst].get("parent_id") != src or node_map[dst].get("incoming_edge_id") != eid: raise PlotTreeValidationError("parent mismatch")
        if apply_state_delta(node_map[src]["state"], edge.get("state_delta", {})) != node_map[dst].get("state"): raise PlotTreeValidationError("delta mismatch")
        refs = edge.get("source_evidence_ids", [])
        if not refs or valid_evidence is not None and any(x not in valid_evidence for x in refs): raise PlotTreeValidationError("invalid evidence")
    for nid, count in incoming.items():
        if nid != root and count != 1: raise PlotTreeValidationError("non-root node must have one parent")
        if node_map[nid].get("state_signature") != state_signature(node_map[nid]["state"]): raise PlotTreeValidationError("bad state signature")
    seen, active = set(), set()
    def visit(nid: str) -> None:
        if nid in active: raise PlotTreeValidationError("cycle")
        if nid in seen: return
        active.add(nid)
        for child in children[nid]: visit(child)
        active.remove(nid); seen.add(nid)
    visit(root)
    if len(seen) != len(nodes): raise PlotTreeValidationError("unreachable node")

def _source_ids(index: dict[str, Any]) -> set[str]:
    world = index.get("world_line", {})
    values = {x.get("event_id") for x in world.get("events", [])} | {x.get("plot_event_id") for x in world.get("plot_events", [])}
    return {x for x in values if x}

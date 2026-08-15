from __future__ import annotations
import copy, hashlib, json
from typing import Any

def apply_state_delta(state: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(state)
    def merge(target: dict[str, Any], patch: dict[str, Any]) -> None:
        for key, value in patch.items():
            if value is None: target.pop(key, None)
            elif isinstance(value, dict) and isinstance(target.get(key), dict): merge(target[key], value)
            else: target[key] = copy.deepcopy(value)
    merge(result, delta)
    return result

def state_signature(state: dict[str, Any]) -> str:
    raw = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

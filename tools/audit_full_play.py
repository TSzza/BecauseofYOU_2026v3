from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path


def request_json(url: str, payload: dict | None = None) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode("utf-8", errors="replace")) from error


def audit_round(current: dict, known: set[str]) -> list[str]:
    issues: list[str] = []
    stem = str(current.get("stem", ""))
    options = current.get("options", [])
    labels = [str(row.get("label", "")) for row in options]
    for left in range(len(labels)):
        for right in range(left + 1, len(labels)):
            ratio = SequenceMatcher(None, labels[left], labels[right]).ratio()
            if ratio >= 0.72:
                issues.append(f"similar_options:{left + 1}:{right + 1}:{ratio:.2f}")
    for vague in ("刚才那些话", "那件事", "那个传闻", "对方的回答", "此前的消息"):
        if vague in stem:
            issues.append(f"vague_anaphora:{vague}")
    for row in current.get("entity_mentions", []):
        name = row.get("name")
        status = row.get("status")
        if status == "known" and name not in known:
            issues.append(f"premature_known:{name}")
        if status == "introduced" and not row.get("source_quote"):
            issues.append(f"unproved_introduction:{name}")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:4190")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reading-seconds", type=float, default=0.0)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runtime = request_json(f"{args.base_url}/api/current")
    known = set(runtime.get("known_entities", []))
    rows: list[dict] = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else []
    if rows and rows[-1].get("error"):
        rows.pop()
    while True:
        current = runtime.get("round", {})
        if current.get("terminal") or not current.get("options"):
            break
        issues = audit_round(current, known)
        if args.reading_seconds > 0:
            time.sleep(args.reading_seconds)
        options = current["options"]
        selected = options[0]
        started = time.perf_counter()
        try:
            nxt = request_json(f"{args.base_url}/api/choose", {
                "session_id": runtime["session"]["session_id"],
                "round_id": current["round_id"],
                "option_id": selected["option_id"],
                "edge_id": selected["edge_id"],
            })
            error = None
        except Exception as exc:
            nxt = runtime
            error = str(exc)
        row = {
            "round": current.get("round_number"), "stem": current.get("stem"),
            "options": [item.get("label") for item in options], "selected": selected.get("label"),
            "entity_mentions": current.get("entity_mentions", []), "issues": issues,
            "elapsed_seconds": round(time.perf_counter() - started, 3), "error": error,
        }
        rows.append(row)
        args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({key: row[key] for key in ("round", "elapsed_seconds", "issues", "error")}, ensure_ascii=False), flush=True)
        if error:
            raise RuntimeError(error)
        known.update(nxt.get("round", {}).get("introduced_entities", []))
        runtime = nxt
    summary = {
        "session_id": runtime.get("session", {}).get("session_id"),
        "rounds_completed": len(rows),
        "issue_count": sum(len(row["issues"]) for row in rows),
        "critic_status": runtime.get("critic", {}).get("status"),
        "terminal": runtime.get("round", {}).get("terminal", False),
    }
    Path(str(args.output) + ".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

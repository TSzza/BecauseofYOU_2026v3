from __future__ import annotations

import argparse
import json
import time
import urllib.request
import urllib.error


def request_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {body}") from error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:4174")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    runtime = request_json(f"{args.base_url}/api/current")
    for index in range(args.rounds):
        current = runtime.get("round", {})
        options = current.get("options", [])
        if current.get("terminal") or not options:
            print(json.dumps({"terminal": True, "completed": index}, ensure_ascii=False))
            return
        option = options[index % len(options)]
        started = time.perf_counter()
        runtime = request_json(f"{args.base_url}/api/choose", {
            "session_id": runtime["session"]["session_id"],
            "round_id": current["round_id"],
            "option_id": option["option_id"],
            "edge_id": option["edge_id"],
        })
        print(json.dumps({
            "step": index + 1,
            "selected": option["label"],
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "next_round": runtime.get("round", {}).get("round_number"),
            "option_count": len(runtime.get("round", {}).get("options", [])),
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()

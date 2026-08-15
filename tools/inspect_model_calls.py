from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--stage", default="realize_round")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    connection = sqlite3.connect(args.database)
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        "SELECT stage, request_json, response_json, error, started_at, completed_at "
        "FROM model_calls WHERE stage=? ORDER BY completed_at DESC LIMIT ?",
        (args.stage, args.limit),
    ).fetchall()
    print(json.dumps([dict(row) for row in rows], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

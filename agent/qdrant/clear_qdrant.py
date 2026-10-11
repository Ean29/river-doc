
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from ..embeddings.artifact import collection_name, read_json


def clear_qdrant(client: Any, collection: str) -> dict[str, Any]:
    existed = client.collection_exists(collection)
    if existed:
        client.delete_collection(collection)
    return {"collection": collection, "deleted": existed}


def main() -> None:
    from qdrant_client import QdrantClient

    parser = argparse.ArgumentParser()
    parser.add_argument("--yes", action="store_true", help="confirm collection deletion")
    args = parser.parse_args()
    if not args.yes:
        parser.error("--yes is required because this deletes the configured collection")
    if not (url := os.getenv("QDRANT_URL", "").strip()):
        parser.error("QDRANT_URL is required")
    agent_root = Path(__file__).resolve().parents[1]
    agent = read_json(agent_root / "config/agent.json")
    result = clear_qdrant(
        QdrantClient(url=url, trust_env=False), collection_name(agent["artifact_id"])
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

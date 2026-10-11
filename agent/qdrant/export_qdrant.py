
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from ..embeddings.artifact import ArtifactError, canonical_json, collection_name, read_json

DUMP_SCHEMA_VERSION = 1


def export_qdrant(
    client: Any,
    collection: str,
    schema: dict[str, Any],
    output: Path,
    *,
    batch_size: int,
    overwrite: bool = False,
) -> dict[str, Any]:
    if not client.collection_exists(collection):
        raise ArtifactError(f"Qdrant collection does not exist: {collection}")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Qdrant dump already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    point_count = client.count(collection, exact=True).count
    header = {
        "type": "qdrant_dump",
        "schema_version": DUMP_SCHEMA_VERSION,
        "collection": collection,
        "vector_size": schema["size"],
        "distance": schema["distance"],
        "point_count": point_count,
    }
    temporary_path: Path | None = None
    exported, offset = 0, None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(canonical_json(header) + "\n")
            while True:
                points, next_offset = client.scroll(
                    collection_name=collection,
                    limit=batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=True,
                )
                for point in points:
                    if not isinstance(point.vector, list) or len(point.vector) != schema["size"]:
                        raise ArtifactError("Qdrant point has an incompatible vector")
                    temporary.write(
                        canonical_json(
                            {
                                "type": "point",
                                "id": point.id,
                                "vector": point.vector,
                                "payload": point.payload or {},
                            }
                        )
                        + "\n"
                    )
                    exported += 1
                if next_offset is None:
                    break
                if next_offset == offset:
                    raise RuntimeError("Qdrant scroll returned a repeated offset")
                offset = next_offset
        if exported != point_count:
            raise ArtifactError(
                f"Qdrant changed during export: expected {point_count}, exported {exported}"
            )
        temporary_path.replace(output)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return {"collection": collection, "point_count": exported, "output": str(output)}


def main() -> None:
    from qdrant_client import QdrantClient

    agent_root = Path(__file__).resolve().parents[1]
    agent = read_json(agent_root / "config/agent.json")
    qdrant = read_json(agent_root / "config/qdrant.json")
    collection = collection_name(agent["artifact_id"])
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=agent_root / "qdrant/dumps" / f"{collection}.jsonl",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not (url := os.getenv("QDRANT_URL", "").strip()):
        parser.error("QDRANT_URL is required")
    result = export_qdrant(
        QdrantClient(url=url, trust_env=False),
        collection,
        {"size": qdrant["vector_size"], "distance": qdrant["distance"]},
        args.output,
        batch_size=qdrant["batch_size"],
        overwrite=args.overwrite,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

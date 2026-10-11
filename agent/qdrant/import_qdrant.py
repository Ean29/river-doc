
from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from ..embeddings.artifact import (
    ArtifactError,
    artifact_path,
    collection_name,
    iter_points,
    read_json,
    sha256_file,
)

DUMP_SCHEMA_VERSION = 1


class ArtifactChecksumError(ArtifactError):
    pass


class CollectionConflictError(RuntimeError):
    pass


def _schema(config: dict[str, Any]) -> dict[str, Any]:
    return {"size": config["vector_size"], "distance": config["distance"]}


def _collection_schema(info: Any) -> dict[str, Any] | None:
    if isinstance(info, dict):
        return info if "size" in info else None
    try:
        vectors = info.config.params.vectors
        return {
            "size": vectors.size,
            "distance": getattr(vectors.distance, "value", vectors.distance),
        }
    except AttributeError:
        return None


def _client(url: str) -> Any:
    from qdrant_client import QdrantClient

    return QdrantClient(url=url.strip(), trust_env=False)


def _vectors_config(client: Any, schema: dict[str, Any]) -> Any:
    if client.__class__.__module__.startswith("qdrant_client"):
        from qdrant_client.models import Distance, VectorParams

        return VectorParams(size=schema["size"], distance=Distance(schema["distance"]))
    return schema


def _point_batch(client: Any, points: list[dict[str, Any]]) -> Any:
    if client.__class__.__module__.startswith("qdrant_client"):
        from qdrant_client.models import PointStruct

        return [
            PointStruct(id=point["id"], vector=point["vector"], payload=point["payload"])
            for point in points
        ]
    return points


def _ensure_collection(
    client: Any,
    qdrant: dict[str, Any],
    name: str,
    *,
    recreate: bool,
) -> None:
    if hasattr(client, "info"):
        version = getattr(client.info(), "version", None)
        if version is not None and version != qdrant["server_version"]:
            raise CollectionConflictError(
                f"Qdrant version {version} does not match {qdrant['server_version']}"
            )
    schema = _schema(qdrant)
    if client.collection_exists(name):
        existing = _collection_schema(client.get_collection(name))
        if recreate:
            client.delete_collection(name)
            client.create_collection(name, vectors_config=_vectors_config(client, schema))
        elif existing != schema:
            raise CollectionConflictError(f"incompatible existing collection: {name}")
    else:
        client.create_collection(name, vectors_config=_vectors_config(client, schema))
    for index in qdrant.get("payload_indexes", []):
        client.create_payload_index(
            name, field_name=index["field"], field_schema=index["schema"], wait=True
        )


def upsert_points(
    client: Any,
    qdrant: dict[str, Any],
    artifact_id: str,
    points: list[dict[str, Any]],
) -> dict[str, Any]:
    name = collection_name(artifact_id)
    _ensure_collection(client, qdrant, name, recreate=False)
    batch_size = qdrant["batch_size"]
    for start in range(0, len(points), batch_size):
        client.upsert(
            name,
            points=_point_batch(client, points[start : start + batch_size]),
            wait=True,
        )
    return {
        "collection": name,
        "upserted": len(points),
        "point_count": client.count(name, exact=True).count,
    }


def import_artifact(
    agent_config_path: Path,
    qdrant_config_path: Path,
    manifest_path: Path,
    artifact_root: Path,
    qdrant_url: str,
    *,
    client: Any | None = None,
    client_factory: Callable[[str], Any] = _client,
    recreate: bool = False,
    allow_alternate_artifact: bool = False,
) -> dict[str, Any]:
    agent, qdrant, manifest = (
        read_json(agent_config_path),
        read_json(qdrant_config_path),
        read_json(manifest_path),
    )
    if not allow_alternate_artifact and agent.get("artifact_id") != manifest.get("artifact_id"):
        raise ArtifactError("agent config and manifest artifact_id differ")
    path = artifact_path(artifact_root, manifest)
    if not path.is_file():
        raise ArtifactError(f"artifact missing: {path}")
    if sha256_file(path) != manifest.get("sha256"):
        raise ArtifactChecksumError("artifact checksum mismatch")
    for _ in iter_points(path, manifest):
        pass
    name = collection_name(manifest["artifact_id"])
    client = client or client_factory(qdrant_url)
    _ensure_collection(client, qdrant, name, recreate=recreate)
    batch_size = qdrant["batch_size"]
    batch: list[dict[str, Any]] = []
    for point in iter_points(path, manifest):
        batch.append(point)
        if len(batch) == batch_size:
            client.upsert(name, points=_point_batch(client, batch), wait=True)
            batch = []
    if batch:
        client.upsert(name, points=_point_batch(client, batch), wait=True)
    count = client.count(name, exact=True).count
    if count != manifest["point_count"]:
        raise CollectionConflictError(f"collection point count mismatch: {count}")
    return {"collection": name, "point_count": count, "artifact_id": manifest["artifact_id"]}


def _iter_dump(
    path: Path,
    expected_collection: str,
    expected_schema: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    seen: set[int | str] = set()
    with path.open(encoding="utf-8") as source:
        try:
            header = json.loads(next(source))
        except (StopIteration, json.JSONDecodeError) as error:
            raise ArtifactError("invalid Qdrant dump header") from error
        expected_header = {
            "type": "qdrant_dump",
            "schema_version": DUMP_SCHEMA_VERSION,
            "collection": expected_collection,
            "vector_size": expected_schema["size"],
            "distance": expected_schema["distance"],
        }
        if not isinstance(header, dict) or any(
            header.get(key) != value for key, value in expected_header.items()
        ):
            raise ArtifactError("Qdrant dump does not match the configured collection")
        point_count = header.get("point_count")
        if type(point_count) is not int or point_count < 0:
            raise ArtifactError("Qdrant dump point_count must be a non-negative integer")
        count = 0
        for line in source:
            try:
                point = json.loads(line)
            except json.JSONDecodeError as error:
                raise ArtifactError("invalid Qdrant dump point") from error
            if not isinstance(point, dict):
                raise ArtifactError("invalid Qdrant dump point")
            point_id = point.get("id")
            vector = point.get("vector")
            payload = point.get("payload")
            if (
                point.get("type") != "point"
                or isinstance(point_id, bool)
                or not isinstance(point_id, (int, str))
                or point_id in seen
                or not isinstance(vector, list)
                or len(vector) != expected_schema["size"]
                or not all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    for value in vector
                )
                or not isinstance(payload, dict)
            ):
                raise ArtifactError("invalid Qdrant dump point")
            seen.add(point_id)
            count += 1
            yield {"id": point_id, "vector": vector, "payload": payload}
        if count != point_count:
            raise ArtifactError("Qdrant dump point_count does not match its rows")


def import_dump(
    agent_config_path: Path,
    qdrant_config_path: Path,
    dump_path: Path,
    qdrant_url: str,
    *,
    client: Any | None = None,
    client_factory: Callable[[str], Any] = _client,
    recreate: bool = False,
) -> dict[str, Any]:
    agent, qdrant = read_json(agent_config_path), read_json(qdrant_config_path)
    name, schema = collection_name(agent["artifact_id"]), _schema(qdrant)
    for _ in _iter_dump(dump_path, name, schema):
        pass
    client = client or client_factory(qdrant_url)
    _ensure_collection(client, qdrant, name, recreate=recreate)
    batch: list[dict[str, Any]] = []
    imported = 0
    for point in _iter_dump(dump_path, name, schema):
        batch.append(point)
        imported += 1
        if len(batch) == qdrant["batch_size"]:
            client.upsert(name, points=_point_batch(client, batch), wait=True)
            batch = []
    if batch:
        client.upsert(name, points=_point_batch(client, batch), wait=True)
    count = client.count(name, exact=True).count
    if count != imported:
        raise CollectionConflictError(f"collection point count mismatch: {count}")
    return {"collection": name, "point_count": count}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=Path)
    parser.add_argument("--artifact-root", type=Path, default=os.getenv("EMBEDDING_ARTIFACT_ROOT"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--recreate", action="store_true")
    args = parser.parse_args()
    if not (url := os.getenv("QDRANT_URL", "").strip()):
        parser.error("QDRANT_URL is required")
    if args.dump is None and args.artifact_root is None:
        parser.error("--dump or EMBEDDING_ARTIFACT_ROOT is required")
    agent_root = Path(__file__).resolve().parents[1]
    agent = read_json(agent_root / "config/agent.json")
    if args.dump is not None:
        result = import_dump(
            agent_root / "config/agent.json",
            agent_root / "config/qdrant.json",
            args.dump,
            url,
            recreate=args.recreate,
        )
        print(json.dumps(result, ensure_ascii=False))
        return
    result = import_artifact(
        agent_root / "config/agent.json",
        agent_root / "config/qdrant.json",
        args.manifest or agent_root / "manifests" / f"{agent['artifact_id']}.json",
        args.artifact_root,
        url,
        recreate=args.recreate,
        allow_alternate_artifact=args.manifest is not None,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

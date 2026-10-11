
from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ARTIFACT_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}\Z")

_MODEL_ALIASES = {"Qwen/Qwen3-Embedding-8B": "Qwen3-Embedding-8B"}


class ArtifactError(ValueError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactError(f"cannot read JSON: {path}") from error
    if not isinstance(value, dict):
        raise ArtifactError(f"JSON object required: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collection_name(artifact_id: str) -> str:
    validate_artifact_id(artifact_id)
    return f"attempt1__{artifact_id}"


def canonical_embedding_model(model: str) -> str:
    return _MODEL_ALIASES.get(model, model)


def validate_artifact_id(artifact_id: str) -> None:
    if not ARTIFACT_ID.fullmatch(artifact_id):
        raise ArtifactError(f"invalid artifact_id: {artifact_id!r}")


def artifact_path(root: Path, manifest: dict[str, Any]) -> Path:
    artifact_id = str(manifest.get("artifact_id", ""))
    validate_artifact_id(artifact_id)
    expected = f"{artifact_id}/points.jsonl"
    if manifest.get("relative_path") != expected:
        raise ArtifactError("manifest relative_path must be <artifact_id>/points.jsonl")
    root = root.resolve()
    target = (root / expected).resolve()
    if root not in target.parents:
        raise ArtifactError("artifact path escapes EMBEDDING_ARTIFACT_ROOT")
    return target


def validate_header(header: dict[str, Any], manifest: dict[str, Any]) -> None:
    if header.get("type") != "artifact" or header.get("schema_version") != 1:
        raise ArtifactError("unsupported artifact header")
    for field in (
        "artifact_id",
        "embedding_provider",
        "embedding_model",
        "embedding_model_revision",
        "vector_size",
        "distance",
        "point_count",
        "source_sha256",
        "source_revision",
    ):
        if header.get(field) != manifest.get(field):
            raise ArtifactError(f"manifest/header mismatch for {field}")


def iter_points(path: Path, manifest: dict[str, Any]) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as source:
        first = source.readline()
        if not first:
            raise ArtifactError("artifact is empty")
        try:
            header = json.loads(first)
        except json.JSONDecodeError as error:
            raise ArtifactError("invalid artifact header") from error
        if not isinstance(header, dict):
            raise ArtifactError("artifact header must be an object")
        validate_header(header, manifest)
        count = 0
        previous_key: tuple[bytes, bytes] | None = None
        for line in source:
            try:
                point = json.loads(line)
            except json.JSONDecodeError as error:
                raise ArtifactError("invalid point JSON") from error
            if not isinstance(point, dict) or point.get("type") != "point":
                raise ArtifactError("invalid artifact point")
            point_id, vector, payload = point.get("id"), point.get("vector"), point.get("payload")
            if not isinstance(point_id, str):
                raise ArtifactError("point ID must be a canonical UUID")
            if not isinstance(vector, list) or len(vector) != manifest["vector_size"]:
                raise ArtifactError("point vector size mismatch")
            if not all(
                isinstance(value, (int, float)) and math.isfinite(value) for value in vector
            ):
                raise ArtifactError("point vector must contain finite numbers")
            if not isinstance(payload, dict) or not all(
                isinstance(payload.get(key), str)
                for key in ("doc_id", "chunk_id", "content_type", "text", "embedding_text")
            ):
                raise ArtifactError("point payload requires finalized text and embedding_text")
            meta = payload.get("meta_info")
            if (
                not isinstance(meta, dict)
                or type(meta.get("page")) is not int
                or meta["page"] < 1
                or type(meta.get("related_to_next_page")) is not bool
            ):
                raise ArtifactError("point payload has invalid meta_info")
            try:
                parsed_id = uuid.UUID(point_id)
            except ValueError as error:
                raise ArtifactError("point ID must be a canonical UUID") from error
            expected_id = uuid.uuid5(
                uuid.NAMESPACE_URL, f"attempt1:{payload['doc_id']}\0{payload['chunk_id']}"
            )
            if str(parsed_id) != point_id or parsed_id != expected_id:
                raise ArtifactError("point ID must be the canonical deterministic UUID")
            key = (payload["doc_id"].encode(), payload["chunk_id"].encode())
            if previous_key is not None and key <= previous_key:
                raise ArtifactError("points must be strictly sorted by doc_id and chunk_id")
            previous_key = key
            count += 1
            yield point
    if count != manifest["point_count"]:
        raise ArtifactError("point count mismatch")


def read_header(path: Path) -> dict[str, Any]:
    try:
        header = json.loads(path.open(encoding="utf-8").readline())
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactError("invalid artifact header") from error
    if not isinstance(header, dict):
        raise ArtifactError("artifact header must be an object")
    return header

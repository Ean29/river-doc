
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from ..qdrant.import_qdrant import _client, upsert_points
from .artifact import (
    ArtifactError,
    canonical_embedding_model,
    canonical_json,
    iter_points,
    read_header,
    read_json,
    sha256_file,
    validate_artifact_id,
)
from .build_embeddings import Embedder, _chunks, embed_chunks, make_point
from .openai_embedder import OpenAIEmbedder


def model_key(model: str) -> str:
    name = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    key = f"{name}-{hashlib.sha256(model.encode()).hexdigest()[:8]}"
    validate_artifact_id(key)
    return key


def _header(
    artifact_id: str,
    source: Path,
    point_count: int,
    embedder: Embedder,
    qdrant: dict[str, Any],
) -> dict[str, Any]:
    return {
        "type": "artifact",
        "schema_version": 1,
        "artifact_id": artifact_id,
        "embedding_provider": "openai-compatible",
        "embedding_model": getattr(embedder, "model", "unknown"),
        "embedding_model_revision": embedder.revision,
        "vector_size": qdrant["vector_size"],
        "distance": qdrant["distance"],
        "point_count": point_count,
        "source_sha256": sha256_file(source),
        "source_revision": "per-document-checkpoint",
    }


def _reuse_shard(path: Path, expected: dict[str, Any]) -> list[dict[str, Any]]:
    actual = read_header(path)
    comparable_actual = dict(actual)
    comparable_expected = dict(expected)
    comparable_actual["embedding_model"] = canonical_embedding_model(
        str(comparable_actual.get("embedding_model", ""))
    )
    comparable_expected["embedding_model"] = canonical_embedding_model(
        str(comparable_expected.get("embedding_model", ""))
    )
    if comparable_actual != comparable_expected:
        raise ArtifactError(f"embedding shard conflicts with its source: {path}")
    return list(iter_points(path, actual))


def build_document_shard(
    source: Path,
    target: Path,
    artifact_id: str,
    qdrant: dict[str, Any],
    batch_size: int,
    max_concurrency: int,
    embedder: Embedder,
) -> list[dict[str, Any]]:
    chunks = _chunks(source)
    if not chunks or len({chunk["doc_id"] for chunk in chunks}) != 1:
        raise ArtifactError(f"one non-empty document is required: {source}")
    expected = _header(artifact_id, source, len(chunks), embedder, qdrant)
    if target.is_file():
        try:
            return _reuse_shard(target, expected)
        except ArtifactError:
            pass

    vectors = embed_chunks(embedder, chunks, batch_size, max_concurrency)
    if len(vectors) != len(chunks) or sha256_file(source) != expected["source_sha256"]:
        raise ArtifactError(f"document checkpoint changed while embedding: {source}")
    points = [
        make_point(chunk, vector, qdrant["vector_size"])
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=target.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(canonical_json(expected) + "\n")
            for point in points:
                temporary.write(canonical_json(point) + "\n")
        temporary_path.replace(target)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return points


def index_document(
    source: Path,
    shard_root: Path,
    artifact_id: str,
    agent: dict[str, Any],
    qdrant: dict[str, Any],
    embedder: Embedder,
    client: Any,
) -> dict[str, Any]:
    target = shard_root / artifact_id / source.stem / "points.jsonl"
    points = build_document_shard(
        source,
        target,
        artifact_id,
        qdrant,
        agent["embedding_batch_size"],
        int(agent.get("embedding_max_concurrency", 1)),
        embedder,
    )
    result = upsert_points(client, qdrant, artifact_id, points)
    result.update(document=source.stem, shard=str(target))
    return result


def watch_completed_documents(
    source_dir: Path,
    shard_root: Path,
    artifact_id: str,
    agent: dict[str, Any],
    qdrant: dict[str, Any],
    embedder: Embedder,
    client: Any,
    *,
    expected_documents: int,
    poll_seconds: float,
) -> None:
    processed: set[Path] = set()
    observed_sizes: dict[Path, int] = {}
    while len(processed) < expected_documents:
        candidates = sorted(source_dir.glob("*.jsonl"))
        for source in candidates:
            size = source.stat().st_size
            if source in processed or observed_sizes.get(source) != size:
                observed_sizes[source] = size
                continue
            result = index_document(
                source, shard_root, artifact_id, agent, qdrant, embedder, client
            )
            processed.add(source)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        if len(processed) < expected_documents:
            time.sleep(poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, default=os.getenv("EMBEDDING_ARTIFACT_ROOT"))
    parser.add_argument("--expected-documents", type=int, required=True)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    args = parser.parse_args()
    if args.artifact_root is None:
        parser.error("--artifact-root or EMBEDDING_ARTIFACT_ROOT is required")
    if not (qdrant_url := os.getenv("QDRANT_URL", "").strip()):
        parser.error("QDRANT_URL is required")
    if args.expected_documents < 1 or args.poll_seconds <= 0:
        parser.error("expected documents and poll seconds must be positive")
    agent_root = Path(__file__).resolve().parents[1]
    agent = read_json(agent_root / "config/agent.json")
    qdrant = read_json(agent_root / "config/qdrant.json")
    embedder = OpenAIEmbedder(agent["embedding_model"])
    artifact_id = model_key(embedder.model)
    watch_completed_documents(
        args.source_dir,
        args.artifact_root,
        artifact_id,
        agent,
        qdrant,
        embedder,
        _client(qdrant_url),
        expected_documents=args.expected_documents,
        poll_seconds=args.poll_seconds,
    )


if __name__ == "__main__":
    main()

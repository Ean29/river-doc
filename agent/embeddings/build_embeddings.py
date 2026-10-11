
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from .artifact import ArtifactError, canonical_json, read_json, sha256_file, validate_artifact_id
from .openai_embedder import OpenAIEmbedder

MAX_EMBEDDING_CONCURRENCY = 64


class Embedder(Protocol):

    revision: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


def make_point(chunk: dict[str, Any], vector: list[float], vector_size: int) -> dict[str, Any]:
    if len(vector) != vector_size:
        raise ArtifactError("embedding vector size mismatch")
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in vector):
        raise ArtifactError("embedding vector must contain finite numbers")
    return {
        "type": "point",
        "id": str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"attempt1:{chunk['doc_id']}\0{chunk['chunk_id']}")
        ),
        "vector": vector,
        "payload": chunk,
    }


def _chunks(path: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as source:
        for line in source:
            value = json.loads(line)
            if not isinstance(value, dict) or not all(
                isinstance(value.get(key), str)
                for key in ("doc_id", "chunk_id", "content_type", "text", "embedding_text")
            ):
                raise ArtifactError("each point input requires finalized text and embedding_text")
            meta = value.get("meta_info")
            if (
                not isinstance(meta, dict)
                or type(meta.get("page")) is not int
                or meta["page"] < 1
                or type(meta.get("related_to_next_page")) is not bool
            ):
                raise ArtifactError("each point input requires valid meta_info")
            result.append(value)
    result.sort(key=lambda item: (item["doc_id"].encode(), item["chunk_id"].encode()))
    if len({(item["doc_id"], item["chunk_id"]) for item in result}) != len(result):
        raise ArtifactError("chunk doc_id/chunk_id pairs must be unique")
    return result


def embed_chunks(
    embedder: Embedder,
    chunks: list[dict[str, Any]],
    batch_size: int,
    max_concurrency: int,
) -> list[list[float]]:
    batches = [
        [chunk["embedding_text"] for chunk in chunks[start : start + batch_size]]
        for start in range(0, len(chunks), batch_size)
    ]
    if max_concurrency == 1:
        vectors: list[list[float]] = []
        for index, batch in enumerate(batches, start=1):
            vectors.extend(embedder.embed(batch))
            if index % 50 == 0 or index == len(batches):
                print(f"embedding batch {index}/{len(batches)}", flush=True)
        return vectors
    with ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="embedding") as pool:
        vectors = []
        for index, batch_vectors in enumerate(pool.map(embedder.embed, batches), start=1):
            vectors.extend(batch_vectors)
            if index % 50 == 0 or index == len(batches):
                print(f"embedding batch {index}/{len(batches)}", flush=True)
        return vectors


def build_artifact(
    agent_config_path: Path,
    qdrant_config_path: Path,
    chunks_path: Path,
    artifact_root: Path,
    manifest_path: Path,
    embedder: Embedder,
    *,
    created_at: str,
    source_revision: str = "unknown",
    artifact_id: str | None = None,
    max_concurrency: int | None = None,
) -> dict[str, Any]:
    agent, qdrant = read_json(agent_config_path), read_json(qdrant_config_path)
    artifact_id = artifact_id or str(agent.get("artifact_id", ""))
    validate_artifact_id(artifact_id)
    chunks = _chunks(chunks_path)
    vector_size = qdrant.get("vector_size")
    batch_size = agent.get("embedding_batch_size")
    configured_concurrency = (
        agent.get("embedding_max_concurrency", 1)
        if max_concurrency is None
        else max_concurrency
    )
    if (
        not isinstance(vector_size, int)
        or not isinstance(batch_size, int)
        or batch_size < 1
        or not isinstance(configured_concurrency, int)
        or isinstance(configured_concurrency, bool)
        or not 1 <= configured_concurrency <= MAX_EMBEDDING_CONCURRENCY
    ):
        raise ArtifactError(
            "embedding batch size must be positive and concurrency must be an integer from 1 to 64"
        )
    vectors = embed_chunks(embedder, chunks, batch_size, configured_concurrency)
    if len(vectors) != len(chunks):
        raise ArtifactError("embedding result count is invalid")

    header = {
        "type": "artifact",
        "schema_version": 1,
        "artifact_id": artifact_id,
        "embedding_provider": "openai-compatible",
        "embedding_model": getattr(embedder, "model", agent.get("embedding_model")),
        "embedding_model_revision": embedder.revision,
        "vector_size": vector_size,
        "distance": qdrant.get("distance"),
        "point_count": len(chunks),
        "source_sha256": sha256_file(chunks_path),
        "source_revision": source_revision,
    }
    target = artifact_root / artifact_id / "points.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=target.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(canonical_json(header) + "\n")
            for chunk, vector in zip(chunks, vectors, strict=True):
                temporary.write(canonical_json(make_point(chunk, vector, vector_size)) + "\n")
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    assert temporary_path is not None
    checksum = sha256_file(temporary_path)
    if target.exists():
        if sha256_file(target) != checksum:
            temporary_path.unlink(missing_ok=True)
            raise ArtifactError(f"artifact already exists with different content: {target}")
        temporary_path.unlink()
    else:
        temporary_path.replace(target)

    manifest = {key: header[key] for key in header if key != "type"}
    manifest.update(
        relative_path=f"{artifact_id}/points.jsonl",
        sha256=checksum,
        bytes=target.stat().st_size,
        created_at=created_at,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(canonical_json(manifest) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, default=os.getenv("EMBEDDING_ARTIFACT_ROOT"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--source-revision", default="unknown")
    parser.add_argument("--config", type=Path, help="agent config path; defaults to agent/config/agent.json")
    parser.add_argument("--artifact-id", help="explicit artifact ID; defaults to the artifact_id in the config")
    parser.add_argument(
        "--max-concurrency", type=int, help="embedding concurrency (1..64); defaults to the value in the config"
    )
    args = parser.parse_args()
    if args.artifact_root is None:
        parser.error("--artifact-root or EMBEDDING_ARTIFACT_ROOT is required")
    agent_root = Path(__file__).resolve().parents[1]
    agent_config = args.config or agent_root / "config/agent.json"
    agent = read_json(agent_config)
    artifact_id = args.artifact_id or agent["artifact_id"]
    manifest = args.manifest or agent_root / "manifests" / f"{artifact_id}.json"
    build_artifact(
        agent_config,
        agent_root / "config/qdrant.json",
        args.chunks,
        args.artifact_root,
        manifest,
        OpenAIEmbedder(agent["embedding_model"]),
        created_at=datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z"),
        source_revision=args.source_revision,
        artifact_id=artifact_id,
        max_concurrency=args.max_concurrency,
    )


if __name__ == "__main__":
    main()

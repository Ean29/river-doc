
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..doc_processing.prepare_pages import _load_dotenv, iter_mineru_points
from ..qdrant.import_qdrant import _client, upsert_points
from .artifact import canonical_json, read_json, sha256_file
from .build_embeddings import (
    MAX_EMBEDDING_CONCURRENCY,
    _chunks,
    embed_chunks,
    make_point,
)
from .openai_embedder import OpenAIEmbedder

RAW_ARTIFACT_SUFFIX = "-mineru-only"


def _write_jsonl(path: Path, points: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as target:
        for point in sorted(points, key=lambda item: (item["doc_id"].encode(), item["chunk_id"].encode())):
            target.write(canonical_json(point) + "\n")
    temporary.replace(path)


def _structured_sources(directories: list[Path]) -> dict[str, Path]:
    sources: dict[str, Path] = {}
    for directory in directories:
        for source in sorted(directory.glob("*.jsonl")):
            sources.setdefault(source.stem, source)
    if not sources:
        raise ValueError("no structured point checkpoints found")
    return sources


def write_structured_inputs(directories: list[Path], output: Path) -> int:
    points: list[dict[str, Any]] = []
    for source in _structured_sources(directories).values():
        for line in source.read_text(encoding="utf-8").splitlines():
            points.append(json.loads(line))
    keys = [(point["doc_id"], point["chunk_id"]) for point in points]
    if len(keys) != len(set(keys)):
        raise ValueError("structured checkpoints contain duplicate point IDs")
    _write_jsonl(output, points)
    return len(points)


def write_mineru_inputs(documents_root: Path, output: Path) -> int:
    points = [
        point
        for document in sorted(documents_root.glob("*/_SUCCESS.json"))
        for point in iter_mineru_points(document.parent)
    ]
    if not points:
        raise ValueError("no completed MinerU documents found")
    keys = [(point["doc_id"], point["chunk_id"]) for point in points]
    if len(keys) != len(set(keys)):
        raise ValueError("MinerU source produced duplicate point IDs")
    _write_jsonl(output, points)
    return len(points)


def delete_attempt1_collections(url: str) -> list[str]:
    client = _client(url)
    names = [item.name for item in client.get_collections().collections if item.name.startswith("attempt1__")]
    for name in names:
        client.delete_collection(name)
    return names


def build_and_import_streaming(
    source: Path,
    artifact_root: Path,
    manifest_path: Path,
    artifact_id: str,
    agent_config: Path,
    qdrant_config: Path,
    embedder: OpenAIEmbedder,
    qdrant_url: str,
    *,
    source_revision: str,
    created_at: str,
    max_concurrency: int | None,
) -> dict[str, Any]:
    agent, qdrant = read_json(agent_config), read_json(qdrant_config)
    chunks = _chunks(source)
    vector_size = qdrant["vector_size"]
    batch_size = agent["embedding_batch_size"]
    concurrency = (
        agent.get("embedding_max_concurrency", 1)
        if max_concurrency is None
        else max_concurrency
    )
    by_document: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunks:
        by_document.setdefault(chunk["doc_id"], []).append(chunk)

    target = artifact_root / artifact_id / "points.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    client = _client(qdrant_url)
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=target.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            header = {
                "type": "artifact",
                "schema_version": 1,
                "artifact_id": artifact_id,
                "embedding_provider": "openai-compatible",
                "embedding_model": embedder.model,
                "embedding_model_revision": embedder.revision,
                "vector_size": vector_size,
                "distance": qdrant["distance"],
                "point_count": len(chunks),
                "source_sha256": sha256_file(source),
                "source_revision": source_revision,
            }
            temporary.write(canonical_json(header) + "\n")
            completed = 0
            for doc_id in sorted(by_document, key=str.encode):
                document_chunks = by_document[doc_id]
                vectors = embed_chunks(embedder, document_chunks, batch_size, concurrency)
                points = [
                    make_point(chunk, vector, vector_size)
                    for chunk, vector in zip(document_chunks, vectors, strict=True)
                ]
                upsert_points(client, qdrant, artifact_id, points)
                for point in points:
                    temporary.write(canonical_json(point) + "\n")
                completed += len(points)
                print(
                    f"embedded and upserted {artifact_id}: {doc_id} "
                    f"({completed}/{len(chunks)} points)",
                    flush=True,
                )
        assert temporary_path is not None
        temporary_path.replace(target)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    checksum = sha256_file(target)
    manifest = {key: header[key] for key in header if key != "type"}
    manifest.update(
        relative_path=f"{artifact_id}/points.jsonl",
        sha256=checksum,
        bytes=target.stat().st_size,
        created_at=created_at,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(canonical_json(manifest) + "\n", encoding="utf-8", newline="\n")
    actual_count = client.count(f"attempt1__{artifact_id}", exact=True).count
    if actual_count != len(chunks):
        raise RuntimeError(f"collection point count mismatch: {actual_count} != {len(chunks)}")
    return {"artifact_id": artifact_id, "point_count": actual_count, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path, default=Path("output/embedding_artifacts"))
    parser.add_argument("--structured-dir", type=Path, action="append", required=True)
    parser.add_argument("--documents-root", type=Path, default=Path("output/documents"))
    parser.add_argument("--clean-artifact-root", action="store_true")
    parser.add_argument("--delete-existing-collections", action="store_true")
    parser.add_argument(
        "--max-concurrency",
        type=int,
        help=f"embedding request concurrency for this run (1-{MAX_EMBEDDING_CONCURRENCY}); defaults to agent.json",
    )
    args = parser.parse_args()
    if args.max_concurrency is not None and not 1 <= args.max_concurrency <= MAX_EMBEDDING_CONCURRENCY:
        parser.error(f"--max-concurrency must be between 1 and {MAX_EMBEDDING_CONCURRENCY}")
    _load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    if not (url := os.getenv("QDRANT_URL", "").strip()):
        parser.error("QDRANT_URL is required")

    agent_root = Path(__file__).resolve().parents[1]
    agent_config = agent_root / "config/agent.json"
    qdrant_config = agent_root / "config/qdrant.json"
    agent = read_json(agent_config)
    structured_id = str(agent["artifact_id"])
    raw_id = structured_id + RAW_ARTIFACT_SUFFIX
    source_root = Path("output/rebuild_point_inputs")
    structured_input = source_root / "structured.jsonl"
    raw_input = source_root / "mineru_only.jsonl"

    structured_count = write_structured_inputs(args.structured_dir, structured_input)
    raw_count = write_mineru_inputs(args.documents_root, raw_input)
    print(f"prepared structured={structured_count}, mineru_only={raw_count} points", flush=True)

    if args.clean_artifact_root and args.artifact_root.exists():
        shutil.rmtree(args.artifact_root)
        print(f"deleted embedding artifact root: {args.artifact_root}", flush=True)
    if args.delete_existing_collections:
        deleted = delete_attempt1_collections(url)
        print(f"deleted collections: {deleted}", flush=True)

    created_at = datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z")
    embedder = OpenAIEmbedder(str(agent["embedding_model"]))
    structured_result = build_and_import_streaming(
        structured_input,
        args.artifact_root,
        agent_root / "manifests" / f"{structured_id}.json",
        structured_id,
        agent_config,
        qdrant_config,
        embedder,
        url,
        source_revision="structured-vlm-v1",
        created_at=created_at,
        max_concurrency=args.max_concurrency,
    )
    raw_result = build_and_import_streaming(
        raw_input,
        args.artifact_root,
        agent_root / "manifests" / f"{raw_id}.json",
        raw_id,
        agent_config,
        qdrant_config,
        embedder,
        url,
        source_revision="mineru-v2-only-v1",
        created_at=created_at,
        max_concurrency=args.max_concurrency,
    )
    print(
        json.dumps(
            {
                "structured": structured_result,
                "mineru_only": raw_result,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

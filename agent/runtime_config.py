
from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .embeddings.artifact import ArtifactError, collection_name, read_json

DEFAULT_CONFIG_RELATIVE_PATH = Path("config") / "agent.json"
CONFIG_PATH_ENV = "AGENT_CONFIG_PATH"
DEFAULT_DOCUMENT_ROOT = Path("output/documents")
DOCUMENT_ROOT_ENV = "AGENT_DOCUMENT_ROOT"


def resolve_agent_config_path(
    here: Path,
    explicit: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    env = os.environ if environ is None else environ
    raw = str(explicit).strip() if explicit else str(env.get(CONFIG_PATH_ENV, "")).strip()
    if not raw:
        return Path(here) / DEFAULT_CONFIG_RELATIVE_PATH
    path = Path(raw).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def load_agent_config(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ArtifactError(f"agent config not found: {path}")
    config = read_json(path)
    if not str(config.get("artifact_id", "")).strip():
        raise ArtifactError(f"agent config is missing artifact_id: {path}")
    if not isinstance(config.get("retrieval"), dict):
        raise ArtifactError(f"agent config is missing the retrieval object: {path}")
    return config


def resolve_document_root(
    config: Mapping[str, Any],
    project_root: Path,
    environ: Mapping[str, str] | None = None,
) -> Path:
    env = os.environ if environ is None else environ
    configured = str(config.get("document_root", "")).strip()
    raw = configured or str(env.get(DOCUMENT_ROOT_ENV, "")).strip()
    path = Path(raw).expanduser() if raw else DEFAULT_DOCUMENT_ROOT
    return path if path.is_absolute() else Path(project_root) / path


def _flatten(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}{key}"
        if isinstance(item, dict):
            flat.update(_flatten(item, f"{name}."))
        else:
            flat[name] = item
    return flat


def describe_config_diff(base: dict[str, Any], variant: dict[str, Any]) -> list[str]:
    left, right = _flatten(base), _flatten(variant)
    lines: list[str] = []
    for key in sorted(set(left) | set(right)):
        if key not in right:
            lines.append(f"  {key}: {left[key]!r} -> <removed>")
        elif key not in left:
            lines.append(f"  {key}: <absent> -> {right[key]!r}")
        elif left[key] != right[key]:
            lines.append(f"  {key}: {left[key]!r} -> {right[key]!r}")
    return lines


def retrieval_identity(
    config: dict[str, Any],
    config_path: Path,
    *,
    document_root: Path | None = None,
) -> dict[str, Any]:
    artifact_id = str(config["artifact_id"])
    retrieval = config.get("retrieval") or {}
    identity = {
        "agent_config": str(config_path),
        "artifact_id": artifact_id,
        "retrieval_collection": collection_name(artifact_id),
        "candidate_content_type": retrieval.get("candidate_content_type"),
        "embedding_model": config.get("embedding_model"),
        "agent_render_page_evidence": retrieval.get("agent_render_page_evidence", True),
    }
    if document_root is not None:
        identity["document_root"] = str(document_root)
    elif str(config.get("document_root", "")).strip():
        identity["document_root"] = str(config["document_root"])
    return identity

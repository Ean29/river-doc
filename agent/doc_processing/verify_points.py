
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..embeddings.artifact import canonical_json
from .prepare_pages import _json, iter_points


def target_documents(questions: Path, start_index: int) -> list[str]:
    values = [json.loads(line) for line in questions.read_text(encoding="utf-8").splitlines()]
    return sorted(
        {
            value["doc_key"]
            for value in values
            if isinstance(value, dict)
            and isinstance(value.get("source_index"), int)
            and value["source_index"] >= start_index
            and isinstance(value.get("doc_key"), str)
        }
    )


def cached_page(context: dict[str, Any]) -> dict[str, Any]:
    cache_path = context.get("cache_path")
    if not isinstance(cache_path, Path) or not cache_path.is_file():
        raise ValueError(f"missing VLM cache for page {context.get('page')}")
    return _json(cache_path)


def verify_document(document: Path, checkpoint: Path) -> dict[str, str]:
    if not document.is_dir():
        return {"status": "failed", "reason": "missing_document"}
    if not checkpoint.is_file():
        return {"status": "failed", "reason": "missing_checkpoint"}
    try:
        expected = [canonical_json(point) for point in iter_points(document, analyze=cached_page)]
        actual = [
            canonical_json(json.loads(line))
            for line in checkpoint.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return {"status": "failed", "reason": str(error)}
    if actual != expected:
        return {"status": "failed", "reason": "checkpoint_content_mismatch"}
    return {"status": "complete", "reason": ""}


def verify_corpus(
    questions: Path,
    documents_root: Path,
    checkpoint_root: Path,
    start_index: int,
) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for document_id in target_documents(questions, start_index):
        result = verify_document(
            documents_root / document_id,
            checkpoint_root / f"{document_id}.jsonl",
        )
        results.append({"document": document_id, **result})
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=Path("output/questions.jsonl"))
    parser.add_argument("--documents-root", type=Path, default=Path("output/documents"))
    parser.add_argument(
        "--checkpoint-root", type=Path, default=Path("output/remaining991_point_inputs_by_document")
    )
    parser.add_argument("--start-index", type=int, default=100)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    results = verify_corpus(
        args.questions, args.documents_root, args.checkpoint_root, args.start_index
    )
    report = {"total": len(results), "complete": sum(item["status"] == "complete" for item in results), "failed": [item for item in results if item["status"] != "complete"]}
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()

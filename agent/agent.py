
from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from .direct_agent import run_direct_agent
from .embeddings.artifact import (
    ArtifactError,
    canonical_embedding_model,
    collection_name,
    read_json,
)
from .embeddings.openai_embedder import OpenAIEmbedder
from .tools.page_evidence import PageEvidenceRenderer
from .tools.search_documents import QdrantRetriever
from .runtime_config import (
    load_agent_config,
    resolve_agent_config_path,
    resolve_document_root,
    retrieval_identity,
)
from .trajectory import TrajectoryWriter, exception_message

from .prompt_utils import disable_thinking_body, thinking_disabled


def trajectory_filename(question_id: str, suffix: str = "") -> str:

    def slug(value: str) -> str:
        value = re.sub(r"[^\w.-]+", "_", value, flags=re.UNICODE).strip("_.")
        return (value or "query")[:100]

    return f"{slug(question_id)}{suffix}.jsonl"


def cited_result_ids(answer: str, evidence: list[dict[str, Any]]) -> list[str]:
    return [
        result_id
        for item in evidence
        if isinstance(result_id := item.get("result_id"), str) and result_id in answer
    ]


def agent_runtime_settings(config: dict[str, Any]) -> tuple[Any, Any]:
    from agents import ModelSettings
    from agents.run_config import ToolExecutionConfig

    disable_thinking = thinking_disabled()
    # 参数格式由 AGENT_THINKING_BODY_STYLE 指定，不再依据 base_url 推断
    extra_body = disable_thinking_body() if disable_thinking else None
    return ModelSettings(
        parallel_tool_calls=config["parallel_tool_calls"],
        temperature=config.get("temperature", 0),
        max_tokens=config.get("max_tokens", 8192),
        extra_body=extra_body,
    ), ToolExecutionConfig(max_function_tool_concurrency=1)


def agent_model(_config: dict[str, Any]) -> Any:
    model = os.getenv("AGENT_MODEL", "").strip()
    api_key = os.getenv("AGENT_API_KEY", "").strip()
    base_url = os.getenv("AGENT_BASE_URL", "").strip()
    if not model or not api_key or not base_url:
        raise ValueError(
            "AGENT_MODEL, AGENT_API_KEY, and AGENT_BASE_URL must be explicitly configured"
        )
    from .sdk_compat import ensure_tool_image_output_supported

    ensure_tool_image_output_supported()
    from agents import OpenAIChatCompletionsModel
    from openai import AsyncOpenAI

    return OpenAIChatCompletionsModel(
        model=model,
        openai_client=AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=120.0, max_retries=0),
    )


def validate_runtime_identity(
    config: dict[str, Any],
    qdrant: dict[str, Any],
    manifest: dict[str, Any],
    embedding_model: str,
) -> None:
    if (
        manifest.get("artifact_id") != config.get("artifact_id")
        or canonical_embedding_model(str(manifest.get("embedding_model")))
        != canonical_embedding_model(embedding_model)
        or manifest.get("vector_size") != qdrant.get("vector_size")
        or manifest.get("distance") != qdrant.get("distance")
    ):
        raise ArtifactError("agent config, manifest and collection schema must match")


def resolve_retrieval_document(
    retrieval: dict[str, Any], document_id: str | None, scope_override: str | None = None
) -> tuple[str, str | None]:
    scope = scope_override or retrieval.get("scope", "document")
    if scope not in {"document", "corpus"}:
        raise ValueError("retrieval scope must be 'document' or 'corpus'")
    if scope == "document" and not document_id:
        raise ValueError("document retrieval scope requires document_id")
    return scope, document_id if scope == "document" else None


def run_agent(
    question: str,
    *,
    here: Path | None = None,
    batch_id: str | None = None,
    runs_root: Path | None = None,
    trajectory_suffix: str = "",
    question_id: str | None = None,
    pdf_id: str | None = None,
    document_id: str | None = None,
    retrieval_scope: str | None = None,
    output_mode: str | None = None,
    agent_config_path: str | Path | None = None,
) -> str:
    from qdrant_client import QdrantClient

    here = here or Path(__file__).resolve().parent
    config_path = resolve_agent_config_path(here, agent_config_path)
    run_id = uuid.uuid4().hex
    base_dir = runs_root or Path(os.getenv("AGENT_RUNS_DIR", here / "runs"))
    resolved_batch_id = (
        batch_id
        or os.getenv("AGENT_TASK_ID", "").strip()
        or os.getenv("AGENT_BATCH_ID", "").strip()
        or datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    trajectory_dir = base_dir / resolved_batch_id / "trajectories"
    resolved_question_id = question_id or os.getenv("AGENT_QUESTION_ID", "").strip()
    if not resolved_question_id:
        resolved_question_id = (
            f"question-{hashlib.sha256(question.encode('utf-8')).hexdigest()[:10]}"
        )
    writer = TrajectoryWriter(
        trajectory_dir / trajectory_filename(resolved_question_id, suffix=trajectory_suffix),
        run_id=run_id,
    )
    try:
        config = load_agent_config(config_path)
        if output_mode not in (None, "direct_agent"):
            raise ValueError("Attempt1 now supports only output_mode='direct_agent'")
        resolved_output_mode = "direct_agent"
        qdrant = read_json(here / "config/qdrant.json")
        manifest = read_json(here / "manifests" / f"{config['artifact_id']}.json")
        embedding_model = os.getenv("EMBEDDING_MODEL", "").strip() or config["embedding_model"]
        validate_runtime_identity(config, qdrant, manifest, embedding_model)
        retrieval = config["retrieval"]
        resolved_scope, retrieval_document_id = resolve_retrieval_document(
            retrieval, document_id, retrieval_scope
        )
        document_root = resolve_document_root(config, here.parent)
        evidence_renderer = (
            PageEvidenceRenderer(document_root)
            if retrieval.get("agent_render_page_evidence", True)
            else None
        )
        retriever = QdrantRetriever(
            QdrantClient(url=os.environ["QDRANT_URL"].strip(), trust_env=False),
            collection_name(config["artifact_id"]),
            retrieval["top_k"],
            retrieval["exact"],
            qdrant["vector_size"],
            OpenAIEmbedder(embedding_model).embed_one,
            retrieval_method=retrieval.get("method", "rrf"),
            point_top_k=retrieval.get("point_top_k"),
            rrf_k=retrieval.get("rrf_k", 60),
            corpus_batch_size=qdrant["batch_size"],
            document_id=retrieval_document_id,
            include_continuation=False,
            candidate_content_type=retrieval.get("candidate_content_type"),
        )
        evidence: list[dict[str, Any]] = []
        search_numbers = itertools.count(1)
        search_number_lock = threading.Lock()

        def admit_tool_call() -> None:
            pass

        def next_search_number() -> int:
            with search_number_lock:
                return next(search_numbers)

        def remember_results(results: list[dict[str, Any]]) -> None:
            evidence.extend(results)
            del evidence[: -config.get("finalizer_max_evidence", 24)]

        def record_rewrite(source: str, rewritten: str) -> None:
            writer.record("query_rewrite", source_query=source, rewritten_query=rewritten)

        def record_search(**data: Any) -> None:
            writer.record("retrieval_completed", **data)

        model_settings, tool_execution = agent_runtime_settings(config)
        model = agent_model(config)

        if resolved_output_mode == "direct_agent":
            final_output, usage = run_direct_agent(
                question,
                retriever=retriever,
                writer=writer,
                model=model,
                model_settings=model_settings,
                tool_execution=tool_execution,
                max_turns=config.get("direct_max_turns", config.get("main_max_turns", 40)),
                max_searches=config.get("direct_max_searches", 10),
                retrieval_scope=resolved_scope,
                retrieval_document_id=retrieval_document_id,
                document_id=document_id,
                admit=admit_tool_call,
                record_results=remember_results,
                record_rewrite=record_rewrite,
                record_search=record_search,
                next_search_number=next_search_number,
                render_page=getattr(evidence_renderer, "render_page", None),
                page_reference=getattr(evidence_renderer, "page_reference", None),
                include_ocr_text=retrieval.get("agent_include_ocr_text", True),
                ocr_format=retrieval.get("agent_ocr_format", "raw_json"),
                model_name=os.getenv("AGENT_MODEL", "").strip(),
                retrieval_identity=retrieval_identity(
                    config, config_path, document_root=document_root
                ),
            )
            writer.terminal(
                "run_end",
                final_output=final_output,
                cited_result_ids=cited_result_ids(final_output, evidence),
                usage=usage,
                output_mode=resolved_output_mode,
            )
            return final_output

        raise AssertionError("direct-agent branch did not return")

    except BaseException as error:
        writer.terminal(
            "run_error",
            error_type=type(error).__name__,
            message=exception_message(error),
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--question-id")
    parser.add_argument("--batch-id")
    parser.add_argument("--pdf-id")
    parser.add_argument("--document-id")
    parser.add_argument("--retrieval-scope", choices=("document", "corpus"))
    parser.add_argument("--output-mode", choices=("direct_agent",))
    parser.add_argument(
        "--config",
        dest="agent_config_path",
        help="override the agent config path; defaults to AGENT_CONFIG_PATH or config/agent.json",
    )
    args = parser.parse_args()
    print(
        run_agent(
            args.question,
            batch_id=args.batch_id,
            question_id=args.question_id,
            pdf_id=args.pdf_id,
            document_id=args.document_id,
            retrieval_scope=args.retrieval_scope,
            output_mode=args.output_mode,
            agent_config_path=args.agent_config_path,
        )
    )


if __name__ == "__main__":
    main()


from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agents import Agent, RunConfig, Runner

from .tools.search_documents import QdrantRetriever, search_documents_tool
from .trajectory import TrajectoryHooks, record_run_context, tool_definitions

from .prompts import direct_agent_user_prompt


def run_direct_agent(
    question: str,
    *,
    retriever: QdrantRetriever,
    writer: Any,
    model: Any,
    model_settings: Any,
    tool_execution: Any,
    max_turns: int,
    max_searches: int,
    retrieval_scope: str,
    retrieval_document_id: str | None,
    document_id: str | None,
    admit: Callable[[], None],
    record_results: Callable[[list[dict[str, Any]]], None],
    record_rewrite: Callable[[str, str], None],
    record_search: Callable[..., None],
    next_search_number: Callable[[], int],
    render_page: Callable[[str, int], bytes] | None = None,
    page_reference: Callable[[str, int], object] | None = None,
    include_ocr_text: bool = True,
    ocr_format: str = "raw_json",
    model_name: str = "",
    retrieval_identity: dict[str, Any] | None = None,
) -> tuple[str, Any]:
    direct_tool = search_documents_tool(
        retriever,
        admit,
        record_results=record_results,
        record_rewrite=record_rewrite,
        record_search=record_search,
        next_search_number=next_search_number,
        max_searches=max_searches,
        render_page=render_page,
        page_reference=page_reference,
        evidence_question=question,
        include_ocr_text=include_ocr_text,
        ocr_format=ocr_format,
    )
    user_prompt = direct_agent_user_prompt(question, max_searches)
    record_run_context(
        writer,
        question,
        document_id,
        agent="Attempt1Direct",
        system_prompt="",
        tools=tool_definitions([direct_tool]),
        runtime_tools=tool_definitions([direct_tool]),
        retrieval_scope=retrieval_scope,
        retrieval_document_id=retrieval_document_id,
        retrieval_method=getattr(retriever, "retrieval_method", "rrf"),
        model=model_name,
        agent_ocr_format=ocr_format,
        output_mode="direct_agent",
        **(retrieval_identity or {}),
    )
    agent = Agent(
        name="Attempt1Direct",
        instructions="",
        model=model,
        tools=[direct_tool],
        model_settings=model_settings,
    )
    result = Runner.run_sync(
        agent,
        user_prompt,
        max_turns=max_turns,
        hooks=TrajectoryHooks(writer),
        run_config=RunConfig(
            tracing_disabled=True,
            tool_execution=tool_execution,
            tool_not_found_behavior="return_error_to_model",
        ),
    )
    writer.record("context_snapshot", messages=result.to_input_list())
    return str(result.final_output).strip() or "Not answerable", result.context_wrapper.usage

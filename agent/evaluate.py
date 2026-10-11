from __future__ import annotations

import argparse
import datetime
import json
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from .agent import run_agent, trajectory_filename
from .evaluation import extract_and_score, summarize
from .runtime_config import (
    describe_config_diff,
    load_agent_config,
    resolve_agent_config_path,
    resolve_document_root,
    retrieval_identity,
)
from .trajectory import exception_message, executed_tool_calls, read_events

DEFAULT_LIMIT = 100
DEFAULT_WORKERS = 4
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_RETRY_DELAY_SECONDS = 2.0

class ZeroToolCallError(RuntimeError):
    pass

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

def pending_questions(
    questions: list[dict[str, Any]],
    results: list[dict[str, Any]],
    *,
    only: set[str] | None = None,
) -> list[dict[str, Any]]:
    if only is not None:
        return [question for question in questions if question["question_id"] in only]
    completed = {
        result["question_id"]
        for result in results
        if str(result.get("reviewer_response", "")).strip()
    }
    return [question for question in questions if question["question_id"] not in completed]

def evaluate_one(
    question: dict[str, Any],
    *,
    batch_id: str,
    trajectory_root: Path,
    output_mode: str = "direct_agent",
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
    agent_config_path: Path | None = None,
) -> dict[str, Any]:
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    for attempt in range(max_attempts):
        trajectory_suffix = "" if attempt == 0 else f"--retry{attempt}"
        resume = 1
        trajectory_name = trajectory_filename(question["question_id"], suffix=trajectory_suffix)
        while (trajectory_root / batch_id / "trajectories" / trajectory_name).exists():
            trajectory_suffix = f"--retry{attempt}--resume{resume}"
            trajectory_name = trajectory_filename(question["question_id"], suffix=trajectory_suffix)
            resume += 1
        trajectory_path = trajectory_root / batch_id / "trajectories" / trajectory_name
        try:
            answer = run_agent(
                question["question"],
                batch_id=batch_id,
                runs_root=trajectory_root,
                question_id=question["question_id"],
                pdf_id=question["doc_id"],
                document_id=question["doc_id"],
                output_mode=output_mode,
                trajectory_suffix=trajectory_suffix,
                agent_config_path=agent_config_path,
            )
            if not executed_tool_calls(read_events(trajectory_path)):
                raise ZeroToolCallError(f"run executed no tool call: {trajectory_name}")
            break
        except Exception as error:
            if attempt + 1 == max_attempts:
                raise
            print(
                json.dumps(
                    {
                        "question_id": question["question_id"],
                        "retry": attempt + 1,
                        "error_type": type(error).__name__,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            time.sleep(retry_delay_seconds * (attempt + 1))
    return {
        "job_index": question["source_index"],
        "sample_id": question["question_id"],
        "question_id": question["question_id"],
        "sample": question,
        "reviewer_response": answer,
        "batch_id": batch_id,
        "task_id": batch_id,
        "trajectory": str(Path("trajectories") / trajectory_name),
    }

def failure_record(question: dict[str, Any], batch_id: str, error: Exception) -> dict[str, Any]:
    return {
        "job_index": question["source_index"],
        "sample_id": question["question_id"],
        "question_id": question["question_id"],
        "sample": question,
        "batch_id": batch_id,
        "error_type": type(error).__name__,
        "error": exception_message(error),
    }

def append_result(target: Path, record: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")
        output.flush()

def validate_embedding_config() -> None:
    """校验评测所需 Embedding 环境变量；输入为当前环境，缺失时抛出明确错误。"""
    import os

    required = {
        "EMBEDDING_MODEL": os.getenv("EMBEDDING_MODEL", "").strip(),
        "EMBEDDING_API_KEY": os.getenv("EMBEDDING_API_KEY", "").strip(),
        "EMBEDDING_BASE_URL": os.getenv("EMBEDDING_BASE_URL", "").strip(),
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise SystemExit(
            "embedding configuration is incomplete: set " + ", ".join(missing)
        )

def finish_answered(record: dict[str, Any]) -> dict[str, Any]:
    return extract_and_score(record)

def run_batch(
    questions_path: Path,
    output_path: Path,
    trajectory_root: Path,
    *,
    limit: int,
    workers: int,
    batch_id: str,
    output_mode: str,
    agent_config_path: Path | None = None,
    only: set[str] | None = None,
) -> tuple[int, int, int]:
    questions = read_jsonl(questions_path)[:limit]
    pending = pending_questions(questions, read_jsonl(output_path), only=only)
    completed = 0
    with (
        ThreadPoolExecutor(max_workers=workers, thread_name_prefix="agent") as agents,
        ThreadPoolExecutor(max_workers=workers, thread_name_prefix="extract") as extractors,
    ):
        running: dict[Future[dict[str, Any]], tuple[str, dict[str, Any]]] = {
            agents.submit(
                evaluate_one,
                question,
                batch_id=batch_id,
                trajectory_root=trajectory_root,
                output_mode=output_mode,
                agent_config_path=agent_config_path,
            ): ("agent", question)
            for question in pending
        }
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                stage, question = running.pop(future)
                try:
                    record = future.result()
                except Exception as error:
                    record = failure_record(question, batch_id, error)
                else:
                    if stage == "agent":
                        running[extractors.submit(finish_answered, record)] = ("extract", question)
                        continue
                    completed += 1
                append_result(output_path, record)
                print(
                    json.dumps(
                        {
                            "question_id": question["question_id"],
                            "completed": completed,
                            "finished": len(read_jsonl(output_path)),
                            "pending_in_this_batch": len(pending),
                            "ok": "reviewer_response" in record,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    return completed, len(pending), len(questions)

def main() -> None:
    agent_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions", type=Path, default=agent_root.parent / "output/questions.jsonl"
    )
    parser.add_argument("--trajectory-root", type=Path, default=agent_root / "runs")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output-mode", choices=("direct_agent",), default="direct_agent")
    parser.add_argument(
        "--batch-id",
        default=datetime.datetime.now().strftime("eval-%Y%m%d-%H%M%S"),
    )
    parser.add_argument(
        "--config",
        dest="agent_config_path",
        help="override the agent config path; defaults to AGENT_CONFIG_PATH or config/agent.json",
    )
    parser.add_argument(
        "--only",
        help="comma-separated question ids to rerun, ignoring their existing result rows",
    )
    args = parser.parse_args()
    if args.limit < 1 or args.workers < 1:
        parser.error("--limit and --workers must be positive")
    only = {item.strip() for item in args.only.split(",") if item.strip()} if args.only else None

    config_path = resolve_agent_config_path(agent_root, args.agent_config_path)
    config = load_agent_config(config_path)
    base_path = resolve_agent_config_path(agent_root, environ={})
    base_config = config if base_path == config_path else load_agent_config(base_path)
    print(
        json.dumps(
            retrieval_identity(
                config,
                config_path,
                document_root=resolve_document_root(config, agent_root.parent),
            ),
            ensure_ascii=False,
            default=str,
        ),
        flush=True,
    )
    diff = describe_config_diff(base_config, config)
    if diff:
        print(f"[config] {config_path} differs from {base_path}:", flush=True)
        print("\n".join(diff), flush=True)
    else:
        print(f"[config] {config_path} matches the main config", flush=True)

    validate_embedding_config()
    if only is not None:
        print(
            json.dumps({"only": len(only), "question_ids": sorted(only)}, ensure_ascii=False),
            flush=True,
        )

    task_dir = args.trajectory_root / args.batch_id
    output_path = task_dir / "results.jsonl"
    completed, attempted, requested = run_batch(
        args.questions,
        output_path,
        args.trajectory_root,
        limit=args.limit,
        workers=args.workers,
        batch_id=args.batch_id,
        output_mode=args.output_mode,
        agent_config_path=config_path,
        only=only,
    )
    summary = summarize(read_jsonl(output_path), requested=requested)
    summary_path = task_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "requested": requested,
                "attempted_in_this_pass": attempted,
                "completed": completed,
                "finished_rows": len(read_jsonl(output_path)),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

if __name__ == "__main__":
    main()

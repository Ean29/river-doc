
from __future__ import annotations

import base64
import dataclasses
import datetime
import enum
import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from agents import RunHooks
from pydantic import BaseModel

SENSITIVE_KEYS = {"api_key", "authorization", "headers", "password", "secret", "token"}


def exception_message(error: BaseException) -> str:
    body = getattr(error, "body", None)
    if body is None:
        body = getattr(error, "detail", None)
    if body is None:
        response = getattr(error, "response", None)
        if response is not None:
            try:
                body = response.json()
            except Exception:
                body = getattr(response, "text", None)
    if body is not None:
        if isinstance(body, (dict, list)):
            return json.dumps(_redact(body), ensure_ascii=False, sort_keys=True)
        if isinstance(body, str) and body.strip():
            return body
    message = getattr(error, "message", None)
    if isinstance(message, str) and message.strip():
        return message
    return str(error)


def _jsonable(value: Any) -> Any:
    if isinstance(value, str):
        if value.startswith("data:image/") and ";base64," in value:
            header, encoded = value.split(",", 1)
            try:
                data = base64.b64decode(encoded, validate=True)
            except (ValueError, TypeError):
                return value
            return {
                "mime_type": header[5:].split(";", 1)[0],
                "byte_size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "storage": "omitted_from_trajectory",
            }
        return value
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, BaseModel):
        return _jsonable(value.model_dump(mode="json"))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, enum.Enum):
        return _jsonable(value.value)
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if callable(dump := getattr(value, "model_dump", None)):
        return _jsonable(dump(mode="json"))
    return str(value)


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "[REDACTED]"
            if key.lower() in SENSITIVE_KEYS or key.lower().endswith("_api_key")
            else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _arguments(value: Any) -> Any:
    if not isinstance(value, str):
        return _jsonable(value)
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def tool_definitions(tools: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "params_json_schema": tool.params_json_schema,
        }
        for tool in tools
    ]



def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def executed_tool_calls(events: list[dict[str, Any]]) -> int:
    return sum(1 for event in events if event.get("type") == "tool_start")


def record_run_context(
    writer: Any, question: str, document_id: str | None, **agent_config: Any
) -> None:
    writer.record("agent_configured", **agent_config)
    writer.record("run_start", question=question, document_id=document_id)


class TrajectoryWriter:

    def __init__(self, path: Path, *, run_id: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False)
        self.path, self.run_id, self._seq, self._terminal = (
            path,
            run_id,
            0,
            False,
        )
        self._lock = threading.RLock()

    def record(self, event_type: str, **data: Any) -> None:
        with self._lock:
            if self._terminal:
                raise RuntimeError("trajectory already has a terminal event")
            self._seq += 1
            event = {
                "run_id": self.run_id,
                "seq": self._seq,
                "timestamp": datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z"),
                "type": event_type,
                **data,
            }
            safe = _redact(_jsonable(event))
            with self.path.open("a", encoding="utf-8", newline="\n") as target:
                line = json.dumps(safe, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                target.write(line + "\n")

    def terminal(self, event_type: str, **data: Any) -> None:
        if event_type not in {"run_end", "run_error"}:
            raise ValueError("terminal event must be run_end or run_error")
        with self._lock:
            self.record(event_type, **data)
            self.record(
                "usage_summary",
                usage=data.get("usage"),
                usage_scope="entire_trajectory",
            )
            self._terminal = True


class TrajectoryHooks(RunHooks[Any]):

    def __init__(self, writer: TrajectoryWriter) -> None:
        self.writer = writer

    async def on_agent_start(self, context: Any, agent: Any) -> None:
        self.writer.record("agent_start", agent=agent.name)

    async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
        self.writer.record(
            "agent_end", agent=agent.name, output=output
        )

    async def on_tool_start(self, context: Any, agent: Any, tool: Any) -> None:
        self.writer.record(
            "tool_start",
            agent=agent.name,
            tool=getattr(context, "tool_name", None) or getattr(tool, "name", None),
            tool_call_id=getattr(context, "tool_call_id", None),
            arguments=_arguments(getattr(context, "tool_arguments", None)),
        )

    async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: object) -> None:
        self.writer.record(
            "tool_end",
            agent=agent.name,
            tool=getattr(context, "tool_name", None) or getattr(tool, "name", None),
            tool_call_id=getattr(context, "tool_call_id", None),
            result=result,
        )

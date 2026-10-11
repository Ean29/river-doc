
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import http.client
import json
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from agents.usage import Usage

from agent.prompts import (
    page_representation_user_prompt,
    prepare_pages_user_prompt,
)

SKIP_TYPES = {"page_header", "page_footer", "page_number", "page_aside_text"}
BOUNDARY_SKIP_TYPES = SKIP_TYPES | {"page_footnote"}
VISUAL_TYPES = {"image", "chart"}
CONTINUATION_KINDS = {"sentence", "paragraph", "list", "table", "code", "algorithm", "caption"}

def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read MinerU JSON: {path}") from error


def _inline_text(value: Any) -> list[str]:
    if isinstance(value, list):
        return [text for item in value for text in _inline_text(item)]
    if not isinstance(value, dict):
        return []
    result: list[str] = []
    for key, child in value.items():
        if key in {"path", "bbox", "html", "image_source"} or key.endswith(
            ("_caption", "_footnote")
        ):
            continue
        if key in {"content", "math_content"} and isinstance(child, str) and child.strip():
            result.append(child.strip())
        else:
            result.extend(_inline_text(child))
    return result


def _field_text(content: dict[str, Any], field: str) -> str:
    return " ".join(_inline_text({"field": content.get(field)})).strip()


def _table_text(markup: Any) -> str:
    if not isinstance(markup, str):
        return ""
    text = re.sub(r"</t[dh]>", "\t", markup, flags=re.IGNORECASE)
    text = re.sub(r"</tr>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    rows = ["\t".join(cell.strip() for cell in row.split("\t") if cell.strip()) for row in text.splitlines()]
    return "\n".join(row for row in (html.unescape(row).strip() for row in rows) if row)


def _body_text(block_type: str, content: dict[str, Any]) -> str:
    if block_type == "table":
        return _table_text(content.get("html"))
    return " ".join(_inline_text(content)).strip()


def _heading_text(headings: dict[int, str]) -> str:
    return "\n".join(f"{'#' * level} {title}" for level, title in sorted(headings.items()))


def _embedding_text(headings: dict[int, str], *parts: str) -> str:
    return "\n\n".join(part for part in (_heading_text(headings), *parts) if part.strip())


def _boundary_blocks(blocks: list[dict[str, Any]], page: int, *, from_end: bool) -> list[dict[str, str]]:
    readable = [
        {
            "block_id": f"page_{page:04d}_block_{index:04d}",
            "type": str(block.get("type", "")),
            "text": _body_text(str(block.get("type", "")), block.get("content", {})),
        }
        for index, block in enumerate(blocks)
        if isinstance(block, dict)
        and block.get("type") not in BOUNDARY_SKIP_TYPES
        and isinstance(block.get("content"), dict)
    ]
    return readable[-3:] if from_end else readable[:3]


def _image_part(data: bytes) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(data).decode(),
            "detail": "high",
        },
    }


def build_payload(
    model: str,
    page: int,
    current_image: bytes,
    next_image: bytes | None,
    visuals: list[dict[str, Any]],
    current_tail: list[dict[str, str]],
    next_head: list[dict[str, str]],
    needs_page_fallback: bool = False,
) -> dict[str, Any]:
    inputs: list[dict[str, Any]] = [
        {"type": "text", "text": f'<shared_inputs current_page="{page}">'},
        {"type": "text", "text": "<current_page_full_render>"},
        _image_part(current_image),
        {"type": "text", "text": "</current_page_full_render>\n</shared_inputs>"},
        {"type": "text", "text": f'<visual_summary_task page="{page}">'},
    ]
    for visual in visuals:
        inputs.extend(
            [
                {
                    "type": "text",
                    "text": f'<visual id="{visual["image_id"]}" type="{visual["type"]}">',
                },
                _image_part(visual["data"]),
                {"type": "text", "text": "</visual>"},
            ]
        )
    inputs.extend(
        [
            {"type": "text", "text": "</visual_summary_task>"},
            {
                "type": "text",
                "text": (
                    '<page_fallback_task required="'
                    + str(needs_page_fallback).lower()
                    + '">Use the shared current-page render.</page_fallback_task>'
                ),
            },
            {
                "type": "text",
                "text": f'<continuation_task current_page="{page}" next_page="{page + 1}">',
            },
            {
                "type": "text",
                "text": "<current_tail_blocks>\n"
                + json.dumps(current_tail, ensure_ascii=False)
                + "\n</current_tail_blocks>",
            },
            {
                "type": "text",
                "text": "<next_head_blocks>\n"
                + json.dumps(next_head, ensure_ascii=False)
                + "\n</next_head_blocks>",
            },
        ]
    )
    if next_image is not None:
        inputs.extend(
            [
                {"type": "text", "text": "<next_page_full_render>"},
                _image_part(next_image),
                {"type": "text", "text": "</next_page_full_render>"},
            ]
        )
    inputs.append({"type": "text", "text": "</continuation_task>"})
    content = prepare_pages_user_prompt(inputs)
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": float(os.getenv("STRUCTURE_VLM_TEMPERATURE", "0")),
        "max_tokens": int(os.getenv("STRUCTURE_VLM_MAX_TOKENS", "4096")),
        "response_format": {"type": "json_object"},
    }


def build_page_representation_payload(model: str, page_image: bytes) -> dict[str, Any]:
    content = page_representation_user_prompt(_image_part(page_image))
    return {
        "_env_prefix": "PAGE_REPRESENTATION_VLM",
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": float(os.getenv("PAGE_REPRESENTATION_VLM_TEMPERATURE", "0")),
        "max_tokens": int(os.getenv("PAGE_REPRESENTATION_VLM_MAX_TOKENS", "8192")),
        "response_format": {"type": "json_object"},
    }


def _render_page(pdf: Path, local_page: int, *, dpi: str | None = None) -> bytes:
    with tempfile.TemporaryDirectory(prefix="attempt1-vlm-") as directory:
        prefix = Path(directory) / "page"
        subprocess.run(
            [
                "pdftoppm",
                "-f",
                str(local_page),
                "-l",
                str(local_page),
                "-singlefile",
                "-jpeg",
                "-r",
                dpi or os.getenv("STRUCTURE_VLM_DPI", "144"),
                str(pdf),
                str(prefix),
            ],
            check=True,
            capture_output=True,
        )
        return prefix.with_suffix(".jpg").read_bytes()


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"invalid .env entry at {path}:{number}")
        name, value = (part.strip() for part in line.split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(name, value)


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"missing {name}")
    return value


def _response_text(raw: dict[str, Any]) -> str:
    content = raw["choices"][0]["message"]["content"]
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if part.get("type") == "text")


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        message = str(error)
        if "Invalid \\escape" in message:
            value = json.loads(re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text))
        elif "Expecting value" in message and re.search(r'([:,]\s*)\\"', text):
            value = json.loads(_restore_value_boundary_escapes(text))
        elif (
            "Expecting ',' delimiter" in message or "Expecting '}' delimiter" in message
        ) and not text.rstrip().endswith("}"):
            value = json.loads(text.rstrip() + "}")
        else:
            raise
    if not isinstance(value, dict):
        raise ValueError("VLM response must be a JSON object")
    return value


def _restore_value_boundary_escapes(text: str) -> str:
    text = re.sub(r'([:,]\s*)\\"', r'\1"', text)
    text = re.sub(r'\\"(?=\s*[,}\]])', '"', text)
    return text


def _call_vlm(payload: dict[str, Any]) -> dict[str, Any]:
    env_prefix = str(payload.get("_env_prefix", "STRUCTURE_VLM"))
    response_mode = payload.get("_response_mode", "json")
    request_payload = {
        key: value for key, value in payload.items() if key not in {"_env_prefix", "_response_mode"}
    }
    base_url = _required_env(f"{env_prefix}_BASE_URL").rstrip("/")
    endpoint = base_url if base_url.endswith("/chat/completions") else base_url + "/chat/completions"
    request = Request(
        endpoint,
                data=json.dumps(request_payload).encode(),
        headers={
            "Authorization": f"Bearer {_required_env(f'{env_prefix}_API_KEY')}",
            "Content-Type": "application/json",
            "User-Agent": "curl/8.7.1",
        },
        method="POST",
    )
    for attempt in range(3):
        delay = 2**attempt
        try:
            with urlopen(
                request,
                timeout=float(
                    os.getenv(
                        f"{env_prefix}_TIMEOUT",
                        os.getenv("STRUCTURE_VLM_TIMEOUT", "180"),
                    )
                ),
            ) as response:
                raw = json.loads(response.read())
                response_text = _response_text(raw)
                result = {"text": response_text} if response_mode == "text" else _parse_json(response_text)
                usage = raw.get("usage")
                if isinstance(usage, dict):
                    input_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0))
                    output_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
                    result["_token_usage"] = Usage(
                        requests=1,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        total_tokens=usage.get("total_tokens", input_tokens + output_tokens),
                    )
                return result
        except (json.JSONDecodeError, ValueError):
            if attempt == 2:
                raise
            print(f"VLM response JSON invalid; retrying {attempt + 1}/2", flush=True)
        except HTTPError as error:
            detail = error.read().decode(errors="replace").lower()
            retryable_json_generation = error.code == 400 and any(
                marker in detail for marker in ("output became abnormal", "incomplete or invalid json")
            )
            if (
                error.code not in {403, 408, 429, 500, 502, 503, 504, 524}
                and not retryable_json_generation
            ) or attempt == 2:
                raise RuntimeError(f"VLM API HTTP {error.code}") from error
            if error.code in {403, 429, 502, 503, 504, 524}:
                delay = 5 * 2**attempt
            print(f"VLM API HTTP {error.code}; retrying {attempt + 1}/2", flush=True)
        except (URLError, TimeoutError, http.client.HTTPException) as error:
            reason = getattr(error, "reason", error)
            if attempt == 2:
                raise RuntimeError(f"VLM API unavailable: {reason}") from error
            delay = 5 * 2**attempt
            print(f"VLM API unavailable ({reason}); retrying {attempt + 1}/2", flush=True)
        time.sleep(delay)
    raise AssertionError("unreachable VLM retry state")


def _validate_page_representation_response(result: dict[str, Any]) -> str:
    model_fields = set(result) - {"_token_usage"}
    if model_fields != {"page_representation"}:
        raise ValueError("page representation response must contain exactly one field")
    representation = result.get("page_representation")
    if not isinstance(representation, str) or not representation.strip():
        raise ValueError("page_representation must be a non-empty string")
    return representation.strip()


def _page_representation_provenance(image: bytes) -> dict[str, Any]:
    prompt_content = page_representation_user_prompt(
        {"type": "image_url", "image_url": {"url": "<IMAGE>", "detail": "high"}}
    )
    return {
        "model": _required_env("PAGE_REPRESENTATION_VLM_MODEL"),
        "base_url": _required_env("PAGE_REPRESENTATION_VLM_BASE_URL").rstrip("/"),
        "prompt_sha256": hashlib.sha256(
            json.dumps(prompt_content, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "prompt_role": "user",
        "image_sha256": hashlib.sha256(image).hexdigest(),
        "dpi": os.getenv(
            "PAGE_REPRESENTATION_VLM_DPI", os.getenv("STRUCTURE_VLM_DPI", "144")
        ),
        "temperature": float(os.getenv("PAGE_REPRESENTATION_VLM_TEMPERATURE", "0")),
        "max_tokens": int(os.getenv("PAGE_REPRESENTATION_VLM_MAX_TOKENS", "8192")),
    }


def analyze_page_representation(context: dict[str, Any]) -> dict[str, Any]:
    dpi = os.getenv(
        "PAGE_REPRESENTATION_VLM_DPI", os.getenv("STRUCTURE_VLM_DPI", "144")
    )
    image = _render_page(context["pdf"], context["local_page"], dpi=dpi)
    provenance = _page_representation_provenance(image)
    cache_path = context.get("representation_cache_path")
    if isinstance(cache_path, Path) and cache_path.is_file():
        cached = _json(cache_path)
        if cached.get("provenance") == provenance:
            try:
                representation = _validate_page_representation_response(
                    {"page_representation": cached.get("page_representation")}
                )
            except ValueError:
                pass
            else:
                print(f"page {context['page']}: using cached page representation", flush=True)
                return {"page_representation": representation}
    result = _call_vlm(
        build_page_representation_payload(provenance["model"], image)
    )
    representation = _validate_page_representation_response(result)
    if isinstance(cache_path, Path):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {"page_representation": representation, "provenance": provenance},
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(cache_path)
    return {
        "page_representation": representation,
        **({"_token_usage": result["_token_usage"]} if "_token_usage" in result else {}),
    }


def _visuals(record: dict[str, Any]) -> list[dict[str, Any]]:
    result_dir = record["result_dir"].resolve()
    visuals: list[dict[str, Any]] = []
    for block_index, block in enumerate(record["blocks"]):
        if block.get("type") not in VISUAL_TYPES:
            continue
        content = block.get("content")
        source = content.get("image_source") if isinstance(content, dict) else None
        relative = source.get("path") if isinstance(source, dict) else None
        if not isinstance(relative, str):
            raise ValueError(f"page {record['page']} visual block {block_index} has no image path")
        path = (result_dir / relative).resolve()
        if result_dir not in path.parents or not path.is_file():
            raise ValueError(f"page {record['page']} visual path is invalid")
        visuals.append(
            {
                "image_id": f"page_{record['page']:04d}_visual_{len(visuals) + 1:04d}",
                "block_index": block_index,
                "type": block["type"],
                "path": path,
            }
        )
    return visuals


def _page_records(document: Path) -> tuple[str, list[dict[str, Any]]]:
    if not document.is_dir() or not (document / "_SUCCESS.json").is_file():
        raise ValueError(f"MinerU document directory required: {document}")
    success = _json(document / "_SUCCESS.json")
    doc_id, chunks = success.get("doc_id"), success.get("chunks")
    if not isinstance(doc_id, str) or not isinstance(chunks, list):
        raise ValueError(f"invalid document metadata: {document / '_SUCCESS.json'}")
    records: list[dict[str, Any]] = []
    for number, chunk in enumerate(chunks, 1):
        if not isinstance(chunk, dict):
            raise ValueError("invalid chunk metadata")
        first, last = chunk.get("first_page"), chunk.get("last_page")
        if not isinstance(first, int) or not isinstance(last, int) or first > last:
            raise ValueError("invalid source page range")
        result_dir = document / "chunks" / f"chunk_{number:04d}" / "result"
        content_lists = sorted(result_dir.glob("*_content_list_v2.json"))
        pdfs = sorted(result_dir.glob("*_origin.pdf"))
        if len(content_lists) != 1 or len(pdfs) != 1:
            raise ValueError(f"expected one V2 content list and origin PDF in {result_dir}")
        pages = _json(content_lists[0])
        if not isinstance(pages, list) or len(pages) != last - first + 1:
            raise ValueError(f"V2 page count does not match source range: {content_lists[0]}")
        for local_index, blocks in enumerate(pages):
            if not isinstance(blocks, list) or not all(isinstance(block, dict) for block in blocks):
                raise ValueError(f"invalid V2 page blocks: {content_lists[0]}")
            records.append(
                {
                    "page": first + local_index,
                    "local_page": local_index + 1,
                    "blocks": blocks,
                    "pdf": pdfs[0],
                    "result_dir": result_dir,
                    "cache_path": document
                    / "structure_vlm_v1"
                    / f"page_{first + local_index:04d}.json",
                    "representation_cache_path": document
                    / "page_representation_qwen36_v1"
                    / f"page_{first + local_index:04d}.json",
                }
            )
    records.sort(key=lambda record: record["page"])
    if [record["page"] for record in records] != list(range(records[0]["page"], records[-1]["page"] + 1)):
        raise ValueError("document source pages must be contiguous")
    return doc_id, records


def _context(records: list[dict[str, Any]], index: int) -> dict[str, Any]:
    current = records[index]
    following = records[index + 1] if index + 1 < len(records) else None
    searchable = any(
        block.get("type") in VISUAL_TYPES
        or (
            isinstance(block.get("type"), str)
            and block.get("type") not in SKIP_TYPES | {"title"}
            and isinstance(block.get("content"), dict)
            and bool(_body_text(block["type"], block["content"]))
        )
        for block in current["blocks"]
        if isinstance(block, dict)
    )
    return {
        **current,
        "visuals": _visuals(current),
        "current_tail": _boundary_blocks(current["blocks"], current["page"], from_end=True),
        "next": following,
        "next_head": (
            _boundary_blocks(following["blocks"], following["page"], from_end=False)
            if following
            else []
        ),
        "needs_page_fallback": not searchable,
    }


def _validate_result(result: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    if result.get("page") != context["page"] or type(result.get("whole_page_image")) is not bool:
        raise ValueError("invalid VLM page or whole_page_image")
    images = result.get("images")
    if not isinstance(images, list) or not all(isinstance(item, dict) for item in images):
        raise ValueError("VLM images must be an array of objects")
    expected_ids = [visual["image_id"] for visual in context["visuals"]]
    if result["whole_page_image"]:
        if images or not isinstance(result.get("whole_page_summary"), str):
            raise ValueError("whole-page result requires only whole_page_summary")
    elif (
        result.get("whole_page_summary") is not None
        or [item.get("image_id") for item in images] != expected_ids
        or not all(isinstance(item.get("summary"), str) and item["summary"].strip() for item in images)
    ):
        raise ValueError("normal-page visual summaries do not match supplied IDs")
    fallback = result.get("page_fallback_summary")
    if result["whole_page_image"]:
        if fallback is not None:
            raise ValueError("whole-page image must not include page fallback")
    elif context.get("needs_page_fallback"):
        if not isinstance(fallback, str) or not fallback.strip():
            raise ValueError("page fallback summary is required")
    elif fallback is not None and (not isinstance(fallback, str) or not fallback.strip()):
        raise ValueError("supplementary page fallback must be non-empty text or null")
    continuation = result.get("continuation_to_next_page")
    if continuation is None:
        return result
    if context["next"] is None or not isinstance(continuation, dict):
        raise ValueError("last page cannot continue")
    if continuation.get("kind") not in CONTINUATION_KINDS:
        raise ValueError("invalid continuation kind")
    for field in ("current_tail_block_id", "next_head_block_id", "evidence"):
        if not isinstance(continuation.get(field), str) or not continuation[field].strip():
            raise ValueError(f"continuation requires {field}")
    if continuation["current_tail_block_id"] not in {
        block["block_id"] for block in context["current_tail"]
    } or continuation["next_head_block_id"] not in {
        block["block_id"] for block in context["next_head"]
    }:
        raise ValueError("continuation must cite supplied boundary block IDs")
    return result


def analyze_page(context: dict[str, Any]) -> dict[str, Any]:
    cache_path = context.get("cache_path")
    if isinstance(cache_path, Path) and cache_path.is_file():
        cached = _json(cache_path)
        try:
            validated = _validate_result(cached, context)
        except ValueError as error:
            print(f"page {context['page']}: refreshing invalid cache ({error})", flush=True)
        else:
            print(f"page {context['page']}: using cached VLM result", flush=True)
            return validated
    current_image = _render_page(context["pdf"], context["local_page"])
    following = context["next"]
    next_image = _render_page(following["pdf"], following["local_page"]) if following else None
    visuals = [
        {"image_id": item["image_id"], "type": item["type"], "data": item["path"].read_bytes()}
        for item in context["visuals"]
    ]
    print(
        f"page {context['page']}: visuals={len(visuals)}, "
        f"boundary={len(context['current_tail'])}+{len(context['next_head'])}, calling VLM",
        flush=True,
    )
    payload = build_payload(
        _required_env("STRUCTURE_VLM_MODEL"),
        context["page"],
        current_image,
        next_image,
        visuals,
        context["current_tail"],
        context["next_head"],
        context.get("needs_page_fallback", False),
    )
    for attempt in range(2):
        try:
            result = _validate_result(_call_vlm(payload), context)
            break
        except ValueError as error:
            if attempt == 1:
                raise
            print(
                f"page {context['page']}: VLM output contract violation ({error}); re-asking once",
                flush=True,
            )
    if isinstance(cache_path, Path):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cached = {key: value for key, value in result.items() if key != "_token_usage"}
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(cached, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(cache_path)
    return result


def _typed_payload(content_type: str, content: dict[str, Any], body: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for suffix in ("caption", "footnote"):
        field = f"{content_type}_{suffix}"
        if field in content:
            result[field] = _field_text(content, field)
    body_field = f"{content_type}_content"
    if body_field in content or content_type in {"table", "code", "algorithm"}:
        result[body_field] = body
    for field in ("code_language", "table_type", "table_nest_level"):
        if field in content:
            result[field] = content[field]
    return result


def _points_for_page(
    doc_id: str,
    context: dict[str, Any],
    result: dict[str, Any],
    headings: dict[int, str],
    *,
    page_representation: str | None = None,
) -> list[dict[str, Any]]:
    page = context["page"]
    continuation = result.get("continuation_to_next_page")
    related = continuation is not None
    if result["whole_page_image"]:
        summary = result["whole_page_summary"].strip()
        points = [
            {
                "doc_id": doc_id,
                "chunk_id": f"page_{page:04d}_visual",
                "content_type": "page_visual",
                "text": summary,
                "embedding_text": _embedding_text(headings, summary),
                "meta_info": {"page": page, "related_to_next_page": related},
            }
        ]
        if page_representation is not None:
            points.append(_page_representation_point(doc_id, page, page_representation))
        return sorted(points, key=lambda point: point["chunk_id"])
    summary_by_block = {
        visual["block_index"]: image["summary"].strip()
        for visual, image in zip(context["visuals"], result["images"], strict=True)
    }
    points: list[dict[str, Any]] = []
    continuation_attached = False
    fallback = result.get("page_fallback_summary")
    for block_index, block in enumerate(context["blocks"]):
        block_type = block.get("type")
        content = block.get("content")
        if not isinstance(block_type, str) or not isinstance(content, dict):
            raise ValueError(f"invalid block on page {page}")
        if block_type == "title":
            level, title = content.get("level"), _field_text(content, "title_content")
            if not isinstance(level, int) or level < 1:
                raise ValueError(f"invalid title on page {page}")
            if not title:
                continue
            for old_level in [old for old in headings if old >= level]:
                del headings[old_level]
            headings[level] = title
            continue
        if block_type in SKIP_TYPES:
            continue
        body = summary_by_block.get(block_index, "") if block_type in VISUAL_TYPES else _body_text(block_type, content)
        if not body:
            continue
        caption = _field_text(content, f"{block_type}_caption")
        footnote = _field_text(content, f"{block_type}_footnote")
        chunk_id = f"page_{page:04d}_block_{block_index:04d}"
        meta: dict[str, Any] = {"page": page, "related_to_next_page": related}
        if continuation and continuation["current_tail_block_id"] == chunk_id:
            meta["continuation_to_next_page"] = continuation
            continuation_attached = True
        point = {
            "doc_id": doc_id,
            "chunk_id": chunk_id,
            "content_type": block_type,
            "text": body,
            "embedding_text": _embedding_text(headings, body, caption, footnote),
            "meta_info": meta,
        }
        point.update(_typed_payload(block_type, content, body))
        points.append(point)
    if isinstance(fallback, str) and fallback.strip():
        points.append(
            {
                "doc_id": doc_id,
                "chunk_id": f"page_{page:04d}_fallback",
                "content_type": "page_fallback",
                "text": fallback.strip(),
                "embedding_text": _embedding_text(headings, fallback.strip()),
                "meta_info": {"page": page, "related_to_next_page": related},
            }
        )
    if continuation and not continuation_attached:
        if not points:
            raise ValueError(f"continuation page produced no searchable point on page {page}")
        points[0]["meta_info"]["continuation_to_next_page"] = continuation
    if page_representation is not None:
        points.append(_page_representation_point(doc_id, page, page_representation))
    return sorted(points, key=lambda point: point["chunk_id"])


def _page_representation_point(doc_id: str, page: int, representation: str) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "chunk_id": f"page_{page:04d}_representation",
        "content_type": "page_representation",
        "text": representation,
        "embedding_text": representation,
        "meta_info": {"page": page, "related_to_next_page": False},
    }


def iter_points(
    document: Path,
    *,
    analyze: Callable[[dict[str, Any]], dict[str, Any]] = analyze_page,
    represent: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> Iterator[dict[str, Any]]:
    doc_id, records = _page_records(document)
    headings: dict[int, str] = {}
    usage = Usage()
    representation_usage = Usage()
    for index in range(len(records)):
        context = _context(records, index)
        result = _validate_result(analyze(context), context)
        page_usage = result.pop("_token_usage", None)
        if isinstance(page_usage, Usage):
            usage.add(page_usage)
            print(
                f"page {context['page']} tokens: input={page_usage.input_tokens}, "
                f"output={page_usage.output_tokens}, total={page_usage.total_tokens}",
                flush=True,
            )
        representation = None
        if represent is not None:
            representation_result = represent(context)
            representation = _validate_page_representation_response(representation_result)
            page_representation_usage = representation_result.get("_token_usage")
            if isinstance(page_representation_usage, Usage):
                representation_usage.add(page_representation_usage)
        yield from _points_for_page(
            doc_id,
            context,
            result,
            headings,
            page_representation=representation,
        )
    print(
        f"document {doc_id} VLM tokens: requests={usage.requests}, input={usage.input_tokens}, "
        f"output={usage.output_tokens}, total={usage.total_tokens}",
        flush=True,
    )
    if represent is not None:
        print(
            f"document {doc_id} page representation tokens: "
            f"requests={representation_usage.requests}, input={representation_usage.input_tokens}, "
            f"output={representation_usage.output_tokens}, total={representation_usage.total_tokens}",
            flush=True,
        )


def iter_mineru_points(document: Path) -> Iterator[dict[str, Any]]:
    doc_id, records = _page_records(document)
    headings: dict[int, str] = {}
    for record in records:
        page = record["page"]
        for block_index, block in enumerate(record["blocks"]):
            block_type, content = block.get("type"), block.get("content")
            if not isinstance(block_type, str) or not isinstance(content, dict):
                raise ValueError(f"invalid block on page {page}")
            if block_type == "title":
                level, title = content.get("level"), _field_text(content, "title_content")
                if not isinstance(level, int) or level < 1:
                    raise ValueError(f"invalid title on page {page}")
                if title:
                    for old_level in [old for old in headings if old >= level]:
                        del headings[old_level]
                    headings[level] = title
                continue
            if block_type in SKIP_TYPES:
                continue
            caption = _field_text(content, f"{block_type}_caption")
            footnote = _field_text(content, f"{block_type}_footnote")
            body = _body_text(block_type, content) if block_type not in VISUAL_TYPES else caption
            if not body:
                continue
            point = {
                "doc_id": doc_id,
                "chunk_id": f"page_{page:04d}_block_{block_index:04d}",
                "content_type": block_type,
                "text": body,
                "embedding_text": _embedding_text(
                    headings, body, "" if block_type in VISUAL_TYPES else caption, footnote
                ),
                "meta_info": {"page": page, "related_to_next_page": False},
            }
            point.update(_typed_payload(block_type, content, body))
            yield point


def write_points(
    document: Path,
    output: Path,
    *,
    analyze: Callable[[dict[str, Any]], dict[str, Any]] = analyze_page,
    represent: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> int:
    points = list(iter_points(document, analyze=analyze, represent=represent))
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_points_atomic(output, points)
    return len(points)


def _write_points_atomic(output: Path, points: list[dict[str, Any]]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
    ) as target:
        temporary = Path(target.name)
        for point in points:
            target.write(json.dumps(point, ensure_ascii=False, sort_keys=True) + "\n")
    try:
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def _documents(path: Path) -> list[Path]:
    if (path / "_SUCCESS.json").is_file():
        return [path]
    documents = [metadata.parent for metadata in sorted(path.glob("*/_SUCCESS.json"))]
    if not documents:
        raise ValueError(f"no MinerU document metadata found under {path}")
    return documents


def _document_page_count(document: Path) -> int:
    metadata = _json(document / "_SUCCESS.json")
    page_count = metadata.get("page_count")
    if not isinstance(page_count, int) or page_count <= 0:
        raise ValueError(f"invalid page_count in {document / '_SUCCESS.json'}")
    return page_count


def _document_points(
    documents: list[Path],
    represent: Callable[[dict[str, Any]], dict[str, Any]] | None,
    workers: int,
) -> list[dict[str, Any]]:
    if workers <= 1 or len(documents) == 1:
        return [
            point
            for document in documents
            for point in iter_points(document, represent=represent)
        ]
    submitted = sorted(range(len(documents)), key=lambda index: -_document_page_count(documents[index]))
    collected: dict[int, list[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                lambda document=documents[index]: list(
                    iter_points(document, represent=represent)
                )
            ): index
            for index in submitted
        }
        try:
            for future in as_completed(futures):
                collected[futures[future]] = future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return [point for index in range(len(documents)) for point in collected[index]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="MinerU document directory or documents root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="documents processed in parallel; pages inside a document always stay ordered",
    )
    parser.add_argument(
        "--page-representation",
        action="store_true",
        help="add one Qwen3.6 page-level retrieval point per physical page",
    )
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    _load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    represent = analyze_page_representation if args.page_representation else None
    documents = _documents(args.input)
    print(f"preparing {len(documents)} document(s) with {args.workers} worker(s)", flush=True)
    points = _document_points(documents, represent, args.workers)
    keys = [(point["doc_id"], point["chunk_id"]) for point in points]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate document point IDs")
    _write_points_atomic(args.output, points)
    print(f"wrote {len(points)} points to {args.output}")


if __name__ == "__main__":
    main()

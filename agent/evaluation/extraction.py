from __future__ import annotations

import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..prompt_utils import disable_thinking_body

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
MMLONGBENCH_PROMPT = PROMPT_DIR / "mmlongbench_answer_extraction.md"
LONGDOCURL_PROMPT = PROMPT_DIR / "longdocurl_answer_extraction.md"

EXTRACTOR_TIMEOUT_SECONDS = 120.0
EXTRACTOR_MAX_ATTEMPTS = 3

LONGDOCURL_SYSTEM_PROMPT = (
    "You are an expert in visual document question-answering, "
    "please answer our questions based on the given images.\n"
)

FAIL_TO_EXTRACT = "Fail to extract"
DEFAULT_ANSWER_FORMAT = "None"

def extractor_credentials() -> tuple[str, str]:
    """读取答案抽取服务的独立凭据；输入为当前进程环境，输出为 key 和端点。"""
    api_key = os.getenv("EXTRACTOR_API_KEY", "").strip()
    base_url = os.getenv("EXTRACTOR_BASE_URL", "").strip()
    missing = [
        name
        for name, value in (
            ("EXTRACTOR_API_KEY", api_key),
            ("EXTRACTOR_BASE_URL", base_url),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "answer extractor configuration is incomplete: set " + ", ".join(missing)
        )
    return api_key, base_url

def extractor_client(**kwargs: Any) -> Any:
    """创建答案抽取 OpenAI-compatible 客户端；输入为客户端参数，输出为客户端实例。"""
    from openai import OpenAI

    api_key, base_url = extractor_credentials()
    return OpenAI(api_key=api_key, **({"base_url": base_url} if base_url else {}), **kwargs)

def extractor_model() -> str:
    """读取显式答案抽取模型名；输入为当前环境，输出为非空模型名。"""
    model = os.getenv("EXTRACTOR_MODEL", "").strip()
    if not model:
        raise RuntimeError("answer extractor configuration is incomplete: set EXTRACTOR_MODEL")
    return model

@lru_cache(maxsize=2)
def extraction_prompt(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")

def mmlongbench_messages(question: str, analysis: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": extraction_prompt(str(MMLONGBENCH_PROMPT))},
        {
            "role": "assistant",
            "content": f"\n\nQuestion:{question}\nAnalysis:{analysis}\n",
        },
    ]

def longdocurl_messages(question: str, analysis: str) -> list[dict[str, str]]:
    content = (
        f"{LONGDOCURL_SYSTEM_PROMPT}"
        f"{extraction_prompt(str(LONGDOCURL_PROMPT))}\n"
        f"Question: {question}\nAnalysis: {analysis}"
    )
    return [{"role": "user", "content": content}]

def _chat(
    messages: list[dict[str, str]],
    *,
    model: str,
    disable_thinking: bool,
) -> tuple[str, str]:
    client = extractor_client(timeout=EXTRACTOR_TIMEOUT_SECONDS, max_retries=0)
    last_error: Exception | None = None
    for attempt in range(1, EXTRACTOR_MAX_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=512,
                top_p=1,
                frequency_penalty=0,
                presence_penalty=0,
                extra_body=(
                    # 参数格式由 AGENT_THINKING_BODY_STYLE 指定，与 Agent 主流程共用同一配置
                    disable_thinking_body() if disable_thinking else None
                ),
            )
            return response.choices[0].message.content or "", response.model
        except Exception as error:
            last_error = error
            if attempt < EXTRACTOR_MAX_ATTEMPTS:
                time.sleep(attempt * 2)
    raise RuntimeError(f"answer extraction failed: {last_error!r}")

def parse_mmlongbench_extraction(text: str) -> tuple[str, str]:
    answer_match = re.search(r"Extracted answer:\s*(.*?)(?:\n|$)", text, re.IGNORECASE)
    format_match = re.search(r"Answer format:\s*(.*?)(?:\n|$)", text, re.IGNORECASE)
    return (
        answer_match.group(1).strip() if answer_match else text.strip(),
        format_match.group(1).strip() if format_match else "",
    )

def parse_longdocurl_extraction(raw: str) -> tuple[str, str]:
    answer = re.findall(r"<concise_answer>(.*?)</concise_answer>", raw, re.DOTALL)
    answer_format = re.findall(r"<answer_format>(.*?)</answer_format>", raw, re.DOTALL)
    if not answer or not answer_format:
        return FAIL_TO_EXTRACT, DEFAULT_ANSWER_FORMAT
    return answer[0], answer_format[0]

def extract_mmlongbench(
    record: dict[str, Any], *, model: str | None = None, disable_thinking: bool = False
) -> dict[str, Any]:
    sample = record.get("sample", record)
    raw, served_model = _chat(
        mmlongbench_messages(sample["question"], record["reviewer_response"]),
        model=model or extractor_model(),
        disable_thinking=disable_thinking,
    )
    answer, answer_format = parse_mmlongbench_extraction(raw)
    return {
        "extracted_answer": answer,
        "extracted_answer_format": answer_format,
        "extractor_raw_response": raw,
        "extractor_model": served_model,
    }

def extract_longdocurl(
    record: dict[str, Any], *, model: str | None = None, disable_thinking: bool = False
) -> dict[str, Any]:
    sample = record.get("sample", record)
    raw, served_model = _chat(
        longdocurl_messages(sample["question"], record["reviewer_response"]),
        model=model or extractor_model(),
        disable_thinking=disable_thinking,
    )
    answer, answer_format = parse_longdocurl_extraction(raw)
    return {
        "extracted_answer": answer,
        "extracted_answer_format": answer_format,
        "extractor_raw_response": raw,
        "extractor_model": served_model,
    }

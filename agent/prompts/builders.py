
import json
from typing import Any

from ._common import _multimodal_prompt, _text_prompt
from .direct import AGENT_PROMPT
from .preprocessing import PREPARE_PAGES_PROMPT
from .representation import PAGE_REPRESENTATION_PROMPT

def direct_agent_user_prompt(question: str, max_searches: int) -> str:
    return _text_prompt(
        AGENT_PROMPT,
        question_json=json.dumps(question, ensure_ascii=False),
        max_searches=max_searches,
    )

def prepare_pages_user_prompt(inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _multimodal_prompt(PREPARE_PAGES_PROMPT, "preprocess_inputs", inputs)

def page_representation_user_prompt(page_image: dict[str, Any]) -> list[dict[str, Any]]:
    return _multimodal_prompt(PAGE_REPRESENTATION_PROMPT, "page_image", [page_image])

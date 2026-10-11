
from string import Template
from typing import Any

def _text_prompt(template: Template, **values: object) -> str:
    return template.substitute(values)

def _multimodal_prompt(
    template: Template, slot: str, blocks: list[dict[str, Any]], **values: object
) -> list[dict[str, Any]]:
    marker = f"${slot}"
    if template.template.count(marker) != 1:
        raise ValueError(f"prompt template must contain exactly one {marker} slot")
    before, _, after = template.template.partition(marker)
    return [
        {"type": "text", "text": Template(before).substitute(values)},
        *blocks,
        {"type": "text", "text": Template(after).substitute(values)},
    ]

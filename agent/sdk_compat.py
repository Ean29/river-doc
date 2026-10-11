from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_patched = False


def ensure_tool_image_output_supported() -> None:
    global _patched
    if _patched:
        return
    from agents.models.chatcmpl_converter import Converter

    original = Converter.items_to_messages.__func__

    def items_to_messages_preserving_images(cls, *args, **kwargs):
        kwargs.setdefault("preserve_tool_output_all_content", True)
        return original(cls, *args, **kwargs)

    Converter.items_to_messages = classmethod(items_to_messages_preserving_images)
    _patched = True
    logger.debug("patched Converter.items_to_messages: preserve_tool_output_all_content=True")


ensure_tool_image_output_supported()
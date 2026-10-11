
from __future__ import annotations

import os


# 关闭思考模式的 extra_body 参数格式因服务而异：有的服务（如 SiliconFlow）用顶层
# enable_thinking，vLLM 系服务用 chat_template_kwargs.enable_thinking。无法从 base_url
# 可靠区分，因此由 AGENT_THINKING_BODY_STYLE 显式指定，避免在代码里硬编码平台域名。
# 未设置时默认 vLLM 风格，保持本地部署的既有行为。
def disable_thinking_body() -> dict[str, object]:
    style = os.getenv("AGENT_THINKING_BODY_STYLE", "").strip().lower()
    if style == "flat":
        return {"enable_thinking": False}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def thinking_disabled() -> bool:
    return os.getenv("AGENT_DISABLE_THINKING", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
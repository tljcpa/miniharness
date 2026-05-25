"""Provider 包导出。

只暴露调用方真正需要的：base 数据类 + 3 个 Provider 实现 + make_provider 工厂。
"""

from __future__ import annotations

from typing import Any

from miniharness.providers.anthropic import AnthropicProvider
from miniharness.providers.base import (
    ChatResponse,
    ContentBlock,
    Message,
    Provider,
    ToolCall,
    ToolDef,
    ToolResult,
    Usage,
)
from miniharness.providers.mock import MockProvider
from miniharness.providers.openai_compat import OpenAICompatProvider

# OpenAI 兼容厂商的默认 base_url。
# 当 make_provider 调用时如果调用方没显式传 base_url，使用这里的默认值。
_OPENAI_COMPAT_BASE_URLS: dict[str, str] = {
    "deepseek": "https://api.deepseek.com/v1",
    "kimi": "https://api.moonshot.cn/v1",
    "glm": "https://open.bigmodel.cn/api/paas/v4",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
}


def make_provider(provider_name: str, **kwargs: Any) -> Provider:
    """根据 provider_name 字符串构造一个 Provider。

    支持的 provider_name：
    - "deepseek" / "kimi" / "glm" / "qwen" → OpenAICompatProvider（带各自默认 base_url）
    - "anthropic" → AnthropicProvider
    - "mock" → MockProvider

    其余 kwargs 直接转交给对应 Provider 的 __init__。
    显式传入的 base_url / name 会覆盖默认值。
    """
    key = provider_name.lower()

    if key == "mock":
        # mock 不需要 key pool
        kwargs.pop("extra_api_keys", None)
        # script 是 MockProvider 唯一必传字段；调用方若未提供，给空 list（永远走兜底）
        if "script" not in kwargs:
            kwargs["script"] = []
        return MockProvider(**kwargs)

    if key == "anthropic":
        # AnthropicProvider v0.01 暂不支持 key pool，静默丢弃以保持调用方一致
        kwargs.pop("extra_api_keys", None)
        return AnthropicProvider(**kwargs)

    if key in _OPENAI_COMPAT_BASE_URLS:
        # 默认 base_url 来自表，但允许调用方显式覆盖
        kwargs.setdefault("base_url", _OPENAI_COMPAT_BASE_URLS[key])
        # name 默认用 provider_name，便于 trace 看出是哪个厂商
        kwargs.setdefault("name", key)
        return OpenAICompatProvider(**kwargs)

    raise ValueError(
        f"Unknown provider_name: {provider_name!r}. "
        f"Expected one of: deepseek, kimi, glm, qwen, anthropic, mock."
    )


__all__ = [
    # 数据类
    "ChatResponse",
    "ContentBlock",
    "Message",
    "Provider",
    "ToolCall",
    "ToolDef",
    "ToolResult",
    "Usage",
    # Provider 实现
    "AnthropicProvider",
    "MockProvider",
    "OpenAICompatProvider",
    # 工厂
    "make_provider",
]

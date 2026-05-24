"""Anthropic 原生 Provider。

和 OpenAI 兼容协议的最大区别：
- system 不放在 messages 里，是 messages.create 的独立参数
- assistant 含 tool_use 用 content blocks 数组承载，不像 OpenAI 那样并列 tool_calls
- tool_result 不是独立的 role=tool 消息，而是塞在 user role 的 content blocks 里
- tools schema 用 {name, description, input_schema}，没有外层 "type": "function" 包装
"""

from __future__ import annotations

from typing import Any

import anthropic

from miniharness.providers.base import (
    ChatResponse,
    Message,
    ToolCall,
    ToolDef,
    Usage,
)

# Anthropic 不传 max_tokens 会报错，给一个保守默认值
_DEFAULT_MAX_TOKENS = 4096


def _tooldef_to_anthropic(tool: ToolDef | dict[str, Any]) -> dict[str, Any]:
    """ToolDef → Anthropic tool schema。"""
    if isinstance(tool, dict):
        # 允许外部直接传 Anthropic 风格的 dict
        return tool
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.parameters,
    }


def _messages_to_anthropic(messages: list[Message]) -> list[dict[str, Any]]:
    """把 internal messages 转成 Anthropic 的 messages 列表。

    规则：
    - tool 角色消息 → user 角色 + content block tool_result
    - assistant 含 list[ContentBlock] → 转成 Anthropic 的 content blocks 数组
    - 其他文本消息 → 直接 role + str content
    - system 消息不应该出现在这里（应该被 chat() 提前取走作为 system 参数）；
      为了健壮，若出现就忽略
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            # Anthropic 把 system 当独立参数；这里跳过
            continue

        if msg.role == "tool":
            # 转成 user role，content 是单 tool_result block
            content_text = msg.content if isinstance(msg.content, str) else ""
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg.tool_call_id or "",
                            "content": content_text,
                        }
                    ],
                }
            )
            continue

        if msg.role == "assistant" and isinstance(msg.content, list):
            # assistant 含 tool_use：转成 Anthropic content blocks 数组
            blocks: list[dict[str, Any]] = []
            for block in msg.content:
                if block.type == "text" and block.text is not None:
                    blocks.append({"type": "text", "text": block.text})
                elif block.type == "tool_use" and block.tool_call is not None:
                    tc = block.tool_call
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                # 不应出现 tool_result，忽略
            out.append({"role": "assistant", "content": blocks})
            continue

        # 普通 user / assistant 文本消息
        content_text = msg.content if isinstance(msg.content, str) else ""
        out.append({"role": msg.role, "content": content_text})

    return out


def _normalize_stop_reason(stop_reason: str | None) -> str:
    """Anthropic 的 stop_reason 映射到我们的四档。"""
    if stop_reason == "tool_use":
        return "tool_use"
    if stop_reason == "end_turn":
        return "end_turn"
    if stop_reason == "max_tokens":
        return "max_tokens"
    # stop_sequence 也算正常结束
    if stop_reason == "stop_sequence":
        return "end_turn"
    return "error"


class AnthropicProvider:
    """Anthropic 原生 Provider。"""

    def __init__(
        self,
        api_key: str,
        model: str,
        name: str = "anthropic",
    ) -> None:
        self.name = name
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key)

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolDef] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        # 1. 转 messages
        anthropic_messages = _messages_to_anthropic(messages)

        # 2. 拼请求体
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": anthropic_messages,
            # max_tokens 是 Anthropic 必传字段
            "max_tokens": kwargs.pop("max_tokens", _DEFAULT_MAX_TOKENS),
        }
        if system is not None:
            request_kwargs["system"] = system
        if tools:
            request_kwargs["tools"] = [_tooldef_to_anthropic(t) for t in tools]

        # 透传 temperature 等其他参数
        request_kwargs.update(kwargs)

        # 3. 调用
        response = self.client.messages.create(**request_kwargs)

        # 4. 解析返回的 content blocks
        text_parts: list[str] = []
        tool_calls_out: list[ToolCall] = []
        for block in response.content:
            # block 是 SDK 的对象，type 是 attribute
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(getattr(block, "text", "") or "")
            elif btype == "tool_use":
                tool_calls_out.append(
                    ToolCall(
                        id=getattr(block, "id", ""),
                        name=getattr(block, "name", ""),
                        # input 已经是 dict，不需要再 parse
                        arguments=getattr(block, "input", {}) or {},
                    )
                )

        stop_reason = _normalize_stop_reason(response.stop_reason)

        # 5. usage
        usage = Usage()
        if response.usage is not None:
            u = response.usage
            usage.prompt_tokens = getattr(u, "input_tokens", 0) or 0
            usage.completion_tokens = getattr(u, "output_tokens", 0) or 0
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
            # Anthropic 的 prompt cache 字段
            cache_read = getattr(u, "cache_read_input_tokens", None)
            cache_creation = getattr(u, "cache_creation_input_tokens", None)
            if cache_read is not None:
                usage.cache_read_tokens = cache_read
            if cache_creation is not None:
                usage.cache_write_tokens = cache_creation

        # 6. raw
        raw_dict: dict[str, Any] | None = None
        try:
            raw_dict = response.model_dump()
        except Exception:
            raw_dict = None

        return ChatResponse(
            text="".join(text_parts),
            tool_calls=tool_calls_out,
            stop_reason=stop_reason,  # type: ignore[arg-type]
            usage=usage,
            raw=raw_dict,
        )

"""OpenAI 兼容协议 Provider。

适用于 OpenAI 官方 API、DeepSeek、Kimi（Moonshot）、GLM（智谱）、Qwen（DashScope 兼容模式）等
所有「假装自己是 OpenAI」的厂商。

核心职责：
- 正向：把 internal Message / ToolDef → OpenAI chat.completions 请求体
- 反向：把 OpenAI response → ChatResponse
- 把 finish_reason、usage 字段都 normalize 到 base.py 定义的口径上。
"""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from miniharness.providers.base import (
    ChatResponse,
    ContentBlock,
    Message,
    ToolCall,
    ToolDef,
    Usage,
)


def _tooldef_to_openai(tool: ToolDef | dict[str, Any]) -> dict[str, Any]:
    """把 ToolDef 转成 OpenAI function-calling 的 schema。
    如果传入已经是 dict（外部直接给 OpenAI 格式），直接透传。"""
    # 已经是 dict 直接返回，方便调用方自己拼好 schema 时不被转两次
    if isinstance(tool, dict):
        return tool
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _message_to_openai(msg: Message) -> dict[str, Any]:
    """把 internal Message 转成 OpenAI message dict。

    特殊处理：
    - tool 角色：用 {"role": "tool", "tool_call_id": ..., "content": ...}
    - assistant 含 tool_use 块（list[ContentBlock]）：拆出文本和 tool_calls 数组
    - 其他：直接把 content 当字符串塞进去
    """
    # tool 角色：必须配 tool_call_id（base.py 约定）
    if msg.role == "tool":
        # 防御：content 不是 str 时强转
        content_text = msg.content if isinstance(msg.content, str) else ""
        return {
            "role": "tool",
            "tool_call_id": msg.tool_call_id or "",
            "content": content_text,
        }

    # assistant 且 content 是 list[ContentBlock]：含 tool_use 的情况
    if msg.role == "assistant" and isinstance(msg.content, list):
        text_parts: list[str] = []
        tool_calls_payload: list[dict[str, Any]] = []
        for block in msg.content:
            if block.type == "text" and block.text is not None:
                text_parts.append(block.text)
            elif block.type == "tool_use" and block.tool_call is not None:
                tc = block.tool_call
                tool_calls_payload.append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            # OpenAI 要求 arguments 是 JSON 字符串
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                )
            # tool_result 不应该出现在 assistant 消息里，忽略

        out: dict[str, Any] = {"role": "assistant"}
        # OpenAI 允许 content 为空字符串或 null，但有 tool_calls 时常见做法是放空字符串
        if text_parts:
            out["content"] = "".join(text_parts)
        else:
            out["content"] = ""
        if tool_calls_payload:
            out["tool_calls"] = tool_calls_payload
        return out

    # 普通 system / user / assistant 文本消息
    content_text = msg.content if isinstance(msg.content, str) else ""
    return {"role": msg.role, "content": content_text}


def _normalize_stop_reason(
    finish_reason: str | None,
) -> str:
    """把 OpenAI 的 finish_reason 映射到我们的四档枚举。"""
    if finish_reason == "tool_calls":
        return "tool_use"
    if finish_reason == "stop":
        return "end_turn"
    if finish_reason == "length":
        return "max_tokens"
    return "error"


class OpenAICompatProvider:
    """OpenAI 兼容协议 Provider。鸭子类型实现 Provider Protocol。"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        name: str = "openai",
    ) -> None:
        self.name = name
        self.model = model
        # 直接用官方 SDK，base_url 让它指向任何兼容厂商
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolDef] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        # 1. 拼 OpenAI 风格的 messages 列表
        openai_messages: list[dict[str, Any]] = []
        # system 作为第一条 role=system 的消息
        if system is not None:
            openai_messages.append({"role": "system", "content": system})
        for m in messages:
            openai_messages.append(_message_to_openai(m))

        # 2. 拼 tools（如果有）
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": openai_messages,
        }
        if tools:
            request_kwargs["tools"] = [_tooldef_to_openai(t) for t in tools]

        # 3. 透传 kwargs（temperature / max_tokens / 等）
        request_kwargs.update(kwargs)

        # 4. 发起请求
        response = self.client.chat.completions.create(**request_kwargs)

        # 5. 解析返回
        choice = response.choices[0]
        msg = choice.message

        text = msg.content or ""

        tool_calls_out: list[ToolCall] = []
        # 注意：msg.tool_calls 可能是 None 或空 list
        raw_tool_calls = getattr(msg, "tool_calls", None) or []
        for tc in raw_tool_calls:
            # arguments 是字符串，需要 parse 成 dict
            args_str = tc.function.arguments or "{}"
            try:
                args_dict = json.loads(args_str)
            except json.JSONDecodeError:
                # 模型偶尔会吐非法 JSON，留下原始字符串作为单字段，便于排错
                args_dict = {"_raw": args_str}
            tool_calls_out.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args_dict,
                )
            )

        stop_reason = _normalize_stop_reason(choice.finish_reason)

        # 6. usage 字段映射
        usage = Usage()
        if response.usage is not None:
            u = response.usage
            usage.prompt_tokens = getattr(u, "prompt_tokens", 0) or 0
            usage.completion_tokens = getattr(u, "completion_tokens", 0) or 0
            usage.total_tokens = getattr(u, "total_tokens", 0) or 0
            # DeepSeek 等厂商扩展字段：prompt_cache_hit_tokens / prompt_cache_miss_tokens
            cache_hit = getattr(u, "prompt_cache_hit_tokens", None)
            if cache_hit is not None:
                usage.cache_read_tokens = cache_hit

        # 7. raw 留一份原始数据用于 trace
        raw_dict: dict[str, Any] | None = None
        try:
            # pydantic v2 模型有 model_dump；OpenAI SDK 用的 pydantic-ish 对象有 model_dump
            raw_dict = response.model_dump()
        except Exception:
            raw_dict = None

        # 防御：text 和 tool_calls 都为空时 stop_reason 仍要可解释
        # 这里不做额外加工，trust finish_reason 的归一化结果
        _ = ContentBlock  # 显式引用以避免静态检查误报未使用（实际类型给 base.py 用）

        return ChatResponse(
            text=text,
            tool_calls=tool_calls_out,
            stop_reason=stop_reason,  # type: ignore[arg-type]
            usage=usage,
            raw=raw_dict,
        )

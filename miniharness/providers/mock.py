"""Mock Provider。

用途：
- 单元测试时不依赖真实 API。
- 早期 demo / E2E 调试在没有 API key 的情况下也能跑通 Agent Loop。

设计思路：
- 由调用方预置一个 ChatResponse 列表（script），每次 chat() 弹一个。
- script 耗尽后退化为「空话」回复，不抛异常——这样测试代码若多调一次也不会炸。
- 记录每次调用的 messages / tools 数量到 self.call_log，便于断言。
"""

from __future__ import annotations

from typing import Any

from miniharness.providers.base import (
    ChatResponse,
    Message,
    ToolDef,
)


class MockProvider:
    """模拟 Provider。鸭子类型实现 Provider Protocol。"""

    def __init__(
        self,
        script: list[ChatResponse],
        name: str = "mock",
        model: str = "mock-1",
    ) -> None:
        # 复制一份，避免外部修改影响内部状态
        self.script: list[ChatResponse] = list(script)
        self.name = name
        self.model = model
        # 当前已经吐出的 response 计数
        self._cursor: int = 0
        # 调用日志，便于测试断言每一轮的 messages / tools 形态
        self.call_log: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolDef] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        # 记录这次调用的 messages 数和 tool 数（None 视作 0）
        tool_count = 0
        if tools is not None:
            tool_count = len(tools)
        self.call_log.append(
            {
                "messages_count": len(messages),
                "tool_count": tool_count,
                "has_system": system is not None,
            }
        )

        # script 耗尽：返回一个安全的兜底回复，不抛异常
        if self._cursor >= len(self.script):
            return ChatResponse(
                text="(script exhausted)",
                stop_reason="end_turn",
            )

        # 弹出下一个预置 response
        resp = self.script[self._cursor]
        self._cursor += 1
        return resp

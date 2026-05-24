"""Provider 抽象层。

设计目标：让 OpenAI 兼容 API（DeepSeek/Kimi/GLM/Qwen）和 Anthropic 原生 API 在 Agent Loop
里看起来一样。所有跨厂商差异都被 normalize 到这里定义的数据类。

刻意保持简单——只覆盖 Coding Agent 真正用到的字段。流式输出、多模态、prompt cache 等
等到 ablation 需要时再补。
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """模型决定调用一个工具的请求。"""

    id: str
    """工具调用 ID。用于把 tool_result 绑回这次调用。
    OpenAI 风格用 tool_call_id；XML 风格我们自己生成。"""

    name: str
    """工具名。"""

    arguments: dict[str, Any]
    """工具入参。已解析为 dict，调用方不需要再 json.loads。"""


class ToolResult(BaseModel):
    """工具执行后返还给模型的结果。"""

    tool_call_id: str
    content: str
    """工具输出文本。约定：全部以字符串呈现给模型，结构化数据自行序列化。"""

    is_error: bool = False


class ContentBlock(BaseModel):
    """消息内容块。多数情况下消息是纯文本，但 Anthropic 的 assistant 消息可能含 tool_use 块。
    我们用 type 字段区分。"""

    type: Literal["text", "tool_use", "tool_result"]
    text: str | None = None
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None


class Message(BaseModel):
    """对话消息。"""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[ContentBlock]
    """绝大多数消息是 str。assistant 在含 tool_calls 时用 list[ContentBlock]。
    tool role 的消息总是 str（约定 = 单条 tool_result 的内容）。"""

    # 给 tool 角色的消息用，承载它对应哪次 tool_call
    tool_call_id: str | None = None


class ToolDef(BaseModel):
    """工具定义（给模型看的元信息）。结构刻意贴合 OpenAI function-calling schema，
    其它格式（Anthropic、XML、prompt）由 ToolFormat 策略层做翻译。"""

    name: str
    description: str
    parameters: dict[str, Any]
    """JSON Schema 描述参数。"""


class Usage(BaseModel):
    """token 用量。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    # 可选：prompt cache 命中量。各厂商字段名不一，统一塞这里。
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class ChatResponse(BaseModel):
    """模型一次响应的 normalized 表示。"""

    text: str = ""
    """模型输出的纯文本部分（thinking / 自然语言回复）。"""

    tool_calls: list[ToolCall] = Field(default_factory=list)
    """模型决定调用的工具。空 = 模型只说话不动手。"""

    stop_reason: Literal["end_turn", "tool_use", "max_tokens", "error"] = "end_turn"

    usage: Usage = Field(default_factory=Usage)

    raw: dict[str, Any] | None = None
    """原始 provider 返回，用于调试与 trace 写入。"""


class Provider(Protocol):
    """所有 Provider 必须实现的接口。

    刻意采用 Protocol 而非 ABC——这样 mock 测试不需要继承基类，鸭子类型即可。
    """

    name: str
    """Provider 标识，写进 trace。"""

    model: str
    """当前选用的模型名。"""

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolDef] | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse: ...

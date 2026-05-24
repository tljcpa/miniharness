"""native_json 格式：直接用 Provider 的原生 function-calling 通道。

这是 OpenAI 系（DeepSeek/Kimi/GLM/Qwen）的"标准答案"路径。Provider 已经做完了
schema 注入和 tool_calls 解析，本格式只做透传。
"""

from __future__ import annotations

from miniharness.providers.base import ChatResponse, ToolCall, ToolDef


class JSONToolFormat:
    """OpenAI function-calling 风格的 tool 协议。"""

    # name 作为类属性而非实例属性即可——所有实例共享，不会被改写。
    name: str = "native_json"

    def render_tools(self, tools: list[ToolDef]) -> list[dict] | None:
        """把每个 ToolDef 翻译成 OpenAI function 对象。

        结构必须严格遵守 OpenAI 规范：
        {"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}
        DeepSeek/Kimi/GLM/Qwen 在 OpenAI 兼容层都接受这套 schema。
        """
        # 空工具列表也返回 [] 而非 None——None 在 Provider 层是"完全不传 tools"的信号，
        # 二者语义不同。这里既然格式是 native_json，就明确表示"我接管 tools 字段"。
        result: list[dict] = []
        for tool in tools:
            result.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
            )
        return result

    def inject_system(self, system: str, tools: list[ToolDef]) -> str:
        """不注入。原生通道下，工具描述通过 tools= 参数走 Provider 协议。

        如果在这里重复注入，会出现工具说明在 system prompt 和 tools schema 里
        各出现一次，反而干扰模型。
        """
        return system

    def parse_response(self, response: ChatResponse) -> tuple[str, list[ToolCall]]:
        """直接读 Provider 已经解析好的 tool_calls。"""
        # response.text 已经是去除了 tool_call 块之后的纯文本部分（由 Provider 负责）。
        return response.text, list(response.tool_calls)

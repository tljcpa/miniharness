"""XML 格式：Claude Code 风格的 <tool_use> 标签协议。

适用场景：
- 模型不支持原生 function calling（比如某些本地部署的开源模型）
- 想跨厂商做严格对照实验（消除 Provider 自带 schema 注入的差异）
- 对模型的 instruction-following 能力做压测

调用语法（模型必须按此输出）：
    <tool_use>
      <name>read_file</name>
      <arguments>{"path": "src/main.py"}</arguments>
    </tool_use>

容错策略：
- arguments 不是合法 JSON 时，仍然产生 ToolCall（arguments=空 dict），
  让 Agent Loop 把"参数解析失败"反馈给模型，由模型自我修复。这比直接
  抛异常更符合 agent 的容错精神。
"""

from __future__ import annotations

import json
import re
import uuid

from miniharness.providers.base import ChatResponse, ToolCall, ToolDef


# 正则解释：
# - re.DOTALL 让 . 匹配换行（参数可能是多行 JSON）
# - 非贪婪 .*? 避免相邻两个 tool_use 块被吞成一个
# - name 和 arguments 都做单独的捕获组
_TOOL_USE_RE = re.compile(
    r"<tool_use>\s*"
    r"<name>\s*(?P<name>.*?)\s*</name>\s*"
    r"<arguments>\s*(?P<args>.*?)\s*</arguments>\s*"
    r"</tool_use>",
    re.DOTALL,
)


class XMLToolFormat:
    """Claude Code 风格的 XML 工具协议。"""

    name: str = "xml"

    def render_tools(self, tools: list[ToolDef]) -> list[dict] | None:
        """不走 Provider 原生 tool 通道。工具描述通过 inject_system 走文本注入。"""
        return None

    def inject_system(self, system: str, tools: list[ToolDef]) -> str:
        """在 system 末尾追加：工具列表 + 调用语法说明。

        工具描述每条独立成块，参数 schema 以 JSON 字符串呈现——
        模型对 JSON 比对自定义伪语法更熟悉。
        """
        # 没工具时，直接返回原 system。免得给模型一句"你有以下工具：（空）"造成迷惑。
        if not tools:
            return system

        lines: list[str] = []
        lines.append("")
        lines.append("# Available Tools")
        lines.append("")
        lines.append("You have access to the following tools:")
        lines.append("")
        for tool in tools:
            lines.append(f"## {tool.name}")
            lines.append("")
            lines.append(tool.description)
            lines.append("")
            lines.append("Parameters (JSON Schema):")
            lines.append("```json")
            # indent=2 让 schema 在 system prompt 里可读，代价是多一些 token——
            # 在 XML/prompt 这种本就吃 prompt token 的格式里，可读性优先。
            lines.append(json.dumps(tool.parameters, ensure_ascii=False, indent=2))
            lines.append("```")
            lines.append("")

        lines.append("# Tool Call Syntax")
        lines.append("")
        lines.append("To call a tool, output XML blocks like:")
        lines.append("")
        lines.append("<tool_use>")
        lines.append("  <name>tool_name_here</name>")
        lines.append('  <arguments>{"key": "value"}</arguments>')
        lines.append("</tool_use>")
        lines.append("")
        lines.append(
            "You may output multiple <tool_use> blocks in one response. "
            "The <arguments> content must be a single valid JSON object. "
            "You may also include natural language outside <tool_use> blocks; "
            "such text will be shown to the user."
        )

        # 用换行拼接。如果原 system 末尾已经有换行就不重复添加。
        suffix = "\n".join(lines)
        if system.endswith("\n"):
            return system + suffix
        return system + "\n" + suffix

    def parse_response(self, response: ChatResponse) -> tuple[str, list[ToolCall]]:
        """从 response.text 里解析所有 <tool_use> 块。

        返回值：
        - 第 0 项：剥掉所有 <tool_use> 块之后的纯文本（保留模型的自然语言部分）
        - 第 1 项：解析出的 ToolCall 列表

        注意：即使 Provider 同时返回了 response.tool_calls（理论上 XML 格式下
        Provider 不应该再走原生 tool 通道，但保险起见），这里只信任 response.text
        的 XML 解析结果——格式策略要 self-consistent。
        """
        text = response.text or ""
        calls: list[ToolCall] = []

        for match in _TOOL_USE_RE.finditer(text):
            name = match.group("name").strip()
            args_raw = match.group("args").strip()

            # 解析 arguments JSON。失败时给空 dict 但仍构造 ToolCall——
            # 让 Agent Loop 把"参数无效"作为 ToolResult 错误回给模型。
            try:
                args_obj = json.loads(args_raw)
                if not isinstance(args_obj, dict):
                    # JSON 合法但不是 object（比如是 list / str），也算失败。
                    # Tool 入参的契约就是 dict。
                    args_obj = {}
            except json.JSONDecodeError:
                args_obj = {}

            calls.append(
                ToolCall(
                    # uuid4 短前缀：可读 + 唯一性足够（agent 一轮里 tool_call 数量极有限）
                    id=f"xml_{uuid.uuid4().hex[:12]}",
                    name=name,
                    arguments=args_obj,
                )
            )

        # 用同一个 regex 把所有 tool_use 块从文本里挖掉，留下自然语言部分。
        cleaned_text = _TOOL_USE_RE.sub("", text).strip()

        return cleaned_text, calls

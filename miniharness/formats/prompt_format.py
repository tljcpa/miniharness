"""prompt 格式：最低公分母的纯自然语言协议。

适用场景：
- 模型完全不支持 function calling，也不擅长输出 XML
- 把工具调用协议的"协议复杂度"降到最低，作为 ablation 的对照基线
- 评估"模型纯靠 instruction following 能力调用工具"的下限表现

调用语法（必须每行一条）：
    TOOL_CALL: <tool_name> <json_arguments>

例如：
    TOOL_CALL: read_file {"path": "src/main.py"}

设计取舍：
- 用一行而非多行：解析鲁棒（不需要状态机匹配开闭标签）
- 用前缀 TOOL_CALL: 而非纯 JSON：易于和自然语言区分，正则成本低
- JSON 必须在同一行：避免和模型的自然语言段落混杂引发歧义
"""

from __future__ import annotations

import json
import re
import uuid

from miniharness.providers.base import ChatResponse, ToolCall, ToolDef


# 一行一调用。^ 配合 re.MULTILINE 匹配行首。
# name 用 \S+（任意非空白，工具名约定不含空格）。
# 后面的 JSON 直接吃到行尾——多行 JSON 在本协议下不支持，这是刻意的简化。
_TOOL_CALL_RE = re.compile(
    r"^\s*TOOL_CALL:\s*(?P<name>\S+)\s*(?P<args>\{.*\})\s*$",
    re.MULTILINE,
)


class PromptToolFormat:
    """纯自然语言（行协议）工具调用格式。"""

    name: str = "prompt"

    def render_tools(self, tools: list[ToolDef]) -> list[dict] | None:
        """不走 Provider 原生 tool 通道。"""
        return None

    def inject_system(self, system: str, tools: list[ToolDef]) -> str:
        """在 system 末尾追加：工具列表 + 行协议说明。"""
        if not tools:
            return system

        lines: list[str] = []
        lines.append("")
        lines.append("# Available Tools")
        lines.append("")
        for tool in tools:
            lines.append(f"- {tool.name}: {tool.description}")
            lines.append(
                f"  parameters schema: "
                f"{json.dumps(tool.parameters, ensure_ascii=False)}"
            )

        lines.append("")
        lines.append("# Tool Call Syntax")
        lines.append("")
        lines.append(
            "To call a tool, output exactly one line in this format:"
        )
        lines.append("")
        lines.append("    TOOL_CALL: <tool_name> <json_arguments>")
        lines.append("")
        lines.append('Example: TOOL_CALL: read_file {"path": "src/main.py"}')
        lines.append("")
        lines.append(
            "Rules: the JSON arguments must be on the same line as TOOL_CALL "
            "and must be a single valid JSON object. You may emit multiple "
            "TOOL_CALL lines (one per line). Any other text in your response "
            "is treated as natural-language reply to the user."
        )

        suffix = "\n".join(lines)
        if system.endswith("\n"):
            return system + suffix
        return system + "\n" + suffix

    def parse_response(self, response: ChatResponse) -> tuple[str, list[ToolCall]]:
        """逐行扫描 response.text，匹配 TOOL_CALL: 行协议。"""
        text = response.text or ""
        calls: list[ToolCall] = []

        for match in _TOOL_CALL_RE.finditer(text):
            name = match.group("name").strip()
            args_raw = match.group("args").strip()

            try:
                args_obj = json.loads(args_raw)
                if not isinstance(args_obj, dict):
                    args_obj = {}
            except json.JSONDecodeError:
                args_obj = {}

            calls.append(
                ToolCall(
                    id=f"prompt_{uuid.uuid4().hex[:12]}",
                    name=name,
                    arguments=args_obj,
                )
            )

        # 把所有 TOOL_CALL 行从原文里剔掉，剩下的当自然语言。
        cleaned_text = _TOOL_CALL_RE.sub("", text).strip()

        return cleaned_text, calls

"""finish 工具：Agent 自报"任务完成"。

为什么需要这个工具：
- 没有 finish，Agent Loop 不知道何时停。靠模型说 "我做完了" 的自然语言很难稳定识别。
- 模型 emit 一个明确的 finish tool_call 比解析自然语言可靠得多。
- finish.execute 本身不做任何工程动作，只是回声 summary——真正的"停止"逻辑在
  Agent Loop 里：检测到 finish tool_call 后 break。
"""

from __future__ import annotations

from pathlib import Path

from ..providers.base import ToolResult
from .base import Tool


class FinishTool(Tool):
    """声明任务完成。Agent Loop 检测到调用此工具即退出。"""

    name = "finish"
    description = (
        "当任务已完成（或确认无法继续）时调用此工具，提交最终总结。"
        "调用后 Agent 会立即停止。"
        "summary 应简要说明做了什么、结果如何、如有未完成项也要说明。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": "任务最终总结（做了什么、结果、剩余问题）",
            },
        },
        "required": ["summary"],
    }

    def execute(self, args: dict, workdir: Path) -> ToolResult:
        # workdir 故意不读：finish 不该做副作用
        del workdir
        summary = args.get("summary", "")
        if not summary:
            # 即使 summary 为空也不报错——Agent Loop 仍要据此终止
            summary = "（无总结）"
        return ToolResult(
            tool_call_id="",
            content=f"任务完成，总结：{summary}",
            is_error=False,
        )

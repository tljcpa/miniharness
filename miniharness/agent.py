"""Agent Loop —— 项目的核心 orchestration。

刻意保持薄，让所有 Harness 设计选择都暴露在外部组件：
- Provider 决定"模型怎么说话"
- ToolFormat 决定"工具怎么沟通"
- ToolRegistry 决定"模型能做什么"
- Context 决定"模型记得什么"
- TerminalUI 决定"人看到什么"

Agent 自己只负责把它们串起来 + 跑循环 + 收数据。
这是为了 ablation 设计的——任意一个组件可独立替换，对照实验。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from miniharness.context import Context
from miniharness.providers import (
    Provider,
    ToolCall,
    ToolResult,
)

if TYPE_CHECKING:
    from miniharness.formats import ToolFormat
    from miniharness.tools import ToolRegistry
    from miniharness.ui import TerminalUI


DEFAULT_SYSTEM_PROMPT = """You are a coding agent operating in a sandboxed working directory.

Your job is to complete the user's task by reading files, running commands, and editing code.
You have a set of tools available. Use them.

Rules:
1. Before editing, read the relevant files to understand context.
2. After editing, verify by reading back or running tests.
3. When the task is complete (or you've determined it cannot be completed), call the `finish` tool with a brief summary.
4. Do not invent file paths — list directories first if unsure.
5. Be concise in natural-language replies; the user mainly cares about whether tool calls produced the right outcome.
""".strip()


@dataclass
class AgentRun:
    """一次 Agent.run() 的完整结果。供外部分析、ablation 表格、trace dump 用。"""

    success: bool
    reason: str
    """end_turn | finished | max_iter | provider_error | parse_error"""

    steps: int = 0
    total_tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_summary: str = ""

    # 完整 trace（每一步的 tool calls + results）
    trace: list[dict] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Agent:
    """Agent Loop 主体。

    一次性使用：每个任务 new 一个新 Agent，run() 一次。
    复用对象会有 Context 状态残留——刻意如此（强制每次 run 干净的初始化）。
    """

    def __init__(
        self,
        provider: Provider,
        tools: ToolRegistry,
        tool_format: ToolFormat,
        ui: TerminalUI,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iter: int = 30,
    ):
        self.provider = provider
        self.tools = tools
        self.tool_format = tool_format
        self.ui = ui
        self.system_prompt = system_prompt
        self.max_iter = max_iter
        """硬性上限。超过即终止——防止失控烧 token。
        v0.01 默认 30，ablation 时可调。"""

    def run(self, task: str, workdir: Path) -> AgentRun:
        """跑完一个完整任务。"""
        workdir = Path(workdir).resolve()
        if not workdir.is_dir():
            raise ValueError(f"workdir does not exist or is not a directory: {workdir}")

        self.ui.banner(
            task=task,
            provider=getattr(self.provider, "name", "?"),
            model=getattr(self.provider, "model", "?"),
            tool_format=self.tool_format.name,
        )

        # 初始化 Context
        # 注意：ToolFormat 可能往 system 里注入工具说明（XML/prompt 路径）
        tool_defs = self.tools.list_defs()
        rendered_system = self.tool_format.inject_system(self.system_prompt, tool_defs)
        ctx = Context(system_prompt=rendered_system)
        ctx.add_user(task)

        run = AgentRun(success=False, reason="max_iter")

        for step in range(1, self.max_iter + 1):
            run.steps = step
            self.ui.step_header(step)

            # 1. 让 ToolFormat 渲染 tools（给 Provider 看的格式）
            rendered_tools = self.tool_format.render_tools(tool_defs)

            # 2. 调 Provider
            try:
                response = self.provider.chat(
                    messages=ctx.snapshot(),
                    tools=rendered_tools,
                    system=ctx.system,
                )
            except Exception as exc:
                self.ui.error(f"provider error: {exc}")
                run.reason = "provider_error"
                run.success = False
                return run

            run.prompt_tokens += response.usage.prompt_tokens
            run.completion_tokens += response.usage.completion_tokens

            # 3. 用 ToolFormat 解析响应（统一拿到 text + tool_calls）
            try:
                text, tool_calls = self.tool_format.parse_response(response)
            except Exception as exc:
                self.ui.error(f"parse error: {exc}")
                run.reason = "parse_error"
                run.success = False
                return run

            # 4. 渲染 assistant 文本
            self.ui.assistant_text(text)

            # 5. 没 tool calls = 模型纯文本结束
            if not tool_calls:
                ctx.add_assistant(text)
                run.success = True
                run.reason = "end_turn"
                self._emit_summary(run)
                return run

            # 6. 有 tool calls：先写入 ctx（assistant 消息含 tool_use 块），再执行
            ctx.add_assistant(text, tool_calls=tool_calls)

            results, finish_summary = self._execute_tools(tool_calls, workdir, run)
            ctx.add_tool_results(results)

            run.trace.append(
                {
                    "step": step,
                    "text": text,
                    "tool_calls": [tc.model_dump() for tc in tool_calls],
                    "results": [r.model_dump() for r in results],
                    "usage": response.usage.model_dump(),
                }
            )

            if finish_summary is not None:
                run.success = True
                run.reason = "finished"
                run.finish_summary = finish_summary
                self._emit_summary(run)
                return run

        # 跑满 max_iter
        run.success = False
        run.reason = "max_iter"
        self._emit_summary(run)
        return run

    # ----- 内部辅助 -----

    def _execute_tools(
        self,
        tool_calls: list[ToolCall],
        workdir: Path,
        run: AgentRun,
    ) -> tuple[list[ToolResult], str | None]:
        """执行一批 tool calls。返回 (results, finish_summary_or_None)。

        如果有 finish 调用，finish_summary 是它的 summary 参数；否则 None。
        无论是否 finish，所有 calls 都会产生对应的 ToolResult（保持对话完整）。
        """
        results: list[ToolResult] = []
        finish_summary: str | None = None

        for tc in tool_calls:
            self.ui.tool_call(tc)
            run.total_tool_calls += 1

            if tc.name == "finish":
                summary = ""
                if isinstance(tc.arguments, dict):
                    summary = str(tc.arguments.get("summary", ""))
                finish_summary = summary
                result = ToolResult(
                    tool_call_id=tc.id,
                    content=f"finish acknowledged: {summary}",
                    is_error=False,
                )
            else:
                result = self.tools.execute(
                    tool_call_id=tc.id,
                    name=tc.name,
                    args=tc.arguments,
                    workdir=workdir,
                )

            self.ui.tool_result(result)
            results.append(result)

        return results, finish_summary

    def _emit_summary(self, run: AgentRun) -> None:
        self.ui.summary(
            success=run.success,
            steps=run.steps,
            total_tool_calls=run.total_tool_calls,
            prompt_tokens=run.prompt_tokens,
            completion_tokens=run.completion_tokens,
            reason=run.reason,
        )

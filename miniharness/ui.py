"""终端 UI。

效仿 Claude Code 的视觉语言：分块、彩色、可读。
不做 TUI（textual 那套太重），就是 rich + print。
所有输出走 Console 单例——便于测试时替换成 record=True 的 Console 抓 frame。
"""

from __future__ import annotations

import json

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from miniharness.providers import ToolCall, ToolResult


class TerminalUI:
    """终端输出管家。

    设计原则：
    - 一种事件一种渲染：user_task / assistant_text / tool_call / tool_result / summary
    - 不传 raw 数据给上层组装样式——所有视觉决策在这里
    - 颜色编码：
        user      → cyan
        assistant → magenta
        tool_call → yellow
        tool_ok   → green
        tool_err  → red
        system    → dim
    """

    def __init__(self, console: Console | None = None, verbose: bool = False):
        self.console = console or Console()
        self.verbose = verbose
        """verbose=True 会打印 tool 入参和完整 output；False 会截断"""

    # ----- 任务级 -----

    def banner(self, task: str, provider: str, model: str, tool_format: str) -> None:
        """开场板报。"""
        body = Text()
        body.append("task     ", style="bold dim")
        body.append(f"{task}\n")
        body.append("provider ", style="bold dim")
        body.append(f"{provider}\n", style="cyan")
        body.append("model    ", style="bold dim")
        body.append(f"{model}\n", style="cyan")
        body.append("format   ", style="bold dim")
        body.append(f"{tool_format}", style="cyan")
        self.console.print(Panel(body, title="miniharness", border_style="dim"))

    def step_header(self, step: int) -> None:
        """每一轮 Agent Loop 的分隔。"""
        self.console.rule(f"[dim]step {step}[/dim]", style="dim", align="left")

    # ----- 模型输出 -----

    def assistant_text(self, text: str) -> None:
        """模型的自然语言部分（thinking / explanation）。"""
        if not text or not text.strip():
            return
        # 用 Markdown 渲染——模型常输出 ``` 代码块
        self.console.print(Panel(Markdown(text), border_style="magenta", title="[magenta]assistant[/]", title_align="left"))

    # ----- 工具调用 -----

    def tool_call(self, call: ToolCall) -> None:
        """模型决定调用一个工具。"""
        header = Text()
        header.append("→ ", style="yellow bold")
        header.append(call.name, style="yellow bold")
        header.append(f"  [{call.id[:8]}]", style="dim")
        self.console.print(header)

        if self.verbose:
            args_str = json.dumps(call.arguments, ensure_ascii=False, indent=2)
            self.console.print(Syntax(args_str, "json", theme="ansi_dark", line_numbers=False, background_color="default"))
        else:
            # 紧凑模式：单行 args，截断
            args_str = json.dumps(call.arguments, ensure_ascii=False)
            if len(args_str) > 120:
                args_str = args_str[:117] + "..."
            self.console.print(Text(f"  {args_str}", style="dim"))

    def tool_result(self, result: ToolResult) -> None:
        """工具执行结果。"""
        if result.is_error:
            prefix = Text("✗ ", style="red bold")
            style = "red"
        else:
            prefix = Text("✓ ", style="green bold")
            style = "green"

        # 截断显示，避免巨量 stdout 刷屏
        content = result.content
        if not self.verbose and len(content) > 800:
            content = content[:800] + f"\n... ({len(result.content) - 800} more chars)"

        body = Text(content, style="default")
        self.console.print(prefix + Text(f"[{result.tool_call_id[:8]}]", style="dim"))
        self.console.print(Panel(body, border_style=style, padding=(0, 1)))

    # ----- 汇总 -----

    def summary(
        self,
        *,
        success: bool,
        steps: int,
        total_tool_calls: int,
        prompt_tokens: int,
        completion_tokens: int,
        reason: str = "",
    ) -> None:
        """收尾汇总。"""
        t = Table(show_header=False, box=None, padding=(0, 2))
        t.add_column(style="dim")
        t.add_column()
        t.add_row("status", "[green]success[/]" if success else "[red]failed[/]")
        if reason:
            t.add_row("reason", reason)
        t.add_row("steps", str(steps))
        t.add_row("tool_calls", str(total_tool_calls))
        t.add_row("prompt_tok", f"{prompt_tokens:,}")
        t.add_row("completion_tok", f"{completion_tokens:,}")
        t.add_row("total_tok", f"{prompt_tokens + completion_tokens:,}")
        self.console.print(Panel(t, title="run summary", border_style="dim", title_align="left"))

    # ----- 杂项 -----

    def warn(self, msg: str) -> None:
        self.console.print(Text(f"[warn] {msg}", style="yellow"))

    def error(self, msg: str) -> None:
        self.console.print(Text(f"[error] {msg}", style="red bold"))

    def info(self, msg: str) -> None:
        self.console.print(Text(f"[info] {msg}", style="dim"))

"""Mock end-to-end 测试。

目标：在不依赖任何真实 API 的情况下，验证 Agent Loop 的完整粘合是对的。
覆盖两个 ablation 维度的关键路径：
- native_json 路径：tool_calls 直接从 ChatResponse.tool_calls 走
- prompt 路径：tool_calls 嵌在文本里，PromptToolFormat.parse_response 解出来

测试设计要点：
- 用 MockProvider 预置一个 3 步脚本：read → edit → finish
- 用 tmp_path 隔离文件系统
- 把 TerminalUI 的 console 重定向到 /dev/null，避免 pytest 输出被刷屏
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from rich.console import Console

from miniharness.agent import Agent
from miniharness.formats import get_format
from miniharness.providers import (
    ChatResponse,
    MockProvider,
    ToolCall,
    Usage,
)
from miniharness.tools import build_default_registry
from miniharness.ui import TerminalUI


# --------- 共享的 fixture-like helpers ---------


_INITIAL = "print('hello world')\n"
_OLD = "print('hello world')"
_NEW = "print('hello miniharness')"


def _silent_ui() -> TerminalUI:
    """构造一个不向 stdout 输出的 TerminalUI。
    rich.Console 的 file 参数允许重定向到任意 file-like 对象。"""
    devnull = open(os.devnull, "w")
    console = Console(file=devnull, force_terminal=False, width=80)
    return TerminalUI(console=console)


def _make_hello_file(workdir: Path) -> Path:
    hello = workdir / "hello.py"
    hello.write_text(_INITIAL, encoding="utf-8")
    return hello


# --------- 测试 1：native_json 路径 ---------


def test_mock_native_json_end_to_end(tmp_path: Path) -> None:
    """3 步：read_file → edit_file → finish。验证 success/reason/total_tool_calls
    + 文件内容真的被改了。"""

    hello = _make_hello_file(tmp_path)

    # 构造 3 步 MockProvider script
    script = [
        # step 1: 模型决定先 read
        ChatResponse(
            text="I'll read the file first.",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="read_file",
                    arguments={"path": "hello.py"},
                ),
            ],
            stop_reason="tool_use",
            usage=Usage(prompt_tokens=10, completion_tokens=5),
        ),
        # step 2: 改文件
        ChatResponse(
            text="Now I'll edit it.",
            tool_calls=[
                ToolCall(
                    id="call_2",
                    name="edit_file",
                    arguments={
                        "path": "hello.py",
                        "old_string": _OLD,
                        "new_string": _NEW,
                    },
                ),
            ],
            stop_reason="tool_use",
            usage=Usage(prompt_tokens=20, completion_tokens=8),
        ),
        # step 3: finish
        ChatResponse(
            text="Done.",
            tool_calls=[
                ToolCall(
                    id="call_3",
                    name="finish",
                    arguments={"summary": "modified hello.py as requested"},
                ),
            ],
            stop_reason="tool_use",
            usage=Usage(prompt_tokens=30, completion_tokens=4),
        ),
    ]

    provider = MockProvider(script=script)
    registry = build_default_registry()
    fmt = get_format("native_json")
    ui = _silent_ui()

    agent = Agent(
        provider=provider,
        tools=registry,
        tool_format=fmt,
        ui=ui,
        max_iter=10,
    )
    run = agent.run(task="modify hello.py to print 'hello miniharness'", workdir=tmp_path)

    # 主断言
    assert run.success is True, f"expected success, got reason={run.reason}"
    assert run.reason == "finished", f"expected reason=finished, got {run.reason}"
    assert run.total_tool_calls == 3, f"expected 3 tool calls, got {run.total_tool_calls}"

    # 文件确实被改了
    after = hello.read_text(encoding="utf-8")
    assert _NEW in after, "edit_file 未生效，文件内容未替换"
    assert _OLD not in after, "edit_file 未生效，旧内容仍在"

    # finish summary 被捕获
    assert "modified" in run.finish_summary

    # Provider 被调了 3 次（每步一次）
    assert len(provider.call_log) == 3


# --------- 测试 2：prompt format 路径 ---------


def test_mock_prompt_format_end_to_end(tmp_path: Path) -> None:
    """同样 3 步，但模型用行协议（TOOL_CALL: <name> <json>）输出。
    验证 PromptToolFormat.parse_response 能正确解析并跑通 Agent Loop。"""

    hello = _make_hello_file(tmp_path)

    # 注意：edit_file 的 old_string/new_string 通过 JSON 传递时
    # 单引号在 JSON 里合法，不需要转义。
    args_read = json.dumps({"path": "hello.py"}, ensure_ascii=False)
    args_edit = json.dumps(
        {"path": "hello.py", "old_string": _OLD, "new_string": _NEW},
        ensure_ascii=False,
    )
    args_finish = json.dumps(
        {"summary": "modified hello.py via prompt format"},
        ensure_ascii=False,
    )

    # prompt 路径下：tool_calls 字段留空，调用嵌在 text 里
    script = [
        ChatResponse(
            text=f"I'll read first.\nTOOL_CALL: read_file {args_read}",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(prompt_tokens=10, completion_tokens=5),
        ),
        ChatResponse(
            text=f"Now editing.\nTOOL_CALL: edit_file {args_edit}",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(prompt_tokens=20, completion_tokens=8),
        ),
        ChatResponse(
            text=f"All done.\nTOOL_CALL: finish {args_finish}",
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(prompt_tokens=30, completion_tokens=4),
        ),
    ]

    provider = MockProvider(script=script)
    registry = build_default_registry()
    fmt = get_format("prompt")
    ui = _silent_ui()

    agent = Agent(
        provider=provider,
        tools=registry,
        tool_format=fmt,
        ui=ui,
        max_iter=10,
    )
    run = agent.run(task="modify hello.py via prompt format", workdir=tmp_path)

    assert run.success is True, f"expected success, got reason={run.reason}"
    assert run.reason == "finished", f"expected reason=finished, got {run.reason}"
    assert run.total_tool_calls == 3, f"expected 3 tool calls, got {run.total_tool_calls}"

    after = hello.read_text(encoding="utf-8")
    assert _NEW in after
    assert _OLD not in after

    assert "prompt format" in run.finish_summary
    assert len(provider.call_log) == 3

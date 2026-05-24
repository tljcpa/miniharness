"""命令执行工具：run_command。

为什么允许 shell=True：
- coding agent 必须能跑 `cd x && make test`、`grep | wc -l` 这种组合命令
- 强行禁 shell=True 会逼模型把命令拆碎，反而难用且容易出错
- 安全边界靠 workdir 隔离（如果整个 agent 都跑在沙箱里，shell 不是额外风险）

输出策略：
- stdout 和 stderr 都 capture，分别展示给模型
- 超时杀进程并明确告知
- 输出过长截断（避免一条 ls -R / 把 context 撑爆）
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..providers.base import ToolResult
from .base import Tool

# 单次命令输出最大字符数。stdout 和 stderr 分别计算。
# 经验值——足够看 pytest 几十条 fail，又不会把 context 占完。
MAX_OUTPUT_CHARS = 30000
DEFAULT_TIMEOUT = 60


def _truncate(text: str, label: str) -> str:
    """超长截断，保留头部和尾部（尾部通常是关键错误信息）。"""
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    head_len = MAX_OUTPUT_CHARS // 2
    tail_len = MAX_OUTPUT_CHARS - head_len
    head = text[:head_len]
    tail = text[-tail_len:]
    omitted = len(text) - MAX_OUTPUT_CHARS
    return f"{head}\n\n[...{label} 截断 {omitted} 字符...]\n\n{tail}"


class RunCommandTool(Tool):
    """在工作目录下执行 shell 命令。"""

    name = "run_command"
    description = (
        "在工作目录下执行 shell 命令（支持管道、重定向、&&）。"
        "返回 stdout、stderr、return_code。默认超时 60 秒；长任务请显式指定 timeout。"
        "命令始终以工作目录为 cwd，不要在命令里 cd 到工作目录外。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "要执行的 shell 命令",
            },
            "timeout": {
                "type": "integer",
                "description": "超时秒数，缺省 60",
            },
        },
        "required": ["command"],
    }

    def execute(self, args: dict, workdir: Path) -> ToolResult:
        command = args.get("command", "")
        if not command or not command.strip():
            return ToolResult(
                tool_call_id="",
                content="错误：缺少 command 参数或命令为空",
                is_error=True,
            )

        timeout = args.get("timeout")
        if timeout is None:
            timeout = DEFAULT_TIMEOUT
        else:
            try:
                timeout = int(timeout)
            except (TypeError, ValueError):
                return ToolResult(
                    tool_call_id="",
                    content=f"错误：timeout 必须是整数，收到 {timeout!r}",
                    is_error=True,
                )

        workdir_abs = workdir.resolve()
        if not workdir_abs.exists() or not workdir_abs.is_dir():
            return ToolResult(
                tool_call_id="",
                content=f"错误：工作目录不存在或不是目录：{workdir_abs}",
                is_error=True,
            )

        try:
            # shell=True 是有意为之，见模块注释
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(workdir_abs),
                capture_output=True,
                text=True,
                timeout=timeout,
                # 避免命令读到无 stdin 时挂住
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as exc:
            # 超时也返回它已经产出的 stdout/stderr
            stdout = exc.stdout if isinstance(exc.stdout, str) else (
                exc.stdout.decode("utf-8", errors="replace") if exc.stdout else ""
            )
            stderr = exc.stderr if isinstance(exc.stderr, str) else (
                exc.stderr.decode("utf-8", errors="replace") if exc.stderr else ""
            )
            content = (
                f"[命令超时，{timeout} 秒内未完成，已被终止]\n"
                f"command: {command}\n"
                f"return_code: -1\n"
                f"--- stdout ---\n{_truncate(stdout, 'stdout')}\n"
                f"--- stderr ---\n{_truncate(stderr, 'stderr')}"
            )
            return ToolResult(tool_call_id="", content=content, is_error=True)
        except Exception as exc:
            return ToolResult(
                tool_call_id="",
                content=f"执行命令失败：{exc}",
                is_error=True,
            )

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        # return_code 非 0 标 is_error；但 stdout/stderr 内容照给，让模型自己判断
        is_error = proc.returncode != 0

        content = (
            f"command: {command}\n"
            f"return_code: {proc.returncode}\n"
            f"--- stdout ---\n{_truncate(stdout, 'stdout')}\n"
            f"--- stderr ---\n{_truncate(stderr, 'stderr')}"
        )
        return ToolResult(tool_call_id="", content=content, is_error=is_error)

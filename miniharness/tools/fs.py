"""文件系统工具：read_file / write_file / edit_file / list_dir。

安全模型：
- 所有路径必须 resolve 后落在 workdir 内（用 Path.resolve + is_relative_to）
- 这能挡住 ../../../etc/passwd、绝对路径、符号链接逃逸（resolve 会解符号链接）
- 越权统一返回 is_error=True，不抛异常（让模型看到、自纠）
"""

from __future__ import annotations

from pathlib import Path

from ..providers.base import ToolResult
from .base import Tool

# 单次 read_file 返回的最大行数。超过自动截断，避免把 context 撑爆。
# 2000 行 ≈ Claude Code 默认值；这是经验值，不是理论最优。
MAX_READ_LINES = 2000


def _resolve_in_workdir(path_str: str, workdir: Path) -> Path:
    """把用户给的 path 解析为 workdir 内的绝对路径。

    返回 resolve 后的 Path。如果越权，抛 ValueError（caller 负责转 ToolResult）。
    """
    workdir_abs = workdir.resolve()
    candidate = Path(path_str)
    if candidate.is_absolute():
        target = candidate.resolve()
    else:
        target = (workdir_abs / candidate).resolve()
    # is_relative_to 在 Python 3.9+ 可用。target == workdir 也算合法（root 自己）。
    if target != workdir_abs and not target.is_relative_to(workdir_abs):
        raise ValueError(
            f"路径越权：{path_str} 解析后为 {target}，不在工作目录 {workdir_abs} 内"
        )
    return target


class ReadFileTool(Tool):
    """读文件。支持按行号区间截取。"""

    name = "read_file"
    description = (
        "读取工作目录内的文本文件内容。可选用 start_line/end_line 读取指定行区间"
        "（1-indexed，闭区间）。文件超过 2000 行会自动截断，请用 start_line 翻页。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "文件相对工作目录的路径（也允许绝对路径，但必须在工作目录内）",
            },
            "start_line": {
                "type": "integer",
                "description": "起始行号，1-indexed，缺省为 1",
            },
            "end_line": {
                "type": "integer",
                "description": "结束行号，1-indexed，闭区间，缺省为文件末尾",
            },
        },
        "required": ["path"],
    }

    def execute(self, args: dict, workdir: Path) -> ToolResult:
        path_str = args.get("path", "")
        if not path_str:
            return ToolResult(tool_call_id="", content="错误：缺少 path 参数", is_error=True)

        try:
            target = _resolve_in_workdir(path_str, workdir)
        except ValueError as exc:
            return ToolResult(tool_call_id="", content=str(exc), is_error=True)

        if not target.exists():
            return ToolResult(
                tool_call_id="",
                content=f"错误：文件不存在 {path_str}",
                is_error=True,
            )
        if not target.is_file():
            return ToolResult(
                tool_call_id="",
                content=f"错误：{path_str} 不是文件",
                is_error=True,
            )

        try:
            # 用 errors='replace' 兼容二进制/混合编码文件，不抛
            text = target.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return ToolResult(
                tool_call_id="",
                content=f"读取失败：{exc}",
                is_error=True,
            )

        lines = text.splitlines()
        total = len(lines)

        # 行区间参数（1-indexed → 0-indexed slice）
        start = args.get("start_line")
        end = args.get("end_line")
        if start is None:
            start_idx = 0
        else:
            start_idx = max(0, int(start) - 1)
        if end is None:
            end_idx = total
        else:
            end_idx = min(total, int(end))

        selected = lines[start_idx:end_idx]
        truncated = False
        # 整体截断：如果用户没给区间且文件超长，自动截前 MAX_READ_LINES 行
        if start is None and end is None and len(selected) > MAX_READ_LINES:
            selected = selected[:MAX_READ_LINES]
            truncated = True
            end_idx = MAX_READ_LINES

        # 输出带行号，便于模型后续用 edit_file 时定位
        numbered = []
        for i, line in enumerate(selected, start=start_idx + 1):
            numbered.append(f"{i:>6}\t{line}")
        out = "\n".join(numbered)

        if truncated:
            out += (
                f"\n\n[文件共 {total} 行，已截断显示前 {MAX_READ_LINES} 行。"
                f"用 start_line={MAX_READ_LINES + 1} 继续读]"
            )
        elif end_idx < total:
            out += f"\n\n[已显示 {start_idx + 1}-{end_idx} 行，文件共 {total} 行]"

        return ToolResult(tool_call_id="", content=out, is_error=False)


class WriteFileTool(Tool):
    """整文件覆盖写。新建文件也走这个。"""

    name = "write_file"
    description = (
        "写入文件内容（整文件覆盖）。文件不存在则创建，父目录不存在会自动创建。"
        "修改已有文件大段内容用这个；只改几行优先用 edit_file。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "文件相对工作目录的路径",
            },
            "content": {
                "type": "string",
                "description": "完整文件内容",
            },
        },
        "required": ["path", "content"],
    }

    def execute(self, args: dict, workdir: Path) -> ToolResult:
        path_str = args.get("path", "")
        content = args.get("content")
        if not path_str:
            return ToolResult(tool_call_id="", content="错误：缺少 path 参数", is_error=True)
        if content is None:
            return ToolResult(
                tool_call_id="",
                content="错误：缺少 content 参数",
                is_error=True,
            )

        try:
            target = _resolve_in_workdir(path_str, workdir)
        except ValueError as exc:
            return ToolResult(tool_call_id="", content=str(exc), is_error=True)

        # 父目录可能不存在；自动建。但父目录的 resolve 必须仍在 workdir 内。
        # 因为 target 已通过越权检查，parent 必然也在内，安全。
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except Exception as exc:
            return ToolResult(
                tool_call_id="",
                content=f"写入失败：{exc}",
                is_error=True,
            )

        n_lines = content.count("\n") + (0 if content.endswith("\n") or not content else 1)
        return ToolResult(
            tool_call_id="",
            content=f"已写入 {path_str}（{n_lines} 行，{len(content)} 字符）",
            is_error=False,
        )


class EditFileTool(Tool):
    """按字符串替换编辑文件。old_string 必须在文件里唯一出现。"""

    name = "edit_file"
    description = (
        "在文件中把 old_string 替换为 new_string。old_string 必须在文件中"
        "唯一出现一次，否则报错——这是为了防止模型误改其它位置。"
        "如要替换多处，请把 old_string 写得更长以包含独特上下文。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "文件相对工作目录的路径",
            },
            "old_string": {
                "type": "string",
                "description": "被替换的原文（必须在文件中唯一出现）",
            },
            "new_string": {
                "type": "string",
                "description": "替换后的新文本",
            },
        },
        "required": ["path", "old_string", "new_string"],
    }

    def execute(self, args: dict, workdir: Path) -> ToolResult:
        path_str = args.get("path", "")
        old_string = args.get("old_string")
        new_string = args.get("new_string")
        if not path_str:
            return ToolResult(tool_call_id="", content="错误：缺少 path 参数", is_error=True)
        if old_string is None or new_string is None:
            return ToolResult(
                tool_call_id="",
                content="错误：缺少 old_string 或 new_string 参数",
                is_error=True,
            )
        if old_string == new_string:
            return ToolResult(
                tool_call_id="",
                content="错误：old_string 和 new_string 相同，无需编辑",
                is_error=True,
            )

        try:
            target = _resolve_in_workdir(path_str, workdir)
        except ValueError as exc:
            return ToolResult(tool_call_id="", content=str(exc), is_error=True)

        if not target.exists():
            return ToolResult(
                tool_call_id="",
                content=f"错误：文件不存在 {path_str}（要新建文件请用 write_file）",
                is_error=True,
            )
        if not target.is_file():
            return ToolResult(
                tool_call_id="",
                content=f"错误：{path_str} 不是文件",
                is_error=True,
            )

        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return ToolResult(tool_call_id="", content=f"读取失败：{exc}", is_error=True)

        count = text.count(old_string)
        if count == 0:
            return ToolResult(
                tool_call_id="",
                content=(
                    f"错误：old_string 在 {path_str} 中未找到。"
                    f"请用 read_file 重新确认文件内容（注意空格、缩进、换行）"
                ),
                is_error=True,
            )
        if count > 1:
            return ToolResult(
                tool_call_id="",
                content=(
                    f"错误：old_string 在 {path_str} 中出现 {count} 次，必须唯一。"
                    f"请把 old_string 写得更长以包含独特上下文。"
                ),
                is_error=True,
            )

        new_text = text.replace(old_string, new_string, 1)
        try:
            target.write_text(new_text, encoding="utf-8")
        except Exception as exc:
            return ToolResult(tool_call_id="", content=f"写入失败：{exc}", is_error=True)

        return ToolResult(
            tool_call_id="",
            content=f"已编辑 {path_str}（替换 1 处）",
            is_error=False,
        )


class ListDirTool(Tool):
    """列目录。过滤掉隐藏文件（.开头）。"""

    name = "list_dir"
    description = (
        "列出指定目录下的文件和子目录。会过滤掉隐藏项（以 . 开头，如 .git）。"
        "目录在条目后以 / 标记。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "目录相对工作目录的路径。缺省为工作目录根。",
            },
        },
        "required": [],
    }

    def execute(self, args: dict, workdir: Path) -> ToolResult:
        # path 缺省 = workdir 自己
        path_str = args.get("path", ".")
        try:
            target = _resolve_in_workdir(path_str, workdir)
        except ValueError as exc:
            return ToolResult(tool_call_id="", content=str(exc), is_error=True)

        if not target.exists():
            return ToolResult(
                tool_call_id="",
                content=f"错误：目录不存在 {path_str}",
                is_error=True,
            )
        if not target.is_dir():
            return ToolResult(
                tool_call_id="",
                content=f"错误：{path_str} 不是目录",
                is_error=True,
            )

        try:
            entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        except Exception as exc:
            return ToolResult(tool_call_id="", content=f"列目录失败：{exc}", is_error=True)

        lines = []
        for entry in entries:
            # 过滤隐藏项
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                lines.append(f"{entry.name}/")
            else:
                lines.append(entry.name)

        if not lines:
            content = f"{path_str}（空目录或仅含隐藏项）"
        else:
            content = "\n".join(lines)
        return ToolResult(tool_call_id="", content=content, is_error=False)

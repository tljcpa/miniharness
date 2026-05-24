"""搜索工具：grep。

实现策略：
- 优先调系统 `rg`（ripgrep），快、自动尊重 .gitignore、处理二进制智能
- 没装 rg 就回退到 Python re 自己走文件树（功能弱化但能跑）
- 最多返回 100 条，避免吃掉 context
"""

from __future__ import annotations

import fnmatch
import re
import shutil
import subprocess
from pathlib import Path

from ..providers.base import ToolResult
from .base import Tool

# 单次最多返回多少行匹配。100 是经验值——够看清主要分布，不撑爆 context。
MAX_MATCHES = 100
# 回退模式下，单文件最大扫描字节数（防止意外读大文件卡住）
PY_FALLBACK_MAX_FILE_BYTES = 5 * 1024 * 1024
# 回退模式下要跳过的目录名
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache"}


def _resolve_in_workdir(path_str: str, workdir: Path) -> Path:
    """简版越权检查，和 fs.py 同义但本地化以避免循环 import 风险。"""
    workdir_abs = workdir.resolve()
    candidate = Path(path_str)
    if candidate.is_absolute():
        target = candidate.resolve()
    else:
        target = (workdir_abs / candidate).resolve()
    if target != workdir_abs and not target.is_relative_to(workdir_abs):
        raise ValueError(
            f"路径越权：{path_str} 解析后为 {target}，不在工作目录 {workdir_abs} 内"
        )
    return target


class GrepTool(Tool):
    """正则搜索文件内容。"""

    name = "grep"
    description = (
        "在工作目录下用正则搜索文件内容。优先使用 ripgrep，"
        "可选 path 限定搜索范围，可选 glob 过滤文件名（如 '*.py'）。"
        "最多返回 100 条匹配，每条形如 文件:行号:行内容。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "正则表达式模式（rg 默认 PCRE-like；回退到 Python re）",
            },
            "path": {
                "type": "string",
                "description": "搜索范围，相对工作目录的路径，缺省为整个工作目录",
            },
            "glob": {
                "type": "string",
                "description": "文件名 glob 过滤，如 '*.py'。缺省搜所有文本文件。",
            },
        },
        "required": ["pattern"],
    }

    def execute(self, args: dict, workdir: Path) -> ToolResult:
        pattern = args.get("pattern", "")
        if not pattern:
            return ToolResult(
                tool_call_id="",
                content="错误：缺少 pattern 参数",
                is_error=True,
            )

        path_str = args.get("path", ".")
        glob = args.get("glob")

        try:
            search_root = _resolve_in_workdir(path_str, workdir)
        except ValueError as exc:
            return ToolResult(tool_call_id="", content=str(exc), is_error=True)

        if not search_root.exists():
            return ToolResult(
                tool_call_id="",
                content=f"错误：搜索路径不存在 {path_str}",
                is_error=True,
            )

        # 优先用 ripgrep
        if shutil.which("rg") is not None:
            return self._run_ripgrep(pattern, search_root, glob, workdir.resolve())
        # 回退到 Python re
        return self._run_python_fallback(pattern, search_root, glob, workdir.resolve())

    def _run_ripgrep(
        self,
        pattern: str,
        search_root: Path,
        glob: str | None,
        workdir_abs: Path,
    ) -> ToolResult:
        """调 rg。"""
        cmd = [
            "rg",
            "--line-number",
            "--no-heading",
            "--color", "never",
            # rg 默认尊重 .gitignore，这里保留默认（coding agent 通常希望忽略它们）
            "--max-count", str(MAX_MATCHES),
        ]
        if glob:
            cmd.extend(["--glob", glob])
        cmd.append(pattern)
        cmd.append(str(search_root))

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                tool_call_id="",
                content="错误：grep 超时（30 秒）",
                is_error=True,
            )
        except Exception as exc:
            return ToolResult(
                tool_call_id="",
                content=f"调用 ripgrep 失败：{exc}",
                is_error=True,
            )

        # rg 没匹配时退出码为 1，这是正常情况，不算错误
        if proc.returncode not in (0, 1):
            return ToolResult(
                tool_call_id="",
                content=f"ripgrep 异常：{proc.stderr}",
                is_error=True,
            )

        raw_lines = (proc.stdout or "").splitlines()
        # rg 输出绝对路径或相对当前目录的路径，统一改成相对 workdir
        normalized = []
        for line in raw_lines:
            # 格式：path:line_no:content
            normalized.append(self._normalize_path_prefix(line, workdir_abs))

        if not normalized:
            return ToolResult(
                tool_call_id="",
                content=f"未找到匹配（pattern={pattern!r}）",
                is_error=False,
            )

        truncated = False
        if len(normalized) > MAX_MATCHES:
            normalized = normalized[:MAX_MATCHES]
            truncated = True

        out = "\n".join(normalized)
        if truncated:
            out += f"\n\n[结果已截断至 {MAX_MATCHES} 条，请细化 pattern 或缩小 path]"
        return ToolResult(tool_call_id="", content=out, is_error=False)

    def _normalize_path_prefix(self, line: str, workdir_abs: Path) -> str:
        """把 rg 输出里的绝对路径前缀替换为工作目录的相对路径。"""
        wd_str = str(workdir_abs)
        if line.startswith(wd_str + "/"):
            return line[len(wd_str) + 1:]
        if line.startswith(wd_str):
            return line[len(wd_str):]
        return line

    def _run_python_fallback(
        self,
        pattern: str,
        search_root: Path,
        glob: str | None,
        workdir_abs: Path,
    ) -> ToolResult:
        """没 rg 时的纯 Python 回退实现。功能弱化但保证有 grep。"""
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return ToolResult(
                tool_call_id="",
                content=f"错误：正则编译失败 {exc}",
                is_error=True,
            )

        matches: list[str] = []
        truncated = False

        # 用 rglob('*') 是因为没 .gitignore 解析；至少手动跳 SKIP_DIRS
        if search_root.is_file():
            files_iter = [search_root]
        else:
            files_iter = self._iter_files(search_root, glob)

        for file_path in files_iter:
            if len(matches) >= MAX_MATCHES:
                truncated = True
                break
            try:
                if file_path.stat().st_size > PY_FALLBACK_MAX_FILE_BYTES:
                    continue
                # errors=replace 兼容二进制混合内容
                with file_path.open("r", encoding="utf-8", errors="replace") as f:
                    for lineno, line in enumerate(f, start=1):
                        if regex.search(line):
                            # 去掉行末换行，避免输出空行
                            rel = file_path.relative_to(workdir_abs) if file_path.is_relative_to(workdir_abs) else file_path
                            matches.append(f"{rel}:{lineno}:{line.rstrip(chr(10))}")
                            if len(matches) >= MAX_MATCHES:
                                truncated = True
                                break
            except (OSError, UnicodeDecodeError):
                # 读不了的文件直接跳过
                continue

        if not matches:
            return ToolResult(
                tool_call_id="",
                content=f"未找到匹配（pattern={pattern!r}，回退模式）",
                is_error=False,
            )

        out = "\n".join(matches)
        if truncated:
            out += f"\n\n[结果已截断至 {MAX_MATCHES} 条]"
        return ToolResult(tool_call_id="", content=out, is_error=False)

    def _iter_files(self, root: Path, glob: str | None):
        """递归遍历，跳过常见垃圾目录。"""
        for path in root.rglob("*"):
            # 检查路径里是否含跳过目录名（用 parts 比 str.contains 更准）
            if any(part in SKIP_DIRS or part.startswith(".") for part in path.relative_to(root).parts[:-1]):
                continue
            if path.name.startswith(".") and path.is_dir():
                continue
            if not path.is_file():
                continue
            if glob and not fnmatch.fnmatch(path.name, glob):
                continue
            yield path

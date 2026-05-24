"""工具基类与注册表。

设计目标：
- 每个工具是一个 Tool 子类，把"给模型看的 schema"和"实际执行逻辑"绑在一起，
  避免两者漂移（schema 改了执行没改，或反过来）。
- ToolRegistry 是 Agent Loop 跟外部世界的唯一接口：拿一份 ToolDef 列表给
  Provider，拿一份 ToolResult 回来。Loop 不需要知道有哪些 tool。
- 任何 tool 执行异常都被 registry 吃掉，转成 is_error=True 的 ToolResult。
  让模型自己看错误信息再决定怎么办，这是 coding agent 自愈能力的关键。
"""

from __future__ import annotations

import traceback
from abc import ABC, abstractmethod
from pathlib import Path

from ..providers.base import ToolDef, ToolResult


class Tool(ABC):
    """工具基类。

    子类必须给三个类属性 + 一个 execute 方法。
    用类属性而不是 __init__ 参数，是为了让 to_def 不需要实例化也能用到，
    并且让"一个工具的 schema"在源码里一眼可见。
    """

    name: str = ""
    """工具名。Provider 用这个名字下发 tool_call。"""

    description: str = ""
    """给模型看的工具说明。要写清楚什么时候用、参数含义。"""

    parameters: dict = {}
    """JSON Schema 描述参数。直接喂给 OpenAI function-calling。"""

    @abstractmethod
    def execute(self, args: dict, workdir: Path) -> ToolResult:
        """执行工具。

        约定：
        - args 已经从模型那边解析成 dict，子类无须 json.loads
        - workdir 是 Agent 的工作目录，所有 fs 操作以它为根，越权要拒绝
        - 返回的 ToolResult.tool_call_id 子类可以留空，registry 会回填
        - 抛异常也行，registry 会接住转成 is_error 的 ToolResult
        """
        ...

    def to_def(self) -> ToolDef:
        """转成 Provider 看得懂的 ToolDef。"""
        return ToolDef(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )


class ToolRegistry:
    """工具注册表。Agent Loop 与 tool 实现之间的唯一桥梁。"""

    def __init__(self) -> None:
        # 用 dict 而非 list，是因为按 name 查询是热路径（每次 tool_call 都要查）
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """注册一个工具。重名直接覆盖——便于在测试里替换实现。"""
        if not tool.name:
            raise ValueError("工具必须有非空的 name 类属性")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        """按 name 取工具。找不到抛 KeyError——caller 应该走 execute 而不是直接 get。"""
        if name not in self._tools:
            raise KeyError(f"未注册的工具: {name}")
        return self._tools[name]

    def list_defs(self) -> list[ToolDef]:
        """返回所有工具的 ToolDef，按 name 排序保证稳定输出（trace diff 友好）。"""
        return [self._tools[n].to_def() for n in sorted(self._tools.keys())]

    def execute(
        self,
        tool_call_id: str,
        name: str,
        args: dict,
        workdir: Path,
    ) -> ToolResult:
        """统一执行入口。任何异常都吃掉，转成 is_error 的 ToolResult。

        为什么吃异常：让模型看到错误信息后能自己改参数重试。如果直接抛，
        Agent Loop 就崩了，自愈能力归零。
        """
        # 工具不存在也走错误返回，不抛
        if name not in self._tools:
            return ToolResult(
                tool_call_id=tool_call_id,
                content=f"错误：工具 '{name}' 不存在。已注册工具: {sorted(self._tools.keys())}",
                is_error=True,
            )

        tool = self._tools[name]
        try:
            result = tool.execute(args, workdir)
            # 子类可能没填 tool_call_id（约定允许），这里回填
            if not result.tool_call_id:
                result = ToolResult(
                    tool_call_id=tool_call_id,
                    content=result.content,
                    is_error=result.is_error,
                )
            return result
        except Exception as exc:
            # 把 traceback 给模型，便于它自己分析。生产环境可考虑裁剪。
            tb = traceback.format_exc()
            return ToolResult(
                tool_call_id=tool_call_id,
                content=f"工具 '{name}' 执行异常: {exc}\n\n{tb}",
                is_error=True,
            )


def build_default_registry() -> ToolRegistry:
    """构造内置默认工具集。

    Agent 默认能力 = read_file + write_file + edit_file + list_dir +
    run_command + grep + finish。这是 coding agent 的最小可用集合。
    Ablation 实验时可以注册不同子集对比。
    """
    # 延迟 import 避免循环依赖（fs/exec/search/finish 都 import 自 base）
    from .exec import RunCommandTool
    from .finish import FinishTool
    from .fs import EditFileTool, ListDirTool, ReadFileTool, WriteFileTool
    from .search import GrepTool

    registry = ToolRegistry()
    registry.register(ReadFileTool())
    registry.register(WriteFileTool())
    registry.register(EditFileTool())
    registry.register(ListDirTool())
    registry.register(RunCommandTool())
    registry.register(GrepTool())
    registry.register(FinishTool())
    return registry

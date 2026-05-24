"""tools 子包：Agent 可调用的工具集。

公共 API 只暴露 Tool 基类、ToolRegistry、build_default_registry 三个。
具体工具类（ReadFileTool 等）作为实现细节藏在子模块里——如果外部要替换某个 tool，
应该走 ToolRegistry.register 注入，而不是直接 import 实现类。
"""

from .base import Tool, ToolRegistry, build_default_registry

__all__ = ["Tool", "ToolRegistry", "build_default_registry"]

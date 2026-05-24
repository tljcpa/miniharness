"""ToolFormat 策略层抽象。

设计目的：把"工具如何呈现给模型 / 如何从模型输出里解析出工具调用"这一过程
独立成一个可替换的策略对象。这样 Agent Loop 不关心模型用的是 OpenAI function
calling、Claude XML 还是纯 prompt——只调用 ToolFormat 的统一接口。

这是项目 ablation 的核心维度之一：在同一组工具定义、同一份 system prompt 下，
切换 ToolFormat 即可对比不同协议在不同模型上的表现差异。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from miniharness.providers.base import ChatResponse, ToolCall, ToolDef


@runtime_checkable
class ToolFormat(Protocol):
    """工具协议策略接口。

    采用 Protocol 而非 ABC，原因和 Provider 一致：测试时可用任何鸭子类型对象冒充。
    """

    name: str
    """格式标识。取值 "native_json" / "xml" / "prompt"。会被写进 trace。"""

    def render_tools(self, tools: list[ToolDef]) -> list[dict] | None:
        """把工具定义渲染成 Provider 的 tools= 参数。

        返回 None 表示该格式不使用 Provider 原生 tool 机制（XML / prompt 都返回 None，
        它们通过注入 system prompt 让模型在文本里自己生成调用语法）。
        """
        ...

    def inject_system(self, system: str, tools: list[ToolDef]) -> str:
        """把工具说明注入 system prompt。

        native_json 不动 system（Provider 已经自带 tool schema 注入）。
        XML / prompt 在 system 末尾追加：工具列表 + 调用语法说明。
        """
        ...

    def parse_response(self, response: ChatResponse) -> tuple[str, list[ToolCall]]:
        """从 ChatResponse 里提取"纯文本部分"和"工具调用列表"。

        native_json: 直接读 response.tool_calls，Provider 已经解析过。
        XML / prompt: 扫描 response.text，自己解析。
        """
        ...


def get_format(name: str) -> ToolFormat:
    """工厂函数。按名字返回对应的 ToolFormat 实例。

    放在 base.py 而不是 __init__.py 是为了避免循环 import——
    __init__.py 只做 re-export。
    """
    # 局部 import：避免本模块和子模块之间的循环依赖。
    from miniharness.formats.json_format import JSONToolFormat
    from miniharness.formats.prompt_format import PromptToolFormat
    from miniharness.formats.xml_format import XMLToolFormat

    if name == "native_json":
        return JSONToolFormat()
    if name == "xml":
        return XMLToolFormat()
    if name == "prompt":
        return PromptToolFormat()
    # 未知格式直接报错，不做 silent fallback——ablation 实验里 typo 静默回退最坑。
    raise ValueError(
        f"unknown tool format: {name!r}, expected one of "
        "'native_json' / 'xml' / 'prompt'"
    )

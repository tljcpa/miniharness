"""miniharness.formats —— tool call 协议策略层。

通过 get_format(name) 拿到对应策略实例。可选的 name：
- "native_json": OpenAI 风格 function calling（直接走 Provider 原生 tools 通道）
- "xml": Claude Code 风格的 <tool_use> XML 标签
- "prompt": 纯自然语言行协议（TOOL_CALL: <name> <json>）

这是项目 ablation 的核心维度——同一份工具定义，三种渲染方式可切换对比。
"""

from miniharness.formats.base import ToolFormat, get_format
from miniharness.formats.json_format import JSONToolFormat
from miniharness.formats.prompt_format import PromptToolFormat
from miniharness.formats.xml_format import XMLToolFormat

__all__ = [
    "ToolFormat",
    "JSONToolFormat",
    "XMLToolFormat",
    "PromptToolFormat",
    "get_format",
]

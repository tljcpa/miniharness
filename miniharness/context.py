"""Context Manager —— Agent Loop 的对话历史管家。

刻意保持简单：
- 一个 list[Message] 作为单一事实源
- system 单独存（不进 messages 列表，留给 Provider 在 chat() 时插）
- token 估计用最朴素的方法（粗略字符数 / 4），不依赖 tiktoken（避免重型依赖）
- compaction 留接口，但 v0.01 默认 "none"，等 ablation 阶段再实现 summary/sliding/hierarchical 三种策略
"""

from __future__ import annotations

from typing import Literal

from miniharness.providers import ContentBlock, Message, ToolCall, ToolResult

CompactionStrategy = Literal["none", "sliding", "summary", "hierarchical"]


class Context:
    """对话上下文容器。

    设计要点：
    - 不持有 Provider 引用——Context 只负责"存"，不负责"发"。Agent Loop 才发。
    - tool_calls 不单独存储，作为 assistant message 的 ContentBlock 一部分存。
      这样不管 Provider 是 OpenAI 还是 Anthropic 风格，序列化时都能还原。
    - tool_results 存为 role="tool" 的 Message（带 tool_call_id 反指回去）。
    """

    def __init__(self, system_prompt: str = "", max_tokens: int | None = None):
        self.system: str = system_prompt
        self.messages: list[Message] = []
        self.max_tokens: int | None = max_tokens
        """soft limit，超过会触发 compaction（如果 strategy 不是 'none'）。
        v0.01 不强制裁切——这是个 ablation 维度，先把行为暴露出来再说。"""

    # ----- 写入 API -----

    def add_user(self, text: str) -> None:
        """加入一条用户消息（通常只在任务开始时调一次，但留口给多轮对话）。"""
        self.messages.append(Message(role="user", content=text))

    def add_assistant(self, text: str, tool_calls: list[ToolCall] | None = None) -> None:
        """加入一条 assistant 响应。

        如果有 tool_calls，content 用 list[ContentBlock] 格式存（text + tool_use 块）。
        如果纯文本，content 用 str 存（更省序列化成本）。
        """
        if not tool_calls:
            # 纯文本——直接 str
            self.messages.append(Message(role="assistant", content=text))
            return

        # 含 tool_use——构造 ContentBlock 列表
        blocks: list[ContentBlock] = []
        if text:
            blocks.append(ContentBlock(type="text", text=text))
        for tc in tool_calls:
            blocks.append(ContentBlock(type="tool_use", tool_call=tc))
        self.messages.append(Message(role="assistant", content=blocks))

    def add_tool_results(self, results: list[ToolResult]) -> None:
        """注入工具执行结果。

        每个 ToolResult 变成一条 role="tool" 的消息。
        Provider 在 normalize 时会把它转换成各家原生格式
        （OpenAI: role=tool；Anthropic: role=user content=[tool_result]）。
        """
        for r in results:
            self.messages.append(
                Message(
                    role="tool",
                    content=r.content,
                    tool_call_id=r.tool_call_id,
                )
            )

    # ----- 读取 API -----

    def snapshot(self) -> list[Message]:
        """返回当前 messages 的浅拷贝（避免外部误改 self.messages）。"""
        return list(self.messages)

    def token_estimate(self) -> int:
        """非常粗略的 token 估计：所有可见字符 / 4。

        刻意不引入 tiktoken（重依赖且各家 tokenizer 不一致）。
        Ablation 阶段需要更精确时再换 provider-specific 实现。
        """
        total_chars = len(self.system or "")
        for m in self.messages:
            if isinstance(m.content, str):
                total_chars += len(m.content)
            else:
                for b in m.content:
                    if b.type == "text" and b.text:
                        total_chars += len(b.text)
                    elif b.type == "tool_use" and b.tool_call:
                        total_chars += len(b.tool_call.name) + 50
                        total_chars += len(str(b.tool_call.arguments))
        return total_chars // 4

    def __len__(self) -> int:
        return len(self.messages)

    # ----- Compaction（v0.01 stub，留接口） -----

    def maybe_compact(self, strategy: CompactionStrategy = "none") -> bool:
        """尝试压缩历史。返回是否真的压缩了。

        v0.01：所有 strategy 都是 no-op。这个方法的存在意义是把 ablation 接口先暴露出来。
        后续：
        - 'sliding'：保留最近 N 轮 + system，丢弃中间
        - 'summary'：调 Provider 总结早期历史
        - 'hierarchical'：分层摘要，最早的最粗，最近的保留原文
        """
        if strategy == "none":
            return False
        # TODO(P1): 实现三种策略并跑 ablation
        return False

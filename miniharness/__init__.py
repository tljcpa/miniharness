"""miniharness — a minimal coding-agent harness for empirical research on Chinese open-source LLMs.

Core design: Agent Loop = (Provider × ToolFormat × ToolRegistry × Context) → action stream
Every component is swappable, so each dimension can be ablated independently.
"""

__version__ = "0.0.1"

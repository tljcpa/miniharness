# miniharness

A minimal coding-agent harness (think: stripped-down Claude Code) built as a research vehicle
for studying how Harness design choices affect coding-agent behavior on Chinese open-source LLMs.

**Status**: pre-alpha (v0.0.1). Scaffolding complete, end-to-end CLI and ablation experiments WIP.

## Why

`Model + Harness = Agent`. The model side gets all the attention; the harness side is where
most product-level differentiation actually happens. This project asks:

- How much of Claude Code's behavior comes from its harness vs. from the underlying Anthropic model?
- Which harness designs port well to Chinese open-source models (DeepSeek, Kimi K2, GLM-4.6, Qwen3-Coder), and which don't?
- For coding agents, what's the marginal value of each harness component (planning, subagent, memory, context compaction, tool call protocol)?

The plan is to measure, not speculate. Each component is built to be independently ablatable.

## Design

A coding agent is just a loop over: `(Provider × ToolFormat × ToolRegistry × Context) → action stream`.

Every component is swappable:

- `providers/` — unified interface over OpenAI-compatible APIs (DeepSeek, Kimi, GLM, Qwen) and Anthropic native
- `formats/` — three tool-call protocols: native JSON function-calling, Claude-style XML, lowest-common-denominator prompt
- `tools/` — file I/O, command exec, grep, finish — the minimum a coding agent needs
- `context.py` — message history + token estimate + compaction strategy hooks
- `agent.py` — the loop itself (thin by design)
- `ui.py` — rich-based terminal output

## Roadmap

- [x] Scaffolding + core abstractions
- [ ] CLI entry point + end-to-end mock run
- [ ] Real-API integration (DeepSeek first, then Kimi, GLM, Qwen)
- [ ] Ablation experiment harness: 4-6 questions × 3-4 models × 2-3 protocols
- [ ] Technical report

## License

MIT

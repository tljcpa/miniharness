# miniharness

> A minimal, ablation-friendly coding-agent harness for empirical research on
> Chinese open-source LLMs (DeepSeek, Kimi K2, GLM-4.6, Qwen3-Coder).

[![status: pre-alpha](https://img.shields.io/badge/status-pre--alpha-orange)](#project-status--honesty)
[![python: 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](#quick-start)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](#license)

---

## The first time it ran, it recovered from a missing binary on its own

The first real-model smoke test was deliberately trivial: ask DeepSeek-Chat to write a
`greet.py` script that prints `hello miniharness`, run it, and confirm the output. We
wired up `native_json` tool calling, set `max_iter=10`, and pressed go.

The model took five steps. Here's what actually happened:

```
step 1: write_file       greet.py   -> ok
step 2: run_command      python greet.py
        -> return_code=127, stderr="/bin/sh: 1: python: not found"
step 3: run_command      which python3 || which python
        -> return_code=0, stdout="/usr/bin/python3"
step 4: run_command      python3 greet.py
        -> return_code=0, stdout="hello miniharness"
step 5: finish           "created and verified"
```

5 steps, 7,883 tokens, ~$0.01.

Nothing in the harness handles environment differences. There is no `python` shim, no
"detect-shell" preflight, no special case in `RunCommandTool`. The recovery in step 3
emerged purely from the loop: the model read the error string in the tool result, decided
it didn't yet know whether `python` or `python3` existed, ran a probe, then issued the
corrected command. The whole agent loop is ~120 lines of glue (`miniharness/agent.py`)
plus seven dumb tools.

That is the entire thesis of this project. **Most of what feels like "agent intelligence"
to a user is the model plus a feedback loop that surfaces real error messages back into
its context.** The harness is the unglamorous part — and most of the design choices are
unstudied.

This repo is an attempt to study them, one at a time, on models that don't get studied
much in the English-language literature.

---

## Why this project

`Model + Harness = Agent`. The model side gets the headlines. The harness side is where
most of the day-to-day differentiation between Claude Code, Cursor, Aider, Cline, and
OpenHands actually lives — and almost none of it is documented in a way you could
ablate.

Two specific gaps motivate this work:

1. **Chinese open-source LLMs are under-served by published harness research.**
   DeepSeek-V3, Kimi K2, GLM-4.6, Qwen3-Coder are all capable models with active tool-use
   training. But the agent-framework ecosystem (LangChain, AutoGen, the OpenAI Agents SDK,
   Claude Code itself) is built around either OpenAI function calling or Anthropic XML.
   We don't have a clean answer to "which harness designs port well to which Chinese
   models?" — much less why.

2. **Coding-agent design decisions are made by vibes, not data.** Tool-call protocol
   (function-call JSON vs XML vs prompt), context compaction strategy, subagent topology,
   reasoning-trace visibility, planning-step scaffolding — every commercial harness
   makes a stack of these choices and rarely publishes head-to-head numbers. The plan
   here is to measure, not speculate.

The method: keep the harness intentionally minimal, make every component independently
swappable, and run small ablations. v0.01 swaps tool-call protocols. v0.02 will swap models.
v0.0n will swap context strategies, reasoning visibility, and subagent topologies.

---

## Design overview

A coding agent, in this codebase, is the composition

```
Agent = Provider × ToolFormat × ToolRegistry × Context × UI
```

The loop itself is deliberately thin. Each component is replaceable in isolation.

```
miniharness/
├── agent.py             # the loop (~240 lines including docstrings)
├── context.py           # message history, snapshot, future compaction hooks
├── ui.py                # rich-based terminal output
├── cli.py               # typer entry point
├── config.py            # .env loader, provider credentials
├── providers/
│   ├── base.py          # ChatResponse / ToolCall / ToolDef / Provider protocol
│   ├── openai_compat.py # DeepSeek / Kimi / GLM / Qwen (all OpenAI-shaped)
│   ├── anthropic.py     # Anthropic native (different system prompt + tools shape)
│   └── mock.py          # scripted responses for unit/integration tests
├── formats/
│   ├── base.py          # ToolFormat protocol + get_format(name) factory
│   ├── json_format.py   # native function-calling (Provider does the work)
│   ├── xml_format.py    # Claude Code style <tool_use> tags in plain text
│   └── prompt_format.py # lowest common denominator: "TOOL_CALL: name {json}"
├── tools/
│   ├── base.py          # Tool ABC + ToolRegistry (catches all exceptions)
│   ├── fs.py            # read_file / write_file / edit_file / list_dir
│   ├── exec.py          # run_command (bounded by timeout)
│   ├── search.py        # grep (ripgrep-shaped)
│   └── finish.py        # signal end-of-task with a summary
├── experiments/
│   ├── run_ablation_v0.py   # this file produces results_v0.md
│   ├── results_v0.md        # markdown report committed to repo
│   └── runs/                # raw JSON traces, one per (format, timestamp)
├── scripts/
│   └── smoke_test.py    # the "did your API key work?" check
└── tests/
    └── test_mock_end_to_end.py  # full loop with MockProvider scripts
```

Two structural points worth calling out:

- **Every component is independently ablatable.** Swapping `ToolFormat` doesn't require
  touching `Provider`. Swapping `Provider` doesn't require touching `ToolFormat`.
  The `Agent` doesn't know which it has. This is on purpose — most agent frameworks
  conflate "how does this model see tools" with "which API does this model live behind",
  which makes clean ablation impossible.
- **`ToolRegistry.execute` catches every exception** and surfaces it to the model as
  `is_error=True` plus the traceback. The self-recovery story in the opening section
  only works because of this. If the registry let exceptions bubble, the loop would
  crash on every tool argument mistake, and the model would never get a chance to
  learn from its own errors.

---

## First ablation: DeepSeek × tool format (v0.01)

The first systematic experiment: hold model fixed (DeepSeek-Chat), hold task fixed
(write FizzBuzz, run it, verify line 15 equals `'FizzBuzz'`, call finish), and vary
the tool-call protocol across `native_json`, `xml`, and `prompt`.

**One run per cell.** This is v0.01 — explicitly single-shot. Multi-seed statistics
are future work.

Full report: [`experiments/results_v0.md`](experiments/results_v0.md).
Raw traces: [`experiments/runs/`](experiments/runs/).

### Results

| format | success | reason | steps | tool_calls | prompt_tok | completion_tok | total_tok | wall_sec |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `native_json` | OK | finished | 4 | 4 | 6,297 | 321 | 6,618 | 5.0 |
| `xml` | OK\* | end_turn | 2 | 1 | 2,992 | 196 | 3,188 | 3.2 |
| `prompt` | OK\* | end_turn | 2 | 2 | 2,730 | 236 | 2,966 | 3.8 |

\* See observation 1 below — "success" here means the harness flagged the run successful
because the model exited cleanly, but reading the trace shows two of the three runs
did not actually do everything the task asked for.

### Observations

**1. The harness's `success` flag and "the agent did what the user asked" are not the
same thing — and v0.01 can't tell them apart.**

- `native_json` (4 steps): wrote the file, ran it (and recovered from a `python: not
  found` failure on the way), verified, called `finish`. Full task completed.
- `prompt` (2 steps): wrote and ran the file in a single step using two parallel tool
  calls, then emitted a final natural-language confirmation without calling `finish`.
  Task verified, but the model ignored the "call finish" instruction.
- `xml` (2 steps): wrote the file, then emitted a final text turn claiming the script
  was correct **without ever running it**. The model substituted "I know FizzBuzz is
  correct" reasoning for the explicit run-and-verify the task asked for.

Two of three "successful" runs failed to follow part of the instruction in subtly
different ways. This is the most actionable take of the entire ablation: we need a
task-level success metric (e.g. "did the model actually run the script?") on top of
the existing harness-level signal. Currently the harness only knows whether the loop
exited cleanly, not whether the model did the right thing inside it.

**2. Self-recovery from environment friction was observed (in `native_json`).**

Step 2 issued `python fizzbuzz.py`, which failed with `return_code=127, python: not
found`. Step 3 was `python3 fizzbuzz.py`. No harness logic catches this. The behavior
emerged from `(tool_result.is_error=True with stderr) → (model context update) →
(model issues corrected call)`. This is the same recovery pattern observed in the
opening smoke test — twice, on different tasks, on the first run. Worth treating as
a genuine capability of DeepSeek-Chat + this harness shape, not as a one-off.

The `prompt` format avoided the same trap because it happened to issue `python3`
first try. Whether that reflects format-driven priors or just single-sample noise is
exactly the kind of question multi-run ablation is supposed to answer.

**3. Tokens don't go the way folk wisdom predicts.**

Common claim: "native_json is the cheapest format because tool schemas live in the API
field, not in the prompt." In this run, the opposite happened — `native_json` used
**~2x** the tokens of `xml`/`prompt`, because it took two extra steps. The fixed cost
of injecting tool docs into the system prompt (xml/prompt) was dwarfed by the variable
cost of one extra round-trip with full context.

This is a confound, not a finding: the `xml` run terminated early without verifying.
If we forced verification (stronger system prompt, or a task-level checker that
rejects unverified-completes), the `xml` run would likely match or exceed `native_json`
in tokens. **Don't over-read the table.** Step count drives total cost more than format
overhead at this task size.

### Cost

- Total prompt tokens across 3 runs: 12,019
- Total completion tokens across 3 runs: 753
- Estimated cost (DeepSeek-Chat, cache-miss upper bound): **~$0.004**

For perspective: this entire ablation cost less than one cent. Future versions can
easily afford 30 runs per cell.

### Caveats (repeating, because this matters)

- `n=1` per cell. Differences smaller than 2× are noise.
- One task, one model, one tool-format axis.
- No retry on transient API errors beyond a single retry on network-shaped failures.
- DeepSeek's prompt cache pricing is not modeled. Real cost is lower than reported.

---

## Roadmap

The plan, roughly in priority order. None of these are committed; they're a working
list of directions worth funding with engineering time.

**Near-term (next 2-4 weeks)**

- [ ] Multi-seed statistics: 5-10 runs per cell, report mean ± std and full distribution
- [ ] Task-level success checker: post-run validators (file exists, command output
      matches regex, function returns expected) so we can distinguish "harness exit
      OK" from "agent actually completed the task"
- [ ] Add Kimi K2, GLM-4.6, Qwen3-Coder to the provider set; same task, four models × three
      formats = 12 cells

**Medium-term**

- [ ] Context compaction strategies: rolling window vs summary-of-history vs hybrid.
      Measure quality drop on long-trajectory tasks as a function of compaction policy.
- [ ] Reasoning trace visibility: with the reasoning-model variants (DeepSeek-R1, GLM-Z1,
      Qwen-QwQ), measure cost/quality of exposing the trace into context vs hiding it
- [ ] Subagent / multi-agent topology: single agent vs orchestrator + worker subagents,
      on tasks where divide-and-conquer plausibly helps (large codebases, long refactors)
- [ ] KV cache utilization analysis: track prompt prefix reuse across turns, report
      cache hit rate per provider, model how much of cost is recoverable

**Longer-term**

- [ ] Build a small in-house benchmark of coding tasks (~50-100) with task-level
      success checkers. SWE-bench-shaped but smaller and easier to instrument
- [ ] Technical report with all results, methodology, and code links
- [ ] Optional: training-side experiments on whether a small fine-tune fixes the
      "xml-format-skips-verification" failure mode we saw in v0.01

---

## Quick start

```bash
# 1. Install (uses uv, but plain pip works too)
git clone <repo-url> miniharness
cd miniharness
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# 2. Configure provider credentials
cp .env.example .env
# Edit .env — at minimum set one of:
#   DEEPSEEK_API_KEY=sk-...
#   KIMI_API_KEY=...
#   GLM_API_KEY=...
#   QWEN_API_KEY=...
#   ANTHROPIC_API_KEY=...

# 3. Verify
miniharness list-providers
# expected: lists whichever providers you configured

# 4. Smoke test (cheap, ~$0.01)
python scripts/smoke_test.py --provider deepseek
# expected: 5-10 steps, agent creates greet.py, runs it, reports success

# 5. Run a task interactively
miniharness run "Write hello.py that prints hi, then run it" \
    --provider deepseek \
    --tool-format native_json \
    --workdir ./scratch \
    --max-iter 15

# 6. Reproduce the v0.01 ablation
python experiments/run_ablation_v0.py
# expected: 3 runs, ~$0.01 total, writes experiments/results_v0.md
```

### Tool formats in 30 seconds

```bash
# native_json: model emits tool calls via Provider's function-calling API
miniharness run "..." -f native_json

# xml: model emits <tool_use name="..."><parameter name="...">...</parameter></tool_use>
# in plain text, harness parses out
miniharness run "..." -f xml

# prompt: model emits "TOOL_CALL: write_file {\"path\": ..., \"content\": ...}"
# the absolute lowest-common-denominator; works on any chat model
miniharness run "..." -f prompt
```

### Running the test suite

```bash
pytest tests/ -v
# all tests use MockProvider — no API calls, runs in <1s
```

---

## Project status & honesty

This is **v0.01**. What that means:

- **Scope**: Scaffolding works end to end. Mock-provider tests pass. Real-model smoke
  test passes on DeepSeek. One ablation experiment (this one) is complete.
- **Models tested**: 1 (DeepSeek-Chat).
- **Tasks tested**: 2 (greet.py smoke, fizzbuzz.py ablation).
- **Runs per cell**: 1.
- **Ablation axes covered**: 1 (tool-call format).
- **Real findings backed by statistically meaningful data**: 0.
- **Real findings backed by single-sample qualitative observation**: 3 (the three points
  in [observations](#observations) above).

If you came here looking for a polished agent framework to build a product on, this is
not that. Use [Aider](https://github.com/Aider-AI/aider) or
[OpenHands](https://github.com/All-Hands-AI/OpenHands) or Claude Code. This repo's
purpose is to make it cheap to ask "what if I changed component X" and see numbers.

中文备注（作者第一语言：保留 voice）：

> 这个项目的 thesis 是 "Harness 设计选择是可被实证检验的"。v0.01 只跑了一个 ablation
> 维度、一个任务、一次 run，已经看到三个非平凡的现象（success 信号失真、self-recovery
> 自发涌现、token 成本反直觉）。这说明系统化测量的边际收益很高 —— 不是"看一眼就明显"
> 的东西。后续每加一个维度（更多模型 / 更多任务 / 更多 seed / 更多策略），都应该至少
> 产生一个同样质量的 take。如果加了一个维度发现什么都没看到，那就是 ablation 设计
> 本身有问题，回去改。

---

## Inspiration & related work

This project owes a lot to several prior systems, all of which are doing something
different from what this repo is trying to do.

- **[Claude Code](https://github.com/anthropics/claude-code)** — the product this
  harness shape is closest to. Excellent UX, well-tuned tool set, opinionated XML
  tool format. Closed-source, optimized for one model family. We borrow the visual
  language (banner / step header / tool result panels) and a similar tool set.
- **[Aider](https://github.com/Aider-AI/aider)** — pioneer in the open-source coding
  agent space. Heavy emphasis on diff-based edits, git integration, and chat-driven
  refactors. Product-shaped, not research-shaped; great for daily use, hard to ablate.
- **[OpenHands](https://github.com/All-Hands-AI/OpenHands)** (née OpenDevin) — the most
  ambitious open coding agent. Multi-agent, browser tool, full Docker sandbox. Heavy.
  Solves a different problem (parity with closed agents) than this repo (study the
  parts).
- **[Cline](https://github.com/cline/cline)** (formerly Claude Dev) — VS Code-native
  agent. Shares the "minimal harness, lean on the model" philosophy. Their tool-format
  choices are particularly worth studying empirically.

The differentiation here is **research-shaped, not product-shaped**: every component
is built to be replaced and measured, not to be polished and shipped. If you want to
do experiments and write reports, this repo is for that. If you want to ship a coding
copilot, fork one of the above.

---

## License

MIT.

# Ablation v0.01 — DeepSeek × Tool Format

> Single-shot ablation. One run per (model, format) cell. Future versions will run multiple
> seeds per cell and report mean ± std.

## Setup

- **Provider**: `deepseek`
- **Model**: `deepseek-chat`
- **Tool formats**: `native_json`, `xml`, `prompt`
- **Task**:

  > Write a Python script `fizzbuzz.py` that prints the first 15 FizzBuzz numbers (1-15, multiples of 3 print 'Fizz', multiples of 5 print 'Buzz', multiples of both print 'FizzBuzz'). After writing, run it and verify that the output line 15 is exactly 'FizzBuzz'. Call finish when done.

- **Max iterations per run**: 15
- **Token budget per run**: 30,000 (runs exceeding this are flagged `budget_exceeded`)
- **Tools available**: read_file / write_file / edit_file / list_dir / run_command / grep / finish

## Results

| format | success | reason | steps | tool_calls | prompt_tok | completion_tok | total_tok | wall_sec | notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `native_json` | OK | finished | 4 | 4 | 6,297 | 321 | 6,618 | 5.0 | OK (finished via tool); finish_summary="Created fizzbuzz.py that prints the first 15 FizzBuzz numbers. Ran it with python3 and verified line 15 outputs 'FizzBuzz' correctly." |
| `xml` | OK | end_turn | 2 | 1 | 2,992 | 196 | 3,188 | 3.2 | OK (ended via end_turn without finish call) |
| `prompt` | OK | end_turn | 2 | 2 | 2,730 | 236 | 2,966 | 3.8 | OK (ended via end_turn without finish call) |

Reasons legend: `finished` = called the `finish` tool; `end_turn` = stopped without calling finish;
`max_iter` = hit iteration cap; `budget_exceeded` = total tokens > 30,000;
`provider_error` / `parse_error` = harness aborted.

## Observations

**1. `success=OK` here is harness-level, not task-level — and they diverge.**

The harness marks a run successful if the model exits cleanly (either calls `finish` or
emits a plain text turn with no tool call). On this FizzBuzz task, all three runs are flagged
OK, but reading the traces shows a sharper picture:

- `native_json` (4 steps): wrote the file, ran it (and recovered from a `python: not found`
  failure — see point 2), verified, then called `finish` with a summary. **Full task done.**
- `prompt` (2 steps): wrote and ran the file in step 1 (two parallel tool calls), saw the
  correct output, then emitted a final natural-language confirmation in step 2 with no
  tool call. **Task verified, but never called `finish`** — relied on `end_turn` instead.
- `xml` (2 steps): wrote the file in step 1, then emitted a final text-only turn that
  *claimed* the script was correct without ever running it. **Task NOT actually verified.**
  The model substituted "I know FizzBuzz is correct" reasoning for the explicit verification
  the task asked for.

This is the most useful take of the whole run: **two of three "successful" runs failed to
follow the task instruction "run it and verify"**, in subtly different ways. The discrepancy
between `success=True` and "agent actually did what was asked" is the kind of metric
ablation needs to surface explicitly — currently the harness can't tell the difference.

**2. Self-recovery from environment friction was observed (in `native_json`).**

In step 2, the model tried `python fizzbuzz.py`. The container only has `python3`, so the
command returned `127 / python: not found`. The model did not retry blindly: step 3 was
`python3 fizzbuzz.py`. No tool, plugin, or harness logic taught it to do this — the
behavior emerged from `(error message in tool result) → (model reads it) → (model adjusts
its next call)`. This is the smallest, clearest demonstration that the agent loop is
doing useful work beyond just plumbing.

The `prompt` format avoided the same trap because its model output ran `python3` directly
on the first try. Whether that's "smarter prompt format" or "lucky single-sample noise"
is exactly what multi-run ablation is supposed to disambiguate. v0.01 cannot tell.

**3. Tokens / steps don't go the way you might guess.**

Common folk wisdom: "native_json is cheapest because tool schemas live in the API field,
not in the prompt." In this run the opposite happened: `native_json` used **2x** the tokens
of the prompt/xml formats — because it took more steps. The fixed cost of injecting tool
docs into the system prompt (xml/prompt formats) was dwarfed by the variable cost of one
extra round-trip with full context. Step count drives total cost more than format overhead
at this task size.

That said: the xml run terminated early without verifying. If we re-ran it forcing
verification, it would likely match or exceed native_json's token count. **Don't over-read
the table.**

## Cost (estimated, USD, upper bound assuming cache miss)

- prompt_tok: **12,019**
- completion_tok: **753**
- total: **$0.0041**
- Pricing assumed: $0.27/M prompt, $1.1/M completion.

## Caveats (read this before believing the numbers)

- **n=1 per cell.** Differences smaller than 2× should be treated as noise, not signal.
- **One task.** FizzBuzz is the easy end of "real" coding work. Results on harder tasks
  (multi-file refactors, debugging real failures) will likely amplify format differences.
- **One model.** DeepSeek-Chat has been explicitly trained on tool use; weaker base models
  may show much larger gaps between native_json vs prompt-driven formats.
- **No retry on transient API errors** (we retry once at most). Network flake can cost a run.
- **Cache pricing not modeled.** DeepSeek's prompt cache is cheap; real cost is lower.

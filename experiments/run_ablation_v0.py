"""Ablation v0.01: DeepSeek deepseek-chat 跨 3 种 tool_format 单次对比。

设计取舍：
- v0.01 每个 (provider, format, task) cell 只跑 1 次。后续 v0.02 上多 seed 平均。
- 任务选择"稍难于 smoke、但 ~10 步内能完成"——FizzBuzz 写 + 跑 + 验证。
- 单个 run 超过 30k tokens 视为 budget_exceeded，立刻中止该 run（提前中止靠
  max_iter 限上限 + 跑完后判断 token；中途 hard cutoff 不实现，避免复杂化）。
- 容错：单个 run 抛异常或 budget 超限不影响其他 run。

输出：
- experiments/runs/{format}_{timestamp}.json —— 完整 trace + usage
- experiments/results_v0.md —— 汇总 markdown 表 + observations
- stdout —— 汇总表（同上）
"""

from __future__ import annotations

import json
import os
import sys
import time
import tempfile
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# 把项目根加到 sys.path，便于直接 python experiments/run_ablation_v0.py 跑
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rich.console import Console

from miniharness import config as cfg
from miniharness.agent import Agent
from miniharness.formats import get_format
from miniharness.providers import make_provider
from miniharness.tools import build_default_registry
from miniharness.ui import TerminalUI


# ---------------- 实验配置 ----------------

TASK = (
    "Write a Python script `fizzbuzz.py` that prints the first 15 FizzBuzz numbers "
    "(1-15, multiples of 3 print 'Fizz', multiples of 5 print 'Buzz', "
    "multiples of both print 'FizzBuzz'). After writing, run it and verify that "
    "the output line 15 is exactly 'FizzBuzz'. Call finish when done."
)

PROVIDER_NAME = "deepseek"
MODEL = "deepseek-chat"
FORMATS = ["native_json", "xml", "prompt"]
MAX_ITER = 15
TOKEN_BUDGET_PER_RUN = 30_000

# DeepSeek deepseek-chat 公开价格（截至 2026-05）：
# 缓存未命中 input  ~ $0.27 / 1M tokens
# 缓存命中 input    ~ $0.07 / 1M tokens
# output            ~ $1.10 / 1M tokens
# 这里不区分 cache，统一按 miss 估，给出保守上限。
PRICE_PROMPT_PER_MTOK = 0.27
PRICE_COMPLETION_PER_MTOK = 1.10


# ---------------- 数据结构 ----------------


@dataclass
class FormatResult:
    """一种 format 跑下来的统计。"""

    format: str
    success: bool
    reason: str
    steps: int
    tool_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    wall_time_sec: float
    notes: str
    trace_path: str
    error: str | None = None  # 抛异常时填


# ---------------- 单 run ----------------


def run_one(
    fmt_name: str,
    runs_dir: Path,
    quiet_console: Console,
    api_key: str,
    base_url: str,
    extra_api_keys: list[str] | None = None,
) -> FormatResult:
    """跑一次 (deepseek-chat, fmt_name, TASK)。

    quiet_console: 一个 quiet=True 的 rich Console，吃掉 UI 输出。
    extra_api_keys: 备用 key pool；遇到 rate limit/auth/timeout 时 provider 自动 cycle。
    """
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    trace_filename = f"{fmt_name}_{timestamp}.json"
    trace_path = runs_dir / trace_filename

    workdir = Path(tempfile.mkdtemp(prefix=f"miniharness-ablation-{fmt_name}-"))
    t0 = time.time()

    provider_kwargs: dict[str, Any] = {
        "model": MODEL,
        "api_key": api_key,
        "base_url": base_url,
    }
    if extra_api_keys:
        provider_kwargs["extra_api_keys"] = extra_api_keys

    try:
        # 每次 run 构造干净的 provider + tools + agent
        provider = make_provider(PROVIDER_NAME, **provider_kwargs)
        registry = build_default_registry()
        fmt = get_format(fmt_name)
        ui = TerminalUI(console=quiet_console, verbose=False)

        agent = Agent(
            provider=provider,
            tools=registry,
            tool_format=fmt,
            ui=ui,
            max_iter=MAX_ITER,
        )

        run = agent.run(task=TASK, workdir=workdir)

    except Exception as exc:
        wall = time.time() - t0
        err = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        result = FormatResult(
            format=fmt_name,
            success=False,
            reason="exception",
            steps=0,
            tool_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            wall_time_sec=wall,
            notes=f"exception during run: {type(exc).__name__}: {exc}",
            trace_path=str(trace_path),
            error=err,
        )
        # 写一个最小 trace 文件方便后续翻看
        trace_path.write_text(
            json.dumps({"format": fmt_name, "error": err}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return result

    wall = time.time() - t0
    total_tok = run.total_tokens

    # 判断 budget
    budget_exceeded = total_tok > TOKEN_BUDGET_PER_RUN

    # notes 说明
    if budget_exceeded:
        notes = f"budget_exceeded ({total_tok} > {TOKEN_BUDGET_PER_RUN})"
    elif run.success and run.reason == "finished":
        notes = f"OK (finished via tool); finish_summary={run.finish_summary!r}"
    elif run.success and run.reason == "end_turn":
        notes = "OK (ended via end_turn without finish call)"
    else:
        # 失败：尽量给出"第几步出问题"。max_iter 时 trace 最后一步通常就是堵点。
        last_step = run.steps
        last_tool = ""
        last_err = ""
        if run.trace:
            last_entry = run.trace[-1]
            calls = last_entry.get("tool_calls", [])
            results = last_entry.get("results", [])
            if calls:
                last_tool = calls[-1].get("name", "")
            for r in results:
                if r.get("is_error"):
                    last_err = (r.get("content") or "")[:120].replace("\n", " ")
                    break
        notes = (
            f"FAIL reason={run.reason} at step={last_step} "
            f"last_tool={last_tool!r} last_err={last_err!r}"
        )

    # 持久化完整 trace
    trace_blob: dict[str, Any] = {
        "meta": {
            "format": fmt_name,
            "provider": PROVIDER_NAME,
            "model": MODEL,
            "task": TASK,
            "max_iter": MAX_ITER,
            "timestamp": timestamp,
            "wall_time_sec": wall,
            "workdir": str(workdir),
        },
        "summary": {
            "success": run.success,
            "reason": run.reason,
            "steps": run.steps,
            "total_tool_calls": run.total_tool_calls,
            "prompt_tokens": run.prompt_tokens,
            "completion_tokens": run.completion_tokens,
            "total_tokens": run.total_tokens,
            "finish_summary": run.finish_summary,
            "budget_exceeded": budget_exceeded,
        },
        "trace": run.trace,
    }
    trace_path.write_text(json.dumps(trace_blob, ensure_ascii=False, indent=2), encoding="utf-8")

    return FormatResult(
        format=fmt_name,
        success=run.success and not budget_exceeded,
        reason=run.reason if not budget_exceeded else "budget_exceeded",
        steps=run.steps,
        tool_calls=run.total_tool_calls,
        prompt_tokens=run.prompt_tokens,
        completion_tokens=run.completion_tokens,
        total_tokens=total_tok,
        wall_time_sec=wall,
        notes=notes,
        trace_path=str(trace_path),
        error=None,
    )


# ---------------- 汇总 ----------------


def render_markdown_table(results: list[FormatResult]) -> str:
    """生成 markdown 对比表。"""
    header = (
        "| format | success | reason | steps | tool_calls | prompt_tok "
        "| completion_tok | total_tok | wall_sec | notes |"
    )
    sep = (
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|"
    )
    lines = [header, sep]
    for r in results:
        success = "OK" if r.success else "FAIL"
        # 把 notes 里的 | 转义
        notes = r.notes.replace("|", "\\|")
        lines.append(
            f"| `{r.format}` | {success} | {r.reason} | {r.steps} | {r.tool_calls} "
            f"| {r.prompt_tokens:,} | {r.completion_tokens:,} | {r.total_tokens:,} "
            f"| {r.wall_time_sec:.1f} | {notes} |"
        )
    return "\n".join(lines)


def estimate_cost_usd(results: list[FormatResult]) -> tuple[int, int, float]:
    """估算 3 个 run 总成本（USD，保守上限：全部按 cache miss 算）。"""
    p_tok = sum(r.prompt_tokens for r in results)
    c_tok = sum(r.completion_tokens for r in results)
    cost = (p_tok / 1_000_000) * PRICE_PROMPT_PER_MTOK + (c_tok / 1_000_000) * PRICE_COMPLETION_PER_MTOK
    return p_tok, c_tok, cost


def write_results_md(results: list[FormatResult], out_path: Path) -> None:
    """写 experiments/results_v0.md。"""
    table = render_markdown_table(results)
    p_tok, c_tok, cost = estimate_cost_usd(results)

    # observations 部分根据 results 自动生成 + 留人工增补空间
    obs_lines: list[str] = []

    # 谁成功了 / 谁失败了
    ok_fmts = [r.format for r in results if r.success]
    fail_fmts = [r.format for r in results if not r.success]
    if ok_fmts and fail_fmts:
        obs_lines.append(
            f"- **Format matters**: `{', '.join(ok_fmts)}` completed the task; "
            f"`{', '.join(fail_fmts)}` did not. Same model, same task, "
            f"only the tool-call protocol differs."
        )
    elif ok_fmts and not fail_fmts:
        obs_lines.append(
            f"- All three formats ({', '.join(ok_fmts)}) completed the task. "
            f"Pure success rate isn't discriminative here — look at steps and tokens instead."
        )
    elif fail_fmts and not ok_fmts:
        obs_lines.append(
            f"- All three formats failed on this task. "
            f"Either the task is too hard for DeepSeek-Chat at max_iter={MAX_ITER}, "
            f"or the system prompt isn't strong enough — both worth investigating."
        )

    # 步数 / token 比较
    if all(r.success for r in results) and len(results) >= 2:
        by_steps = sorted(results, key=lambda r: r.steps)
        by_tok = sorted(results, key=lambda r: r.total_tokens)
        obs_lines.append(
            f"- **Steps**: `{by_steps[0].format}` finished fastest "
            f"({by_steps[0].steps} steps), `{by_steps[-1].format}` slowest "
            f"({by_steps[-1].steps} steps)."
        )
        obs_lines.append(
            f"- **Tokens**: `{by_tok[0].format}` used fewest total tokens "
            f"({by_tok[0].total_tokens:,}), `{by_tok[-1].format}` used most "
            f"({by_tok[-1].total_tokens:,}). "
            f"native_json typically wins on tokens because tool schemas don't pollute the prompt; "
            f"xml/prompt formats pay a fixed cost up front to teach the model the syntax."
        )

    # 异常
    for r in results:
        if r.error:
            obs_lines.append(
                f"- `{r.format}` raised an exception: "
                f"`{r.notes}`. See trace `{r.trace_path}` for full traceback."
            )

    if not obs_lines:
        obs_lines.append("- (no auto-observations — see the table above)")

    body = f"""# Ablation v0.01 — DeepSeek × Tool Format

> Single-shot ablation. One run per (model, format) cell. Future versions will run multiple
> seeds per cell and report mean ± std.

## Setup

- **Provider**: `{PROVIDER_NAME}`
- **Model**: `{MODEL}`
- **Tool formats**: {", ".join(f"`{f}`" for f in FORMATS)}
- **Task**:

  > {TASK}

- **Max iterations per run**: {MAX_ITER}
- **Token budget per run**: {TOKEN_BUDGET_PER_RUN:,} (runs exceeding this are flagged `budget_exceeded`)
- **Tools available**: read_file / write_file / edit_file / list_dir / run_command / grep / finish

## Results

{table}

Reasons legend: `finished` = called the `finish` tool; `end_turn` = stopped without calling finish;
`max_iter` = hit iteration cap; `budget_exceeded` = total tokens > {TOKEN_BUDGET_PER_RUN:,};
`provider_error` / `parse_error` = harness aborted.

## Observations

{chr(10).join(obs_lines)}

## Cost (estimated, USD, upper bound assuming cache miss)

- prompt_tok: **{p_tok:,}**
- completion_tok: **{c_tok:,}**
- total: **${cost:.4f}**
- Pricing assumed: ${PRICE_PROMPT_PER_MTOK}/M prompt, ${PRICE_COMPLETION_PER_MTOK}/M completion.

## Caveats (read this before believing the numbers)

- **n=1 per cell.** Differences smaller than 2× should be treated as noise, not signal.
- **One task.** FizzBuzz is the easy end of "real" coding work. Results on harder tasks
  (multi-file refactors, debugging real failures) will likely amplify format differences.
- **One model.** DeepSeek-Chat has been explicitly trained on tool use; weaker base models
  may show much larger gaps between native_json vs prompt-driven formats.
- **No retry on transient API errors** (we retry once at most). Network flake can cost a run.
- **Cache pricing not modeled.** DeepSeek's prompt cache is cheap; real cost is lower.
"""
    out_path.write_text(body, encoding="utf-8")


# ---------------- 主入口 ----------------


def main() -> int:
    cfg.load_env()
    creds = cfg.get_credentials(PROVIDER_NAME)
    if creds is None:
        print(
            f"[ablation] no API key for {PROVIDER_NAME}; "
            f"set DEEPSEEK_API_KEY in .env and retry.",
            file=sys.stderr,
        )
        return 1

    # 目录准备
    exp_root = Path(__file__).resolve().parent
    runs_dir = exp_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    results_md = exp_root / "results_v0.md"

    # 抑制 UI：用一个 record=False, file=devnull 风格的 Console
    # rich Console 没有内置 "quiet"，最干净的做法是给它一个写到 devnull 的 file 句柄。
    devnull = open(os.devnull, "w")  # noqa: SIM115 -- 程序退出时自然回收
    quiet_console = Console(file=devnull, force_terminal=False, width=120)

    # 同时保留一个 stdout 控制台，用于打印进度（不是 UI，是元信息）
    stdout = Console()

    stdout.print(f"[bold]Ablation v0.01[/bold] | provider={PROVIDER_NAME} | model={MODEL}")
    stdout.print(f"task: {TASK}\n")

    total_budget = 80_000
    used_budget = 0
    results: list[FormatResult] = []

    for fmt_name in FORMATS:
        # 预算守门：剩余预算不够再跑一个，就跳过
        if used_budget >= total_budget:
            stdout.print(
                f"[yellow]skipping {fmt_name}: aggregate budget ({total_budget}) exhausted "
                f"(used {used_budget})[/yellow]"
            )
            results.append(
                FormatResult(
                    format=fmt_name,
                    success=False,
                    reason="not_run",
                    steps=0,
                    tool_calls=0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    wall_time_sec=0.0,
                    notes="not_run (aggregate budget exhausted)",
                    trace_path="",
                )
            )
            continue

        stdout.print(f"[cyan]running format={fmt_name}...[/cyan]")
        # 一次重试：API 失败再试一次
        result = run_one(
            fmt_name=fmt_name,
            runs_dir=runs_dir,
            quiet_console=quiet_console,
            api_key=creds.api_key,
            base_url=creds.base_url or "https://api.deepseek.com/v1",
            extra_api_keys=creds.extra_api_keys,
        )
        if result.error and "provider_error" not in result.notes:
            # 抛了非 provider_error 异常的，原则上别盲目重试。但 API 限流也可能落到这里。
            # 简单起见：如果是网络相关关键词出现在 error 里，重试一次。
            err_lower = (result.error or "").lower()
            if any(k in err_lower for k in ("timeout", "connection", "rate", "429", "5xx", "502", "503", "504")):
                stdout.print(f"[yellow]retrying {fmt_name} after error...[/yellow]")
                result = run_one(
                    fmt_name=fmt_name,
                    runs_dir=runs_dir,
                    quiet_console=quiet_console,
                    api_key=creds.api_key,
                    base_url=creds.base_url or "https://api.deepseek.com/v1",
                )

        used_budget += result.total_tokens
        stdout.print(
            f"  -> success={result.success} steps={result.steps} "
            f"tokens={result.total_tokens} wall={result.wall_time_sec:.1f}s"
        )
        results.append(result)

    # 写汇总
    write_results_md(results, results_md)

    # 打印汇总表
    stdout.print()
    stdout.print(render_markdown_table(results))

    p_tok, c_tok, cost = estimate_cost_usd(results)
    stdout.print()
    stdout.print(
        f"[bold]Totals[/bold]: prompt_tok={p_tok:,} completion_tok={c_tok:,} "
        f"est_cost=${cost:.4f}"
    )
    stdout.print(f"results -> {results_md}")
    stdout.print(f"traces  -> {runs_dir}/")

    devnull.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""CLI 粘合层。

只负责把命令行参数翻译成 Agent.run() 的输入，不做任何业务逻辑。
设计原则：保持薄，所有"有意思的"决策都在 Agent / Provider / ToolFormat 里。

入口在 pyproject [project.scripts]：
    miniharness = "miniharness.cli:app"
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer

from miniharness import __version__
from miniharness import config as cfg
from miniharness.agent import Agent
from miniharness.formats import get_format
from miniharness.providers import make_provider
from miniharness.tools import build_default_registry
from miniharness.ui import TerminalUI

# typer 主应用对象——pyproject 的 [project.scripts] 直接引用它
app = typer.Typer(
    help="miniharness — a minimal coding-agent harness.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command("version")
def version_cmd() -> None:
    """打印 miniharness 版本号。"""
    typer.echo(__version__)


@app.command("list-providers")
def list_providers_cmd() -> None:
    """列出 .env / 环境变量里已配置的 provider。"""
    # 先加载 .env，否则环境变量可能没注入
    cfg.load_env()
    configured = cfg.list_configured_providers()
    if not configured:
        typer.echo(
            "no provider configured.\n"
            "create a .env file (or export env vars) with one of:\n"
            "  DEEPSEEK_API_KEY / KIMI_API_KEY / GLM_API_KEY / "
            "QWEN_API_KEY / ANTHROPIC_API_KEY"
        )
        return
    typer.echo("configured providers:")
    for name in configured:
        typer.echo(f"  - {name}")


@app.command("run")
def run_cmd(
    task: str = typer.Argument(..., help="任务描述，自然语言。"),
    provider: str = typer.Option(
        None,
        "--provider",
        "-p",
        help="provider 名: deepseek/kimi/glm/qwen/anthropic/mock。缺省读环境变量。",
    ),
    model: str = typer.Option(
        None,
        "--model",
        "-m",
        help="模型名。缺省读环境变量。",
    ),
    tool_format: str = typer.Option(
        "native_json",
        "--tool-format",
        "-f",
        help="工具调用协议: native_json / xml / prompt。",
    ),
    workdir: Path = typer.Option(
        Path("."),
        "--workdir",
        "-w",
        help="Agent 的工作目录（沙盒根）。所有文件操作以它为根。",
    ),
    max_iter: int = typer.Option(
        30,
        "--max-iter",
        help="Agent Loop 最大迭代轮数。防失控烧 token。",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="详细模式：打印工具完整入参与输出。",
    ),
) -> None:
    """跑一个 Agent 任务。"""
    # 1. 加载 .env
    cfg.load_env()

    # 2. 选 provider / model
    if provider is None:
        provider = cfg.get_default_provider()
    if model is None:
        model = cfg.get_default_model()

    # 3. mock 走单独分支：CLI 不构造 script，直接退出建议用 Python API
    if provider.lower() == "mock":
        typer.echo(
            "mock provider 仅供测试，请用 Python API 调用（CLI 无法构造 script）",
            err=True,
        )
        raise typer.Exit(code=1)

    # 4. 取凭证；anthropic 之外的 OpenAI 兼容厂商需要 api_key + base_url
    creds = cfg.get_credentials(provider)
    if creds is None:
        typer.echo(
            f"no credentials for provider {provider!r}. "
            f"set env var or .env entry first (run `miniharness list-providers` to check).",
            err=True,
        )
        raise typer.Exit(code=1)

    # 5. 构造 Provider
    # make_provider 对不同 provider 的 kwargs 不一样：
    # - OpenAI 兼容：api_key + base_url + model
    # - anthropic：api_key + model
    provider_kwargs: dict = {"model": model, "api_key": creds.api_key}
    if creds.base_url is not None:
        provider_kwargs["base_url"] = creds.base_url
    if creds.extra_api_keys:
        # 仅 OpenAI 兼容厂商真用得上；make_provider 对 anthropic/mock 会自动忽略
        provider_kwargs["extra_api_keys"] = creds.extra_api_keys

    try:
        prov = make_provider(provider, **provider_kwargs)
    except Exception as exc:
        typer.echo(f"failed to construct provider: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    # 6. 构造 tools + format + ui
    registry = build_default_registry()
    try:
        fmt = get_format(tool_format)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    ui = TerminalUI(verbose=verbose)

    # 7. workdir 兜底
    workdir_resolved = workdir.expanduser().resolve()
    if not workdir_resolved.exists():
        typer.echo(f"workdir 不存在: {workdir_resolved}", err=True)
        raise typer.Exit(code=1)
    if not workdir_resolved.is_dir():
        typer.echo(f"workdir 不是目录: {workdir_resolved}", err=True)
        raise typer.Exit(code=1)

    # 8. 跑 Agent
    agent = Agent(
        provider=prov,
        tools=registry,
        tool_format=fmt,
        ui=ui,
        max_iter=max_iter,
    )
    run = agent.run(task=task, workdir=workdir_resolved)

    # 9. 退出码
    if run.success:
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    app()

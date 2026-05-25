"""周一拿到 API key 后用的真模型 smoke 脚本。

设计意图：
- 无 key 环境也能跑：friendly 提示 + exit 0，不报错
- 有 key 时：跑一个 trivial 任务（写文件 + run_command 验证），打印结果
- 不引入任何重型依赖（torch / transformers / tiktoken 等）

用法：
    python scripts/smoke_test.py --provider deepseek
    python scripts/smoke_test.py --provider kimi --model moonshot-v1-32k
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from miniharness import config as cfg
from miniharness.agent import Agent
from miniharness.formats import get_format
from miniharness.providers import make_provider
from miniharness.tools import build_default_registry
from miniharness.ui import TerminalUI


# 各 provider 的默认模型——选最便宜/最稳的入门款。
# 真实场景可通过 --model 覆盖。
_DEFAULT_MODELS = {
    "deepseek": "deepseek-chat",
    "kimi": "moonshot-v1-8k",
    "glm": "glm-4-flash",
    "qwen": "qwen-plus",
}


SMOKE_TASK = (
    "Create a file named greet.py that prints 'hello miniharness' "
    "when run. Then verify by running it with `python greet.py` and "
    "checking the output. Call finish when done."
)


def main() -> int:
    parser = argparse.ArgumentParser(description="miniharness real-model smoke test")
    parser.add_argument(
        "--provider",
        default="deepseek",
        choices=list(_DEFAULT_MODELS.keys()),
        help="要测试的 provider。默认 deepseek。",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="模型名。缺省按 provider 选默认款。",
    )
    parser.add_argument(
        "--tool-format",
        default="native_json",
        choices=["native_json", "xml", "prompt"],
        help="工具调用协议。默认 native_json。",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=10,
        help="最大迭代轮数。smoke 任务很小，10 足够。",
    )
    args = parser.parse_args()

    # 1. 加载 .env
    cfg.load_env()

    # 2. 检查凭证——无 key 友好退出，不报错
    creds = cfg.get_credentials(args.provider)
    if creds is None:
        print(
            f"no API key for {args.provider}, configure in .env "
            f"(env var: {args.provider.upper()}_API_KEY). "
            f"skipping smoke test."
        )
        # 注意：这里 exit 0，因为"没 key 而跳过"不算失败
        return 0

    # 3. 选模型
    model = args.model or _DEFAULT_MODELS[args.provider]

    # 4. 构造 Provider
    provider_kwargs: dict = {"model": model, "api_key": creds.api_key}
    if creds.base_url is not None:
        provider_kwargs["base_url"] = creds.base_url
    if creds.extra_api_keys:
        provider_kwargs["extra_api_keys"] = creds.extra_api_keys

    try:
        prov = make_provider(args.provider, **provider_kwargs)
    except Exception as exc:
        print(f"failed to construct provider: {exc}", file=sys.stderr)
        return 1

    # 5. 在临时目录里跑（避免污染当前目录）
    with tempfile.TemporaryDirectory(prefix="miniharness-smoke-") as td:
        workdir = Path(td)
        print(f"[smoke] provider={args.provider} model={model} workdir={workdir}")

        registry = build_default_registry()
        fmt = get_format(args.tool_format)
        ui = TerminalUI(verbose=False)

        agent = Agent(
            provider=prov,
            tools=registry,
            tool_format=fmt,
            ui=ui,
            max_iter=args.max_iter,
        )

        try:
            run = agent.run(task=SMOKE_TASK, workdir=workdir)
        except Exception as exc:
            print(f"[smoke] agent crashed: {exc}", file=sys.stderr)
            return 1

        # 6. 报告
        print()
        print(f"[smoke] success={run.success} reason={run.reason} "
              f"steps={run.steps} tool_calls={run.total_tool_calls} "
              f"tokens={run.total_tokens}")
        if run.finish_summary:
            print(f"[smoke] finish_summary: {run.finish_summary}")

        # 检查文件是否真被创建——给个最朴素的额外校验
        greet = workdir / "greet.py"
        if greet.exists():
            print(f"[smoke] greet.py created ({greet.stat().st_size} bytes)")
        else:
            print("[smoke] WARN: greet.py was NOT created in workdir")

    return 0 if run.success else 1


if __name__ == "__main__":
    sys.exit(main())

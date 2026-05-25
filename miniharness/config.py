"""配置加载。

读取 .env 或环境变量，统一管理 provider 凭证 + 默认值。
不引入额外配置框架（pydantic-settings 等），保持简单。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class ProviderCredentials:
    """单个 provider 的凭证 + 端点。

    支持 key pool：api_key 是主 key（永远是 pool 第一个），extra_api_keys 是备用。
    Provider 内部遇到 RateLimit/Auth/Timeout 类错误时会 cycle 到下一个 key。
    """

    api_key: str
    base_url: str | None = None  # Anthropic 不需要 base_url，None 即用 SDK 默认
    extra_api_keys: list[str] = field(default_factory=list)

    @property
    def all_keys(self) -> list[str]:
        """完整 key pool（主 key + 备用 key）。"""
        return [self.api_key, *self.extra_api_keys]


# 各 provider 在环境变量里的 key 名称
# 设计权衡：宁可每家显式写一条，也不动态拼字符串——读起来更清楚
# 每家都支持两种 env var：
#   - 单数（XXX_API_KEY）：传统单 key
#   - 复数（XXX_API_KEYS）：逗号分隔的 key pool，优先级高于单数
_PROVIDER_ENV_MAP = {
    "deepseek": {
        "key": "DEEPSEEK_API_KEY",
        "keys_plural": "DEEPSEEK_API_KEYS",
        "url": "DEEPSEEK_BASE_URL",
        "default_url": "https://api.deepseek.com/v1",
    },
    "kimi": {
        "key": "KIMI_API_KEY",
        "keys_plural": "KIMI_API_KEYS",
        "url": "KIMI_BASE_URL",
        "default_url": "https://api.moonshot.cn/v1",
    },
    "glm": {
        "key": "GLM_API_KEY",
        "keys_plural": "GLM_API_KEYS",
        "url": "GLM_BASE_URL",
        "default_url": "https://open.bigmodel.cn/api/paas/v4",
    },
    "qwen": {
        "key": "QWEN_API_KEY",
        "keys_plural": "QWEN_API_KEYS",
        "url": "QWEN_BASE_URL",
        "default_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    },
    "anthropic": {
        "key": "ANTHROPIC_API_KEY",
        "keys_plural": "ANTHROPIC_API_KEYS",
        "url": None,
        "default_url": None,
    },
}


def load_env(env_file: Path | str | None = None) -> None:
    """加载 .env。可显式指定路径，否则在 cwd 找 .env。
    幂等——多次调用无副作用。"""
    if env_file is None:
        load_dotenv()
    else:
        load_dotenv(env_file)


def get_credentials(provider: str) -> ProviderCredentials | None:
    """读取某个 provider 的凭证。
    返回 None 表示没配置（让上层决定怎么处理：报错 / fallback / 跳过 ablation 项）。

    key 解析顺序：
        1. 复数环境变量（XXX_API_KEYS，逗号分隔），允许 key pool。
        2. 若复数不存在，回退单数环境变量（XXX_API_KEY）。
    两个都没有 → 返回 None。
    """
    if provider not in _PROVIDER_ENV_MAP:
        return None

    spec = _PROVIDER_ENV_MAP[provider]

    # 1. 优先读复数（key pool）
    all_keys: list[str] = []
    plural_var = spec.get("keys_plural")
    if plural_var:
        plural_val = os.environ.get(plural_var, "").strip()
        if plural_val:
            all_keys = [k.strip() for k in plural_val.split(",") if k.strip()]

    # 2. 回退单数
    if not all_keys:
        single_val = os.environ.get(spec["key"], "").strip()
        if single_val:
            all_keys = [single_val]

    if not all_keys:
        return None

    base_url: str | None = None
    if spec["url"] is not None:
        base_url = os.environ.get(spec["url"], "").strip() or spec["default_url"]

    return ProviderCredentials(
        api_key=all_keys[0],
        base_url=base_url,
        extra_api_keys=all_keys[1:],
    )


def get_default_provider() -> str:
    """默认 provider。优先环境变量，fallback 到 deepseek（最便宜最稳）。"""
    return os.environ.get("MINIHARNESS_DEFAULT_PROVIDER", "deepseek")


def get_default_model() -> str:
    """默认 model。"""
    return os.environ.get("MINIHARNESS_DEFAULT_MODEL", "deepseek-chat")


def list_configured_providers() -> list[str]:
    """枚举当前环境配置好的 provider（用于 CLI --list 子命令）。"""
    return [name for name in _PROVIDER_ENV_MAP if get_credentials(name) is not None]

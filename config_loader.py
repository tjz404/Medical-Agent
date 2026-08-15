"""Configuration loader for YAML-based business parameters.

职责分离：
- .env: 敏感凭证（API keys, tokens）→ 不提交到 git
- config.yaml: 业务参数（超时、阈值、路由规则）→ 提交到 git
- config.py: 运行时配置类（从两者读取并封装）
"""

import os
from typing import Any, Dict

import yaml


def load_yaml_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_environment() -> str:
    """Get current environment from APP_ENV variable (default: dev)."""
    return os.getenv("APP_ENV", "dev").lower()


def get_env_config(config: Dict[str, Any], env: str = None) -> Dict[str, Any]:
    """Get environment-specific configuration."""
    if env is None:
        env = get_environment()

    if env not in config.get("environments", {}):
        raise ValueError(f"Unknown environment: {env}. Valid: {list(config.get('environments', {}).keys())}")

    return config["environments"][env]


# Load config at module level
_yaml_config = load_yaml_config()
_current_env = get_environment()
_env_config = get_env_config(_yaml_config, _current_env)


def get_config(key_path: str, default: Any = None) -> Any:
    """Get configuration value by dot-separated key path.

    Examples:
        get_config("rag.chunk_size")  # 从通用配置读取
        get_config("api.rate_limit")  # 从环境配置读取
    """
    # Try environment-specific config first
    keys = key_path.split(".")
    value = _env_config
    for key in keys:
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            # Fallback to common config
            value = _yaml_config
            for k in keys:
                if isinstance(value, dict) and k in value:
                    value = value[k]
                else:
                    return default
            break
    return value if value != _yaml_config and value != _env_config else default

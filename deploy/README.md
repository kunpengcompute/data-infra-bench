# deploy 目录

| 文件 | 内容 |
|---|---|
| `benchmark_env_pins.yml` | `xarch` / `xdj` 锁定版本；`scripts/env/check_env_pins.py` 以此核对实际安装 |
| `requirements-cross-arch.txt` | `xarch` 的 pip 依赖清单 |

安装步骤见 `docs/ops/INSTALL_DEPLOY.md`。`pyproject.toml` 与 `uv.lock` 提供与本目录一致的 uv 安装方式。

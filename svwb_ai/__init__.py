"""影之诗：超凡世界（SVWB）双端高智力 AI 参谋与代打系统。"""

from __future__ import annotations

import importlib

__all__ = ["swb_core"]


def __getattr__(name: str):
    if name == "swb_core":
        try:
            mod = importlib.import_module("svwb_ai.swb_core")
        except ModuleNotFoundError as exc:
            raise ImportError(
                "尚未编译 Rust 扩展模块 svwb_ai/swb_core.pyd，请先运行 cargo build --profile dev-search --features python-numpy 并复制 swb_core.dll 为 svwb_ai/swb_core.pyd"
            ) from exc
        globals()["swb_core"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

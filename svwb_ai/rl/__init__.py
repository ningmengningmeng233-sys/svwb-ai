"""SVWB 强化学习与五道质检门禁包。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from svwb_ai.rl.distill import DistillConfig, run_stage_a_distillation
    from svwb_ai.rl.gates import GateConfig, GateReport, evaluate_five_gates
    from svwb_ai.rl.model import EntityActionNet, LocalInferenceEngine
    from svwb_ai.rl.ppo_league import PPOConfig, attribute_step_rewards, run_stage_b_ppo_league

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_PATH = _REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"
DEFAULT_LETHAL_BENCHMARK_PATH = _REPO_ROOT / "data" / "benchmarks" / "lethal_100.json"
DEFAULT_TACTICAL_BENCHMARK_PATH = _REPO_ROOT / "data" / "benchmarks" / "tactical_120.json"

_BUNDLE_LOADED = False


def ensure_bundle_loaded(bundle_path: Path | str | None = None) -> None:
    """确保 swb_core 全局卡牌/规则包已加载（幂等）。"""
    global _BUNDLE_LOADED
    if _BUNDLE_LOADED:
        return
    from svwb_ai import swb_core

    path = str(bundle_path or DEFAULT_BUNDLE_PATH)
    swb_core.load_bundle(path)
    _BUNDLE_LOADED = True


__all__ = [
    "DEFAULT_BUNDLE_PATH",
    "DEFAULT_LETHAL_BENCHMARK_PATH",
    "DEFAULT_TACTICAL_BENCHMARK_PATH",
    "ensure_bundle_loaded",
]

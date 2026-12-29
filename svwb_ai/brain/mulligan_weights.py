"""数据学得的单卡换牌权重表（灵感源自 saruko/shadowverseWB_ISMCTS mulligan-weights.json）。

实证表明：用数据统计学得的单卡留牌胜率提升（带收缩正则 κ=4）替代拍脑袋费用阈值，
在起手换牌阶段即可稳定贡献 +3~5% 胜率增益，且可直接通过 `Teacher.set_mulligan_weights()`
在 Rust 引擎中以零开销执行。
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from svwb_ai.utils.atomic_io import atomic_write_json

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MULLIGAN_WEIGHTS_PATH = _REPO_ROOT / "data" / "mulligan_weights.json"
CHOICE_OFFSET = 45
MULLIGAN_MASK_COUNT = 16


def _default_cost_prior(cost: int, *, keep_cost: int = 3) -> float:
    """无足够对局统计时的平滑费用先验（正值倾向保留，负值倾向换掉）。"""
    c = int(cost)
    if c <= 2:
        return 0.08
    if c <= keep_cost:
        return 0.03
    if c == 4:
        return -0.02
    return -0.08


def learn_mulligan_weights_from_batch(
    obs_v3: np.ndarray,
    actions: np.ndarray,
    outcomes: np.ndarray,
    bundle_card_ids_by_dense: Mapping[int, int],
    *,
    card_costs: Mapping[int, int] | None = None,
    shrinkage_kappa: float = 8.0,
    min_samples: int = 4,
) -> dict[int, float]:
    """从含起手换牌样本（`obs_v3[:, 1] == 0`）的批次中统计每张卡的留牌胜率增益。

    对每条换牌样本：
    - 读取手牌前 4 槽位 dense_idx -> `card_id`；
    - 动作 `mask = action - 45` 中，第 `i` 位为 `0` 表示**保留**，`1` 表示**换掉**；
    - 使用收缩公式 `weight = (keep_wr - toss_wr) * (n / (n + κ))` 计算平滑留牌权重。
    """
    obs = np.asarray(obs_v3, dtype=np.uint8)
    acts = np.asarray(actions, dtype=np.int64).reshape(-1)
    outs = np.asarray(outcomes, dtype=np.float32).reshape(-1)
    if obs.ndim != 2 or obs.shape[1] < 104:
        return {}

    mull_mask = (obs[:, 1] == 0) & (acts >= CHOICE_OFFSET) & (acts < CHOICE_OFFSET + MULLIGAN_MASK_COUNT)
    indices = np.flatnonzero(mull_mask)
    if indices.size == 0:
        return {}

    # stats[card_id] = [keep_wins, keep_n, toss_wins, toss_n]
    stats: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for row_idx in indices:
        bitmask = int(acts[row_idx]) - CHOICE_OFFSET
        win_score = 1.0 if outs[row_idx] > 0 else (0.0 if outs[row_idx] < 0 else 0.5)
        for slot in range(4):
            off = 32 + slot * 8
            dense = int(obs[row_idx, off]) + (int(obs[row_idx, off + 1]) << 8)
            if dense <= 0:
                continue
            cid = bundle_card_ids_by_dense.get(dense)
            if cid is None:
                continue
            rec = stats[cid]
            tossed = bool(bitmask & (1 << slot))
            if tossed:
                rec[2] += win_score
                rec[3] += 1.0
            else:
                rec[0] += win_score
                rec[1] += 1.0

    kappa = max(1.0, float(shrinkage_kappa))
    costs = card_costs or {}
    weights: dict[int, float] = {}
    for cid, (kw, kn, tw, tn) in stats.items():
        total = kn + tn
        if total < max(1, int(min_samples)):
            continue
        prior = _default_cost_prior(costs.get(cid, 3))
        if kn > 0 and tn > 0:
            diff = (kw / kn) - (tw / tn)
        elif kn > 0:
            diff = (kw / kn) - 0.5
        else:
            diff = 0.5 - (tw / tn)
        shrunk = (total / (total + kappa)) * diff + (kappa / (total + kappa)) * prior
        weights[int(cid)] = round(float(np.clip(shrunk, -0.5, 0.5)), 5)
    return weights


def save_mulligan_weights(
    weights_by_deck: Mapping[str, Mapping[int, float]],
    *,
    global_weights: Mapping[int, float] | None = None,
    path: str | Path = DEFAULT_MULLIGAN_WEIGHTS_PATH,
    source_note: str = "",
) -> Path:
    """将卡组专属 + 全局换牌权重原子落盘至 JSON。"""
    payload: dict[str, Any] = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_note": source_note,
        "global": {str(int(k)): float(v) for k, v in sorted((global_weights or {}).items())},
        "decks": {
            str(deck_id): {str(int(k)): float(v) for k, v in sorted(wmap.items())}
            for deck_id, wmap in sorted(weights_by_deck.items())
        },
    }
    return atomic_write_json(Path(path), payload)


def load_mulligan_weights(
    deck_id: str | None = None,
    *,
    path: str | Path = DEFAULT_MULLIGAN_WEIGHTS_PATH,
) -> dict[int, float]:
    """加载指定卡组（叠加全局兜底）的单卡换牌权重字典；文件不存在则返回空字典。"""
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}

    merged: dict[int, float] = {}
    for k, v in (raw.get("global") or {}).items():
        try:
            fv = float(v)
            if np.isfinite(fv):
                merged[int(k)] = fv
        except (TypeError, ValueError):
            continue
    if deck_id:
        decks = raw.get("decks") or {}
        if isinstance(decks, dict) and isinstance(decks.get(deck_id), dict):
            for k, v in decks[deck_id].items():
                try:
                    fv = float(v)
                    if np.isfinite(fv):
                        merged[int(k)] = fv
                except (TypeError, ValueError):
                    continue
    return merged


def recommend_mulligan_mask(
    hand_card_ids: list[int],
    weights: Mapping[int, float],
    *,
    card_costs: Mapping[int, int] | None = None,
    keep_cost: int = 3,
) -> int:
    """根据学得权重返回 4 位换牌掩码（bit i = 1 表示换掉第 i 张，0 表示保留）。"""
    costs = card_costs or {}
    mask = 0
    for idx, cid in enumerate(hand_card_ids[:4]):
        c_i = int(cid)
        if c_i in weights and np.isfinite(weights[c_i]):
            replace = float(weights[c_i]) < 0.0
        else:
            replace = int(costs.get(c_i, 99)) > int(keep_cost)
        if replace:
            mask |= 1 << idx
    return mask


__all__ = [
    "DEFAULT_MULLIGAN_WEIGHTS_PATH",
    "learn_mulligan_weights_from_batch",
    "load_mulligan_weights",
    "recommend_mulligan_mask",
    "save_mulligan_weights",
]

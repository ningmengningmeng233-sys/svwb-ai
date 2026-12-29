"""16 世界 CRN 避死题库（Avoidable Death Pool）采集与回归评测器。

核心思路（借鉴 SephieLab 负样本回归池）：
- 从败局或关键高压局面中筛选「原策略走向死亡/大劣，但存在另一合法动作能在 16 组 CRN 公共随机世界中存活或翻盘」的局面；
- 持久化为紧凑 JSON 题库（每题存 `live_spec`、原败招、已验证更优招法、16 世界均值差 `min_delta`）；
- 新候选模型/搜索配置上线前可一键重跑避死题库，严格防范模型在新训版本中“旧伤复发”。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.utils.atomic_io import atomic_write_json

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AVOIDABLE_DEATH_POOL_PATH = _REPO_ROOT / "data" / "benchmarks" / "avoidable_death_pool.json"


@dataclass(frozen=True)
class AvoidableDeathCase:
    """单道避死回归题。"""

    case_id: str
    deck_id: str
    turn: int
    losing_action: int
    better_action: int
    losing_q: float
    better_q: float
    q_gap: float
    worlds: int
    live_spec: dict[str, Any]
    note: str = ""


def probe_avoidable_death(
    live_spec: Mapping[str, Any],
    losing_action: int,
    *,
    deck_id: str = "unknown",
    case_id: str = "",
    worlds: int = 16,
    beam: int = 16,
    reply: bool = True,
    min_q_gap: float = 0.12,
    seed: int = 2026,
    threads: int = 4,
    belief_kind: str = "pool",
    belief_data: dict[int, Any] | None = None,
) -> AvoidableDeathCase | None:
    """使用 16 世界 CRN 深入评估给定局面，判定 `losing_action` 是否为可避免失误。"""
    from svwb_ai import swb_core

    ensure_bundle_loaded()
    spec_dict = dict(live_spec)
    game = swb_core.live_build(json.dumps(spec_dict, ensure_ascii=False))
    legal = game.legal_actions()
    if len(legal) < 2 or int(losing_action) not in legal:
        return None

    teacher = swb_core.Teacher(
        worlds=max(1, int(worlds)),
        beam=max(6, int(beam)),
        reply=bool(reply),
        threads=max(1, int(threads)),
        seed=int(seed),
    )
    if belief_kind in ("oracle", "cheat"):
        teacher.set_belief(belief_kind)
    elif belief_data is not None:
        teacher.set_belief(belief_kind, belief_data)
    else:
        from svwb_ai.brain.profiler import OpponentProfiler

        prof = OpponentProfiler()
        if belief_kind == "arch":
            teacher.set_belief("arch", prof.arch_belief_all_classes(include_pool_fallback=True))
        elif belief_kind == "pool":
            teacher.set_belief("pool", prof.pool_belief_all_classes())
        else:
            raise ValueError(f"不支持的 belief_kind={belief_kind!r}")
    an = teacher.analyze(game)
    q_pairs = an.get("q") or []
    q_map = {int(a): float(v) for a, v in q_pairs if np.isfinite(float(v))}
    if int(losing_action) not in q_map or not q_map:
        return None

    best_act = max(q_map, key=lambda a: (q_map[a], -a))
    best_q = float(q_map[best_act])
    losing_q = float(q_map[int(losing_action)])
    gap = best_q - losing_q
    if best_act == int(losing_action) or gap < float(min_q_gap):
        return None

    turn = int(spec_dict.get("turn") or game.turn)
    cid = case_id or f"{deck_id}_t{turn}_a{losing_action}_vs_{best_act}"
    return AvoidableDeathCase(
        case_id=cid,
        deck_id=str(deck_id),
        turn=turn,
        losing_action=int(losing_action),
        better_action=int(best_act),
        losing_q=round(losing_q, 5),
        better_q=round(best_q, 5),
        q_gap=round(gap, 5),
        worlds=max(1, int(worlds)),
        live_spec=spec_dict,
        note=f"{worlds}W CRN 检出可避失误：动作 {losing_action} (Q={losing_q:+.3f}) 劣于 {best_act} (Q={best_q:+.3f})",
    )


def save_avoidable_death_pool(
    cases: Sequence[AvoidableDeathCase],
    path: str | Path = DEFAULT_AVOIDABLE_DEATH_POOL_PATH,
) -> Path:
    """将去重后的避死题库原子落盘。"""
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for c in cases:
        if c.case_id in seen:
            continue
        seen.add(c.case_id)
        uniq.append(asdict(c))
    payload = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "count": len(uniq),
        "items": uniq,
    }
    return atomic_write_json(Path(path), payload)


def load_avoidable_death_pool(
    path: str | Path = DEFAULT_AVOIDABLE_DEATH_POOL_PATH,
    *,
    deck_id: str | None = None,
) -> list[AvoidableDeathCase]:
    p = Path(path)
    if not p.is_file():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    items = raw.get("items", []) if isinstance(raw, dict) else []
    out: list[AvoidableDeathCase] = []
    for it in items:
        if not isinstance(it, Mapping):
            continue
        if deck_id is not None and str(it.get("deck_id", "")) != str(deck_id):
            continue
        out.append(
            AvoidableDeathCase(
                case_id=str(it["case_id"]),
                deck_id=str(it.get("deck_id", "")),
                turn=int(it.get("turn", 0)),
                losing_action=int(it["losing_action"]),
                better_action=int(it["better_action"]),
                losing_q=float(it.get("losing_q", 0.0)),
                better_q=float(it.get("better_q", 0.0)),
                q_gap=float(it.get("q_gap", 0.0)),
                worlds=int(it.get("worlds", 16)),
                live_spec=dict(it["live_spec"]),
                note=str(it.get("note", "")),
            )
        )
    return out


def evaluate_avoidable_death_pool(
    engine: Any,
    cases: Sequence[AvoidableDeathCase],
    *,
    min_avoid_rate: float = 0.70,
) -> dict[str, Any]:
    """用候选推理引擎对避死题库做回归评测：统计避开 `losing_action` 与命中 `better_action` 比率。"""
    from svwb_ai import swb_core

    ensure_bundle_loaded()
    total = len(cases)
    if total == 0:
        return {
            "total": 0,
            "avoided": 0,
            "matched_better": 0,
            "avoid_rate": 1.0,
            "better_rate": 1.0,
            "passed": True,
            "failures": [],
        }

    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    for c in cases:
        g = swb_core.live_build(json.dumps(c.live_spec, ensure_ascii=False))
        obs_arr = np.frombuffer(g.observation_v3(0), dtype=np.uint8).copy()
        obs_arr[995:1013] = 0  # 防止观战明牌 live_spec 泄漏对手已知手牌段
        obs_list.append(obs_arr)
        mask_list.append(np.frombuffer(g.mask(), dtype=np.uint8).astype(np.bool_))

    obs_batch = np.stack(obs_list, axis=0)
    mask_batch = np.stack(mask_list, axis=0)
    _, logits = engine.predict_batch(obs_batch, mask_batch)
    preds = np.argmax(logits, axis=-1)

    avoided = 0
    matched = 0
    failures: list[dict[str, Any]] = []
    for idx, c in enumerate(cases):
        pred = int(preds[idx])
        if pred != c.losing_action:
            avoided += 1
        else:
            failures.append(
                {
                    "case_id": c.case_id,
                    "deck_id": c.deck_id,
                    "predicted": pred,
                    "losing_action": c.losing_action,
                    "better_action": c.better_action,
                }
            )
        if pred == c.better_action:
            matched += 1

    avoid_rate = avoided / total
    better_rate = matched / total
    return {
        "total": total,
        "avoided": avoided,
        "matched_better": matched,
        "avoid_rate": round(avoid_rate, 4),
        "better_rate": round(better_rate, 4),
        "passed": avoid_rate >= float(min_avoid_rate),
        "failures": failures,
    }


__all__ = [
    "AvoidableDeathCase",
    "DEFAULT_AVOIDABLE_DEATH_POOL_PATH",
    "evaluate_avoidable_death_pool",
    "load_avoidable_death_pool",
    "probe_avoidable_death",
    "save_avoidable_death_pool",
]

"""五道质检门禁评估器：合法性零错误、100 题必杀、卡组专属战术题、CRN 配对统计外战与延迟门禁。

注意：本模块在导入阶段不依赖 `swb_core` 或 `svwb_ai.rl.model`，支持无扩展环境下的纯统计计算与报告反序列化。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from statistics import NormalDist
import time
from typing import Any

import numpy as np

from svwb_ai.decks import DeckRegistry, DeckSpec
from svwb_ai.rl import (
    DEFAULT_LETHAL_BENCHMARK_PATH,
    DEFAULT_TACTICAL_BENCHMARK_PATH,
    ensure_bundle_loaded,
)

OBS_V3_BYTES = 1024
ORACLE_OBS_BYTES = 256
ACTION_DIM = 112

VALID_CRN_EVAL_MODES: tuple[str, ...] = ("standard", "deployment")
VALID_CRN_BELIEF_MODES: tuple[str, ...] = ("oracle", "arch", "pool")

# 精确双侧 95% Student-t 分布临界值（df = 1..30），df > 30 采用 4 阶 Cornish-Fisher 展开
_T_CRIT_95_TABLE: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    13: 2.160369,
    14: 2.144787,
    15: 2.131450,
    16: 2.119905,
    17: 2.109816,
    18: 2.100922,
    19: 2.093024,
    20: 2.085963,
    21: 2.079614,
    22: 2.073873,
    23: 2.068658,
    24: 2.063899,
    25: 2.059539,
    26: 2.055529,
    27: 2.051831,
    28: 2.048407,
    29: 2.045230,
    30: 2.042272,
}


def _t_critical(df: int, confidence: float = 0.95) -> float:
    """返回自由度 df 的双侧 Student-t 临界值。"""
    if df < 1:
        return float("inf")
    conf = float(confidence)
    if not (0.0 < conf < 1.0):
        raise ValueError(f"confidence 必须在 (0, 1) 之间，当前为 {confidence}")
    if math.isclose(conf, 0.95, rel_tol=0.0, abs_tol=1e-9) and df in _T_CRIT_95_TABLE:
        return _T_CRIT_95_TABLE[df]
    z = NormalDist().inv_cdf(0.5 + 0.5 * conf)
    v = float(df)
    z2 = z * z
    z3 = z2 * z
    z5 = z3 * z2
    z7 = z5 * z2
    return float(
        z
        + (z3 + z) / (4.0 * v)
        + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * v * v)
        + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * v * v * v)
    )


def compute_paired_crn_stats(
    pair_records: Sequence[Mapping[str, Any] | float | int],
    *,
    min_winrate_gain: float = 0.0,
    min_seeds: int = 10,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """对同种子先后手配对 CRN 战绩计算配对差值、精确 t 分布 95% 置信区间与统计结论。

    每个种子（先手+后手两局）组成一个独立配对单元：`diff = cand_seed_score - base_seed_score`。
    判定规则：
    - `num_seeds < min_seeds` -> `"insufficient_evidence"`
    - `ci95_low > min_winrate_gain` -> `"pass"`
    - `ci95_high <= min_winrate_gain`（含全 0 差值） -> `"reject"`
    - 置信区间跨过阈值 -> `"insufficient_evidence"`
    """
    diffs: list[float] = []
    games_per_arm = 0
    for rec in pair_records:
        if isinstance(rec, Mapping):
            if "diff" in rec and rec["diff"] is not None:
                diff = float(rec["diff"])
            else:
                if "cand_first" in rec and "cand_second" in rec:
                    c_score = 0.5 * (float(rec["cand_first"]) + float(rec["cand_second"]))
                else:
                    c_score = float(rec["cand_score"])
                if "base_first" in rec and "base_second" in rec:
                    b_score = 0.5 * (float(rec["base_first"]) + float(rec["base_second"]))
                else:
                    b_score = float(rec["base_score"])
                diff = c_score - b_score
            diffs.append(diff)
            games_per_arm += int(rec.get("games_per_arm", 2))
        else:
            diffs.append(float(rec))
            games_per_arm += 2

    num_seeds = len(diffs)
    min_gain = float(min_winrate_gain)
    req_seeds = max(1, int(min_seeds))
    ci_method = "paired_t_ci95" if math.isclose(confidence, 0.95, abs_tol=1e-9) else f"paired_t_ci{int(round(confidence * 100))}"

    if num_seeds == 0:
        return {
            "num_seeds": 0,
            "games_per_arm": 0,
            "mean_diff": 0.0,
            "std_diff": 0.0,
            "se_diff": 0.0,
            "t_critical": None,
            "confidence": float(confidence),
            "min_winrate_gain": min_gain,
            "min_seeds": req_seeds,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "ci_method": ci_method,
            "verdict": "insufficient_evidence",
            "passed": False,
        }

    arr = np.asarray(diffs, dtype=np.float64)
    mean_diff = float(np.mean(arr))
    if num_seeds >= 2:
        std_diff = float(np.std(arr, ddof=1))
        se_diff = float(std_diff / math.sqrt(num_seeds))
        t_crit = _t_critical(num_seeds - 1, confidence=float(confidence))
        half_w = float(t_crit * se_diff)
    else:
        std_diff = 0.0
        se_diff = 0.0
        t_crit = float("inf")
        half_w = 0.0

    ci_low = float(mean_diff - half_w)
    ci_high = float(mean_diff + half_w)

    if num_seeds < req_seeds:
        verdict = "insufficient_evidence"
    elif ci_low > min_gain:
        verdict = "pass"
    elif ci_high <= min_gain:
        verdict = "reject"
    else:
        verdict = "insufficient_evidence"

    return {
        "num_seeds": int(num_seeds),
        "games_per_arm": int(games_per_arm),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "se_diff": se_diff,
        "t_critical": None if not math.isfinite(t_crit) else float(t_crit),
        "confidence": float(confidence),
        "min_winrate_gain": min_gain,
        "min_seeds": req_seeds,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "ci_method": ci_method,
        "verdict": verdict,
        "passed": verdict == "pass",
    }


def compute_stratified_cluster_bootstrap(
    pair_records: Sequence[Mapping[str, Any] | float | int],
    *,
    n_resamples: int = 5000,
    min_winrate_gain: float = 0.0,
    min_seeds: int = 10,
    confidence: float = 0.95,
    seed: int = 2026,
) -> dict[str, Any]:
    """分层 Cluster Bootstrap 95% 置信区间（默认 5,000 次重抽样，按对阵分层保持各职业权重均衡）。"""
    strata: dict[str, list[float]] = {}
    all_diffs: list[float] = []
    games_per_arm = 0
    for rec in pair_records:
        if isinstance(rec, Mapping):
            if "diff" in rec and rec["diff"] is not None:
                diff = float(rec["diff"])
            elif "cand_first" in rec and "cand_second" in rec and "base_first" in rec and "base_second" in rec:
                diff = 0.5 * (float(rec["cand_first"]) + float(rec["cand_second"])) - 0.5 * (
                    float(rec["base_first"]) + float(rec["base_second"])
                )
            else:
                diff = float(rec.get("cand_score", 0.0)) - float(rec.get("base_score", 0.0))
            stratum = str(rec.get("opponent_id") or rec.get("matchup") or rec.get("stratum") or "all")
            games_per_arm += int(rec.get("games_per_arm", 2))
        else:
            diff = float(rec)
            stratum = "all"
            games_per_arm += 2
        strata.setdefault(stratum, []).append(diff)
        all_diffs.append(diff)

    num_seeds = len(all_diffs)
    req_seeds = max(1, int(min_seeds))
    min_gain = float(min_winrate_gain)
    if num_seeds == 0:
        return {
            "num_seeds": 0,
            "num_strata": 0,
            "games_per_arm": 0,
            "mean_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "n_resamples": int(n_resamples),
            "ci_method": "stratified_cluster_bootstrap",
            "verdict": "insufficient_evidence",
            "passed": False,
        }

    rng = np.random.default_rng(int(seed))
    n_boot = max(200, int(n_resamples))
    total_w = float(num_seeds)
    boot_means = np.zeros(n_boot, dtype=np.float64)
    for key in sorted(strata.keys()):
        vals = np.asarray(strata[key], dtype=np.float64)
        k = vals.size
        idx = rng.integers(0, k, size=(n_boot, k))
        boot_means += vals[idx].sum(axis=1)
    boot_means /= total_w

    alpha = max(1e-6, min(0.5, 1.0 - float(confidence)))
    ci_low = float(np.quantile(boot_means, alpha * 0.5))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha * 0.5))
    mean_diff = float(np.mean(np.asarray(all_diffs, dtype=np.float64)))

    if num_seeds < req_seeds:
        verdict = "insufficient_evidence"
    elif ci_low > min_gain:
        verdict = "pass"
    elif ci_high <= min_gain:
        verdict = "reject"
    else:
        verdict = "insufficient_evidence"

    return {
        "num_seeds": int(num_seeds),
        "num_strata": len(strata),
        "games_per_arm": int(games_per_arm),
        "mean_diff": mean_diff,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "n_resamples": int(n_boot),
        "confidence": float(confidence),
        "min_winrate_gain": min_gain,
        "min_seeds": req_seeds,
        "ci_method": "stratified_cluster_bootstrap",
        "verdict": verdict,
        "passed": verdict == "pass",
    }


def evaluate_dual_baseline_verdict(
    vs_teacher_records: Sequence[Mapping[str, Any] | float | int],
    vs_incumbent_records: Sequence[Mapping[str, Any] | float | int] | None = None,
    *,
    min_teacher_gain: float = 0.0,
    min_incumbent_gain: float = 0.0,
    min_seeds: int = 10,
    n_resamples: int = 5000,
    seed: int = 2026,
) -> dict[str, Any]:
    """双基线分层 Cluster Bootstrap 门禁：同时检验「胜过纯搜索 Teacher」与「不劣于/胜过现役模型」。"""
    teacher_boot = compute_stratified_cluster_bootstrap(
        vs_teacher_records,
        n_resamples=n_resamples,
        min_winrate_gain=min_teacher_gain,
        min_seeds=min_seeds,
        seed=seed,
    )
    incumbent_boot: dict[str, Any] | None = None
    if vs_incumbent_records is not None and len(vs_incumbent_records) > 0:
        incumbent_boot = compute_stratified_cluster_bootstrap(
            vs_incumbent_records,
            n_resamples=n_resamples,
            min_winrate_gain=min_incumbent_gain,
            min_seeds=min_seeds,
            seed=seed + 17,
        )
        passed = bool(teacher_boot["passed"] and incumbent_boot["passed"])
        if passed:
            verdict = "pass"
        elif teacher_boot["verdict"] == "reject" or incumbent_boot["verdict"] == "reject":
            verdict = "reject"
        else:
            verdict = "insufficient_evidence"
    else:
        passed = bool(teacher_boot["passed"])
        verdict = str(teacher_boot["verdict"])
    return {
        "passed": passed,
        "verdict": verdict,
        "vs_teacher": teacher_boot,
        "vs_incumbent": incumbent_boot,
    }


@dataclass
class GateConfig:
    """五道质检门禁配置。"""

    legality_games: int = 1000
    max_legality_errors: int = 0
    min_lethal_pass_rate: float = 1.0
    min_tactical_top1: float = 0.55
    crn_pairs: int = 200
    crn_vs_teacher: bool = True
    crn_teacher_worlds: int = 4
    crn_teacher_beam: int = 12
    crn_teacher_reply: bool = True
    crn_net_alpha: float = 0.35
    crn_net_prior_k: int = 0
    min_winrate_gain: float = 0.0
    max_inference_ms: float = 600.0
    require_winrate_gain: bool = True
    require_tactical_gate: bool = True
    lethal_limit: int | None = None
    tactical_limit: int | None = None
    threads: int = 4
    seed: int = 2026
    lethal_path: Path = DEFAULT_LETHAL_BENCHMARK_PATH
    tactical_path: Path = DEFAULT_TACTICAL_BENCHMARK_PATH
    opponent_pool: str = "all"
    crn_eval_mode: str = "standard"
    crn_leaf_top: int = 0
    crn_reply_leaf_top: int = 0
    crn_mulligan_keep_cost: int = 3
    crn_belief_mode: str = "oracle"
    crn_min_seeds: int = 10
    crn_confidence: float = 0.95
    min_tactical_items: int = 1
    fixed_work_search: bool = True
    bootstrap_resamples: int = 5000
    min_incumbent_gain: float = -0.01


def resolve_crn_eval_params(cfg: GateConfig) -> dict[str, Any]:
    """根据标准模式 / 部署配置对打模式解析最终生效的搜索、剪枝与信念参数。"""
    eval_mode = str(cfg.crn_eval_mode or "standard").strip().lower()
    if eval_mode not in VALID_CRN_EVAL_MODES:
        raise ValueError(
            f"不支持的 crn_eval_mode={cfg.crn_eval_mode!r}，仅支持 {', '.join(VALID_CRN_EVAL_MODES)}"
        )
    raw_belief = str(cfg.crn_belief_mode or "oracle").strip().lower()
    if raw_belief not in VALID_CRN_BELIEF_MODES:
        raise ValueError(
            f"不支持的 crn_belief_mode={cfg.crn_belief_mode!r}，仅支持 {', '.join(VALID_CRN_BELIEF_MODES)}"
        )

    if eval_mode == "deployment":
        belief_mode = "arch" if raw_belief == "oracle" else raw_belief
        leaf_top = int(cfg.crn_leaf_top) if int(cfg.crn_leaf_top) > 0 else 4
        reply_leaf_top = int(cfg.crn_reply_leaf_top) if int(cfg.crn_reply_leaf_top) > 0 else 2
        prior_k = int(cfg.crn_net_prior_k)
        mulligan_keep_cost = int(cfg.crn_mulligan_keep_cost)
    else:
        belief_mode = raw_belief
        leaf_top = int(cfg.crn_leaf_top)
        reply_leaf_top = int(cfg.crn_reply_leaf_top)
        prior_k = int(cfg.crn_net_prior_k)
        mulligan_keep_cost = int(cfg.crn_mulligan_keep_cost)

    return {
        "eval_mode": eval_mode,
        "worlds": int(cfg.crn_teacher_worlds),
        "beam": int(cfg.crn_teacher_beam),
        "reply": bool(cfg.crn_teacher_reply),
        "alpha": float(cfg.crn_net_alpha),
        "prior_k": prior_k,
        "leaf_top": leaf_top,
        "reply_leaf_top": reply_leaf_top,
        "mulligan_keep_cost": mulligan_keep_cost,
        "belief_mode": belief_mode,
        "opponent_pool": str(cfg.opponent_pool),
        "seed": int(cfg.seed),
        "crn_pairs": int(cfg.crn_pairs),
        "min_seeds": int(cfg.crn_min_seeds),
        "min_winrate_gain": float(cfg.min_winrate_gain),
        "fixed_work_search": bool(cfg.fixed_work_search),
    }


@dataclass
class GateReport:
    """五道质检门禁输出报告（保持向后兼容旧 eval_report.json 结构）。"""

    deck_id: str
    passed: bool
    legality_errors: int
    legality_games: int
    lethal_pass_rate: float
    lethal_solved: int
    lethal_total: int
    tactical_top1: float
    tactical_q_regret: float
    tactical_total: int
    candidate_winrate: float
    baseline_winrate: float
    winrate_delta: float
    crn_games: int
    latency_ms_p95: float
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GateReport:
        """向后兼容反序列化新旧版本的 eval_report.json。"""
        if not isinstance(raw, Mapping):
            raise ValueError("eval_report.json 顶层必须为 JSON 对象")
        return cls(
            deck_id=str(raw["deck_id"]),
            passed=bool(raw["passed"]),
            legality_errors=int(raw["legality_errors"]),
            legality_games=int(raw["legality_games"]),
            lethal_pass_rate=float(raw["lethal_pass_rate"]),
            lethal_solved=int(raw["lethal_solved"]),
            lethal_total=int(raw["lethal_total"]),
            tactical_top1=float(raw["tactical_top1"]),
            tactical_q_regret=float(raw["tactical_q_regret"]),
            tactical_total=int(raw["tactical_total"]),
            candidate_winrate=float(raw["candidate_winrate"]),
            baseline_winrate=float(raw["baseline_winrate"]),
            winrate_delta=float(raw["winrate_delta"]),
            crn_games=int(raw["crn_games"]),
            latency_ms_p95=float(raw["latency_ms_p95"]),
            details=dict(raw.get("details") or {}),
        )


def _resolve_deck(deck_id: str, registry: DeckRegistry) -> DeckSpec:
    aces = registry.ace_decks()
    if deck_id in aces:
        return aces[deck_id]
    for m in registry.meta_archetypes():
        if m.id == deck_id:
            return m
    raise KeyError(f"未找到卡组：{deck_id}")


def _run_batch_games_detailed(
    engine: Any,
    pairs: list[tuple[list[int], int, list[int], int]],
    seeds: list[int],
    threads: int,
    target_seats: np.ndarray | None = None,
    opponent_engine: Any | None = None,
) -> tuple[int, float, list[float]]:
    """在 BatchEnv 上并行执行完整对局，返回 (error_count, target_seat_winrate, per_game_scores)。"""
    from svwb_ai import swb_core

    n = len(pairs)
    env = swb_core.BatchEnv(pairs, seeds, threads=max(1, min(threads, n)))
    obs_buf = np.zeros(n * OBS_V3_BYTES, dtype=np.uint8)
    oracle_buf = np.zeros(n * ORACLE_OBS_BYTES, dtype=np.uint8)
    mask_buf = np.zeros(n * ACTION_DIM, dtype=np.uint8)
    rew_buf = np.zeros(n, dtype=np.float32)
    done_buf = np.zeros(n, dtype=np.uint8)
    dp_buf = np.zeros(n, dtype=np.uint8)
    act_buf = np.zeros(n, dtype=np.int64)

    env.reset_rl_into(obs_buf, oracle_buf, mask_buf, dp_buf, anti_loop=True)
    finished = np.zeros(n, dtype=np.bool_)
    error_slots = np.zeros(n, dtype=np.bool_)
    game_scores = np.full(n, 0.5, dtype=np.float64)
    rng = np.random.default_rng(seeds[0] if seeds else 0)

    max_steps = 400
    for _ in range(max_steps):
        if np.all(finished):
            break
        active_idx = np.flatnonzero(~finished)
        inactive_idx = np.flatnonzero(finished)
        obs_2d = obs_buf.reshape(n, OBS_V3_BYTES)
        mask_2d = mask_buf.reshape(n, ACTION_DIM).astype(np.bool_, copy=False)
        prev_dp = dp_buf.copy()

        if len(inactive_idx) > 0:
            act_buf[inactive_idx] = np.argmax(mask_2d[inactive_idx], axis=-1)

        if target_seats is None:
            _, logits = engine.predict_batch(obs_2d[active_idx], mask_2d[active_idx])
            act_buf[active_idx] = np.argmax(logits, axis=-1)
        else:
            is_target = prev_dp[active_idx] == target_seats[active_idx]
            t_idx = active_idx[is_target]
            o_idx = active_idx[~is_target]
            if len(t_idx) > 0:
                _, t_logits = engine.predict_batch(obs_2d[t_idx], mask_2d[t_idx])
                act_buf[t_idx] = np.argmax(t_logits, axis=-1)
            if len(o_idx) > 0:
                if opponent_engine is not None:
                    _, o_logits = opponent_engine.predict_batch(obs_2d[o_idx], mask_2d[o_idx])
                    act_buf[o_idx] = np.argmax(o_logits, axis=-1)
                else:
                    for ei in o_idx:
                        legal = np.flatnonzero(mask_2d[ei])
                        act_buf[ei] = int(rng.choice(legal))

        env.step_rl_into(act_buf, obs_buf, oracle_buf, mask_buf, rew_buf, done_buf, dp_buf, anti_loop=True)
        step_errs = env.errors()
        for ei in active_idx:
            if step_errs[ei] != 0:
                error_slots[ei] = True
            if done_buf[ei] != 0:
                finished[ei] = True
                if target_seats is not None:
                    r_target = rew_buf[ei] if prev_dp[ei] == target_seats[ei] else -rew_buf[ei]
                    if r_target > 0.0:
                        game_scores[ei] = 1.0
                    elif r_target < 0.0:
                        game_scores[ei] = 0.0
                    else:
                        game_scores[ei] = 0.5

    errors = int(error_slots.sum())
    winrate = float(np.mean(game_scores)) if n > 0 else 0.0
    return errors, winrate, [float(x) for x in game_scores.tolist()]


def _run_batch_games(
    engine: Any,
    pairs: list[tuple[list[int], int, list[int], int]],
    seeds: list[int],
    threads: int,
    target_seats: np.ndarray | None = None,
    opponent_engine: Any | None = None,
) -> tuple[int, float]:
    """兼容旧调用签名，返回 (error_count, target_seat_winrate)。"""
    errors, winrate, _ = _run_batch_games_detailed(
        engine,
        pairs,
        seeds,
        threads,
        target_seats=target_seats,
        opponent_engine=opponent_engine,
    )
    return errors, winrate


def _evaluate_lethal_gate(
    engine: Any,
    lethal_path: Path,
    limit: int | None,
) -> tuple[float, int, int, float]:
    from svwb_ai import swb_core

    data = json.loads(Path(lethal_path).read_text(encoding="utf-8"))
    items = data.get("items", [])
    if limit is not None:
        items = items[: int(limit)]
    total = len(items)
    if total == 0:
        return 0.0, 0, 0, 0.0

    srv = engine.bind_net_server(max_batch=128, min_rows=4, max_wait_us=500)
    teacher = swb_core.Teacher(worlds=1, beam=24, reply=False, threads=1, seed=1)
    teacher.set_net(srv, alpha=0.75, prior_k=8)

    solved = 0
    raw_solved = 0
    for it in items:
        spec_str = json.dumps(it["live_spec"])
        g = swb_core.live_build(spec_str)
        for _ in range(16):
            if g.terminated:
                break
            if g.decision_player != 0:
                break
            act = teacher.act(g)
            g.step(act)
            if act == 0:
                break
        if g.terminated and g.winner == 0:
            solved += 1

        g_raw = swb_core.live_build(spec_str)
        for _ in range(16):
            if g_raw.terminated or g_raw.decision_player != 0:
                break
            obs = np.frombuffer(g_raw.observation_v3(0), dtype=np.uint8).reshape(1, OBS_V3_BYTES)
            mask = np.frombuffer(g_raw.mask(), dtype=np.uint8).astype(np.bool_).reshape(1, ACTION_DIM)
            _, logits = engine.predict_batch(obs, mask)
            act_raw = int(np.argmax(logits[0]))
            g_raw.step(act_raw)
            if act_raw == 0:
                break
        if g_raw.terminated and g_raw.winner == 0:
            raw_solved += 1

    return solved / total, solved, total, raw_solved / total


def _evaluate_tactical_gate(
    engine: Any,
    deck_id: str,
    tactical_path: Path,
    limit: int | None,
    *,
    min_items: int = 1,
    min_tactical_top1: float = 0.55,
) -> tuple[float, float, int, str]:
    """Gate 3：严格只加载与当前 deck_id 精确匹配的题目；绝不回退旧 120 题。"""
    data = json.loads(Path(tactical_path).read_text(encoding="utf-8"))
    items = [it for it in data.get("items", []) if it.get("deck_id") == deck_id]
    if limit is not None:
        items = items[: int(limit)]
    req_min = max(1, int(min_items))
    if len(items) < req_min:
        return 0.0, 0.0, len(items), "insufficient_evidence"

    from svwb_ai import swb_core

    obs_list = []
    mask_list = []
    for it in items:
        g = swb_core.live_build(json.dumps(it["live_spec"]))
        obs_list.append(np.frombuffer(g.observation_v3(0), dtype=np.uint8).copy())
        mask_list.append(np.frombuffer(g.mask(), dtype=np.uint8).astype(np.bool_))

    obs_batch = np.stack(obs_list, axis=0)
    mask_batch = np.stack(mask_list, axis=0)
    _, logits = engine.predict_batch(obs_batch, mask_batch)
    preds = np.argmax(logits, axis=-1)

    hits = 0
    regrets = []
    for i, it in enumerate(items):
        pred = int(preds[i])
        acceptable = set(int(a) for a in it.get("acceptable_actions", [it["teacher_action"]]))
        if pred in acceptable:
            hits += 1
        q_map = {int(k): float(v) for k, v in it.get("q_values", {}).items()}
        best_q = max(q_map.values()) if q_map else 0.0
        pred_q = q_map.get(pred, min(q_map.values()) if q_map else 0.0)
        regrets.append(max(0.0, best_q - pred_q))

    top1 = hits / len(items)
    status = "pass" if top1 >= float(min_tactical_top1) else "fail"
    return float(top1), float(np.mean(regrets)), len(items), status


def _build_belief_payload(
    belief_mode: str,
    registry: DeckRegistry,
    opponent_pool: str,
) -> tuple[str, Any]:
    """按指定信念模式构造喂给 Teacher.set_belief 的全职业信念载荷。"""
    mode = str(belief_mode or "oracle").strip().lower()
    if mode == "oracle":
        return "oracle", None

    from svwb_ai.brain.profiler import OpponentProfiler

    profiler = OpponentProfiler(registry=registry, opponent_pool=opponent_pool)
    if mode == "arch":
        return "arch", profiler.arch_belief_all_classes(include_pool_fallback=True)
    if mode == "pool":
        return "pool", profiler.pool_belief_all_classes()
    raise ValueError(f"不支持的 belief_mode: {belief_mode!r}")


def _evaluate_vs_teacher_crn(
    candidate: Any,
    target_spec: DeckSpec,
    metas: list[DeckSpec],
    crn_pairs: int,
    threads: int,
    seed: int,
    *,
    worlds: int = 4,
    beam: int = 12,
    reply: bool = True,
    alpha: float = 0.35,
    prior_k: int = 0,
    leaf_top: int = 0,
    reply_leaf_top: int = 0,
    mulligan_keep_cost: int = 3,
    belief_mode: str = "oracle",
    registry: DeckRegistry | None = None,
    opponent_pool: str = "all",
    fixed_work_search: bool = True,
) -> tuple[float, float, float, int, list[dict[str, Any]]]:
    """真·CRN 门禁：Candidate(Net+Teacher) vs 纯启发式 Teacher 同种子同卡组先后手实打，返回逐种子配对明细。"""
    from svwb_ai import swb_core

    n_pairs = max(1, int(crn_pairs))
    srv = candidate.bind_net_server(max_batch=256, min_rows=4, max_wait_us=500)
    reg = registry or DeckRegistry.default()
    resolved_belief_kind, belief_payload = _build_belief_payload(belief_mode, reg, opponent_pool)

    games_spec: list[tuple[list[int], int, list[int], int, int, int]] = []
    seed_meta: list[tuple[int, str, int]] = []
    for i in range(n_pairs):
        opp = metas[i % len(metas)]
        g_seed = int(seed) + 50000 + i * 97
        seed_meta.append((g_seed, opp.id, int(opp.class_id)))
        games_spec.append((list(target_spec.cards), target_spec.class_id, list(opp.cards), opp.class_id, g_seed, 0))
        games_spec.append((list(opp.cards), opp.class_id, list(target_spec.cards), target_spec.class_id, g_seed, 1))

    def _make_teacher(t_seed: int, use_net: bool) -> Any:
        t = swb_core.Teacher(
            worlds=int(worlds),
            beam=int(beam),
            reply=bool(reply),
            threads=1,
            seed=int(t_seed),
            mulligan_keep_cost=int(mulligan_keep_cost),
        )
        if use_net:
            t.set_net(
                srv,
                alpha=float(alpha),
                prior_k=int(prior_k),
                leaf_top=int(leaf_top),
                reply_leaf_top=int(reply_leaf_top),
            )
        if fixed_work_search and hasattr(t, "reuse_lines"):
            try:
                t.reuse_lines = False
            except Exception:
                pass
        if resolved_belief_kind != "oracle" and belief_payload:
            t.set_belief(resolved_belief_kind, belief_payload)
        return t

    def _play_arm(use_net: bool) -> list[float]:
        t_cand = _make_teacher(int(seed) + 11, use_net=use_net)
        t_base = _make_teacher(int(seed) + 29, use_net=False)
        workers = max(1, min(int(threads), len(games_spec)))
        even_specs = [
            (d0, c0, d1, c1, g_seed, 0)
            for (d0, c0, d1, c1, g_seed, my_seat) in games_spec
            if my_seat == 0
        ]
        odd_specs = [
            (d0, c0, d1, c1, g_seed, 0)
            for (d0, c0, d1, c1, g_seed, my_seat) in games_spec
            if my_seat == 1
        ]
        res_even = swb_core.play_match(even_specs, t_cand, t_base, workers) if even_specs else []
        res_odd = swb_core.play_match(odd_specs, t_base, t_cand, workers) if odd_specs else []
        it_even = iter(res_even)
        it_odd = iter(res_odd)
        scores: list[float] = []
        for _d0, _c0, _d1, _c1, g_seed, my_seat in games_spec:
            r = next(it_even) if my_seat == 0 else next(it_odd)
            if r.get("error"):
                raise RuntimeError(f"CRN play_match 引擎/搜索异常 (seed={g_seed}, seat={my_seat}): {r['error']}")
            winner = r.get("winner")
            if r.get("truncated") or winner is None:
                scores.append(0.5)
            elif int(winner) == my_seat:
                scores.append(1.0)
            else:
                scores.append(0.0)
        return scores

    cand_scores = _play_arm(use_net=True)
    base_scores = _play_arm(use_net=False)

    paired_results: list[dict[str, Any]] = []
    for i, (g_seed, opp_id, opp_cls) in enumerate(seed_meta):
        c0 = float(cand_scores[2 * i])
        c1 = float(cand_scores[2 * i + 1])
        b0 = float(base_scores[2 * i])
        b1 = float(base_scores[2 * i + 1])
        c_mean = 0.5 * (c0 + c1)
        b_mean = 0.5 * (b0 + b1)
        paired_results.append(
            {
                "seed": int(g_seed),
                "opponent_id": opp_id,
                "opponent_class": opp_cls,
                "cand_first": c0,
                "cand_second": c1,
                "base_first": b0,
                "base_second": b1,
                "cand_score": c_mean,
                "base_score": b_mean,
                "diff": c_mean - b_mean,
            }
        )

    cand_wr = float(sum(cand_scores) / max(1, len(cand_scores)))
    base_wr = float(sum(base_scores) / max(1, len(base_scores)))
    return cand_wr, base_wr, cand_wr - base_wr, len(games_spec), paired_results


def _evaluate_crn_gate(
    candidate: Any,
    baseline: Any | None,
    target_spec: DeckSpec,
    metas: list[DeckSpec],
    crn_pairs: int,
    threads: int,
    seed: int,
    *,
    vs_teacher: bool = True,
    teacher_worlds: int = 4,
    teacher_beam: int = 12,
    teacher_reply: bool = True,
    net_alpha: float = 0.35,
    net_prior_k: int = 0,
    leaf_top: int = 0,
    reply_leaf_top: int = 0,
    mulligan_keep_cost: int = 3,
    belief_mode: str = "oracle",
    registry: DeckRegistry | None = None,
    opponent_pool: str = "all",
    fixed_work_search: bool = True,
) -> tuple[float, float, float, int, str, list[dict[str, Any]]]:
    """Gate 4：固定 (meta_deck_i, seed_i) × 先后手 CRN 配对擂台。"""
    if baseline is None and vs_teacher:
        c_wr, b_wr, delta, total, paired = _evaluate_vs_teacher_crn(
            candidate,
            target_spec,
            metas,
            crn_pairs,
            threads,
            seed,
            worlds=teacher_worlds,
            beam=teacher_beam,
            reply=teacher_reply,
            alpha=net_alpha,
            prior_k=net_prior_k,
            leaf_top=leaf_top,
            reply_leaf_top=reply_leaf_top,
            mulligan_keep_cost=mulligan_keep_cost,
            belief_mode=belief_mode,
            registry=registry,
            opponent_pool=opponent_pool,
            fixed_work_search=fixed_work_search,
        )
        return c_wr, b_wr, delta, total, "heuristic_teacher", paired

    n_pairs = max(1, int(crn_pairs))
    pairs: list[tuple[list[int], int, list[int], int]] = []
    seeds: list[int] = []
    seats: list[int] = []
    seed_meta: list[tuple[int, str, int]] = []
    for i in range(n_pairs):
        opp = metas[i % len(metas)]
        g_seed = int(seed) + 50000 + i * 97
        seed_meta.append((g_seed, opp.id, int(opp.class_id)))
        pairs.append((list(target_spec.cards), target_spec.class_id, list(opp.cards), opp.class_id))
        seeds.append(g_seed)
        seats.append(0)
        pairs.append((list(opp.cards), opp.class_id, list(target_spec.cards), target_spec.class_id))
        seeds.append(g_seed)
        seats.append(1)

    seat_arr = np.asarray(seats, dtype=np.uint8)
    _, cand_wr, cand_scores = _run_batch_games_detailed(
        candidate,
        pairs,
        seeds,
        threads,
        target_seats=seat_arr,
        opponent_engine=baseline,
    )
    if baseline is not None:
        _, base_wr, base_scores = _run_batch_games_detailed(
            baseline,
            pairs,
            seeds,
            threads,
            target_seats=seat_arr,
            opponent_engine=candidate,
        )
        eval_opp = "baseline_ckpt"
    else:
        base_scores = [0.5] * len(cand_scores)
        base_wr = 0.5
        eval_opp = "random_legal"

    paired_results: list[dict[str, Any]] = []
    for i, (g_seed, opp_id, opp_cls) in enumerate(seed_meta):
        c0 = float(cand_scores[2 * i])
        c1 = float(cand_scores[2 * i + 1])
        b0 = float(base_scores[2 * i])
        b1 = float(base_scores[2 * i + 1])
        c_mean = 0.5 * (c0 + c1)
        b_mean = 0.5 * (b0 + b1)
        paired_results.append(
            {
                "seed": int(g_seed),
                "opponent_id": opp_id,
                "opponent_class": opp_cls,
                "cand_first": c0,
                "cand_second": c1,
                "base_first": b0,
                "base_second": b1,
                "cand_score": c_mean,
                "base_score": b_mean,
                "diff": c_mean - b_mean,
            }
        )

    return cand_wr, base_wr, cand_wr - base_wr, len(pairs), eval_opp, paired_results


def _measure_latency_p95(engine: Any) -> float:
    obs = np.zeros((1, OBS_V3_BYTES), dtype=np.uint8)
    mask = np.ones((1, ACTION_DIM), dtype=np.bool_)
    for _ in range(5):
        engine.predict_batch(obs, mask)
    times_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        engine.predict_batch(obs, mask)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(times_ms, 95))


def evaluate_five_gates(
    deck_id: str,
    candidate_ckpt: Path | str,
    baseline_ckpt: Path | str | None,
    cfg: GateConfig,
) -> GateReport:
    """运行全套五道质检门禁，返回结构化 GateReport。"""
    from svwb_ai.rl.model import LocalInferenceEngine

    ensure_bundle_loaded()
    registry = DeckRegistry.default()
    target_spec = _resolve_deck(deck_id, registry)
    metas = registry.filter_opponents(cfg.opponent_pool)
    resolved_crn = resolve_crn_eval_params(cfg)

    cand_eng = LocalInferenceEngine.load(candidate_ckpt)
    base_eng = LocalInferenceEngine.load(baseline_ckpt) if baseline_ckpt is not None else None

    try:
        # Gate 1: 合法性零错误
        leg_n = max(1, int(cfg.legality_games))
        leg_pairs = [
            (
                list(target_spec.cards),
                target_spec.class_id,
                list(metas[i % len(metas)].cards),
                metas[i % len(metas)].class_id,
            )
            for i in range(leg_n)
        ]
        leg_seeds = [int(cfg.seed) + i * 31 for i in range(leg_n)]
        leg_errors, _ = _run_batch_games(cand_eng, leg_pairs, leg_seeds, cfg.threads)

        # Gate 2: 100 题确定性斩杀库
        lethal_rate, lethal_solved, lethal_total, raw_lethal_rate = _evaluate_lethal_gate(
            cand_eng,
            cfg.lethal_path,
            cfg.lethal_limit,
        )

        # Gate 3: 仅限当前卡组专属战术考卷（绝不回退旧 120 题；无专属题标记 insufficient_evidence 且降为非阻断诊断项）
        tac_top1, tac_regret, tac_total, tactical_status = _evaluate_tactical_gate(
            cand_eng,
            deck_id,
            cfg.tactical_path,
            cfg.tactical_limit,
            min_items=cfg.min_tactical_items,
            min_tactical_top1=cfg.min_tactical_top1,
        )

        # Gate 4: 同种子先后手配对 CRN 擂台 + 统计置信区间判定
        # 当 crn_vs_teacher=True 时，主臂恒以 Candidate(Net+Teacher) vs Heuristic Teacher 作为主胜率口径；
        # 若同时提供了现役 baseline_ckpt，则在相同种子上评估现役模型的 CRN 表现并计算同分布配对双基线裁决。
        primary_base = None if cfg.crn_vs_teacher else base_eng
        cand_wr, base_wr, wr_delta, crn_games, eval_opp, paired_results = _evaluate_crn_gate(
            cand_eng,
            primary_base,
            target_spec,
            metas,
            cfg.crn_pairs,
            cfg.threads,
            cfg.seed,
            vs_teacher=cfg.crn_vs_teacher,
            teacher_worlds=resolved_crn["worlds"],
            teacher_beam=resolved_crn["beam"],
            teacher_reply=resolved_crn["reply"],
            net_alpha=resolved_crn["alpha"],
            net_prior_k=resolved_crn["prior_k"],
            leaf_top=resolved_crn["leaf_top"],
            reply_leaf_top=resolved_crn["reply_leaf_top"],
            mulligan_keep_cost=resolved_crn["mulligan_keep_cost"],
            belief_mode=resolved_crn["belief_mode"],
            registry=registry,
            opponent_pool=cfg.opponent_pool,
            fixed_work_search=cfg.fixed_work_search,
        )
        crn_stats = compute_paired_crn_stats(
            paired_results,
            min_winrate_gain=cfg.min_winrate_gain,
            min_seeds=cfg.crn_min_seeds,
            confidence=cfg.crn_confidence,
        )
        crn_bootstrap = compute_stratified_cluster_bootstrap(
            paired_results,
            min_winrate_gain=cfg.min_winrate_gain,
            min_seeds=cfg.crn_min_seeds,
            confidence=cfg.crn_confidence,
            n_resamples=cfg.bootstrap_resamples,
            seed=cfg.seed,
        )
        dual_verdict: dict[str, Any] | None = None
        if base_eng is not None and cfg.crn_vs_teacher:
            _, _, _, _, _, inc_paired = _evaluate_crn_gate(
                base_eng,
                None,
                target_spec,
                metas,
                cfg.crn_pairs,
                cfg.threads,
                cfg.seed,
                vs_teacher=True,
                teacher_worlds=resolved_crn["worlds"],
                teacher_beam=resolved_crn["beam"],
                teacher_reply=resolved_crn["reply"],
                net_alpha=resolved_crn["alpha"],
                net_prior_k=resolved_crn["prior_k"],
                leaf_top=resolved_crn["leaf_top"],
                reply_leaf_top=resolved_crn["reply_leaf_top"],
                mulligan_keep_cost=resolved_crn["mulligan_keep_cost"],
                belief_mode=resolved_crn["belief_mode"],
                registry=registry,
                opponent_pool=cfg.opponent_pool,
                fixed_work_search=cfg.fixed_work_search,
            )
            vs_incumbent_paired = [
                {
                    "seed": int(c_rec["seed"]),
                    "opponent_id": c_rec["opponent_id"],
                    "opponent_class": c_rec["opponent_class"],
                    "cand_score": float(c_rec["cand_score"]),
                    "base_score": float(b_rec["cand_score"]),
                    "diff": float(c_rec["cand_score"]) - float(b_rec["cand_score"]),
                }
                for c_rec, b_rec in zip(paired_results, inc_paired)
            ]
            dual_verdict = evaluate_dual_baseline_verdict(
                paired_results,
                vs_incumbent_paired,
                min_teacher_gain=cfg.min_winrate_gain,
                min_incumbent_gain=cfg.min_incumbent_gain,
                min_seeds=cfg.crn_min_seeds,
                n_resamples=cfg.bootstrap_resamples,
                seed=cfg.seed,
            )

        # Gate 5: 推理延迟门禁（单步前向 P95）
        p95_ms = _measure_latency_p95(cand_eng)
    finally:
        cand_eng.close()
        if base_eng is not None:
            base_eng.close()

    # Gate 3 若为 insufficient_evidence 则降为非阻断诊断项（不误杀，也不因 Gate 3 自动放行）
    tactical_ok = (
        (not cfg.require_tactical_gate)
        or tactical_status == "insufficient_evidence"
        or tac_top1 >= cfg.min_tactical_top1
    )
    # Gate 4 严格按配对统计置信下界 > 增益门槛判定（含双基线分层自助法保护）
    crn_ok = (not cfg.require_winrate_gain) or (
        crn_stats["verdict"] == "pass"
        and crn_bootstrap["verdict"] == "pass"
        and (dual_verdict is None or bool(dual_verdict["passed"]))
    )

    passed = (
        leg_errors <= cfg.max_legality_errors
        and lethal_rate >= cfg.min_lethal_pass_rate
        and p95_ms <= cfg.max_inference_ms
        and tactical_ok
        and crn_ok
    )

    config_fingerprint = dict(resolved_crn)
    config_fingerprint["eval_opponent"] = eval_opp
    config_fingerprint["tactical_gate_required"] = bool(cfg.require_tactical_gate)
    config_fingerprint["winrate_gate_required"] = bool(cfg.require_winrate_gain)

    return GateReport(
        deck_id=deck_id,
        passed=bool(passed),
        legality_errors=int(leg_errors),
        legality_games=int(leg_n),
        lethal_pass_rate=float(lethal_rate),
        lethal_solved=int(lethal_solved),
        lethal_total=int(lethal_total),
        tactical_top1=float(tac_top1),
        tactical_q_regret=float(tac_regret),
        tactical_total=int(tac_total),
        candidate_winrate=float(cand_wr),
        baseline_winrate=float(base_wr),
        winrate_delta=float(wr_delta),
        crn_games=int(crn_games),
        latency_ms_p95=float(p95_ms),
        details={
            "raw_policy_lethal_rate": float(raw_lethal_rate),
            "eval_opponent": eval_opp,
            "opponent_pool": str(cfg.opponent_pool),
            "tactical_status": tactical_status,
            "games_per_arm": int(crn_stats["games_per_arm"]),
            "num_seeds": int(crn_stats["num_seeds"]),
            "mean_diff": float(crn_stats["mean_diff"]),
            "std_diff": float(crn_stats["std_diff"]),
            "se_diff": float(crn_stats["se_diff"]),
            "ci95_low": float(crn_stats["ci95_low"]),
            "ci95_high": float(crn_stats["ci95_high"]),
            "ci_method": str(crn_stats["ci_method"]),
            "verdict": str(crn_stats["verdict"]),
            "crn_stats": crn_stats,
            "crn_bootstrap": crn_bootstrap,
            "dual_baseline_verdict": dual_verdict,
            "paired_results": paired_results,
            "config_fingerprint": config_fingerprint,
        },
    )

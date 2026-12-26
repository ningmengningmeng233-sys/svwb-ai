"""五道质检门禁评估器：合法性零错误、100 题必杀、120 题战术、400 局 CRN 同种子外战与延迟门禁。"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from svwb_ai import swb_core
from svwb_ai.decks import DeckRegistry, DeckSpec
from svwb_ai.rl import (
    DEFAULT_LETHAL_BENCHMARK_PATH,
    DEFAULT_TACTICAL_BENCHMARK_PATH,
    ensure_bundle_loaded,
)
from svwb_ai.rl.model import ACTION_DIM, LocalInferenceEngine, OBS_V3_BYTES, ORACLE_OBS_BYTES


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


@dataclass
class GateReport:
    """五道质检门禁输出报告。"""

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


def _resolve_deck(deck_id: str, registry: DeckRegistry) -> DeckSpec:
    aces = registry.ace_decks()
    if deck_id in aces:
        return aces[deck_id]
    for m in registry.meta_archetypes():
        if m.id == deck_id:
            return m
    raise KeyError(f"未找到卡组：{deck_id}")


def _run_batch_games(
    engine: LocalInferenceEngine,
    pairs: list[tuple[list[int], int, list[int], int]],
    seeds: list[int],
    threads: int,
    target_seats: np.ndarray | None = None,
    opponent_engine: LocalInferenceEngine | None = None,
) -> tuple[int, float]:
    """在 BatchEnv 上并行执行完整对局，返回 (error_count, target_seat_winrate)。"""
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
    wins = 0.0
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
            # BatchEnv.step_rl_into 会同步推进所有槽位；已完赛槽位需填入当前新局合法动作，避免触发伪非法报错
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
                    # 严格使用 prev_dp 归属终局胜负
                    r_target = rew_buf[ei] if prev_dp[ei] == target_seats[ei] else -rew_buf[ei]
                    if r_target > 0.0:
                        wins += 1.0
                    elif r_target == 0.0:
                        wins += 0.5

    # 未完赛（超时）按 0.5 平局计入总分母，绝不从分母静默丢弃
    unfinished = int((~finished).sum())
    errors = int(error_slots.sum())
    winrate = (wins + 0.5 * unfinished) / max(1, n)
    return errors, float(winrate)


def _evaluate_lethal_gate(
    engine: LocalInferenceEngine,
    lethal_path: Path,
    limit: int | None,
) -> tuple[float, int, int, float]:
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
        # 搜索 + 神经网络闭环斩杀校验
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

        # 额外记录纯神经网络贪心策略的直觉斩杀率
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
    engine: LocalInferenceEngine,
    deck_id: str,
    tactical_path: Path,
    limit: int | None,
) -> tuple[float, float, int]:
    data = json.loads(Path(tactical_path).read_text(encoding="utf-8"))
    items = [it for it in data.get("items", []) if it.get("deck_id") == deck_id]
    if not items:
        items = data.get("items", [])
    if limit is not None:
        items = items[: int(limit)]
    if not items:
        return 0.0, 0.0, 0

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

    return hits / len(items), float(np.mean(regrets)), len(items)


def _evaluate_vs_teacher_crn(
    candidate: LocalInferenceEngine,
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
) -> tuple[float, float, float, int]:
    """真·CRN 门禁：Candidate(Net+Teacher) vs 纯启发式 Teacher 同种子同卡组先后手实打。"""
    from concurrent.futures import ThreadPoolExecutor

    n_pairs = max(1, int(crn_pairs))
    srv = candidate.bind_net_server(max_batch=256, min_rows=4, max_wait_us=500)
    games_spec: list[tuple[list[int], int, list[int], int, int, int]] = []
    for i in range(n_pairs):
        opp = metas[i % len(metas)]
        g_seed = int(seed) + 50000 + i * 97
        games_spec.append((list(target_spec.cards), target_spec.class_id, list(opp.cards), opp.class_id, g_seed, 0))
        games_spec.append((list(opp.cards), opp.class_id, list(target_spec.cards), target_spec.class_id, g_seed, 1))

    def _play_arm(use_net: bool) -> list[float]:
        def _play_one(idx_spec: tuple[int, tuple[list[int], int, list[int], int, int, int]]) -> float:
            _idx, (d0, c0, d1, c1, g_seed, my_seat) = idx_spec
            t_cand = swb_core.Teacher(worlds=worlds, beam=beam, reply=reply, threads=1, seed=g_seed + 11)
            if use_net:
                t_cand.set_net(srv, alpha=float(alpha), prior_k=int(prior_k))
            t_base = swb_core.Teacher(worlds=worlds, beam=beam, reply=reply, threads=1, seed=g_seed + 29)
            g = swb_core.new_game(d0, c0, d1, c1, g_seed, 0)
            for _ in range(320):
                if g.terminated:
                    break
                act = t_cand.act(g) if g.decision_player == my_seat else t_base.act(g)
                g.step(act)
            if not g.terminated:
                return 0.5
            if g.winner == my_seat:
                return 1.0
            if g.winner in (0, 1):
                return 0.0
            return 0.5

        workers = max(1, min(int(threads), len(games_spec)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_play_one, enumerate(games_spec)))

    cand_scores = _play_arm(use_net=True)
    base_scores = _play_arm(use_net=False)
    cand_wr = float(sum(cand_scores) / max(1, len(cand_scores)))
    base_wr = float(sum(base_scores) / max(1, len(base_scores)))
    return cand_wr, base_wr, cand_wr - base_wr, len(games_spec)


def _evaluate_crn_gate(
    candidate: LocalInferenceEngine,
    baseline: LocalInferenceEngine | None,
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
) -> tuple[float, float, float, int, str]:
    """Gate 4：固定 (meta_deck_i, seed_i) × 先后手 CRN 配对擂台。"""
    if baseline is None and vs_teacher:
        c_wr, b_wr, delta, total = _evaluate_vs_teacher_crn(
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
        )
        return c_wr, b_wr, delta, total, "heuristic_teacher"

    pairs: list[tuple[list[int], int, list[int], int]] = []
    seeds: list[int] = []
    seats: list[int] = []
    for i in range(max(1, int(crn_pairs))):
        opp = metas[i % len(metas)]
        g_seed = int(seed) + 50000 + i * 97
        # 先手局
        pairs.append((list(target_spec.cards), target_spec.class_id, list(opp.cards), opp.class_id))
        seeds.append(g_seed)
        seats.append(0)
        # 后手局
        pairs.append((list(opp.cards), opp.class_id, list(target_spec.cards), target_spec.class_id))
        seeds.append(g_seed)
        seats.append(1)

    seat_arr = np.asarray(seats, dtype=np.uint8)
    _, cand_wr = _run_batch_games(candidate, pairs, seeds, threads, target_seats=seat_arr, opponent_engine=baseline)
    if baseline is not None:
        _, base_wr = _run_batch_games(baseline, pairs, seeds, threads, target_seats=seat_arr, opponent_engine=candidate)
        return cand_wr, base_wr, cand_wr - base_wr, len(pairs), "baseline_ckpt"
    return cand_wr, 1.0 - cand_wr, cand_wr - 0.5, len(pairs), "random_legal"


def _measure_latency_p95(engine: LocalInferenceEngine) -> float:
    obs = np.zeros((1, OBS_V3_BYTES), dtype=np.uint8)
    mask = np.ones((1, ACTION_DIM), dtype=np.bool_)
    # Warmup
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
    ensure_bundle_loaded()
    registry = DeckRegistry.default()
    target_spec = _resolve_deck(deck_id, registry)
    metas = registry.filter_opponents(cfg.opponent_pool)

    cand_eng = LocalInferenceEngine.load(candidate_ckpt)
    base_eng = LocalInferenceEngine.load(baseline_ckpt) if baseline_ckpt is not None else None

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

    # Gate 3: 120 题战术抉择考卷
    tac_top1, tac_regret, tac_total = _evaluate_tactical_gate(
        cand_eng,
        deck_id,
        cfg.tactical_path,
        cfg.tactical_limit,
    )

    # Gate 4: 同种子配对擂台（无 baseline 时默认与纯启发式 Teacher 实打，绝不再刷随机对手）
    cand_wr, base_wr, wr_delta, crn_games, eval_opp = _evaluate_crn_gate(
        cand_eng,
        base_eng,
        target_spec,
        metas,
        cfg.crn_pairs,
        cfg.threads,
        cfg.seed,
        vs_teacher=cfg.crn_vs_teacher,
        teacher_worlds=cfg.crn_teacher_worlds,
        teacher_beam=cfg.crn_teacher_beam,
        teacher_reply=cfg.crn_teacher_reply,
        net_alpha=cfg.crn_net_alpha,
        net_prior_k=cfg.crn_net_prior_k,
    )

    # Gate 5: 推理延迟门禁（单步前向 P95）
    p95_ms = _measure_latency_p95(cand_eng)

    passed = (
        leg_errors <= cfg.max_legality_errors
        and lethal_rate >= cfg.min_lethal_pass_rate
        and p95_ms <= cfg.max_inference_ms
        and (not cfg.require_tactical_gate or tac_top1 >= cfg.min_tactical_top1)
        and (not cfg.require_winrate_gain or wr_delta >= cfg.min_winrate_gain)
    )

    cand_eng.close()
    if base_eng is not None:
        base_eng.close()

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
        },
    )

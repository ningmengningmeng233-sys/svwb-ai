"""Stage A 搜索蒸馏器：使用 swb_core.Teacher.generate_v3 生成 1024B obs_v3 + 256B oracle 轨迹，
并行训练专精模型 stage_a.pt 与覆盖全 7 职业主流构筑的通用陪练网 sparring_net.pt。"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from svwb_ai import swb_core
from svwb_ai.decks import DeckRegistry, DeckSpec
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.rl.model import (
    ACTION_DIM,
    EntityActionNet,
    ILLEGAL_LOGIT_FILL,
    OBS_V3_BYTES,
    ORACLE_OBS_BYTES,
    safe_torch_load,
)
from svwb_ai.utils.atomic_io import (
    atomic_npz_save,
    atomic_torch_save,
    atomic_write_json,
    atomic_write_text,
    file_sha256,
)


@dataclass
class DistillConfig:
    """Stage A 搜索蒸馏训练配置。"""

    games: int = 256
    sparring_games: int | None = None
    epochs: int = 6
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    temperature: float = 0.25
    value_weight: float = 1.0
    oracle_weight: float = 1.0
    out_dir: Path = Path("models/stage_a")
    threads: int = 8
    seed: int = 42
    worlds: int = 4
    beam: int = 12
    reply: bool = True
    d_model: int = 192
    n_layers: int = 3
    nhead: int | None = None
    vocab_size: int = 2048
    card_id_dropout: float = 0.15
    use_discrete_hand_emb: bool = False
    amp: bool = True
    device: str | None = None
    sparring_ckpt: Path | None = None
    extra_train_decks: tuple[str, ...] = ()
    primary_deck_weight: float = 0.60
    arena_replay_npz: Path | None = None
    arena_bc_weight: float = 0.35
    arena_min_rating: int = 1550
    arena_filter_class: int | None = None
    cosine_lr: bool = True
    select_best_val: bool = True
    opponent_pool: str = "all"
    checkpoint_dir: Path | None = None
    resume: bool = False
    seat_balance: bool = True
    mulligan_keep_cost: int = 3
    chunk_games: int = 64


def _resolve_deck_spec(deck_id: str, registry: DeckRegistry) -> DeckSpec:
    aces = registry.ace_decks()
    if deck_id in aces:
        return aces[deck_id]
    for m in registry.meta_archetypes():
        if m.id == deck_id:
            return m
    raise KeyError(f"未在 Ace 或 Meta 注册表中找到卡组：{deck_id}")


def _build_specialist_specs(
    target: DeckSpec,
    opponents: list[DeckSpec],
    num_games: int,
    seed: int,
    extra_targets: list[DeckSpec] | None = None,
    primary_weight: float = 0.60,
    *,
    seat_balance: bool = True,
) -> list[tuple[list[int], int, list[int], int, int, int]]:
    """构建专精卡组蒸馏对局列表。

    Rust `arena::new_env` 中 `deck_a` 固定入座 seat 0，`deck_b` 入座 seat 1，
    `starting_player = Some(spec.first)` 指定先手座位号（0 或 1）。
    当 `seat_balance=True` 时固定 `first=0` 并在奇偶局交替交换主客座位，
    使目标卡组在偶数局任 seat 0（先手）、奇数局任 seat 1（后手），先后手严格各占一半。
    """
    n_games = int(num_games)
    if n_games <= 0:
        raise ValueError(f"专精对局数 num_games 必须 >= 1，当前为 {num_games}")
    if not opponents:
        raise ValueError("对手卡组池 opponents 不能为空")
    rng = random.Random(seed)
    extras = list(extra_targets or [])
    p_w = min(1.0, max(0.2, float(primary_weight)))
    specs: list[tuple[list[int], int, list[int], int, int, int]] = []
    pair_target = target
    pair_opp = opponents[0]
    for i in range(n_games):
        pair_idx = i // 2
        if i % 2 == 0:
            if extras and rng.random() >= p_w:
                pair_target = extras[pair_idx % len(extras)]
            else:
                pair_target = target
            pair_opp = opponents[pair_idx % len(opponents)] if pair_idx < len(opponents) else rng.choice(opponents)
        g_seed = seed + 1 + i * 7919
        if i % 2 == 0:
            specs.append((list(pair_target.cards), pair_target.class_id, list(pair_opp.cards), pair_opp.class_id, g_seed, 0))
        else:
            odd_first = 0 if seat_balance else 1
            specs.append((list(pair_opp.cards), pair_opp.class_id, list(pair_target.cards), pair_target.class_id, g_seed, odd_first))
    return specs


def _build_sparring_specs(
    metas: list[DeckSpec],
    num_games: int,
    seed: int,
) -> list[tuple[list[int], int, list[int], int, int, int]]:
    n_games = int(num_games)
    if n_games <= 0:
        raise ValueError(f"陪练对局数 num_games 必须 >= 1，当前为 {num_games}")
    rng = random.Random(seed ^ 0x9E3779B9)
    specs: list[tuple[list[int], int, list[int], int, int, int]] = []
    n_meta = len(metas)
    for i in range(n_games):
        da = metas[i % n_meta]
        db = metas[(i * 7 + 3) % n_meta] if i < n_meta else rng.choice(metas)
        g_seed = seed + 100003 + i * 104729
        specs.append((list(da.cards), da.class_id, list(db.cards), db.class_id, g_seed, i % 2))
    return specs


def _compute_soft_q_targets(q: torch.Tensor, mask: torch.Tensor, temperature: float) -> torch.Tensor:
    """仅在合法动作集合上计算温度缩放后的 Soft-Q 目标分布。"""
    temp = max(float(temperature), 1e-3)
    scaled = torch.where(mask, q / temp, q.new_full((), ILLEGAL_LOGIT_FILL))
    probs = F.softmax(scaled, dim=-1)
    probs = torch.where(mask, probs, torch.zeros_like(probs))
    denom = torch.clamp(probs.sum(dim=-1, keepdim=True), min=1e-8)
    return probs / denom


def _compute_masked_label_smoothed_ce(
    logits: torch.Tensor,
    actions: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 0.05,
) -> torch.Tensor:
    """仅在合法动作位上分配标签平滑概率的交叉熵损失，严格避免非法位污染或 NaN。"""
    mask_f = mask.to(dtype=logits.dtype)
    legal_counts = torch.clamp(mask_f.sum(dim=-1, keepdim=True), min=1.0)
    one_hot = F.one_hot(actions.long(), num_classes=logits.shape[-1]).to(dtype=logits.dtype)
    one_hot = one_hot * mask_f
    target_probs = (1.0 - float(eps)) * one_hot + float(eps) * (mask_f / legal_counts)
    target_probs = torch.where(mask, target_probs, torch.zeros_like(target_probs))
    log_probs = F.log_softmax(logits, dim=-1)
    safe_log_probs = torch.where(mask, log_probs, torch.zeros_like(log_probs))
    return -(target_probs * safe_log_probs).sum(dim=-1).mean()


def _compute_masked_oracle_mse(
    oracle_pred: torch.Tensor | None,
    target_val: torch.Tensor,
    oracle_loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """按样本掩码计算特权 Oracle 价值头 MSE；复盘样本（mask=0）不产生任何损失与梯度。"""
    if oracle_pred is None:
        return target_val.new_zeros(())
    sq_err = (oracle_pred.float() - target_val.float()) ** 2
    if oracle_loss_mask is None:
        return sq_err.mean()
    w = oracle_loss_mask.to(dtype=sq_err.dtype, device=sq_err.device)
    total_w = w.sum()
    if float(total_w.item()) <= 0.0:
        return target_val.new_zeros(())
    return (sq_err * w).sum() / total_w


def _compute_arena_replay_loss(
    net: EntityActionNet,
    a_obs: torch.Tensor,
    a_ora: torch.Tensor | None,
    a_mask: torch.Tensor,
    a_act: torch.Tensor,
    a_val: torch.Tensor,
    cfg: DistillConfig,
    oracle_loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """计算复盘分支损失：默认关闭 Oracle 特权价值损失（R-12），防止伪牌序/占位牌污染。"""
    del a_ora  # 复盘样本暗区含占位牌与伪牌序，显式阻断进入特权价值头
    if oracle_loss_mask is not None and float(oracle_loss_mask.sum().item()) > 0.0:
        raise ValueError("复盘分支样本的 oracle_loss_mask 必须全为 0")
    a_out = net(a_obs, action_mask=a_mask, oracle_obs=None)
    a_logits = a_out["logits"].float()
    a_value = a_out["value"].float()
    a_loss_pi = _compute_masked_label_smoothed_ce(a_logits, a_act, a_mask, eps=0.05)
    a_loss_v = F.mse_loss(a_value, a_val)
    return a_loss_pi + float(cfg.value_weight) * a_loss_v


def _filter_valid_games_batch(batch: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """按对局结果剔除引擎报错或异常截断局的所有样本行（R-09），并统计被剔除局数与行数。"""
    n_raw = int(batch.get("n", len(batch["obs_v3"])))
    results = batch.get("results")
    games = batch.get("game")
    if results is None or games is None or n_raw == 0:
        existing_stats = batch.get("_filter_stats")
        if isinstance(existing_stats, dict):
            return batch, dict(existing_stats)
        return batch, {
            "total_games": len(results) if results is not None else 0,
            "dropped_games": 0,
            "dropped_error_games": 0,
            "dropped_truncated_games": 0,
            "dropped_rows": 0,
            "kept_rows": n_raw,
        }

    game_arr = np.asarray(games, dtype=np.int64)
    bad_game_ids: set[int] = set()
    err_games = 0
    trunc_games = 0
    for gi, item in enumerate(results):
        _winner, truncated, _turns, err = item
        has_err = err is not None and str(err) != ""
        is_trunc = bool(truncated)
        if has_err:
            err_games += 1
        if is_trunc:
            trunc_games += 1
        if has_err or is_trunc:
            bad_game_ids.add(int(gi))

    if not bad_game_ids:
        stats = {
            "total_games": len(results),
            "dropped_games": 0,
            "dropped_error_games": 0,
            "dropped_truncated_games": 0,
            "dropped_rows": 0,
            "kept_rows": n_raw,
        }
        out = dict(batch)
        out["_filter_stats"] = stats
        return out, stats

    bad_arr = np.array(sorted(bad_game_ids), dtype=np.int64)
    keep_mask = ~np.isin(game_arr, bad_arr)
    kept = int(keep_mask.sum())
    dropped_rows = int(n_raw - kept)

    filtered: dict[str, Any] = {"n": kept}
    row_keys = (
        "obs_v3",
        "oracle",
        "mask",
        "q",
        "action",
        "outcome",
        "value",
        "turn",
        "seat",
        "game",
        "teacher",
        "is_replay",
        "oracle_loss_mask",
    )
    for k in row_keys:
        if k in batch and batch[k] is not None:
            arr = np.asarray(batch[k])
            if arr.shape[0] == n_raw:
                filtered[k] = np.ascontiguousarray(arr[keep_mask])
    filtered["results"] = list(results)
    stats = {
        "total_games": len(results),
        "dropped_games": len(bad_game_ids),
        "dropped_error_games": err_games,
        "dropped_truncated_games": trunc_games,
        "dropped_rows": dropped_rows,
        "kept_rows": kept,
    }
    filtered["_filter_stats"] = stats
    return filtered, stats


def _split_train_val_by_game(
    n_samples: int,
    game_ids: np.ndarray | None,
    *,
    val_ratio: float = 0.05,
    seed: int = 42,
    fixed_val_game_ids: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """按 game_id 对局维度分组切分训练/验证索引（R-10）。

    当总对局数 >= 2 时，同一局的任何行绝不跨训练/验证集；
    当仅有单局或未提供 game_ids（极小合成单测）时，退回行级切分兜底。
    """
    if n_samples < 2:
        return np.arange(n_samples, dtype=np.int64), np.empty(0, dtype=np.int64), []

    if game_ids is not None and len(game_ids) == n_samples:
        g_arr = np.asarray(game_ids, dtype=np.int64)
        unique_games = np.unique(g_arr)
        if len(unique_games) >= 2:
            if fixed_val_game_ids:
                cand_val = np.array([int(g) for g in fixed_val_game_ids], dtype=np.int64)
                valid_cand = cand_val[np.isin(cand_val, unique_games)]
                if 0 < len(valid_cand) < len(unique_games):
                    val_games = valid_cand
                else:
                    perm_games = np.random.default_rng(int(seed)).permutation(unique_games)
                    n_val_g = min(len(unique_games) - 1, max(1, int(round(len(unique_games) * float(val_ratio)))))
                    val_games = perm_games[:n_val_g]
            else:
                perm_games = np.random.default_rng(int(seed)).permutation(unique_games)
                n_val_g = min(len(unique_games) - 1, max(1, int(round(len(unique_games) * float(val_ratio)))))
                val_games = perm_games[:n_val_g]

            is_val = np.isin(g_arr, val_games)
            val_idx = np.flatnonzero(is_val).astype(np.int64)
            train_idx = np.flatnonzero(~is_val).astype(np.int64)
            return train_idx, val_idx, [int(x) for x in sorted(val_games.tolist())]

    perm_idx = np.random.default_rng(int(seed)).permutation(n_samples)
    n_val = min(n_samples - 1, max(1, int(round(n_samples * float(val_ratio)))))
    val_idx = perm_idx[:n_val].astype(np.int64).copy()
    train_idx = perm_idx[n_val:].astype(np.int64).copy()
    return train_idx, val_idx, []


def _load_arena_replay_dataset(
    path: Path | str | None,
    *,
    min_rating: int = 1550,
    filter_class: int | None = None,
) -> dict[str, Any] | None:
    """加载并防御性过滤 SV AiRENA S11 顶级对局 .npz 数据集（显式标记 is_replay 并关闭 oracle 监督）。"""
    if path is None:
        return None
    npz_path = Path(path)
    if not npz_path.is_file():
        return None

    with np.load(npz_path, allow_pickle=False) as data:
        required = ("obs_v3", "oracle", "mask", "action", "outcome", "actor_class", "actor_rating")
        missing = [k for k in required if k not in data]
        if missing:
            raise KeyError(f"Arena 复盘数据集缺少必需字段 {missing}: {npz_path}")
        obs_v3 = np.asarray(data["obs_v3"], dtype=np.uint8)
        oracle = np.asarray(data["oracle"], dtype=np.uint8)
        mask = np.asarray(data["mask"], dtype=np.bool_)
        action = np.asarray(data["action"], dtype=np.int64)
        outcome = np.asarray(data["outcome"], dtype=np.float32)
        actor_class = np.asarray(data["actor_class"], dtype=np.uint8)
        actor_rating = np.asarray(data["actor_rating"], dtype=np.int16)

    n = int(action.shape[0])
    if n == 0:
        return None
    if mask.ndim != 2 or mask.shape[0] != n or mask.shape[1] != ACTION_DIM:
        raise ValueError(f"Arena 复盘 mask 形状异常：{mask.shape}，期望 ({n}, {ACTION_DIM})")

    valid = (action >= 0) & (action < ACTION_DIM) & np.isfinite(outcome)
    safe_act = np.clip(action, 0, ACTION_DIM - 1)
    valid &= mask[np.arange(n), safe_act]
    valid &= actor_rating >= int(min_rating)
    if filter_class is not None:
        valid &= actor_class == int(filter_class)

    kept = int(valid.sum())
    if kept == 0:
        return None

    return {
        "n": kept,
        "obs_v3": np.ascontiguousarray(obs_v3[valid], dtype=np.uint8),
        "oracle": np.ascontiguousarray(oracle[valid], dtype=np.uint8),
        "mask": np.ascontiguousarray(mask[valid], dtype=np.bool_),
        "action": np.ascontiguousarray(action[valid], dtype=np.int64),
        "outcome": np.ascontiguousarray(outcome[valid], dtype=np.float32),
        "actor_class": np.ascontiguousarray(actor_class[valid], dtype=np.uint8),
        "actor_rating": np.ascontiguousarray(actor_rating[valid], dtype=np.int16),
        "is_replay": np.ones(kept, dtype=np.bool_),
        "oracle_loss_mask": np.zeros(kept, dtype=np.float32),
    }


def _capture_rng_state() -> dict[str, Any]:
    np_alg, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (str(np_alg), np_keys.tolist(), int(np_pos), int(np_has_gauss), float(np_cached)),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": [t.cpu() for t in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state and state["python"] is not None:
        py_st = state["python"]
        random.setstate((int(py_st[0]), tuple(int(x) for x in py_st[1]), py_st[2]))
    if "numpy" in state and state["numpy"] is not None:
        np_alg, np_keys, np_pos, np_has_gauss, np_cached = state["numpy"]
        np.random.set_state(
            (str(np_alg), np.asarray(np_keys, dtype=np.uint32), int(np_pos), int(np_has_gauss), float(np_cached))
        )
    if "torch_cpu" in state and isinstance(state["torch_cpu"], torch.Tensor):
        torch.set_rng_state(state["torch_cpu"].to(dtype=torch.uint8, device="cpu"))
    if torch.cuda.is_available() and state.get("torch_cuda"):
        cuda_states = state["torch_cuda"]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([t.to(dtype=torch.uint8, device="cpu") for t in cuda_states])


def _load_valid_chunk_npz(
    chunk_path: Path,
    sha_path: Path,
    expected_games: int,
    *,
    game_start: int | None = None,
    game_end: int | None = None,
) -> dict[str, Any] | None:
    """校验分片 SHA-256、数组结构与 game 区间完整性，损坏或不符返回 None。"""
    if not chunk_path.is_file() or not sha_path.is_file():
        return None
    try:
        expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
        if not expected_sha or file_sha256(chunk_path) != expected_sha:
            return None
        with np.load(chunk_path, allow_pickle=False) as z:
            req = (
                "obs_v3",
                "oracle",
                "mask",
                "q",
                "action",
                "outcome",
                "value",
                "turn",
                "seat",
                "game",
                "teacher",
                "res_winner",
                "res_truncated",
                "res_turns",
                "res_has_error",
            )
            if any(k not in z for k in req):
                return None
            res_winner = np.asarray(z["res_winner"], dtype=np.int8)
            res_trunc = np.asarray(z["res_truncated"], dtype=np.bool_)
            res_turns = np.asarray(z["res_turns"], dtype=np.int64)
            res_err = np.asarray(z["res_has_error"], dtype=np.bool_)
            if (
                res_winner.shape != (expected_games,)
                or res_trunc.shape != (expected_games,)
                or res_turns.shape != (expected_games,)
                or res_err.shape != (expected_games,)
            ):
                return None
            obs_v3 = np.asarray(z["obs_v3"], dtype=np.uint8)
            n = int(obs_v3.shape[0])
            if obs_v3.ndim != 2 or obs_v3.shape[1] != OBS_V3_BYTES:
                return None
            oracle = np.asarray(z["oracle"], dtype=np.uint8)
            mask = np.asarray(z["mask"], dtype=np.uint8)
            q = np.asarray(z["q"], dtype=np.float32)
            if oracle.shape != (n, ORACLE_OBS_BYTES) or mask.shape != (n, ACTION_DIM) or q.shape != (n, ACTION_DIM):
                return None
            action = np.asarray(z["action"], dtype=np.uint8)
            outcome = np.asarray(z["outcome"], dtype=np.int8)
            value = np.asarray(z["value"], dtype=np.float32)
            turn = np.asarray(z["turn"], dtype=np.uint8)
            seat = np.asarray(z["seat"], dtype=np.uint8)
            game_arr = np.asarray(z["game"], dtype=np.uint32)
            teacher_arr = np.asarray(z["teacher"], dtype=np.uint8)
            if any(arr.shape != (n,) for arr in (action, outcome, value, turn, seat, game_arr, teacher_arr)):
                return None
            if n > 0 and game_start is not None and game_end is not None:
                if not bool((game_arr >= int(game_start)).all() and (game_arr < int(game_end)).all()):
                    return None
            results = [
                (
                    int(res_winner[i]),
                    bool(res_trunc[i]),
                    int(res_turns[i]),
                    "engine_error" if bool(res_err[i]) else None,
                )
                for i in range(expected_games)
            ]
            return {
                "n": n,
                "obs_v3": obs_v3,
                "oracle": oracle,
                "mask": mask,
                "q": q,
                "action": action,
                "outcome": outcome,
                "value": value,
                "turn": turn,
                "seat": seat,
                "game": game_arr,
                "teacher": teacher_arr,
                "results": results,
            }
    except Exception:
        return None


def _generate_v3_chunked(
    teacher: Any,
    specs: list[tuple[list[int], int, list[int], int, int, int]],
    *,
    threads: int,
    base_seed: int,
    chunk_games: int,
    data_dir: Path | None,
    resume: bool,
    fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按 chunk_games 分片生成并落盘搜索轨迹；resume=True 时跳过哈希校验通过的分片，坏分片自动重生成。"""
    total_games = len(specs)
    if data_dir is None:
        raw = teacher.generate_v3(specs, [], threads=int(threads), seed=int(base_seed))
        filtered, _ = _filter_valid_games_batch(raw)
        return filtered

    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    c_size = max(1, int(chunk_games))
    n_chunks = (total_games + c_size - 1) // c_size

    can_reuse_dir = bool(resume)
    if can_reuse_dir and fingerprint is not None:
        if not manifest_path.is_file():
            can_reuse_dir = False
        else:
            try:
                old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if (
                    not isinstance(old_manifest, dict)
                    or old_manifest.get("fingerprint") != fingerprint
                    or int(old_manifest.get("chunk_games", -1)) != c_size
                    or int(old_manifest.get("total_games", -1)) != total_games
                ):
                    can_reuse_dir = False
            except Exception:
                can_reuse_dir = False

    if not can_reuse_dir:
        for stale in data_dir.glob("chunk_*.npz*"):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass

    atomic_write_json(
        manifest_path,
        {
            "status": "in_progress",
            "total_games": total_games,
            "chunk_games": c_size,
            "num_chunks": n_chunks,
            "fingerprint": fingerprint or {},
            "chunks": [],
        },
    )

    chunk_batches: list[dict[str, Any]] = []
    manifest_chunks: list[dict[str, Any]] = []

    for ck_idx in range(n_chunks):
        start = ck_idx * c_size
        end = min(total_games, start + c_size)
        sub_specs = specs[start:end]
        expected_g = end - start
        chunk_path = data_dir / f"chunk_{ck_idx:03d}.npz"
        sha_path = data_dir / f"chunk_{ck_idx:03d}.npz.sha256"

        loaded = (
            _load_valid_chunk_npz(chunk_path, sha_path, expected_g, game_start=start, game_end=end)
            if can_reuse_dir
            else None
        )
        if loaded is None:
            chunk_path.unlink(missing_ok=True)
            sha_path.unlink(missing_ok=True)
            ck_seed = int(base_seed) + ck_idx * 10007
            raw_ck = teacher.generate_v3(sub_specs, [], threads=int(threads), seed=ck_seed)
            res_list = list(raw_ck.get("results", []))
            res_winner = np.array([int(r[0]) for r in res_list], dtype=np.int8)
            res_trunc = np.array([bool(r[1]) for r in res_list], dtype=np.bool_)
            res_turns = np.array([int(r[2]) for r in res_list], dtype=np.int64)
            res_err = np.array([bool(r[3] is not None and str(r[3]) != "") for r in res_list], dtype=np.bool_)
            game_global = np.asarray(raw_ck["game"], dtype=np.uint32) + np.uint32(start)

            atomic_npz_save(
                chunk_path,
                compressed=False,
                obs_v3=np.asarray(raw_ck["obs_v3"], dtype=np.uint8),
                oracle=np.asarray(raw_ck["oracle"], dtype=np.uint8),
                mask=np.asarray(raw_ck["mask"], dtype=np.uint8),
                q=np.asarray(raw_ck["q"], dtype=np.float32),
                action=np.asarray(raw_ck["action"], dtype=np.uint8),
                outcome=np.asarray(raw_ck["outcome"], dtype=np.int8),
                value=np.asarray(raw_ck["value"], dtype=np.float32),
                turn=np.asarray(raw_ck["turn"], dtype=np.uint8),
                seat=np.asarray(raw_ck["seat"], dtype=np.uint8),
                game=game_global,
                teacher=np.asarray(raw_ck["teacher"], dtype=np.uint8),
                res_winner=res_winner,
                res_truncated=res_trunc,
                res_turns=res_turns,
                res_has_error=res_err,
            )
            digest = file_sha256(chunk_path)
            atomic_write_text(sha_path, f"{digest}  {chunk_path.name}\n")
            loaded = {
                "n": int(raw_ck["n"]),
                "obs_v3": np.asarray(raw_ck["obs_v3"], dtype=np.uint8),
                "oracle": np.asarray(raw_ck["oracle"], dtype=np.uint8),
                "mask": np.asarray(raw_ck["mask"], dtype=np.uint8),
                "q": np.asarray(raw_ck["q"], dtype=np.float32),
                "action": np.asarray(raw_ck["action"], dtype=np.uint8),
                "outcome": np.asarray(raw_ck["outcome"], dtype=np.int8),
                "value": np.asarray(raw_ck["value"], dtype=np.float32),
                "turn": np.asarray(raw_ck["turn"], dtype=np.uint8),
                "seat": np.asarray(raw_ck["seat"], dtype=np.uint8),
                "game": game_global,
                "teacher": np.asarray(raw_ck["teacher"], dtype=np.uint8),
                "results": res_list,
            }
        else:
            digest = sha_path.read_text(encoding="utf-8").strip().split()[0]

        manifest_chunks.append(
            {
                "index": ck_idx,
                "file": chunk_path.name,
                "sha256": digest,
                "game_start": start,
                "game_end": end,
                "rows": int(loaded["n"]),
            }
        )
        chunk_batches.append(loaded)

    atomic_write_json(
        manifest_path,
        {
            "status": "completed",
            "total_games": total_games,
            "chunk_games": c_size,
            "num_chunks": n_chunks,
            "fingerprint": fingerprint or {},
            "chunks": manifest_chunks,
        },
    )

    total_rows = sum(int(b["n"]) for b in chunk_batches)
    merged_results: list[tuple[int, bool, int, str | None]] = []
    for b in chunk_batches:
        merged_results.extend(b["results"])

    if total_rows == 0:
        merged: dict[str, Any] = {
            "n": 0,
            "obs_v3": np.zeros((0, OBS_V3_BYTES), dtype=np.uint8),
            "oracle": np.zeros((0, ORACLE_OBS_BYTES), dtype=np.uint8),
            "mask": np.zeros((0, ACTION_DIM), dtype=np.uint8),
            "q": np.zeros((0, ACTION_DIM), dtype=np.float32),
            "action": np.zeros(0, dtype=np.uint8),
            "outcome": np.zeros(0, dtype=np.int8),
            "value": np.zeros(0, dtype=np.float32),
            "turn": np.zeros(0, dtype=np.uint8),
            "seat": np.zeros(0, dtype=np.uint8),
            "game": np.zeros(0, dtype=np.uint32),
            "teacher": np.zeros(0, dtype=np.uint8),
            "results": merged_results,
        }
    else:
        non_empty = [b for b in chunk_batches if int(b["n"]) > 0]
        merged = {
            "n": total_rows,
            "obs_v3": np.concatenate([b["obs_v3"] for b in non_empty], axis=0),
            "oracle": np.concatenate([b["oracle"] for b in non_empty], axis=0),
            "mask": np.concatenate([b["mask"] for b in non_empty], axis=0),
            "q": np.concatenate([b["q"] for b in non_empty], axis=0),
            "action": np.concatenate([b["action"] for b in non_empty], axis=0),
            "outcome": np.concatenate([b["outcome"] for b in non_empty], axis=0),
            "value": np.concatenate([b["value"] for b in non_empty], axis=0),
            "turn": np.concatenate([b["turn"] for b in non_empty], axis=0),
            "seat": np.concatenate([b["seat"] for b in non_empty], axis=0),
            "game": np.concatenate([b["game"] for b in non_empty], axis=0),
            "teacher": np.concatenate([b["teacher"] for b in non_empty], axis=0),
            "results": merged_results,
        }

    filtered, _ = _filter_valid_games_batch(merged)
    return filtered


def _done_marker_path(ckpt_path: Path, checkpoint_dir: Path | None, marker_name: str) -> Path:
    if checkpoint_dir is not None:
        return Path(checkpoint_dir) / marker_name
    return ckpt_path.parent / f".{ckpt_path.name}.done.json"


def _is_completed_model_checkpoint(
    ckpt_path: Path,
    *,
    marker_path: Path | None = None,
    require_marker: bool = True,
    expected_tag: str | None = None,
    expected_fingerprint: dict[str, Any] | None = None,
) -> bool:
    """校验模型权重是否完整可读（及完成标记 SHA-256、tag、指纹是否匹配），杜绝半截或错配文件被误判为完成。"""
    if not ckpt_path.is_file():
        return False
    if marker_path is not None and marker_path.is_file():
        try:
            meta = json.loads(marker_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict) or not meta.get("completed"):
                return False
            expected_sha = str(meta.get("sha256", ""))
            if not expected_sha or file_sha256(ckpt_path) != expected_sha:
                return False
            if expected_tag is not None and meta.get("tag") != expected_tag:
                return False
            if expected_fingerprint is not None and meta.get("fingerprint") != expected_fingerprint:
                return False
        except Exception:
            return False
    elif require_marker:
        return False

    try:
        EntityActionNet.from_checkpoint(ckpt_path, device="cpu")
        return True
    except Exception:
        return False


def _write_completion_marker(
    ckpt_path: Path,
    marker_path: Path,
    tag: str,
    *,
    fingerprint: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "completed": True,
        "tag": tag,
        "file": ckpt_path.name,
        "size": ckpt_path.stat().st_size,
        "sha256": file_sha256(ckpt_path),
    }
    if fingerprint is not None:
        payload["fingerprint"] = fingerprint
    atomic_write_json(marker_path, payload)


def _train_distill_model(
    batch: dict[str, Any],
    cfg: DistillConfig,
    save_path: Path,
    tag: str,
    *,
    arena_batch: dict[str, Any] | None = None,
    train_ckpt_path: Path | None = None,
    fingerprint: dict[str, Any] | None = None,
) -> Path:
    filtered_batch, filter_stats = _filter_valid_games_batch(batch)
    n_samples = int(filtered_batch["n"])
    if n_samples == 0:
        raise RuntimeError(f"Teacher.generate_v3 有效样本数为 0 ({tag}, filter={filter_stats})")

    obs_t = torch.from_numpy(np.ascontiguousarray(filtered_batch["obs_v3"], dtype=np.uint8))
    oracle_t = torch.from_numpy(np.ascontiguousarray(filtered_batch["oracle"], dtype=np.uint8))
    mask_t = torch.from_numpy(np.ascontiguousarray(filtered_batch["mask"], dtype=np.bool_))
    q_t = torch.from_numpy(np.ascontiguousarray(filtered_batch["q"], dtype=np.float32))
    outcome_t = torch.from_numpy(np.ascontiguousarray(filtered_batch["outcome"], dtype=np.float32)) * 0.5
    val_t = torch.from_numpy(np.ascontiguousarray(filtered_batch["value"], dtype=np.float32)).clamp(-0.5, 0.5)
    target_val_t = (0.5 * outcome_t + 0.5 * val_t).clamp(-0.5, 0.5)

    if "oracle_loss_mask" in filtered_batch and filtered_batch["oracle_loss_mask"] is not None:
        ora_mask_np = np.ascontiguousarray(filtered_batch["oracle_loss_mask"], dtype=np.float32)
    elif "is_replay" in filtered_batch and filtered_batch["is_replay"] is not None:
        ora_mask_np = (~np.asarray(filtered_batch["is_replay"], dtype=np.bool_)).astype(np.float32)
    else:
        ora_mask_np = np.ones(n_samples, dtype=np.float32)
    ora_mask_t = torch.from_numpy(ora_mask_np)

    game_ids_np = (
        np.asarray(filtered_batch["game"], dtype=np.int64)
        if "game" in filtered_batch and filtered_batch["game"] is not None
        else None
    )

    dev = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    use_bf16 = bool(
        cfg.amp
        and dev.type == "cuda"
        and torch.cuda.get_device_capability(dev)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    use_fp16 = bool(cfg.amp and dev.type == "cuda" and not use_bf16)
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else None)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    amp_label = "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32")
    t0 = time.perf_counter()

    net = EntityActionNet(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        nhead=cfg.nhead,
        action_dim=ACTION_DIM,
        use_discrete_hand_emb=bool(cfg.use_discrete_hand_emb),
        card_id_dropout=float(cfg.card_id_dropout),
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    epochs = max(1, int(cfg.epochs))
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(cfg.lr) * 0.1)
        if cfg.cosine_lr
        else None
    )

    resolved_train_ckpt = train_ckpt_path
    if resolved_train_ckpt is None and cfg.checkpoint_dir is not None:
        ckpt_fname = "stage_a_train.pt" if tag.startswith("stage_a") else "sparring_train.pt"
        resolved_train_ckpt = Path(cfg.checkpoint_dir) / ckpt_fname
    best_ckpt_path = (
        resolved_train_ckpt.with_name(resolved_train_ckpt.stem.replace("_train", "_best") + ".pt")
        if resolved_train_ckpt is not None
        else None
    )

    start_epoch = 0
    best_val_loss = float("inf")
    best_epoch = epochs
    best_state: dict[str, torch.Tensor] | None = None
    resumed_val_games: list[int] | None = None
    resumed_rng: dict[str, Any] | None = None

    n_arena = int(arena_batch["n"]) if arena_batch is not None else 0
    stored_fingerprint: dict[str, Any] = (
        dict(fingerprint)
        if fingerprint is not None
        else {
            "samples": int(n_samples),
            "arena_samples": int(n_arena),
            "epochs": int(epochs),
            "seed": int(cfg.seed),
        }
    )

    if cfg.resume and resolved_train_ckpt is not None and resolved_train_ckpt.is_file():
        try:
            saved = safe_torch_load(resolved_train_ckpt, map_location="cpu")
            fp_ok = fingerprint is None or saved.get("fingerprint") == fingerprint
            if (
                isinstance(saved, dict)
                and saved.get("tag") == tag
                and saved.get("config") == net.config_dict()
                and fp_ok
            ):
                net.load_state_dict(saved["model"])
                net.to(dev)
                opt.load_state_dict(saved["optimizer"])
                if scheduler is not None and saved.get("scheduler") is not None:
                    scheduler.load_state_dict(saved["scheduler"])
                if saved.get("scaler") is not None:
                    scaler.load_state_dict(saved["scaler"])
                start_epoch = int(saved.get("epoch", 0))
                best_val_loss = float(saved.get("best_val_loss", float("inf")))
                best_epoch = int(saved.get("best_epoch", epochs))
                raw_best = saved.get("best_state")
                if isinstance(raw_best, dict):
                    best_state = {k: v.detach().cpu().clone() for k, v in raw_best.items()}
                raw_val_g = saved.get("val_game_ids")
                if isinstance(raw_val_g, list):
                    resumed_val_games = [int(x) for x in raw_val_g]
                if isinstance(saved.get("rng_state"), dict):
                    resumed_rng = saved["rng_state"]
            else:
                print(
                    f"[Distill {tag}] 训练检查点 tag/config/fingerprint 不匹配，忽略并从头开始 ({resolved_train_ckpt})",
                    flush=True,
                )
        except Exception as exc:
            print(f"[Distill {tag}] 训练检查点损坏，忽略并从头开始 ({resolved_train_ckpt}): {exc}", flush=True)

    if start_epoch == 0 and best_ckpt_path is not None and best_ckpt_path.is_file():
        try:
            best_ckpt_path.unlink(missing_ok=True)
        except OSError:
            pass

    has_multi_games = game_ids_np is not None and len(np.unique(game_ids_np)) >= 2
    use_val_split = bool(
        cfg.select_best_val
        and epochs >= 2
        and ((has_multi_games and n_samples >= 2) or n_samples >= 400)
    )
    val_game_ids: list[int] = []
    if use_val_split:
        tr_np, va_np, val_game_ids = _split_train_val_by_game(
            n_samples,
            game_ids_np,
            val_ratio=0.05,
            seed=int(cfg.seed),
            fixed_val_game_ids=resumed_val_games,
        )
        train_idx = torch.from_numpy(tr_np).long()
        val_idx = torch.from_numpy(va_np).long()
        train_ds = TensorDataset(
            obs_t[train_idx],
            oracle_t[train_idx],
            mask_t[train_idx],
            q_t[train_idx],
            target_val_t[train_idx],
            ora_mask_t[train_idx],
        )
        val_ds = TensorDataset(
            obs_t[val_idx],
            oracle_t[val_idx],
            mask_t[val_idx],
            q_t[val_idx],
            target_val_t[val_idx],
            ora_mask_t[val_idx],
        )
        loader = DataLoader(train_ds, batch_size=max(1, min(cfg.batch_size, len(train_ds))), shuffle=True)
        val_loader: DataLoader | None = DataLoader(
            val_ds, batch_size=max(1, min(cfg.batch_size, len(val_ds))), shuffle=False
        )
    else:
        dataset = TensorDataset(obs_t, oracle_t, mask_t, q_t, target_val_t, ora_mask_t)
        loader = DataLoader(dataset, batch_size=max(1, min(cfg.batch_size, n_samples)), shuffle=True)
        val_loader = None

    arena_loader: DataLoader | None = None
    if arena_batch is not None and n_arena > 0 and float(cfg.arena_bc_weight) > 0.0:
        a_obs_t = torch.from_numpy(np.ascontiguousarray(arena_batch["obs_v3"], dtype=np.uint8))
        a_ora_t = torch.from_numpy(np.ascontiguousarray(arena_batch["oracle"], dtype=np.uint8))
        a_mask_t = torch.from_numpy(np.ascontiguousarray(arena_batch["mask"], dtype=np.bool_))
        a_act_t = torch.from_numpy(np.ascontiguousarray(arena_batch["action"], dtype=np.int64))
        a_val_t = (
            torch.from_numpy(np.ascontiguousarray(arena_batch["outcome"], dtype=np.float32)) * 0.5
        ).clamp(-0.5, 0.5)
        arena_ds = TensorDataset(a_obs_t, a_ora_t, a_mask_t, a_act_t, a_val_t)
        arena_loader = DataLoader(
            arena_ds, batch_size=max(1, min(cfg.batch_size, n_arena)), shuffle=True
        )

    if resumed_rng is not None:
        _restore_rng_state(resumed_rng)

    arena_iter = iter(arena_loader) if arena_loader is not None else None

    for epoch_idx in range(start_epoch, epochs):
        net.train()
        for b_obs, b_oracle, b_mask, b_q, b_val, b_omask in loader:
            b_obs = b_obs.to(dev)
            b_oracle = b_oracle.to(dev)
            b_mask = b_mask.to(dev)
            b_q = b_q.to(dev)
            b_val = b_val.to(dev)
            b_omask = b_omask.to(dev)
            need_oracle = bool(float(b_omask.sum().item()) > 0.0)

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with amp_ctx:
                out = net(b_obs, action_mask=b_mask, oracle_obs=b_oracle if need_oracle else None)
                logits = out["logits"].float()
                value = out["value"].float()
                oracle_value = out["oracle_value"].float() if out["oracle_value"] is not None else None

                target_probs = _compute_soft_q_targets(b_q, b_mask, cfg.temperature)
                log_probs = F.log_softmax(logits, dim=-1)
                safe_log_probs = torch.where(b_mask, log_probs, torch.zeros_like(log_probs))
                loss_pi = -(target_probs * safe_log_probs).sum(dim=-1).mean()
                loss_v = F.mse_loss(value, b_val)
                loss_o = _compute_masked_oracle_mse(oracle_value, b_val, b_omask)
                loss = loss_pi + cfg.value_weight * loss_v + cfg.oracle_weight * loss_o

                if arena_loader is not None and arena_iter is not None:
                    try:
                        a_obs, a_ora, a_mask, a_act, a_val = next(arena_iter)
                    except StopIteration:
                        arena_iter = iter(arena_loader)
                        a_obs, a_ora, a_mask, a_act, a_val = next(arena_iter)
                    a_obs = a_obs.to(dev)
                    a_ora = a_ora.to(dev)
                    a_mask = a_mask.to(dev)
                    a_act = a_act.to(dev)
                    a_val = a_val.to(dev)

                    arena_loss = _compute_arena_replay_loss(net, a_obs, a_ora, a_mask, a_act, a_val, cfg)
                    loss = loss + float(cfg.arena_bc_weight) * arena_loss

            opt.zero_grad(set_to_none=True)
            if use_fp16:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

        if scheduler is not None:
            scheduler.step()

        improved_best = False
        if val_loader is not None:
            net.eval()
            val_loss_sum = 0.0
            val_count = 0
            with torch.no_grad():
                for v_obs, v_ora, v_mask, v_q, v_val, v_omask in val_loader:
                    v_obs = v_obs.to(dev)
                    v_ora = v_ora.to(dev)
                    v_mask = v_mask.to(dev)
                    v_q = v_q.to(dev)
                    v_val = v_val.to(dev)
                    v_omask = v_omask.to(dev)
                    v_need_ora = bool(float(v_omask.sum().item()) > 0.0)
                    v_out = net(v_obs, action_mask=v_mask, oracle_obs=v_ora if v_need_ora else None)
                    v_logits = v_out["logits"].float()
                    v_probs = _compute_soft_q_targets(v_q, v_mask, cfg.temperature)
                    v_logp = F.log_softmax(v_logits, dim=-1)
                    v_safe_logp = torch.where(v_mask, v_logp, torch.zeros_like(v_logp))
                    v_loss_pi = -(v_probs * v_safe_logp).sum(dim=-1).mean()
                    v_loss_v = F.mse_loss(v_out["value"].float(), v_val)
                    v_ora_pred = v_out["oracle_value"].float() if v_out["oracle_value"] is not None else None
                    v_loss_o = _compute_masked_oracle_mse(v_ora_pred, v_val, v_omask)
                    v_total = float(
                        (v_loss_pi + cfg.value_weight * v_loss_v + cfg.oracle_weight * v_loss_o).item()
                    )
                    bsz = int(v_obs.shape[0])
                    val_loss_sum += v_total * bsz
                    val_count += bsz
            avg_val_loss = val_loss_sum / max(1, val_count)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_epoch = epoch_idx + 1
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                improved_best = True

        if resolved_train_ckpt is not None:
            cur_model_cpu = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            if best_ckpt_path is not None and (improved_best or not best_ckpt_path.is_file()):
                atomic_torch_save(
                    {
                        "config": net.config_dict(),
                        "model_state": best_state if best_state is not None else cur_model_cpu,
                        "extra": {
                            "tag": tag,
                            "best_epoch": int(best_epoch if best_state is not None else (epoch_idx + 1)),
                            "best_val_loss": float(best_val_loss) if best_state is not None else None,
                        },
                    },
                    best_ckpt_path,
                )
            atomic_torch_save(
                {
                    "tag": tag,
                    "fingerprint": stored_fingerprint,
                    "config": net.config_dict(),
                    "model": cur_model_cpu,
                    "optimizer": opt.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "scaler": scaler.state_dict(),
                    "epoch": int(epoch_idx + 1),
                    "best_epoch": int(best_epoch),
                    "best_state": best_state,
                    "best_val_loss": float(best_val_loss),
                    "rng_state": _capture_rng_state(),
                    "val_game_ids": list(val_game_ids),
                },
                resolved_train_ckpt,
            )

    if best_state is not None:
        net.load_state_dict(best_state)

    print(
        f"[Distill {tag}] samples={n_samples} arena_samples={n_arena} epochs={epochs} "
        f"start_epoch={start_epoch} best_epoch={best_epoch} dropped_games={filter_stats['dropped_games']} "
        f"dropped_rows={filter_stats['dropped_rows']} amp={amp_label} disc_emb={cfg.use_discrete_hand_emb} "
        f"cosine_lr={cfg.cosine_lr} elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    extra_meta: dict[str, object] = {
        "tag": tag,
        "samples": n_samples,
        "arena_samples": n_arena,
        "games": int(cfg.games),
        "best_epoch": int(best_epoch),
        "cosine_lr": bool(cfg.cosine_lr),
        "select_best_val": bool(use_val_split),
        "opponent_pool": str(cfg.opponent_pool),
        "seat_balance": bool(cfg.seat_balance),
        "mulligan_keep_cost": int(cfg.mulligan_keep_cost),
        "val_game_ids": list(val_game_ids),
        "dropped_games": int(filter_stats["dropped_games"]),
        "dropped_error_games": int(filter_stats["dropped_error_games"]),
        "dropped_truncated_games": int(filter_stats["dropped_truncated_games"]),
        "dropped_rows": int(filter_stats["dropped_rows"]),
    }
    if best_state is not None:
        extra_meta["best_val_loss"] = float(best_val_loss)
    net.save_checkpoint(save_path, extra=extra_meta)
    return save_path


def _build_train_fingerprint(
    data_fp: dict[str, Any],
    cfg: DistillConfig,
    *,
    arena_samples: int,
    arena_filter_class: int | None,
) -> dict[str, Any]:
    return {
        "data": data_fp,
        "epochs": int(max(1, int(cfg.epochs))),
        "arena_samples": int(arena_samples),
        "arena_bc_weight": float(cfg.arena_bc_weight) if arena_samples > 0 else 0.0,
        "arena_min_rating": int(cfg.arena_min_rating) if arena_samples > 0 else None,
        "arena_filter_class": int(arena_filter_class) if (arena_samples > 0 and arena_filter_class is not None) else None,
        "model": {
            "vocab_size": int(cfg.vocab_size),
            "d_model": int(cfg.d_model),
            "n_layers": int(cfg.n_layers),
            "nhead": cfg.nhead,
            "use_discrete_hand_emb": bool(cfg.use_discrete_hand_emb),
            "card_id_dropout": float(cfg.card_id_dropout),
        },
        "batch_size": int(cfg.batch_size),
        "lr": float(cfg.lr),
        "weight_decay": float(cfg.weight_decay),
        "temperature": float(cfg.temperature),
        "cosine_lr": bool(cfg.cosine_lr),
        "select_best_val": bool(cfg.select_best_val),
        "seed": int(cfg.seed),
    }


def _load_configured_arena_replay(
    cfg: DistillConfig,
    *,
    filter_class: int | None,
) -> dict[str, Any] | None:
    """按 R-05 边界加载显式配置的 Arena 复盘数据集：启用 BC 权重时缺失或滤空必须立刻报错。"""
    if cfg.arena_replay_npz is None:
        return None
    require_arena = float(cfg.arena_bc_weight) > 0.0
    raw_str = str(cfg.arena_replay_npz).strip()
    arena_path = Path(cfg.arena_replay_npz)
    if not raw_str or not arena_path.is_file():
        if require_arena:
            raise FileNotFoundError(f"显式指定的 Arena 复盘数据集不存在：{cfg.arena_replay_npz}")
        return None
    if not require_arena:
        return None
    loaded = _load_arena_replay_dataset(
        arena_path,
        min_rating=cfg.arena_min_rating,
        filter_class=filter_class,
    )
    if loaded is None:
        raise ValueError(
            f"显式指定的 Arena 复盘数据集过滤后有效样本为 0：{cfg.arena_replay_npz} "
            f"(min_rating={cfg.arena_min_rating}, filter_class={filter_class})"
        )
    return loaded


def _cleanup_stage_artifacts(marker_path: Path, ckpt_dir: Path | None, stem_prefix: str) -> None:
    targets = [marker_path]
    if ckpt_dir is not None:
        targets.append(ckpt_dir / f"{stem_prefix}_train.pt")
        targets.append(ckpt_dir / f"{stem_prefix}_best.pt")
    for p in targets:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def run_stage_a_distillation(deck_id: str, cfg: DistillConfig) -> tuple[Path, Path]:
    """运行 Stage A 搜索蒸馏，产出专精冷启动 stage_a.pt 与通用陪练网 sparring_net.pt。"""
    ensure_bundle_loaded()
    registry = DeckRegistry.default()
    target_spec = _resolve_deck_spec(deck_id, registry)
    opponents = registry.filter_opponents(cfg.opponent_pool)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(cfg.checkpoint_dir) if cfg.checkpoint_dir is not None else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    stage_a_path = out_dir / "stage_a.pt"
    sparring_path = Path(cfg.sparring_ckpt) if cfg.sparring_ckpt is not None else (out_dir / "sparring_net.pt")
    stage_a_marker = _done_marker_path(stage_a_path, ckpt_dir, "stage_a.done.json")
    sparring_marker = _done_marker_path(sparring_path, ckpt_dir, "sparring_net.done.json")

    stage_a_tag = f"stage_a:{deck_id}"
    spar_tag = "sparring_net:25plus_meta" if cfg.opponent_pool == "all" else f"sparring_net:{cfg.opponent_pool}"
    c_size = max(1, int(cfg.chunk_games))

    # R-05 前置防御：无论 sparring_ckpt 是否显式传入，sparring_games <= 0 时均校验复用目标，缺失/损坏立即报错！
    reuse_sparring_only = cfg.sparring_games is not None and int(cfg.sparring_games) <= 0
    sparring_ready = False
    n_spar_games = 0
    spar_fp: dict[str, Any] | None = None
    spar_arena: dict[str, Any] | None = None
    spar_train_fp: dict[str, Any] | None = None

    if cfg.sparring_ckpt is not None or reuse_sparring_only:
        sparring_ready = _is_completed_model_checkpoint(
            sparring_path,
            marker_path=sparring_marker if sparring_marker.is_file() else None,
            require_marker=False,
        )
    else:
        n_spar_games = int(cfg.sparring_games) if cfg.sparring_games is not None else max(len(opponents), int(cfg.games))
        spar_fp = {
            "sparring_games": int(n_spar_games),
            "total_games": int(n_spar_games),
            "chunk_games": int(c_size),
            "seed": int(cfg.seed) + 1,
            "worlds": int(cfg.worlds),
            "beam": int(cfg.beam),
            "reply": bool(cfg.reply),
            "mulligan_keep_cost": int(cfg.mulligan_keep_cost),
            "opponent_pool": str(cfg.opponent_pool),
        }
        spar_arena = _load_configured_arena_replay(cfg, filter_class=None)
        spar_train_fp = _build_train_fingerprint(
            spar_fp,
            cfg,
            arena_samples=int(spar_arena["n"]) if spar_arena is not None else 0,
            arena_filter_class=None,
        )
        if cfg.resume:
            sparring_ready = _is_completed_model_checkpoint(
                sparring_path,
                marker_path=sparring_marker,
                require_marker=True,
                expected_tag=spar_tag,
                expected_fingerprint=spar_train_fp,
            )

    if reuse_sparring_only and not sparring_ready:
        if not sparring_path.exists():
            raise FileNotFoundError(
                f"sparring_games={cfg.sparring_games} <= 0，但期望复用的陪练权重不存在：{sparring_path}"
            )
        raise ValueError(
            f"sparring_games={cfg.sparring_games} <= 0，但陪练权重损坏或未完成校验：{sparring_path}"
        )

    spec_filter_cls = cfg.arena_filter_class if cfg.arena_filter_class is not None else target_spec.class_id
    spec_arena = _load_configured_arena_replay(cfg, filter_class=spec_filter_cls)
    spec_fp = {
        "deck_id": deck_id,
        "extra_train_decks": list(cfg.extra_train_decks or ()),
        "primary_deck_weight": float(cfg.primary_deck_weight),
        "games": int(cfg.games),
        "total_games": int(cfg.games),
        "chunk_games": int(c_size),
        "seed": int(cfg.seed),
        "worlds": int(cfg.worlds),
        "beam": int(cfg.beam),
        "reply": bool(cfg.reply),
        "seat_balance": bool(cfg.seat_balance),
        "mulligan_keep_cost": int(cfg.mulligan_keep_cost),
        "opponent_pool": str(cfg.opponent_pool),
    }
    stage_a_train_fp = _build_train_fingerprint(
        spec_fp,
        cfg,
        arena_samples=int(spec_arena["n"]) if spec_arena is not None else 0,
        arena_filter_class=spec_filter_cls,
    )

    teacher = swb_core.Teacher(
        worlds=int(cfg.worlds),
        beam=int(cfg.beam),
        reply=bool(cfg.reply),
        threads=int(cfg.threads),
        seed=int(cfg.seed),
        mulligan_keep_cost=int(cfg.mulligan_keep_cost),
    )

    stage_a_ready = bool(
        cfg.resume
        and _is_completed_model_checkpoint(
            stage_a_path,
            marker_path=stage_a_marker,
            require_marker=True,
            expected_tag=stage_a_tag,
            expected_fingerprint=stage_a_train_fp,
        )
    )
    if not stage_a_ready:
        if not cfg.resume:
            _cleanup_stage_artifacts(stage_a_marker, ckpt_dir, "stage_a")

        extra_specs = [
            _resolve_deck_spec(eid, registry)
            for eid in (cfg.extra_train_decks or ())
            if eid and eid != deck_id
        ]
        spec_games = _build_specialist_specs(
            target_spec,
            opponents,
            cfg.games,
            cfg.seed,
            extra_targets=extra_specs,
            primary_weight=cfg.primary_deck_weight,
            seat_balance=bool(cfg.seat_balance),
        )
        spec_batch = _generate_v3_chunked(
            teacher,
            spec_games,
            threads=int(cfg.threads),
            base_seed=int(cfg.seed),
            chunk_games=c_size,
            data_dir=(ckpt_dir / "stage_a_data") if ckpt_dir is not None else None,
            resume=bool(cfg.resume),
            fingerprint=spec_fp,
        )
        _train_distill_model(
            spec_batch,
            cfg,
            stage_a_path,
            tag=stage_a_tag,
            arena_batch=spec_arena,
            train_ckpt_path=(ckpt_dir / "stage_a_train.pt") if ckpt_dir is not None else None,
            fingerprint=stage_a_train_fp,
        )
        _write_completion_marker(stage_a_path, stage_a_marker, tag=stage_a_tag, fingerprint=stage_a_train_fp)

    if sparring_ready:
        return stage_a_path, sparring_path

    if not cfg.resume:
        _cleanup_stage_artifacts(sparring_marker, ckpt_dir, "sparring")

    if spar_fp is None or spar_train_fp is None:
        n_spar_games = int(cfg.sparring_games) if cfg.sparring_games is not None else max(len(opponents), int(cfg.games))
        spar_fp = {
            "sparring_games": int(n_spar_games),
            "total_games": int(n_spar_games),
            "chunk_games": int(c_size),
            "seed": int(cfg.seed) + 1,
            "worlds": int(cfg.worlds),
            "beam": int(cfg.beam),
            "reply": bool(cfg.reply),
            "mulligan_keep_cost": int(cfg.mulligan_keep_cost),
            "opponent_pool": str(cfg.opponent_pool),
        }
        spar_arena = _load_configured_arena_replay(cfg, filter_class=None)
        spar_train_fp = _build_train_fingerprint(
            spar_fp,
            cfg,
            arena_samples=int(spar_arena["n"]) if spar_arena is not None else 0,
            arena_filter_class=None,
        )

    spar_specs = _build_sparring_specs(opponents, n_spar_games, cfg.seed)
    spar_batch = _generate_v3_chunked(
        teacher,
        spar_specs,
        threads=int(cfg.threads),
        base_seed=int(cfg.seed) + 1,
        chunk_games=c_size,
        data_dir=(ckpt_dir / "sparring_data") if ckpt_dir is not None else None,
        resume=bool(cfg.resume),
        fingerprint=spar_fp,
    )
    _train_distill_model(
        spar_batch,
        cfg,
        sparring_path,
        tag=spar_tag,
        arena_batch=spar_arena,
        train_ckpt_path=(ckpt_dir / "sparring_train.pt") if ckpt_dir is not None else None,
        fingerprint=spar_train_fp,
    )
    _write_completion_marker(sparring_path, sparring_marker, tag=spar_tag, fingerprint=spar_train_fp)
    return stage_a_path, sparring_path

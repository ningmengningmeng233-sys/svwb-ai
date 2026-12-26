"""Stage A 搜索蒸馏器：使用 swb_core.Teacher.generate_v3 生成 1024B obs_v3 + 256B oracle 轨迹，
并行训练专精模型 stage_a.pt 与覆盖全 7 职业主流构筑的通用陪练网 sparring_net.pt。"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from svwb_ai import swb_core
from svwb_ai.decks import DeckRegistry, DeckSpec
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.rl.model import ACTION_DIM, EntityActionNet, ILLEGAL_LOGIT_FILL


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
    vocab_size: int = 1024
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
) -> list[tuple[list[int], int, list[int], int, int, int]]:
    rng = random.Random(seed)
    extras = list(extra_targets or [])
    p_w = min(1.0, max(0.2, float(primary_weight)))
    specs: list[tuple[list[int], int, list[int], int, int, int]] = []
    for i in range(max(1, int(num_games))):
        if extras and rng.random() >= p_w:
            cur_target = extras[i % len(extras)]
        else:
            cur_target = target
        opp = opponents[i % len(opponents)] if i < len(opponents) else rng.choice(opponents)
        g_seed = seed + 1 + i * 7919
        if i % 2 == 0:
            specs.append((list(cur_target.cards), cur_target.class_id, list(opp.cards), opp.class_id, g_seed, 0))
        else:
            specs.append((list(opp.cards), opp.class_id, list(cur_target.cards), cur_target.class_id, g_seed, 1))
    return specs


def _build_sparring_specs(
    metas: list[DeckSpec],
    num_games: int,
    seed: int,
) -> list[tuple[list[int], int, list[int], int, int, int]]:
    rng = random.Random(seed ^ 0x9E3779B9)
    specs: list[tuple[list[int], int, list[int], int, int, int]] = []
    n_meta = len(metas)
    for i in range(max(1, int(num_games))):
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
    # 彻底清零非法位，并做归一化防止数值误差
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


def _load_arena_replay_dataset(
    path: Path | str | None,
    *,
    min_rating: int = 1550,
    filter_class: int | None = None,
) -> dict[str, np.ndarray] | None:
    """加载并防御性过滤 SV AiRENA S11 顶级对局 .npz 数据集。"""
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
    }


def _train_distill_model(
    batch: dict[str, np.ndarray],
    cfg: DistillConfig,
    save_path: Path,
    tag: str,
    *,
    arena_batch: dict[str, np.ndarray] | None = None,
) -> Path:
    n_samples = int(batch["n"])
    if n_samples == 0:
        raise RuntimeError(f"Teacher.generate_v3 生成了 0 条样本 ({tag})")

    obs_t = torch.from_numpy(np.ascontiguousarray(batch["obs_v3"], dtype=np.uint8))
    oracle_t = torch.from_numpy(np.ascontiguousarray(batch["oracle"], dtype=np.uint8))
    mask_t = torch.from_numpy(np.ascontiguousarray(batch["mask"], dtype=np.bool_))
    q_t = torch.from_numpy(np.ascontiguousarray(batch["q"], dtype=np.float32))
    # Teacher outcome 为 {-1, 0, 1}，压缩至 [-0.5, 0.5] 并与叶子最佳 Q 值融合
    outcome_t = torch.from_numpy(np.ascontiguousarray(batch["outcome"], dtype=np.float32)) * 0.5
    val_t = torch.from_numpy(np.ascontiguousarray(batch["value"], dtype=np.float32)).clamp(-0.5, 0.5)
    target_val_t = (0.5 * outcome_t + 0.5 * val_t).clamp(-0.5, 0.5)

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
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    epochs = max(1, int(cfg.epochs))
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(cfg.lr) * 0.1)
        if cfg.cosine_lr
        else None
    )

    use_val_split = bool(cfg.select_best_val and n_samples >= 400 and epochs >= 2)
    if use_val_split:
        perm_idx = np.random.default_rng(int(cfg.seed)).permutation(n_samples)
        n_val = max(1, int(round(n_samples * 0.05)))
        val_idx = torch.from_numpy(perm_idx[:n_val].copy()).long()
        train_idx = torch.from_numpy(perm_idx[n_val:].copy()).long()
        train_ds = TensorDataset(
            obs_t[train_idx],
            oracle_t[train_idx],
            mask_t[train_idx],
            q_t[train_idx],
            target_val_t[train_idx],
        )
        val_ds = TensorDataset(
            obs_t[val_idx],
            oracle_t[val_idx],
            mask_t[val_idx],
            q_t[val_idx],
            target_val_t[val_idx],
        )
        loader = DataLoader(train_ds, batch_size=max(1, min(cfg.batch_size, len(train_ds))), shuffle=True)
        val_loader: DataLoader | None = DataLoader(
            val_ds, batch_size=max(1, min(cfg.batch_size, len(val_ds))), shuffle=False
        )
    else:
        dataset = TensorDataset(obs_t, oracle_t, mask_t, q_t, target_val_t)
        loader = DataLoader(dataset, batch_size=max(1, min(cfg.batch_size, n_samples)), shuffle=True)
        val_loader = None

    n_arena = int(arena_batch["n"]) if arena_batch is not None else 0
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

    arena_iter = iter(arena_loader) if arena_loader is not None else None
    best_val_loss = float("inf")
    best_epoch = epochs
    best_state: dict[str, torch.Tensor] | None = None

    for epoch_idx in range(epochs):
        net.train()
        for b_obs, b_oracle, b_mask, b_q, b_val in loader:
            b_obs = b_obs.to(dev)
            b_oracle = b_oracle.to(dev)
            b_mask = b_mask.to(dev)
            b_q = b_q.to(dev)
            b_val = b_val.to(dev)

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with amp_ctx:
                out = net(b_obs, action_mask=b_mask, oracle_obs=b_oracle)
                logits = out["logits"].float()
                value = out["value"].float()
                oracle_value = out["oracle_value"].float()

                target_probs = _compute_soft_q_targets(b_q, b_mask, cfg.temperature)
                log_probs = F.log_softmax(logits, dim=-1)
                safe_log_probs = torch.where(b_mask, log_probs, torch.zeros_like(log_probs))
                loss_pi = -(target_probs * safe_log_probs).sum(dim=-1).mean()
                loss_v = F.mse_loss(value, b_val)
                loss_o = F.mse_loss(oracle_value, b_val)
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

                    a_out = net(a_obs, action_mask=a_mask, oracle_obs=a_ora)
                    a_logits = a_out["logits"].float()
                    a_value = a_out["value"].float()
                    a_oracle_value = a_out["oracle_value"].float()

                    a_loss_pi = _compute_masked_label_smoothed_ce(a_logits, a_act, a_mask, eps=0.05)
                    a_loss_v = F.mse_loss(a_value, a_val)
                    a_loss_o = F.mse_loss(a_oracle_value, a_val)
                    arena_loss = a_loss_pi + cfg.value_weight * a_loss_v + cfg.oracle_weight * a_loss_o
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

        if val_loader is not None:
            net.eval()
            val_loss_sum = 0.0
            val_count = 0
            with torch.no_grad():
                for v_obs, v_ora, v_mask, v_q, v_val in val_loader:
                    v_obs = v_obs.to(dev)
                    v_ora = v_ora.to(dev)
                    v_mask = v_mask.to(dev)
                    v_q = v_q.to(dev)
                    v_val = v_val.to(dev)
                    v_out = net(v_obs, action_mask=v_mask, oracle_obs=v_ora)
                    v_logits = v_out["logits"].float()
                    v_probs = _compute_soft_q_targets(v_q, v_mask, cfg.temperature)
                    v_logp = F.log_softmax(v_logits, dim=-1)
                    v_safe_logp = torch.where(v_mask, v_logp, torch.zeros_like(v_logp))
                    v_loss_pi = -(v_probs * v_safe_logp).sum(dim=-1).mean()
                    v_loss_v = F.mse_loss(v_out["value"].float(), v_val)
                    v_loss_o = F.mse_loss(v_out["oracle_value"].float(), v_val)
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

    if best_state is not None:
        net.load_state_dict(best_state)

    print(
        f"[Distill {tag}] samples={n_samples} arena_samples={n_arena} epochs={epochs} "
        f"best_epoch={best_epoch} amp={amp_label} disc_emb={cfg.use_discrete_hand_emb} "
        f"cosine_lr={cfg.cosine_lr} elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    extra_meta: dict[str, object] = {
        "tag": tag,
        "samples": n_samples,
        "arena_samples": n_arena,
        "games": cfg.games,
        "best_epoch": best_epoch,
        "cosine_lr": bool(cfg.cosine_lr),
        "select_best_val": bool(use_val_split),
        "opponent_pool": str(cfg.opponent_pool),
    }
    if best_state is not None:
        extra_meta["best_val_loss"] = float(best_val_loss)
    net.save_checkpoint(save_path, extra=extra_meta)
    return save_path


def run_stage_a_distillation(deck_id: str, cfg: DistillConfig) -> tuple[Path, Path]:
    """运行 Stage A 搜索蒸馏，产出专精冷启动 stage_a.pt 与通用陪练网 sparring_net.pt。"""
    ensure_bundle_loaded()
    registry = DeckRegistry.default()
    target_spec = _resolve_deck_spec(deck_id, registry)
    opponents = registry.filter_opponents(cfg.opponent_pool)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_a_path = out_dir / "stage_a.pt"
    sparring_path = Path(cfg.sparring_ckpt) if cfg.sparring_ckpt is not None else (out_dir / "sparring_net.pt")

    teacher = swb_core.Teacher(
        worlds=int(cfg.worlds),
        beam=int(cfg.beam),
        reply=bool(cfg.reply),
        threads=int(cfg.threads),
        seed=int(cfg.seed),
        mulligan_keep_cost=-1,
    )

    spec_arena: dict[str, np.ndarray] | None = None
    if cfg.arena_replay_npz is not None and Path(cfg.arena_replay_npz).is_file():
        spec_filter_cls = (
            cfg.arena_filter_class if cfg.arena_filter_class is not None else target_spec.class_id
        )
        spec_arena = _load_arena_replay_dataset(
            cfg.arena_replay_npz,
            min_rating=cfg.arena_min_rating,
            filter_class=spec_filter_cls,
        )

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
    )
    spec_batch = teacher.generate_v3(spec_games, [], threads=int(cfg.threads), seed=int(cfg.seed))
    _train_distill_model(
        spec_batch,
        cfg,
        stage_a_path,
        tag=f"stage_a:{deck_id}",
        arena_batch=spec_arena,
    )

    if cfg.sparring_ckpt is not None and Path(cfg.sparring_ckpt).is_file():
        return stage_a_path, sparring_path

    spar_arena: dict[str, np.ndarray] | None = None
    if cfg.arena_replay_npz is not None and Path(cfg.arena_replay_npz).is_file():
        spar_arena = _load_arena_replay_dataset(
            cfg.arena_replay_npz,
            min_rating=cfg.arena_min_rating,
            filter_class=None,
        )

    n_spar_games = int(cfg.sparring_games) if cfg.sparring_games is not None else max(len(opponents), int(cfg.games))
    spar_specs = _build_sparring_specs(opponents, n_spar_games, cfg.seed)
    spar_batch = teacher.generate_v3(spar_specs, [], threads=int(cfg.threads), seed=int(cfg.seed) + 1)
    spar_tag = "sparring_net:25plus_meta" if cfg.opponent_pool == "all" else f"sparring_net:{cfg.opponent_pool}"
    _train_distill_model(
        spar_batch,
        cfg,
        sparring_path,
        tag=spar_tag,
        arena_batch=spar_arena,
    )
    return stage_a_path, sparring_path

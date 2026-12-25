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


def _train_distill_model(
    batch: dict[str, np.ndarray],
    cfg: DistillConfig,
    save_path: Path,
    tag: str,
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

    dataset = TensorDataset(obs_t, oracle_t, mask_t, q_t, target_val_t)
    loader = DataLoader(dataset, batch_size=max(1, min(cfg.batch_size, n_samples)), shuffle=True)

    net.train()
    for _epoch in range(max(1, int(cfg.epochs))):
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
                loss_pi = -(target_probs * log_probs).sum(dim=-1).mean()
                loss_v = F.mse_loss(value, b_val)
                loss_o = F.mse_loss(oracle_value, b_val)
                loss = loss_pi + cfg.value_weight * loss_v + cfg.oracle_weight * loss_o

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

    print(
        f"[Distill {tag}] samples={n_samples} epochs={cfg.epochs} amp={amp_label} "
        f"disc_emb={cfg.use_discrete_hand_emb} elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    net.save_checkpoint(save_path, extra={"tag": tag, "samples": n_samples, "games": cfg.games})
    return save_path


def run_stage_a_distillation(deck_id: str, cfg: DistillConfig) -> tuple[Path, Path]:
    """运行 Stage A 搜索蒸馏，产出专精冷启动 stage_a.pt 与通用陪练网 sparring_net.pt。"""
    ensure_bundle_loaded()
    registry = DeckRegistry.default()
    target_spec = _resolve_deck_spec(deck_id, registry)
    metas = registry.meta_archetypes()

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

    extra_specs = [
        _resolve_deck_spec(eid, registry)
        for eid in (cfg.extra_train_decks or ())
        if eid and eid != deck_id
    ]
    spec_games = _build_specialist_specs(
        target_spec,
        metas,
        cfg.games,
        cfg.seed,
        extra_targets=extra_specs,
        primary_weight=cfg.primary_deck_weight,
    )
    spec_batch = teacher.generate_v3(spec_games, [], threads=int(cfg.threads), seed=int(cfg.seed))
    _train_distill_model(spec_batch, cfg, stage_a_path, tag=f"stage_a:{deck_id}")

    if cfg.sparring_ckpt is not None and Path(cfg.sparring_ckpt).is_file():
        return stage_a_path, sparring_path

    n_spar_games = int(cfg.sparring_games) if cfg.sparring_games is not None else max(len(metas), int(cfg.games))
    spar_specs = _build_sparring_specs(metas, n_spar_games, cfg.seed)
    spar_batch = teacher.generate_v3(spar_specs, [], threads=int(cfg.threads), seed=int(cfg.seed) + 1)
    _train_distill_model(spar_batch, cfg, sparring_path, tag="sparring_net:25plus_meta")
    return stage_a_path, sparring_path

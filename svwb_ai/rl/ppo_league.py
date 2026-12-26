"""Stage B 全 GPU 通用陪练网驱动的 PPO + Hard PFSP 非对称特权联赛训练器。"""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from svwb_ai import swb_core
from svwb_ai.decks import DeckRegistry, DeckSpec
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.rl.model import ACTION_DIM, EntityActionNet, OBS_V3_BYTES, ORACLE_OBS_BYTES


def attribute_step_rewards(
    prev_dp: np.ndarray,
    raw_rew: np.ndarray,
    done: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """严格依据步进前缓存的 prev_dp 归属 BatchEnv auto-reset 终局步双方奖励。

    BatchEnv.step_rl_into 会在局末步立即原地重置下一局并改写 decision_player 缓冲，
    因此必须使用步进前的 prev_dp 判定胜负归属：
    - done[i] != 0 时：prev_dp[i] 获得 raw_rew[i]，另一方获得 -raw_rew[i]。
    - done[i] == 0 时：双方均获得 0.0。
    """
    dp_i = np.asarray(prev_dp, dtype=np.int64)
    rew_f = np.asarray(raw_rew, dtype=np.float32)
    done_b = np.asarray(done, dtype=np.uint8) != 0

    term_r = np.where(done_b, rew_f, 0.0).astype(np.float32)
    seat0_r = np.where(done_b, np.where(dp_i == 0, term_r, -term_r), 0.0).astype(np.float32)
    seat1_r = np.where(done_b, -seat0_r, 0.0).astype(np.float32)
    return seat0_r, seat1_r


@dataclass
class PPOConfig:
    """Stage B PPO 联赛训练超参配置。"""

    num_envs: int = 2048
    rollout_steps: int = 64
    total_updates: int = 80
    minibatch_size: int = 1024
    ppo_epochs: int = 3
    lr: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    kl_coef: float = 0.06
    val_anchor_coef: float = 0.25
    opp_vf_coef: float = 0.5
    pfsp_gamma: float = 2.0
    self_play_prob: float = 0.25
    threads: int = 8
    seed: int = 2026
    amp: bool = True
    device: str | None = None
    out_dir: Path = Path("models/stage_b")
    save_onnx: bool = True
    extra_train_decks: tuple[str, ...] = ()
    primary_deck_weight: float = 0.60
    cosine_lr: bool = True
    min_lr_ratio: float = 0.15
    select_best_ckpt: bool = True
    opponent_pool: str = "all"


class HardPFSPPool:
    """Hard Priority Fictitious Self-Play 对手难局采样池。"""

    def __init__(self, opponents: list[DeckSpec], gamma: float = 2.0, min_prob: float = 0.05) -> None:
        self.opponents = list(opponents)
        self.gamma = float(gamma)
        self.min_prob = float(min_prob)
        self.win_rates = np.full(len(self.opponents), 0.5, dtype=np.float64)
        self.counts = np.zeros(len(self.opponents), dtype=np.int64)

    def sampling_probs(self) -> np.ndarray:
        hardness = np.power(np.clip(1.0 - self.win_rates, 0.0, 1.0), self.gamma) + self.min_prob
        return hardness / hardness.sum()

    def sample_indices(self, n: int, rng: np.random.Generator) -> np.ndarray:
        probs = self.sampling_probs()
        return rng.choice(len(self.opponents), size=n, replace=True, p=probs)

    def update(self, opp_idx: int, learner_won: float) -> None:
        self.counts[opp_idx] += 1
        alpha = 0.1 if self.counts[opp_idx] > 10 else (1.0 / self.counts[opp_idx])
        self.win_rates[opp_idx] = (1.0 - alpha) * self.win_rates[opp_idx] + alpha * float(learner_won)


def _resolve_target_deck(deck_id: str, registry: DeckRegistry) -> DeckSpec:
    aces = registry.ace_decks()
    if deck_id in aces:
        return aces[deck_id]
    for m in registry.meta_archetypes():
        if m.id == deck_id:
            return m
    raise KeyError(f"未在 Ace 或 Meta 注册表中找到卡组：{deck_id}")


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    gae_lambda: float,
    bootstrap_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """按单环境序列独立计算 GAE 优势与回报（杜绝跨环境状态引导）。"""
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        non_terminal = 0.0 if dones[t] else 1.0
        if dones[t]:
            next_val = 0.0
        elif t + 1 < n:
            next_val = float(values[t + 1])
        else:
            next_val = float(bootstrap_value)
        delta = float(rewards[t]) + gamma * next_val * non_terminal - float(values[t])
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        adv[t] = last_gae
    returns = np.clip(adv + values, -0.5, 0.5).astype(np.float32)
    return adv, returns


def run_stage_b_ppo_league(
    deck_id: str,
    init_ckpt: Path | str,
    sparring_ckpt: Path | str,
    cfg: PPOConfig,
) -> Path:
    """运行 Stage B 全 GPU 通用陪练网 PPO 联赛训练并导出最优化权重（及可选 ONNX）。"""
    ensure_bundle_loaded()
    registry = DeckRegistry.default()
    target_spec = _resolve_target_deck(deck_id, registry)
    metas = registry.filter_opponents(cfg.opponent_pool)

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
    t_ppo_start = time.perf_counter()

    learner = EntityActionNet.from_checkpoint(init_ckpt, device=dev)
    anchor_net = EntityActionNet.from_checkpoint(init_ckpt, device=dev)
    anchor_net.eval()
    for p in anchor_net.parameters():
        p.requires_grad_(False)

    sparring_net = EntityActionNet.from_checkpoint(sparring_ckpt, device=dev)
    sparring_net.eval()
    for p in sparring_net.parameters():
        p.requires_grad_(False)
    # 独立承载 learner 自博弈快照，确保 V5 learner 与 V1-V4/异构 sparring_net 混跑时无 state_dict 冲突
    self_play_net = EntityActionNet(**learner.config_dict()).to(dev)
    self_play_net.eval()
    for p in self_play_net.parameters():
        p.requires_grad_(False)
    active_opp_net: EntityActionNet = sparring_net

    optimizer = torch.optim.AdamW(learner.parameters(), lr=cfg.lr, weight_decay=1e-4)
    total_u = max(1, int(cfg.total_updates))
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_u,
            eta_min=float(cfg.lr) * float(cfg.min_lr_ratio),
        )
        if cfg.cosine_lr
        else None
    )

    n_envs = max(2, int(cfg.num_envs))
    rng = np.random.default_rng(cfg.seed)
    pfsp = HardPFSPPool(metas, gamma=cfg.pfsp_gamma)
    opp_indices = pfsp.sample_indices(n_envs, rng)
    learner_seats = np.array([i % 2 for i in range(n_envs)], dtype=np.uint8)
    extra_specs = [
        _resolve_target_deck(eid, registry)
        for eid in (cfg.extra_train_decks or ())
        if eid and eid != deck_id
    ]
    primary_weight = min(1.0, max(0.2, float(cfg.primary_deck_weight)))

    def _pick_learner_spec() -> DeckSpec:
        if not extra_specs:
            return target_spec
        if float(rng.random()) < primary_weight:
            return target_spec
        return extra_specs[int(rng.integers(0, len(extra_specs)))]

    pairs = []
    seeds = []
    for i in range(n_envs):
        opp = metas[int(opp_indices[i])]
        cur_target = _pick_learner_spec()
        if learner_seats[i] == 0:
            pairs.append((list(cur_target.cards), cur_target.class_id, list(opp.cards), opp.class_id))
        else:
            pairs.append((list(opp.cards), opp.class_id, list(cur_target.cards), cur_target.class_id))
        seeds.append(int(cfg.seed) + 1 + i * 131)

    batch_env = swb_core.BatchEnv(pairs, seeds, threads=int(cfg.threads))
    obs_buf = np.zeros(n_envs * OBS_V3_BYTES, dtype=np.uint8)
    oracle_buf = np.zeros(n_envs * ORACLE_OBS_BYTES, dtype=np.uint8)
    mask_buf = np.zeros(n_envs * ACTION_DIM, dtype=np.uint8)
    rew_buf = np.zeros(n_envs, dtype=np.float32)
    done_buf = np.zeros(n_envs, dtype=np.uint8)
    dp_buf = np.zeros(n_envs, dtype=np.uint8)
    act_buf = np.zeros(n_envs, dtype=np.int64)

    batch_env.reset_rl_into(obs_buf, oracle_buf, mask_buf, dp_buf, anti_loop=True)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / "stage_b.pt"

    py_rng = random.Random(cfg.seed)
    snapshots: list[dict[str, torch.Tensor]] = []
    wr_window: deque[float] = deque(maxlen=3)
    best_state: dict[str, torch.Tensor] | None = None
    best_pfsp_wr = -1.0
    best_update = total_u
    min_best_update = max(1, total_u // 4)

    for upd in range(total_u):
        learner.eval()
        # 按环境独立缓存轨迹（仅收集 learner_seat 数据；对手槽位全部由 GPU sparring/snapshot 驱动）
        env_obs: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
        env_ora: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
        env_mask: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
        env_act: list[list[int]] = [[] for _ in range(n_envs)]
        env_logp: list[list[float]] = [[] for _ in range(n_envs)]
        env_val: list[list[float]] = [[] for _ in range(n_envs)]
        env_rew: list[list[float]] = [[] for _ in range(n_envs)]
        env_done: list[list[bool]] = [[] for _ in range(n_envs)]
        env_opp_obs: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
        opp_done_obs: list[np.ndarray] = []
        opp_done_ret: list[float] = []
        last_idx_per_env = [-1] * n_envs

        for _step in range(max(1, int(cfg.rollout_steps))):
            obs_2d = obs_buf.reshape(n_envs, OBS_V3_BYTES)
            oracle_2d = oracle_buf.reshape(n_envs, ORACLE_OBS_BYTES)
            mask_2d = mask_buf.reshape(n_envs, ACTION_DIM).astype(np.bool_, copy=False)

            # 关键：在 step_rl_into 前缓存当前 decision_player！
            prev_dp = dp_buf.copy()
            is_learner = prev_dp == learner_seats

            rollout_amp = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with torch.no_grad(), rollout_amp:
                if np.any(is_learner):
                    l_idx = np.flatnonzero(is_learner)
                    l_obs_t = torch.from_numpy(obs_2d[l_idx]).to(dev)
                    l_ora_t = torch.from_numpy(oracle_2d[l_idx]).to(dev)
                    l_mask_t = torch.from_numpy(mask_2d[l_idx]).to(dev)
                    l_out = learner(l_obs_t, action_mask=l_mask_t, oracle_obs=l_ora_t)
                    dist = Categorical(logits=l_out["logits"].float())
                    l_act = dist.sample()
                    l_logp = dist.log_prob(l_act)
                    l_val = l_out["oracle_value"].float()

                    l_act_np = l_act.cpu().numpy()
                    l_logp_np = l_logp.cpu().numpy()
                    l_val_np = l_val.cpu().numpy()
                    act_buf[l_idx] = l_act_np

                    for k, ei in enumerate(l_idx):
                        ei_i = int(ei)
                        tid = len(env_obs[ei_i])
                        env_obs[ei_i].append(obs_2d[ei_i].copy())
                        env_ora[ei_i].append(oracle_2d[ei_i].copy())
                        env_mask[ei_i].append(mask_2d[ei_i].copy())
                        env_act[ei_i].append(int(l_act_np[k]))
                        env_logp[ei_i].append(float(l_logp_np[k]))
                        env_val[ei_i].append(float(l_val_np[k]))
                        env_rew[ei_i].append(0.0)
                        env_done[ei_i].append(False)
                        last_idx_per_env[ei_i] = tid

                opp_mask_arr = ~is_learner
                if np.any(opp_mask_arr):
                    o_idx = np.flatnonzero(opp_mask_arr)
                    o_obs_t = torch.from_numpy(obs_2d[o_idx]).to(dev)
                    o_mask_t = torch.from_numpy(mask_2d[o_idx]).to(dev)
                    o_out = active_opp_net(o_obs_t, action_mask=o_mask_t, oracle_obs=None)
                    o_dist = Categorical(logits=o_out["logits"].float())
                    act_buf[o_idx] = o_dist.sample().cpu().numpy()
                    for ei in o_idx:
                        env_opp_obs[int(ei)].append(obs_2d[int(ei)].copy())

            batch_env.step_rl_into(act_buf, obs_buf, oracle_buf, mask_buf, rew_buf, done_buf, dp_buf, anti_loop=True)

            # Review Focus #1：严格用 prev_dp 归属终局奖励，并按 [-0.5, 0.5] 刻度对齐 value_head 与 Rust Heuristic
            seat0_r, seat1_r = attribute_step_rewards(prev_dp, rew_buf, done_buf)
            done_indices = np.flatnonzero(done_buf != 0)
            for ei in done_indices:
                ei_i = int(ei)
                raw_r_learner = float(seat0_r[ei_i] if learner_seats[ei_i] == 0 else seat1_r[ei_i])
                r_learner = 0.5 * raw_r_learner
                prev_tid = last_idx_per_env[ei_i]
                if prev_tid >= 0:
                    env_rew[ei_i][prev_tid] += r_learner
                    env_done[ei_i][prev_tid] = True
                last_idx_per_env[ei_i] = -1
                if env_opp_obs[ei_i]:
                    # 零和双视角对称估值监督：serve.rs 在我方回合末翻转为对手视角估值并取反，
                    # 必须让 value_head 在对手视角看到精确的 -r_learner 折扣回报，消除单边过乐观塌缩。
                    r_opp = -r_learner
                    opp_seq = env_opp_obs[ei_i]
                    seq_len = len(opp_seq)
                    for idx_o, o_arr in enumerate(opp_seq):
                        disc = (cfg.gamma ** (seq_len - 1 - idx_o)) * r_opp
                        opp_done_obs.append(o_arr)
                        opp_done_ret.append(float(np.clip(disc, -0.5, 0.5)))
                    env_opp_obs[ei_i].clear()
                if raw_r_learner != 0.0:
                    pfsp.update(int(opp_indices[ei_i]), 1.0 if raw_r_learner > 0.0 else 0.0)

        # 对尚未完局的环境计算 rollout 末态 Oracle Critic bootstrap 值，再按单环境独立计算 GAE
        bootstrap_vals = np.zeros(n_envs, dtype=np.float32)
        pending_envs = [ei for ei in range(n_envs) if env_obs[ei] and not env_done[ei][-1]]
        if pending_envs:
            boot_amp = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with torch.no_grad(), boot_amp:
                p_idx = np.asarray(pending_envs, dtype=np.int64)
                p_obs_t = torch.from_numpy(obs_buf.reshape(n_envs, OBS_V3_BYTES)[p_idx]).to(dev)
                p_ora_t = torch.from_numpy(oracle_buf.reshape(n_envs, ORACLE_OBS_BYTES)[p_idx]).to(dev)
                p_mask_t = torch.from_numpy(mask_buf.reshape(n_envs, ACTION_DIM)[p_idx].astype(np.bool_)).to(dev)
                p_out = learner(p_obs_t, action_mask=p_mask_t, oracle_obs=p_ora_t)
                p_v = p_out["oracle_value"].float().detach().cpu().numpy()
                for k, ei in enumerate(pending_envs):
                    bootstrap_vals[ei] = float(p_v[k])

        flat_obs: list[np.ndarray] = []
        flat_ora: list[np.ndarray] = []
        flat_mask: list[np.ndarray] = []
        flat_act: list[int] = []
        flat_logp: list[float] = []
        flat_adv: list[np.ndarray] = []
        flat_ret: list[np.ndarray] = []

        for ei in range(n_envs):
            if not env_obs[ei]:
                continue
            adv_ei, ret_ei = _compute_gae(
                np.asarray(env_rew[ei], dtype=np.float32),
                np.asarray(env_val[ei], dtype=np.float32),
                np.asarray(env_done[ei], dtype=np.bool_),
                cfg.gamma,
                cfg.gae_lambda,
                bootstrap_value=float(bootstrap_vals[ei]),
            )
            flat_obs.extend(env_obs[ei])
            flat_ora.extend(env_ora[ei])
            flat_mask.extend(env_mask[ei])
            flat_act.extend(env_act[ei])
            flat_logp.extend(env_logp[ei])
            flat_adv.append(adv_ei)
            flat_ret.append(ret_ei)

        if len(flat_obs) < 2:
            continue

        t_obs = torch.from_numpy(np.stack(flat_obs, axis=0))
        t_ora = torch.from_numpy(np.stack(flat_ora, axis=0))
        t_mask = torch.from_numpy(np.stack(flat_mask, axis=0))
        t_act = torch.tensor(flat_act, dtype=torch.long)
        t_old_logp = torch.tensor(flat_logp, dtype=torch.float32)

        t_adv = torch.from_numpy(np.concatenate(flat_adv, axis=0))
        if t_adv.numel() > 1:
            t_adv = (t_adv - t_adv.mean()) / torch.clamp(t_adv.std(), min=1e-6)
        t_ret = torch.from_numpy(np.concatenate(flat_ret, axis=0))
        t_opp_obs = torch.from_numpy(np.stack(opp_done_obs, axis=0)) if opp_done_obs else None
        t_opp_ret = torch.tensor(opp_done_ret, dtype=torch.float32) if opp_done_ret else None
        n_opp_samples = t_opp_obs.shape[0] if t_opp_obs is not None else 0

        n_samples = t_obs.shape[0]
        mb_size = max(1, min(int(cfg.minibatch_size), n_samples))
        learner.train()
        for _ep in range(max(1, int(cfg.ppo_epochs))):
            perm = torch.randperm(n_samples)
            for start in range(0, n_samples, mb_size):
                mb = perm[start : start + mb_size]
                mb_obs = t_obs[mb].to(dev)
                mb_ora = t_ora[mb].to(dev)
                mb_mask = t_mask[mb].to(dev)
                mb_act = t_act[mb].to(dev)
                mb_old_logp = t_old_logp[mb].to(dev)
                mb_adv = t_adv[mb].to(dev)
                mb_ret = t_ret[mb].to(dev)

                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=amp_dtype)
                    if amp_dtype is not None
                    else nullcontext()
                )
                with amp_ctx:
                    out = learner(mb_obs, action_mask=mb_mask, oracle_obs=mb_ora)
                    logits = out["logits"].float()
                    dist = Categorical(logits=logits)
                    new_logp = dist.log_prob(mb_act)
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(new_logp - mb_old_logp)
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
                    policy_loss = -torch.min(surr1, surr2).mean()

                    v_loss = 0.5 * (
                        F.mse_loss(out["oracle_value"].float(), mb_ret)
                        + F.mse_loss(out["value"].float(), mb_ret)
                    )

                    kl_loss = logits.new_zeros(())
                    val_anchor_loss = logits.new_zeros(())
                    if cfg.kl_coef > 0.0 or cfg.val_anchor_coef > 0.0:
                        with torch.no_grad():
                            ref_out = anchor_net(mb_obs, action_mask=mb_mask)
                            ref_logits = ref_out["logits"].float()
                            ref_probs = F.softmax(ref_logits, dim=-1)
                            ref_val = ref_out["value"].float()
                        if cfg.kl_coef > 0.0:
                            cur_logp = F.log_softmax(logits, dim=-1)
                            kl_loss = (
                                ref_probs * (torch.log(torch.clamp(ref_probs, min=1e-8)) - cur_logp)
                            ).sum(dim=-1).mean()
                        if cfg.val_anchor_coef > 0.0:
                            val_anchor_loss = F.mse_loss(out["value"].float(), ref_val)

                    opp_v_loss = logits.new_zeros(())
                    if cfg.opp_vf_coef > 0.0 and t_opp_obs is not None and t_opp_ret is not None and n_opp_samples > 0:
                        o_take = min(mb_obs.shape[0], n_opp_samples)
                        o_sel = torch.randint(0, n_opp_samples, (o_take,))
                        mb_opp_obs = t_opp_obs[o_sel].to(dev)
                        mb_opp_ret = t_opp_ret[o_sel].to(dev)
                        opp_val_pred = learner(mb_opp_obs, action_mask=None, oracle_obs=None)["value"].float()
                        with torch.no_grad():
                            opp_ref_val = anchor_net(mb_opp_obs, action_mask=None, oracle_obs=None)["value"].float()
                        # 将真实终局零和回报与 Stage-A 教师校准值 50/50 融合，稳定对手视角零和估值
                        opp_target = 0.5 * mb_opp_ret + 0.5 * opp_ref_val
                        opp_v_loss = F.mse_loss(opp_val_pred, opp_target)

                    loss = (
                        policy_loss
                        + cfg.vf_coef * v_loss
                        + cfg.opp_vf_coef * opp_v_loss
                        + cfg.val_anchor_coef * val_anchor_loss
                        - cfg.ent_coef * entropy
                        + cfg.kl_coef * kl_loss
                    )

                optimizer.zero_grad(set_to_none=True)
                if use_fp16:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(learner.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(learner.parameters(), 1.0)
                    optimizer.step()

        if scheduler is not None:
            scheduler.step()

        mean_wr = float(pfsp.win_rates.mean()) if pfsp.win_rates.size else 0.5
        wr_window.append(mean_wr)
        rolling_wr = float(np.mean(wr_window))
        pfsp_games = int(pfsp.counts.sum())
        if (
            cfg.select_best_ckpt
            and (upd + 1) >= min_best_update
            and pfsp_games >= 16
            and (best_state is None or rolling_wr > best_pfsp_wr)
        ):
            best_pfsp_wr = rolling_wr
            best_update = upd + 1
            best_state = {k: v.detach().cpu().clone() for k, v in learner.state_dict().items()}

        if upd == 0 or (upd + 1) % 5 == 0 or (upd + 1) == total_u:
            elapsed_s = time.perf_counter() - t_ppo_start
            cur_lr = float(optimizer.param_groups[0]["lr"])
            learner.eval()
            with torch.no_grad():
                v_my_probe = learner(t_obs[: min(512, n_samples)].to(dev))["value"].float()
                v_my_m, v_my_s = float(v_my_probe.mean()), float(v_my_probe.std())
                if t_opp_obs is not None and n_opp_samples > 0:
                    v_opp_probe = learner(t_opp_obs[: min(512, n_opp_samples)].to(dev))["value"].float()
                    v_opp_m, v_opp_s = float(v_opp_probe.mean()), float(v_opp_probe.std())
                else:
                    v_opp_m, v_opp_s = 0.0, 0.0
            print(
                f"[PPO {deck_id}] upd {upd + 1}/{total_u} samples={n_samples} opp_v={n_opp_samples} "
                f"pfsp_wr={mean_wr:.3f} roll_wr={rolling_wr:.3f} lr={cur_lr:.2e} "
                f"v_my={v_my_m:+.3f}±{v_my_s:.3f} v_opp={v_opp_m:+.3f}±{v_opp_s:.3f} "
                f"amp={amp_label} elapsed={elapsed_s:.1f}s",
                flush=True,
            )

        # 定期更新联赛对手快照与 Hard PFSP 热重配部分槽位
        if (upd + 1) % 10 == 0 and len(snapshots) < 6:
            snapshots.append({k: v.detach().cpu().clone() for k, v in learner.state_dict().items()})
        if snapshots and py_rng.random() < cfg.self_play_prob:
            snap = py_rng.choice(snapshots)
            self_play_net.load_state_dict(snap)
            self_play_net.to(dev)
            active_opp_net = self_play_net
        else:
            active_opp_net = sparring_net
            # 按 PFSP 采样并热重配部分陪练槽位，同时对重配槽位执行 reset_rl_into 初始化观测缓冲
            n_refresh = max(1, n_envs // 8)
            refresh_idx = rng.choice(n_envs, size=n_refresh, replace=False)
            new_opps = pfsp.sample_indices(n_refresh, rng)
            new_pairs = []
            new_seeds = []
            for k, ei in enumerate(refresh_idx):
                opp_indices[ei] = new_opps[k]
                opp = metas[int(new_opps[k])]
                cur_target = _pick_learner_spec()
                if learner_seats[ei] == 0:
                    new_pairs.append((list(cur_target.cards), cur_target.class_id, list(opp.cards), opp.class_id))
                else:
                    new_pairs.append((list(opp.cards), opp.class_id, list(cur_target.cards), cur_target.class_id))
                new_seeds.append(int(cfg.seed) + (upd + 1) * 10000 + int(ei))
            batch_env.reconfigure_slots([int(x) for x in refresh_idx], new_pairs, new_seeds)
            for ei in refresh_idx:
                ei_i = int(ei)
                batch_env.reset_rl_into(
                    obs_buf[ei_i * OBS_V3_BYTES : (ei_i + 1) * OBS_V3_BYTES],
                    oracle_buf[ei_i * ORACLE_OBS_BYTES : (ei_i + 1) * ORACLE_OBS_BYTES],
                    mask_buf[ei_i * ACTION_DIM : (ei_i + 1) * ACTION_DIM],
                    dp_buf[ei_i : ei_i + 1],
                    start=ei_i,
                    end=ei_i + 1,
                    anti_loop=True,
                )
                last_idx_per_env[ei_i] = -1
                env_opp_obs[ei_i].clear()

    final_pfsp_wr = (
        float(np.mean(wr_window))
        if wr_window
        else (float(pfsp.win_rates.mean()) if pfsp.win_rates.size else 0.5)
    )
    selected_best = False
    if cfg.select_best_ckpt and best_state is not None and best_pfsp_wr > final_pfsp_wr:
        learner.save_checkpoint(
            out_dir / "stage_b_final.pt",
            extra={
                "deck_id": deck_id,
                "updates": cfg.total_updates,
                "final_pfsp_wr": final_pfsp_wr,
            },
        )
        learner.load_state_dict(best_state)
        learner.to(dev)
        selected_best = True

    recorded_best_update = best_update if best_state is not None else total_u
    recorded_best_wr = best_pfsp_wr if best_state is not None else final_pfsp_wr
    print(
        f"[PPO {deck_id}] Summary: updates={total_u} selected_best={selected_best} "
        f"best_update={recorded_best_update} best_pfsp_wr={recorded_best_wr:.3f} "
        f"final_pfsp_wr={final_pfsp_wr:.3f} final_lr={float(optimizer.param_groups[0]['lr']):.2e}",
        flush=True,
    )

    learner.save_checkpoint(
        best_ckpt_path,
        extra={
            "deck_id": deck_id,
            "extra_train_decks": list(cfg.extra_train_decks or ()),
            "updates": cfg.total_updates,
            "pfsp_win_rates": pfsp.win_rates.tolist(),
            "best_update": int(recorded_best_update),
            "best_pfsp_wr": float(recorded_best_wr),
            "final_pfsp_wr": float(final_pfsp_wr),
            "selected_best_ckpt": bool(selected_best),
            "cosine_lr": bool(cfg.cosine_lr),
            "opponent_pool": str(cfg.opponent_pool),
        },
    )
    if cfg.save_onnx:
        learner.export_onnx(best_ckpt_path.with_suffix(".onnx"))
    return best_ckpt_path

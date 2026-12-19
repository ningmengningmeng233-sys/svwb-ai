"""Stage B 全 GPU 通用陪练网驱动的 PPO + Hard PFSP 非对称特权联赛训练器。"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import random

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
    kl_coef: float = 0.03
    pfsp_gamma: float = 2.0
    self_play_prob: float = 0.2
    threads: int = 8
    seed: int = 2026
    amp: bool = True
    device: str | None = None
    out_dir: Path = Path("models/stage_b")
    save_onnx: bool = True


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
) -> tuple[np.ndarray, np.ndarray]:
    """按序列计算 GAE 优势与回报（已收集到的 learner 轨迹）。"""
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        non_terminal = 0.0 if dones[t] else 1.0
        next_val = float(values[t + 1]) if (t + 1 < n and not dones[t]) else 0.0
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
    metas = registry.meta_archetypes()

    dev = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = bool(cfg.amp and dev.type == "cuda" and torch.cuda.is_bf16_supported())

    learner = EntityActionNet.from_checkpoint(init_ckpt, device=dev)
    anchor_net = EntityActionNet.from_checkpoint(init_ckpt, device=dev)
    anchor_net.eval()
    for p in anchor_net.parameters():
        p.requires_grad_(False)

    sparring_net = EntityActionNet.from_checkpoint(sparring_ckpt, device=dev)
    sparring_net.eval()
    for p in sparring_net.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(learner.parameters(), lr=cfg.lr, weight_decay=1e-4)

    n_envs = max(2, int(cfg.num_envs))
    rng = np.random.default_rng(cfg.seed)
    pfsp = HardPFSPPool(metas, gamma=cfg.pfsp_gamma)
    opp_indices = pfsp.sample_indices(n_envs, rng)
    learner_seats = np.array([i % 2 for i in range(n_envs)], dtype=np.uint8)

    pairs = []
    seeds = []
    for i in range(n_envs):
        opp = metas[int(opp_indices[i])]
        if learner_seats[i] == 0:
            pairs.append((list(target_spec.cards), target_spec.class_id, list(opp.cards), opp.class_id))
        else:
            pairs.append((list(opp.cards), opp.class_id, list(target_spec.cards), target_spec.class_id))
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

    for upd in range(max(1, int(cfg.total_updates))):
        learner.eval()
        # 收集轨迹（仅对 learner_seat 收集 PPO 更新数据；对手槽位全部由 GPU sparring/snapshot 驱动）
        traj_obs: list[np.ndarray] = []
        traj_oracle: list[np.ndarray] = []
        traj_mask: list[np.ndarray] = []
        traj_act: list[int] = []
        traj_logp: list[float] = []
        traj_val: list[float] = []
        traj_rew: list[float] = []
        traj_done: list[bool] = []
        last_idx_per_env = [-1] * n_envs

        for _step in range(max(1, int(cfg.rollout_steps))):
            obs_2d = obs_buf.reshape(n_envs, OBS_V3_BYTES)
            oracle_2d = oracle_buf.reshape(n_envs, ORACLE_OBS_BYTES)
            mask_2d = mask_buf.reshape(n_envs, ACTION_DIM).astype(np.bool_, copy=False)

            # 关键：在 step_rl_into 前缓存当前 decision_player！
            prev_dp = dp_buf.copy()
            is_learner = prev_dp == learner_seats

            with torch.no_grad():
                if np.any(is_learner):
                    l_idx = np.flatnonzero(is_learner)
                    l_obs_t = torch.from_numpy(obs_2d[l_idx]).to(dev)
                    l_ora_t = torch.from_numpy(oracle_2d[l_idx]).to(dev)
                    l_mask_t = torch.from_numpy(mask_2d[l_idx]).to(dev)
                    l_out = learner(l_obs_t, action_mask=l_mask_t, oracle_obs=l_ora_t)
                    dist = Categorical(logits=l_out["logits"])
                    l_act = dist.sample()
                    l_logp = dist.log_prob(l_act)
                    l_val = l_out["oracle_value"]

                    l_act_np = l_act.cpu().numpy()
                    l_logp_np = l_logp.cpu().numpy()
                    l_val_np = l_val.cpu().numpy()
                    act_buf[l_idx] = l_act_np

                    for k, ei in enumerate(l_idx):
                        tid = len(traj_obs)
                        traj_obs.append(obs_2d[ei].copy())
                        traj_oracle.append(oracle_2d[ei].copy())
                        traj_mask.append(mask_2d[ei].copy())
                        traj_act.append(int(l_act_np[k]))
                        traj_logp.append(float(l_logp_np[k]))
                        traj_val.append(float(l_val_np[k]))
                        traj_rew.append(0.0)
                        traj_done.append(False)
                        last_idx_per_env[int(ei)] = tid

                opp_mask_arr = ~is_learner
                if np.any(opp_mask_arr):
                    o_idx = np.flatnonzero(opp_mask_arr)
                    o_obs_t = torch.from_numpy(obs_2d[o_idx]).to(dev)
                    o_mask_t = torch.from_numpy(mask_2d[o_idx]).to(dev)
                    o_out = sparring_net(o_obs_t, action_mask=o_mask_t, oracle_obs=None)
                    o_dist = Categorical(logits=o_out["logits"])
                    act_buf[o_idx] = o_dist.sample().cpu().numpy()

            batch_env.step_rl_into(act_buf, obs_buf, oracle_buf, mask_buf, rew_buf, done_buf, dp_buf, anti_loop=True)

            # Review Focus #1：严格用 prev_dp 归属终局奖励
            seat0_r, seat1_r = attribute_step_rewards(prev_dp, rew_buf, done_buf)
            done_indices = np.flatnonzero(done_buf != 0)
            for ei in done_indices:
                ei_i = int(ei)
                r_learner = float(seat0_r[ei_i] if learner_seats[ei_i] == 0 else seat1_r[ei_i])
                prev_tid = last_idx_per_env[ei_i]
                if prev_tid >= 0:
                    traj_rew[prev_tid] += r_learner
                    traj_done[prev_tid] = True
                last_idx_per_env[ei_i] = -1
                if r_learner != 0.0:
                    pfsp.update(int(opp_indices[ei_i]), 1.0 if r_learner > 0.0 else 0.0)

        if len(traj_obs) < 2:
            continue

        # 按环境分轨并不连续，但单局终局标志 done 已准确标出，使用按轨迹顺序 GAE 近似并屏蔽跨局引导
        t_obs = torch.from_numpy(np.stack(traj_obs, axis=0))
        t_ora = torch.from_numpy(np.stack(traj_oracle, axis=0))
        t_mask = torch.from_numpy(np.stack(traj_mask, axis=0))
        t_act = torch.tensor(traj_act, dtype=torch.long)
        t_old_logp = torch.tensor(traj_logp, dtype=torch.float32)

        adv_np, ret_np = _compute_gae(
            np.asarray(traj_rew, dtype=np.float32),
            np.asarray(traj_val, dtype=np.float32),
            np.asarray(traj_done, dtype=np.bool_),
            cfg.gamma,
            cfg.gae_lambda,
        )
        t_adv = torch.from_numpy(adv_np)
        if t_adv.numel() > 1:
            t_adv = (t_adv - t_adv.mean()) / torch.clamp(t_adv.std(), min=1e-6)
        t_ret = torch.from_numpy(ret_np)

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

                amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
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
                    if cfg.kl_coef > 0.0:
                        with torch.no_grad():
                            ref_logits = anchor_net(mb_obs, action_mask=mb_mask)["logits"].float()
                            ref_probs = F.softmax(ref_logits, dim=-1)
                        cur_logp = F.log_softmax(logits, dim=-1)
                        kl_loss = (ref_probs * (torch.log(torch.clamp(ref_probs, min=1e-8)) - cur_logp)).sum(dim=-1).mean()

                    loss = policy_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy + cfg.kl_coef * kl_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(learner.parameters(), 1.0)
                optimizer.step()

        # 定期更新联赛对手快照与 Hard PFSP 热重配部分槽位
        if (upd + 1) % 10 == 0 and len(snapshots) < 6:
            snapshots.append({k: v.detach().cpu().clone() for k, v in learner.state_dict().items()})
        if snapshots and py_rng.random() < cfg.self_play_prob:
            snap = py_rng.choice(snapshots)
            sparring_net.load_state_dict(snap)
            sparring_net.to(dev)
        else:
            # 周期性切回 25+ 卡组通用陪练网并按 PFSP 刷新部分陪练卡组
            n_refresh = max(1, n_envs // 8)
            refresh_idx = rng.choice(n_envs, size=n_refresh, replace=False)
            new_opps = pfsp.sample_indices(n_refresh, rng)
            new_pairs = []
            new_seeds = []
            for k, ei in enumerate(refresh_idx):
                opp_indices[ei] = new_opps[k]
                opp = metas[int(new_opps[k])]
                if learner_seats[ei] == 0:
                    new_pairs.append((list(target_spec.cards), target_spec.class_id, list(opp.cards), opp.class_id))
                else:
                    new_pairs.append((list(opp.cards), opp.class_id, list(target_spec.cards), target_spec.class_id))
                new_seeds.append(int(cfg.seed) + (upd + 1) * 10000 + int(ei))
            batch_env.reconfigure_slots([int(x) for x in refresh_idx], new_pairs, new_seeds)
            for ei in refresh_idx:
                last_idx_per_env[int(ei)] = -1

    learner.save_checkpoint(
        best_ckpt_path,
        extra={"deck_id": deck_id, "updates": cfg.total_updates, "pfsp_win_rates": pfsp.win_rates.tolist()},
    )
    if cfg.save_onnx:
        learner.export_onnx(best_ckpt_path.with_suffix(".onnx"))
    return best_ckpt_path

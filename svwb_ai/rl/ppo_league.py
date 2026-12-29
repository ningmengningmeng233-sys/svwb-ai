"""Stage B 全 GPU 通用陪练网驱动的 PPO + Hard PFSP 非对称特权联赛训练器。

断点续跑语义说明（安全边界近似恢复）：
Stage B 检查点在每次 PPO 更新完成后的安全边界保存模型、最佳权重、优化器、学习率调度器、
AMP GradScaler、当前 update 号、Hard PFSP 胜率/计数表、自博弈快照池、滚动胜率窗口、
学习座位/对手分配以及 Python/NumPy/Torch(CPU+CUDA) 随机数状态。
由于底层 Rust `BatchEnv` 的在途对局内部引擎状态不做序列化，`resume=True` 恢复时会丢弃中断时刻尚未完结的半局，
并使用确定性派生种子（`seed + resumed_update * 100003 + slot * 131`）重新初始化各并行槽位，
因此属于“安全边界的近似恢复”，不承诺与未中断连续训练逐位（bitwise）一致。
"""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from svwb_ai import swb_core
from svwb_ai.decks import DeckRegistry, DeckSpec
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.rl.model import (
    ACTION_DIM,
    DEFAULT_VOCAB_SIZE,
    EntityActionNet,
    OBS_V3_BYTES,
    ORACLE_OBS_BYTES,
    safe_torch_load,
    verify_onnx_parity,
)
from svwb_ai.utils.atomic_io import atomic_torch_save, atomic_write_json, file_sha256


def attribute_step_rewards(
    prev_dp: np.ndarray,
    raw_rew: np.ndarray,
    done: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """严格依据步进前缓存的 prev_dp 归属 BatchEnv auto-reset 终局步双方奖励。"""
    dp_i = np.asarray(prev_dp, dtype=np.int64)
    rew_f = np.asarray(raw_rew, dtype=np.float32)
    done_b = np.asarray(done, dtype=np.uint8) != 0

    term_r = np.where(done_b, rew_f, 0.0).astype(np.float32)
    seat0_r = np.where(done_b, np.where(dp_i == 0, term_r, -term_r), 0.0).astype(np.float32)
    seat1_r = np.where(done_b, -seat0_r, 0.0).astype(np.float32)
    return seat0_r, seat1_r


def _compute_bootstrap_values(
    raw_decider_values: np.ndarray,
    current_dp: np.ndarray,
    learner_seats: np.ndarray,
) -> np.ndarray:
    """将当前行动方（current_dp）视角的末态估值折回学习方（learner_seats）视角（T-07 / R-07）。

    BatchEnv 的 obs_v3 与 oracle_obs 始终按当前行动方 current_dp 编码：
    - 若 current_dp == learner_seat，估值已是学习方视角，保持原号；
    - 若 current_dp != learner_seat（末态轮到对手行动），零和博弈下必须取反。
    """
    vals = np.asarray(raw_decider_values, dtype=np.float32)
    dp = np.asarray(current_dp, dtype=np.uint8)
    seats = np.asarray(learner_seats, dtype=np.uint8)
    return np.where(dp == seats, vals, -vals).astype(np.float32)


def _select_bootstrap_head_values(
    oracle_values: torch.Tensor,
    public_values: torch.Tensor,
    current_dp: np.ndarray,
    learner_seats: np.ndarray,
) -> np.ndarray:
    """按槽位当前行动方选择已受监督的 bootstrap 价值头（B-07）：
    - current_dp == learner_seat：取训练期受学习方回报监督的特权 oracle_value 头；
    - current_dp != learner_seat：取受 opp_v_loss 监督的公开 value 头（后续再由 _compute_bootstrap_values 取反）。
    """
    is_learner_t = torch.from_numpy(
        np.asarray(current_dp, dtype=np.uint8) == np.asarray(learner_seats, dtype=np.uint8)
    ).to(device=oracle_values.device, dtype=torch.bool)
    chosen = torch.where(is_learner_t, oracle_values.float(), public_values.float())
    return chosen.detach().cpu().numpy()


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
    checkpoint_dir: Path | None = None
    resume: bool = False
    checkpoint_every_updates: int = 5
    checkpoint_every_sec: float = 300.0
    card_id_dropout: float = 0.0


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


@dataclass
class _PendingLearnerStep:
    obs: np.ndarray
    ora: np.ndarray
    mask: np.ndarray
    act: int
    logp: float
    val: float


class _RolloutTrajectoryTracker:
    """跨 rollout 边界维护待结算学习方末步、对手视角轨迹及引擎错误隔离（T-08 / R-08 / R-09 / T-28）。"""

    def __init__(self, n_envs: int, learner_seats: np.ndarray, gamma: float) -> None:
        self.n_envs = int(n_envs)
        self.learner_seats = np.asarray(learner_seats, dtype=np.uint8)
        self.gamma = float(gamma)
        self.pending_learner: list[_PendingLearnerStep | None] = [None] * self.n_envs
        self.env_opp_obs: list[list[np.ndarray]] = [[] for _ in range(self.n_envs)]
        self.error_episodes: int = 0
        self.error_dropped_steps: int = 0
        self.start_update()

    def start_update(self) -> None:
        self.env_obs: list[list[np.ndarray]] = [[] for _ in range(self.n_envs)]
        self.env_ora: list[list[np.ndarray]] = [[] for _ in range(self.n_envs)]
        self.env_mask: list[list[np.ndarray]] = [[] for _ in range(self.n_envs)]
        self.env_act: list[list[int]] = [[] for _ in range(self.n_envs)]
        self.env_logp: list[list[float]] = [[] for _ in range(self.n_envs)]
        self.env_val: list[list[float]] = [[] for _ in range(self.n_envs)]
        self.env_rew: list[list[float]] = [[] for _ in range(self.n_envs)]
        self.env_done: list[list[bool]] = [[] for _ in range(self.n_envs)]
        self.ep_start_idx: list[int] = [0] * self.n_envs
        self.opp_done_obs: list[np.ndarray] = []
        self.opp_done_ret: list[float] = []

    def _emit_settled(self, ei: int, step: _PendingLearnerStep, rew: float, done: bool) -> None:
        self.env_obs[ei].append(step.obs)
        self.env_ora[ei].append(step.ora)
        self.env_mask[ei].append(step.mask)
        self.env_act[ei].append(int(step.act))
        self.env_logp[ei].append(float(step.logp))
        self.env_val[ei].append(float(step.val))
        self.env_rew[ei].append(float(rew))
        self.env_done[ei].append(bool(done))

    def _purge_active_episode(self, ei: int) -> int:
        cut = self.ep_start_idx[ei]
        dropped = (len(self.env_obs[ei]) - cut) + (1 if self.pending_learner[ei] is not None else 0)
        del self.env_obs[ei][cut:]
        del self.env_ora[ei][cut:]
        del self.env_mask[ei][cut:]
        del self.env_act[ei][cut:]
        del self.env_logp[ei][cut:]
        del self.env_val[ei][cut:]
        del self.env_rew[ei][cut:]
        del self.env_done[ei][cut:]
        self.pending_learner[ei] = None
        self.env_opp_obs[ei].clear()
        return dropped

    def record_learner_step(
        self,
        ei: int,
        obs: np.ndarray,
        ora: np.ndarray,
        mask: np.ndarray,
        act: int,
        logp: float,
        val: float,
    ) -> None:
        prev = self.pending_learner[ei]
        if prev is not None:
            self._emit_settled(ei, prev, rew=0.0, done=False)
        self.pending_learner[ei] = _PendingLearnerStep(
            obs=obs.copy(),
            ora=ora.copy(),
            mask=mask.copy(),
            act=int(act),
            logp=float(logp),
            val=float(val),
        )

    def record_opponent_step(self, ei: int, obs: np.ndarray) -> None:
        self.env_opp_obs[ei].append(obs.copy())

    def process_step_outcome(
        self,
        prev_dp: np.ndarray,
        rew_buf: np.ndarray,
        done_buf: np.ndarray,
        current_dp: np.ndarray,
        step_errors: bytes | bytearray | list[int] | np.ndarray,
    ) -> tuple[list[tuple[int, float]], list[int]]:
        """处理单步环境推进结果，返回 (正常完赛的 [(env_idx, raw_r_learner)], 报错的 [env_idx])。"""
        if isinstance(step_errors, (bytes, bytearray, memoryview)):
            err_arr = np.frombuffer(step_errors, dtype=np.uint8)
        else:
            err_arr = np.asarray(step_errors, dtype=np.uint8)
        seat0_r, seat1_r = attribute_step_rewards(prev_dp, rew_buf, done_buf)

        clean_dones: list[tuple[int, float]] = []
        error_envs: list[int] = []

        err_indices = np.flatnonzero(err_arr != 0)
        for ei_np in err_indices:
            ei = int(ei_np)
            self.error_episodes += 1
            self.error_dropped_steps += self._purge_active_episode(ei)
            error_envs.append(ei)

        done_indices = np.flatnonzero((done_buf != 0) & (err_arr == 0))
        for ei_np in done_indices:
            ei = int(ei_np)
            raw_r_learner = float(seat0_r[ei] if self.learner_seats[ei] == 0 else seat1_r[ei])
            r_learner = 0.5 * raw_r_learner
            pend = self.pending_learner[ei]
            if pend is not None:
                self._emit_settled(ei, pend, rew=r_learner, done=True)
                self.pending_learner[ei] = None
            elif len(self.env_obs[ei]) > self.ep_start_idx[ei]:
                self.env_rew[ei][-1] += r_learner
                self.env_done[ei][-1] = True
            self.ep_start_idx[ei] = len(self.env_obs[ei])

            if self.env_opp_obs[ei]:
                r_opp = -r_learner
                opp_seq = self.env_opp_obs[ei]
                seq_len = len(opp_seq)
                for idx_o, o_arr in enumerate(opp_seq):
                    disc = (self.gamma ** (seq_len - 1 - idx_o)) * r_opp
                    self.opp_done_obs.append(o_arr)
                    self.opp_done_ret.append(float(np.clip(disc, -0.5, 0.5)))
                self.env_opp_obs[ei].clear()

            clean_dones.append((ei, raw_r_learner))

        # 对于未完局且无错的环境：若行动权已回到学习方，说明上一条待结算学习方动作安全度过对手回合并未终局，可立即结算
        ongoing_learner = np.flatnonzero((done_buf == 0) & (err_arr == 0) & (current_dp == self.learner_seats))
        for ei_np in ongoing_learner:
            ei = int(ei_np)
            pend = self.pending_learner[ei]
            if pend is not None:
                self._emit_settled(ei, pend, rew=0.0, done=False)
                self.pending_learner[ei] = None

        return clean_dones, error_envs

    def finalize_rollout(
        self,
        current_dp: np.ndarray,
        eval_decider_values: Callable[[np.ndarray], np.ndarray],
        *,
        flush_pending: bool = False,
    ) -> np.ndarray:
        """结算本轮 rollout 各环境尾部 bootstrap 值（按行动方视角自动符号折算）。"""
        if flush_pending:
            for ei in range(self.n_envs):
                pend = self.pending_learner[ei]
                if pend is not None:
                    self._emit_settled(ei, pend, rew=0.0, done=False)
                    self.pending_learner[ei] = None

        bootstrap_vals = np.zeros(self.n_envs, dtype=np.float32)
        need_env_eval: list[int] = []
        for ei in range(self.n_envs):
            if not self.env_obs[ei] or self.env_done[ei][-1]:
                continue
            pend = self.pending_learner[ei]
            if pend is not None:
                # 当前已结算序列的下一学习方状态正是暂存待跨轮结算的 pend，直接用其学习方视角估值引导
                bootstrap_vals[ei] = float(pend.val)
            else:
                need_env_eval.append(ei)

        if need_env_eval:
            eval_idx = np.asarray(need_env_eval, dtype=np.int64)
            raw_v = eval_decider_values(eval_idx)
            corrected_v = _compute_bootstrap_values(
                raw_v,
                np.asarray(current_dp, dtype=np.uint8)[eval_idx],
                self.learner_seats[eval_idx],
            )
            for k, ei in enumerate(need_env_eval):
                bootstrap_vals[ei] = float(corrected_v[k])

        return bootstrap_vals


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


def _capture_ppo_rng_state(py_rng: random.Random, np_rng: np.random.Generator) -> dict[str, Any]:
    np_alg, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    bg_state = np_rng.bit_generator.state
    return {
        "py_rng": py_rng.getstate(),
        "python_global": random.getstate(),
        "np_rng": {
            "bit_generator": str(bg_state["bit_generator"]),
            "state": {
                "state": int(bg_state["state"]["state"]),
                "inc": int(bg_state["state"]["inc"]),
            },
            "has_uint32": int(bg_state["has_uint32"]),
            "uinteger": int(bg_state["uinteger"]),
        },
        "numpy_global": (str(np_alg), np_keys.tolist(), int(np_pos), int(np_has_gauss), float(np_cached)),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": [t.cpu() for t in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }


def _restore_ppo_rng_state(
    state: dict[str, Any],
    py_rng: random.Random,
    np_rng: np.random.Generator,
) -> None:
    if state.get("py_rng") is not None:
        st = state["py_rng"]
        py_rng.setstate((int(st[0]), tuple(int(x) for x in st[1]), st[2]))
    if state.get("python_global") is not None:
        gst = state["python_global"]
        random.setstate((int(gst[0]), tuple(int(x) for x in gst[1]), gst[2]))
    if isinstance(state.get("np_rng"), dict):
        np_rng.bit_generator.state = state["np_rng"]
    if state.get("numpy_global") is not None:
        np_alg, np_keys, np_pos, np_has_gauss, np_cached = state["numpy_global"]
        np.random.set_state(
            (str(np_alg), np.asarray(np_keys, dtype=np.uint32), int(np_pos), int(np_has_gauss), float(np_cached))
        )
    if isinstance(state.get("torch_cpu"), torch.Tensor):
        torch.set_rng_state(state["torch_cpu"].to(dtype=torch.uint8, device="cpu"))
    if torch.cuda.is_available() and state.get("torch_cuda"):
        cuda_states = state["torch_cuda"]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([t.to(dtype=torch.uint8, device="cpu") for t in cuda_states])


def _save_ppo_rolling_checkpoint(
    ckpt_dir: Path,
    *,
    deck_id: str,
    completed_upd: int,
    total_updates: int,
    learner: EntityActionNet,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    pfsp: HardPFSPPool,
    snapshots: list[dict[str, torch.Tensor]],
    wr_window: deque[float],
    best_state: dict[str, torch.Tensor] | None,
    best_pfsp_wr: float,
    best_update: int,
    learner_seats: np.ndarray,
    opp_indices: np.ndarray,
    env_use_self_play: np.ndarray,
    env_snap_idx: np.ndarray,
    slot_learner_decks: list[str],
    tracker: _RolloutTrajectoryTracker,
    py_rng: random.Random,
    np_rng: np.random.Generator,
    keep_generations: int = 2,
) -> Path:
    """原子写入滚动检查点（保留最近 2 代 ppo_ckpt_uXXXX.pt + ppo_best.pt + 指针索引文件）。"""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = f"ppo_ckpt_u{completed_upd:04d}.pt"
    ckpt_path = ckpt_dir / ckpt_name
    best_path = ckpt_dir / "ppo_best.pt"
    index_path = ckpt_dir / "ppo_checkpoint_index.json"

    cur_state = {k: v.detach().cpu().clone() for k, v in learner.state_dict().items()}
    best_copy = (
        {k: v.detach().cpu().clone() for k, v in best_state.items()}
        if best_state is not None
        else None
    )
    snap_copies = [
        {k: v.detach().cpu().clone() for k, v in snap.items()}
        for snap in snapshots
    ]

    payload: dict[str, Any] = {
        "deck_id": str(deck_id),
        "config": learner.config_dict(),
        "update": int(completed_upd),
        "total_updates": int(total_updates),
        "model_state": cur_state,
        "best_state": best_copy,
        "best_pfsp_wr": float(best_pfsp_wr),
        "best_update": int(best_update),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict(),
        "pfsp": {
            "win_rates": [float(x) for x in pfsp.win_rates.tolist()],
            "counts": [int(x) for x in pfsp.counts.tolist()],
            "gamma": float(pfsp.gamma),
            "min_prob": float(pfsp.min_prob),
        },
        "snapshots": snap_copies,
        "wr_window": [float(x) for x in wr_window],
        "learner_seats": [int(x) for x in learner_seats.tolist()],
        "opp_indices": [int(x) for x in opp_indices.tolist()],
        "env_use_self_play": [bool(x) for x in env_use_self_play.tolist()],
        "env_snap_idx": [int(x) for x in env_snap_idx.tolist()],
        "slot_learner_decks": list(slot_learner_decks),
        "engine_error_episodes": int(tracker.error_episodes),
        "engine_error_dropped_steps": int(tracker.error_dropped_steps),
        "rng_state": _capture_ppo_rng_state(py_rng, np_rng),
    }
    atomic_torch_save(payload, ckpt_path)
    ckpt_sha = file_sha256(ckpt_path)

    best_info: dict[str, Any] | None = None
    if best_copy is not None:
        atomic_torch_save(
            {
                "config": learner.config_dict(),
                "model_state": best_copy,
                "extra": {
                    "deck_id": str(deck_id),
                    "best_update": int(best_update),
                    "best_pfsp_wr": float(best_pfsp_wr),
                },
            },
            best_path,
        )
        best_info = {
            "filename": best_path.name,
            "best_update": int(best_update),
            "best_pfsp_wr": float(best_pfsp_wr),
            "sha256": file_sha256(best_path),
        }

    history: list[dict[str, Any]] = []
    if index_path.is_file():
        try:
            old_idx = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(old_idx, dict) and old_idx.get("deck_id", deck_id) == deck_id:
                for item in old_idx.get("history", []):
                    if not isinstance(item, dict):
                        continue
                    fn = str(item.get("filename", ""))
                    item_upd = int(item.get("update", 0))
                    if (
                        fn
                        and fn != ckpt_name
                        and item_upd < int(completed_upd)
                        and (ckpt_dir / fn).is_file()
                    ):
                        history.append(item)
                if best_info is None and isinstance(old_idx.get("best"), dict):
                    old_best = old_idx["best"]
                    old_best_fn = str(old_best.get("filename", ""))
                    if (
                        old_best_fn
                        and int(old_best.get("best_update", 0)) < int(completed_upd)
                        and (ckpt_dir / old_best_fn).is_file()
                    ):
                        best_info = old_best
        except Exception:
            history = []

    history.append(
        {
            "filename": ckpt_name,
            "update": int(completed_upd),
            "sha256": ckpt_sha,
        }
    )
    history.sort(key=lambda x: int(x.get("update", 0)))
    keep = max(2, int(keep_generations))
    retained = history[-keep:]
    retained_names = {str(x["filename"]) for x in retained}

    atomic_write_json(
        index_path,
        {
            "deck_id": str(deck_id),
            "latest": retained[-1]["filename"],
            "latest_update": int(retained[-1]["update"]),
            "history": retained,
            "best": best_info,
        },
    )

    for old_pt in ckpt_dir.glob("ppo_ckpt_u*.pt"):
        if old_pt.name not in retained_names:
            try:
                old_pt.unlink(missing_ok=True)
            except OSError:
                pass

    return ckpt_path


def _load_latest_valid_ppo_checkpoint(
    ckpt_dir: Path,
    *,
    deck_id: str,
    expected_config: dict[str, Any],
) -> tuple[dict[str, Any], Path] | None:
    """按最新优先顺序加载有效 PPO 检查点；若最新一代损坏，自动回退到上一代有效检查点。"""
    if not ckpt_dir.is_dir():
        return None

    index_path = ckpt_dir / "ppo_checkpoint_index.json"
    candidates: list[tuple[Path, str | None]] = []
    seen: set[Path] = set()

    if index_path.is_file():
        try:
            idx_data = json.loads(index_path.read_text(encoding="utf-8"))
            hist = list(idx_data.get("history", []))
            hist.sort(key=lambda x: int(x.get("update", 0)), reverse=True)
            for item in hist:
                fn = str(item.get("filename", ""))
                if not fn:
                    continue
                p = (ckpt_dir / fn).resolve()
                if p not in seen and p.is_file():
                    seen.add(p)
                    candidates.append((ckpt_dir / fn, str(item.get("sha256", "")) or None))
        except Exception:
            pass

    for p in sorted(ckpt_dir.glob("ppo_ckpt_u*.pt"), key=lambda x: x.name, reverse=True):
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            candidates.append((p, None))

    required_keys = ("config", "model_state", "optimizer", "update", "pfsp", "rng_state")
    for cand_path, expected_sha in candidates:
        try:
            if expected_sha and file_sha256(cand_path) != expected_sha:
                print(f"[PPO Resume] 检查点 SHA-256 校验失败，回退上一代: {cand_path}", flush=True)
                continue
            payload = safe_torch_load(cand_path, map_location="cpu")
            if not isinstance(payload, dict):
                continue
            if any(k not in payload for k in required_keys):
                continue
            if payload.get("deck_id", deck_id) != deck_id:
                continue
            if payload.get("config") != expected_config:
                continue
            pfsp_d = payload["pfsp"]
            if not isinstance(pfsp_d, dict) or "win_rates" not in pfsp_d or "counts" not in pfsp_d:
                continue
            return payload, cand_path
        except Exception as exc:
            print(f"[PPO Resume] 检查点损坏，自动回退上一代 ({cand_path}): {exc}", flush=True)
            continue
    return None


def run_stage_b_ppo_league(
    deck_id: str,
    init_ckpt: Path | str,
    sparring_ckpt: Path | str,
    cfg: PPOConfig,
) -> Path:
    """运行 Stage B 全 GPU 通用陪练网 PPO 联赛训练并导出最优化权重（及可选 ONNX）。

    注：当开启 `checkpoint_dir` 与 `resume=True` 时，采用更新边界的安全近似恢复——
    恢复模型/优化器/调度器/PFSP/快照与随机数状态，丢弃中断时刻在途未完对局并以确定性派生种子重采，
    不保证与未中断训练逐位（bitwise）一致。
    """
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
    if learner.vocab_size < DEFAULT_VOCAB_SIZE:
        learner.expand_vocab(DEFAULT_VOCAB_SIZE).to(dev)
    # Stage B On-Policy PPO 强制对齐 cfg.card_id_dropout（默认 0.0），杜绝 rollout(eval) 与 update(train) 掩码不一致导致伪 clipping
    learner.card_id_dropout = float(cfg.card_id_dropout)
    anchor_net = EntityActionNet.from_checkpoint(init_ckpt, device=dev)
    if anchor_net.vocab_size < DEFAULT_VOCAB_SIZE:
        anchor_net.expand_vocab(DEFAULT_VOCAB_SIZE).to(dev)
    anchor_net.eval()
    for p in anchor_net.parameters():
        p.requires_grad_(False)

    sparring_net = EntityActionNet.from_checkpoint(sparring_ckpt, device=dev)
    if sparring_net.vocab_size < DEFAULT_VOCAB_SIZE:
        sparring_net.expand_vocab(DEFAULT_VOCAB_SIZE).to(dev)
    sparring_net.eval()
    for p in sparring_net.parameters():
        p.requires_grad_(False)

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
    py_rng = random.Random(cfg.seed)
    pfsp = HardPFSPPool(metas, gamma=cfg.pfsp_gamma)

    extra_specs = [
        _resolve_target_deck(eid, registry)
        for eid in (cfg.extra_train_decks or ())
        if eid and eid != deck_id
    ]
    deck_lookup: dict[str, DeckSpec] = {deck_id: target_spec}
    for sp in extra_specs:
        deck_lookup[sp.id] = sp
    primary_weight = min(1.0, max(0.2, float(cfg.primary_deck_weight)))

    def _pick_learner_spec() -> DeckSpec:
        if not extra_specs:
            return target_spec
        if float(rng.random()) < primary_weight:
            return target_spec
        return extra_specs[int(rng.integers(0, len(extra_specs)))]

    opp_indices = pfsp.sample_indices(n_envs, rng)
    learner_seats = np.array([i % 2 for i in range(n_envs)], dtype=np.uint8)
    env_use_self_play = np.zeros(n_envs, dtype=np.bool_)
    env_snap_idx = np.full(n_envs, -1, dtype=np.int64)
    slot_learner_decks: list[str] = []

    snapshots: list[dict[str, torch.Tensor]] = []
    snapshot_nets: list[EntityActionNet] = []
    wr_window: deque[float] = deque(maxlen=3)
    best_state: dict[str, torch.Tensor] | None = None
    best_pfsp_wr = -1.0
    best_update = total_u
    min_best_update = max(1, total_u // 4)
    start_upd = 0
    reconfigure_seq = 0

    ckpt_dir = Path(cfg.checkpoint_dir) if cfg.checkpoint_dir is not None else None
    resumed_rng_payload: dict[str, Any] | None = None

    if not cfg.resume and ckpt_dir is not None and ckpt_dir.is_dir():
        for stale_pt in ckpt_dir.glob("ppo_ckpt_u*.pt"):
            try:
                stale_pt.unlink(missing_ok=True)
            except OSError:
                pass
        for stale_meta in (ckpt_dir / "ppo_best.pt", ckpt_dir / "ppo_checkpoint_index.json"):
            try:
                stale_meta.unlink(missing_ok=True)
            except OSError:
                pass

    if cfg.resume and ckpt_dir is not None:
        loaded_ckpt = _load_latest_valid_ppo_checkpoint(
            ckpt_dir,
            deck_id=deck_id,
            expected_config=learner.config_dict(),
        )
        if loaded_ckpt is not None:
            payload, loaded_path = loaded_ckpt
            learner.load_state_dict(payload["model_state"])
            learner.to(dev)
            optimizer.load_state_dict(payload["optimizer"])
            if scheduler is not None and payload.get("scheduler") is not None:
                scheduler.load_state_dict(payload["scheduler"])
            if payload.get("scaler") is not None:
                scaler.load_state_dict(payload["scaler"])

            pfsp_d = payload["pfsp"]
            if len(pfsp_d["win_rates"]) == len(metas):
                pfsp.win_rates = np.asarray(pfsp_d["win_rates"], dtype=np.float64)
                pfsp.counts = np.asarray(pfsp_d["counts"], dtype=np.int64)

            for snap_sd in payload.get("snapshots", []):
                snap_cpu = {k: v.detach().cpu().clone() for k, v in snap_sd.items()}
                snapshots.append(snap_cpu)
                s_net = EntityActionNet(**learner.config_dict()).to(dev)
                s_net.load_state_dict(snap_cpu)
                s_net.eval()
                for p in s_net.parameters():
                    p.requires_grad_(False)
                snapshot_nets.append(s_net)

            wr_window.clear()
            for wv in payload.get("wr_window", []):
                wr_window.append(float(wv))

            raw_best = payload.get("best_state")
            if isinstance(raw_best, dict):
                best_state = {k: v.detach().cpu().clone() for k, v in raw_best.items()}
            best_pfsp_wr = float(payload.get("best_pfsp_wr", -1.0))
            best_update = int(payload.get("best_update", total_u))
            start_upd = int(payload.get("update", 0))

            saved_seats = payload.get("learner_seats", [])
            saved_opps = payload.get("opp_indices", [])
            saved_sp = payload.get("env_use_self_play", [])
            saved_snap = payload.get("env_snap_idx", [])
            saved_decks = payload.get("slot_learner_decks", [])
            if len(saved_seats) == n_envs and len(saved_opps) == n_envs:
                learner_seats = np.asarray(saved_seats, dtype=np.uint8)
                opp_indices = np.clip(np.asarray(saved_opps, dtype=np.int64), 0, len(metas) - 1)
                if len(saved_sp) == n_envs and len(saved_snap) == n_envs and snapshot_nets:
                    env_use_self_play = np.asarray(saved_sp, dtype=np.bool_)
                    env_snap_idx = np.clip(np.asarray(saved_snap, dtype=np.int64), -1, len(snapshot_nets) - 1)
                    env_use_self_play &= env_snap_idx >= 0
                if len(saved_decks) == n_envs and all(d in deck_lookup for d in saved_decks):
                    slot_learner_decks = list(saved_decks)

            resumed_rng_payload = payload.get("rng_state")
            print(f"[PPO {deck_id}] Resumed from {loaded_path.name} (completed_update={start_upd}/{total_u})", flush=True)

    pairs: list[tuple[list[int], int, list[int], int]] = []
    seeds: list[int] = []
    if not slot_learner_decks:
        for i in range(n_envs):
            cur_target = _pick_learner_spec()
            slot_learner_decks.append(cur_target.id)
    for i in range(n_envs):
        opp = metas[int(opp_indices[i])]
        cur_target = deck_lookup.get(slot_learner_decks[i], target_spec)
        if learner_seats[i] == 0:
            pairs.append((list(cur_target.cards), cur_target.class_id, list(opp.cards), opp.class_id))
        else:
            pairs.append((list(opp.cards), opp.class_id, list(cur_target.cards), cur_target.class_id))
        seeds.append(int(cfg.seed) + start_upd * 100003 + 1 + i * 131)

    batch_env = swb_core.BatchEnv(pairs, seeds, threads=int(cfg.threads))
    obs_buf = np.zeros(n_envs * OBS_V3_BYTES, dtype=np.uint8)
    oracle_buf = np.zeros(n_envs * ORACLE_OBS_BYTES, dtype=np.uint8)
    mask_buf = np.zeros(n_envs * ACTION_DIM, dtype=np.uint8)
    rew_buf = np.zeros(n_envs, dtype=np.float32)
    done_buf = np.zeros(n_envs, dtype=np.uint8)
    dp_buf = np.zeros(n_envs, dtype=np.uint8)
    act_buf = np.zeros(n_envs, dtype=np.int64)

    batch_env.reset_rl_into(obs_buf, oracle_buf, mask_buf, dp_buf, anti_loop=True)

    tracker = _RolloutTrajectoryTracker(n_envs=n_envs, learner_seats=learner_seats, gamma=cfg.gamma)
    if cfg.resume and ckpt_dir is not None and resumed_rng_payload is not None:
        if loaded_ckpt is not None:
            tracker.error_episodes = int(loaded_ckpt[0].get("engine_error_episodes", 0))
            tracker.error_dropped_steps = int(loaded_ckpt[0].get("engine_error_dropped_steps", 0))
        _restore_ppo_rng_state(resumed_rng_payload, py_rng, rng)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / "stage_b.pt"

    ckpt_every_u = max(1, int(cfg.checkpoint_every_updates))
    ckpt_every_sec = float(cfg.checkpoint_every_sec)
    last_ckpt_time = time.perf_counter()

    def _reconfigure_finished_slots(slot_ids: list[int], upd_idx: int) -> None:
        """仅在环境终局（done）或报错重置边界切换对手卡组与自博弈/陪练网，绝不截断在途对局（R-08）。"""
        nonlocal reconfigure_seq
        if not slot_ids:
            return
        new_opps = pfsp.sample_indices(len(slot_ids), rng)
        new_pairs: list[tuple[list[int], int, list[int], int]] = []
        new_seeds: list[int] = []
        for k, ei in enumerate(slot_ids):
            if snapshot_nets and py_rng.random() < cfg.self_play_prob:
                env_use_self_play[ei] = True
                env_snap_idx[ei] = py_rng.randrange(len(snapshot_nets))
            else:
                env_use_self_play[ei] = False
                env_snap_idx[ei] = -1

            opp_indices[ei] = int(new_opps[k])
            opp = metas[int(new_opps[k])]
            cur_target = _pick_learner_spec()
            slot_learner_decks[ei] = cur_target.id
            if learner_seats[ei] == 0:
                new_pairs.append((list(cur_target.cards), cur_target.class_id, list(opp.cards), opp.class_id))
            else:
                new_pairs.append((list(opp.cards), opp.class_id, list(cur_target.cards), cur_target.class_id))
            reconfigure_seq += 1
            new_seeds.append(int(cfg.seed) + (upd_idx + 1) * 100003 + reconfigure_seq * 97 + int(ei))

        batch_env.reconfigure_slots(slot_ids, new_pairs, new_seeds)
        for ei in slot_ids:
            batch_env.reset_rl_into(
                obs_buf[ei * OBS_V3_BYTES : (ei + 1) * OBS_V3_BYTES],
                oracle_buf[ei * ORACLE_OBS_BYTES : (ei + 1) * ORACLE_OBS_BYTES],
                mask_buf[ei * ACTION_DIM : (ei + 1) * ACTION_DIM],
                dp_buf[ei : ei + 1],
                start=ei,
                end=ei + 1,
                anti_loop=True,
            )

    for upd in range(start_upd, total_u):
        learner.eval()
        tracker.start_update()

        for _step in range(max(1, int(cfg.rollout_steps))):
            obs_2d = obs_buf.reshape(n_envs, OBS_V3_BYTES)
            oracle_2d = oracle_buf.reshape(n_envs, ORACLE_OBS_BYTES)
            mask_2d = mask_buf.reshape(n_envs, ACTION_DIM).astype(np.bool_, copy=False)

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
                        tracker.record_learner_step(
                            int(ei),
                            obs_2d[int(ei)],
                            oracle_2d[int(ei)],
                            mask_2d[int(ei)],
                            int(l_act_np[k]),
                            float(l_logp_np[k]),
                            float(l_val_np[k]),
                        )

                opp_mask_arr = ~is_learner
                if np.any(opp_mask_arr):
                    o_idx = np.flatnonzero(opp_mask_arr)
                    sp_flags = env_use_self_play[o_idx] & (env_snap_idx[o_idx] >= 0) & (len(snapshot_nets) > 0)
                    spar_o_idx = o_idx[~sp_flags]
                    if len(spar_o_idx) > 0:
                        o_obs_t = torch.from_numpy(obs_2d[spar_o_idx]).to(dev)
                        o_mask_t = torch.from_numpy(mask_2d[spar_o_idx]).to(dev)
                        o_out = sparring_net(o_obs_t, action_mask=o_mask_t, oracle_obs=None)
                        o_dist = Categorical(logits=o_out["logits"].float())
                        act_buf[spar_o_idx] = o_dist.sample().cpu().numpy()

                    sp_o_idx = o_idx[sp_flags]
                    if len(sp_o_idx) > 0:
                        for sid in np.unique(env_snap_idx[sp_o_idx]):
                            sub_idx = sp_o_idx[env_snap_idx[sp_o_idx] == sid]
                            s_obs_t = torch.from_numpy(obs_2d[sub_idx]).to(dev)
                            s_mask_t = torch.from_numpy(mask_2d[sub_idx]).to(dev)
                            s_out = snapshot_nets[int(sid)](s_obs_t, action_mask=s_mask_t, oracle_obs=None)
                            s_dist = Categorical(logits=s_out["logits"].float())
                            act_buf[sub_idx] = s_dist.sample().cpu().numpy()

                    for ei in o_idx:
                        tracker.record_opponent_step(int(ei), obs_2d[int(ei)])

            batch_env.step_rl_into(act_buf, obs_buf, oracle_buf, mask_buf, rew_buf, done_buf, dp_buf, anti_loop=True)
            step_errors = batch_env.errors()
            clean_dones, error_envs = tracker.process_step_outcome(
                prev_dp=prev_dp,
                rew_buf=rew_buf,
                done_buf=done_buf,
                current_dp=dp_buf,
                step_errors=step_errors,
            )

            for ei, raw_r_learner in clean_dones:
                if raw_r_learner != 0.0:
                    pfsp.update(int(opp_indices[ei]), 1.0 if raw_r_learner > 0.0 else 0.0)

            slots_to_reconf = [ei for ei, _ in clean_dones] + error_envs
            if slots_to_reconf:
                _reconfigure_finished_slots(slots_to_reconf, upd)

        def _eval_boot_decider(p_idx: np.ndarray) -> np.ndarray:
            boot_amp = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with torch.no_grad(), boot_amp:
                p_obs_t = torch.from_numpy(obs_buf.reshape(n_envs, OBS_V3_BYTES)[p_idx]).to(dev)
                p_ora_t = torch.from_numpy(oracle_buf.reshape(n_envs, ORACLE_OBS_BYTES)[p_idx]).to(dev)
                p_mask_t = torch.from_numpy(mask_buf.reshape(n_envs, ACTION_DIM)[p_idx].astype(np.bool_)).to(dev)
                p_out = learner(p_obs_t, action_mask=p_mask_t, oracle_obs=p_ora_t)
                return _select_bootstrap_head_values(
                    p_out["oracle_value"],
                    p_out["value"],
                    dp_buf[p_idx],
                    learner_seats[p_idx],
                )

        bootstrap_vals = tracker.finalize_rollout(
            current_dp=dp_buf,
            eval_decider_values=_eval_boot_decider,
            flush_pending=(upd == total_u - 1),
        )

        flat_obs: list[np.ndarray] = []
        flat_ora: list[np.ndarray] = []
        flat_mask: list[np.ndarray] = []
        flat_act: list[int] = []
        flat_logp: list[float] = []
        flat_adv: list[np.ndarray] = []
        flat_ret: list[np.ndarray] = []

        for ei in range(n_envs):
            if not tracker.env_obs[ei]:
                continue
            adv_ei, ret_ei = _compute_gae(
                np.asarray(tracker.env_rew[ei], dtype=np.float32),
                np.asarray(tracker.env_val[ei], dtype=np.float32),
                np.asarray(tracker.env_done[ei], dtype=np.bool_),
                cfg.gamma,
                cfg.gae_lambda,
                bootstrap_value=float(bootstrap_vals[ei]),
            )
            flat_obs.extend(tracker.env_obs[ei])
            flat_ora.extend(tracker.env_ora[ei])
            flat_mask.extend(tracker.env_mask[ei])
            flat_act.extend(tracker.env_act[ei])
            flat_logp.extend(tracker.env_logp[ei])
            flat_adv.append(adv_ei)
            flat_ret.append(ret_ei)

        if len(flat_obs) >= 2:
            t_obs = torch.from_numpy(np.stack(flat_obs, axis=0))
            t_ora = torch.from_numpy(np.stack(flat_ora, axis=0))
            t_mask = torch.from_numpy(np.stack(flat_mask, axis=0))
            t_act = torch.tensor(flat_act, dtype=torch.long)
            t_old_logp = torch.tensor(flat_logp, dtype=torch.float32)

            t_adv = torch.from_numpy(np.concatenate(flat_adv, axis=0))
            if t_adv.numel() > 1:
                t_adv = (t_adv - t_adv.mean()) / torch.clamp(t_adv.std(), min=1e-6)
            t_ret = torch.from_numpy(np.concatenate(flat_ret, axis=0))
            t_opp_obs = torch.from_numpy(np.stack(tracker.opp_done_obs, axis=0)) if tracker.opp_done_obs else None
            t_opp_ret = torch.tensor(tracker.opp_done_ret, dtype=torch.float32) if tracker.opp_done_ret else None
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
        else:
            n_samples = 0
            n_opp_samples = 0
            t_obs = None
            t_opp_obs = None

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

        if (upd == 0 or (upd + 1) % 5 == 0 or (upd + 1) == total_u) and t_obs is not None and n_samples > 0:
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
                f"err_ep={tracker.error_episodes} pfsp_wr={mean_wr:.3f} roll_wr={rolling_wr:.3f} lr={cur_lr:.2e} "
                f"v_my={v_my_m:+.3f}±{v_my_s:.3f} v_opp={v_opp_m:+.3f}±{v_opp_s:.3f} "
                f"amp={amp_label} elapsed={elapsed_s:.1f}s",
                flush=True,
            )

        if (upd + 1) % 10 == 0 and len(snapshots) < 6:
            snap_cpu = {k: v.detach().cpu().clone() for k, v in learner.state_dict().items()}
            snapshots.append(snap_cpu)
            s_net = EntityActionNet(**learner.config_dict()).to(dev)
            s_net.load_state_dict(snap_cpu)
            s_net.eval()
            for p in s_net.parameters():
                p.requires_grad_(False)
            snapshot_nets.append(s_net)

        if ckpt_dir is not None:
            now_t = time.perf_counter()
            due_by_upd = ((upd + 1) % ckpt_every_u == 0) or ((upd + 1) == total_u)
            due_by_sec = ckpt_every_sec >= 0.0 and (now_t - last_ckpt_time) >= ckpt_every_sec
            if due_by_upd or due_by_sec:
                _save_ppo_rolling_checkpoint(
                    ckpt_dir,
                    deck_id=deck_id,
                    completed_upd=upd + 1,
                    total_updates=total_u,
                    learner=learner,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    pfsp=pfsp,
                    snapshots=snapshots,
                    wr_window=wr_window,
                    best_state=best_state,
                    best_pfsp_wr=best_pfsp_wr,
                    best_update=best_update,
                    learner_seats=learner_seats,
                    opp_indices=opp_indices,
                    env_use_self_play=env_use_self_play,
                    env_snap_idx=env_snap_idx,
                    slot_learner_decks=slot_learner_decks,
                    tracker=tracker,
                    py_rng=py_rng,
                    np_rng=rng,
                )
                last_ckpt_time = time.perf_counter()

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
        f"final_pfsp_wr={final_pfsp_wr:.3f} err_episodes={tracker.error_episodes} "
        f"err_dropped_steps={tracker.error_dropped_steps} "
        f"final_lr={float(optimizer.param_groups[0]['lr']):.2e}",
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
            "engine_error_episodes": int(tracker.error_episodes),
            "engine_error_dropped_steps": int(tracker.error_dropped_steps),
        },
    )
    if cfg.save_onnx:
        onnx_out = best_ckpt_path.with_suffix(".onnx")
        learner.export_onnx(onnx_out)
        parity = verify_onnx_parity(learner, onnx_out, max_abs_tol=1e-4)
        if not parity.get("passed", False):
            raise RuntimeError(f"Stage B ONNX 导出对拍校验失败: {parity}")
    return best_ckpt_path

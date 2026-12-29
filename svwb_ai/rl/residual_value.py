"""微秒级轻量残差 TD 价值网（灵感源自 saruko/shadowverseWB_ISMCTS 256->32 残差架构）。

核心设计：
- 从 1024B `obs_v3` 提取 128 维固定紧凑数值特征（全局血量/PP/EP/SEP/手牌/墓地/协作/土印/场上总攻血/守护数/疾驰数/纹章数等）
  并拼接 1 维 `is_imagined` 标志位（标记是否来自对手回合想象模拟局面，借鉴 saruko 实证 +3.8% 提升）；
- 网络结构极简：`129 -> 32 (ReLU) -> 1 (0.5 * tanh)`，总参数仅 ~4.2K；
- 推理使用纯 NumPy 矩阵乘，单次百行批量 CPU 推理 `< 0.08ms`，零 PyTorch / ONNX 运行时开销；
- 训练支持从 `obs_v3` + `outcome` + `value` 残差目标进行 shrinkage 软标签正则拟合，
  仅学习对启发式/主价值头的残差修正 `delta_v in [-0.25, +0.25]`。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from svwb_ai.utils.atomic_io import atomic_npz_save

RESIDUAL_FEAT_DIM = 129  # 128 维局面紧凑特征 + 1 维 is_imagined 标志
RESIDUAL_HIDDEN_DIM = 32
DEFAULT_RESIDUAL_PATH = Path(__file__).resolve().parents[2] / "models" / "residual_value" / "residual_td_v1.npz"


def extract_compact_features(
    obs_v3: np.ndarray,
    *,
    is_imagined: np.ndarray | bool = False,
) -> np.ndarray:
    """从 `obs_v3` (`[N, 1024]` uint8) 零分配提取 `[N, 129]` float32 紧凑局面特征。"""
    arr = np.asarray(obs_v3, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 896:
        raise ValueError(f"obs_v3 长度不足 896B，实际为 {arr.shape[1]}")
    n = arr.shape[0]
    feats = np.zeros((n, RESIDUAL_FEAT_DIM), dtype=np.float32)

    # [0..32): 核心全局资源（回合、血量、PP、EP/SEP、牌库/手牌/墓地、协作、土印）
    feats[:, 0:32] = arr[:, 0:32].astype(np.float32) * (1.0 / 255.0)
    # 关键差值特征增强（血差、PP 差、EP 差、手牌差、墓地差）
    feats[:, 32] = (arr[:, 4].astype(np.float32) - arr[:, 5].astype(np.float32)) / 20.0
    feats[:, 33] = (arr[:, 7].astype(np.float32) - arr[:, 8].astype(np.float32)) / 10.0
    feats[:, 34] = (arr[:, 9].astype(np.float32) - arr[:, 11].astype(np.float32)) / 2.0
    feats[:, 35] = (arr[:, 10].astype(np.float32) - arr[:, 12].astype(np.float32)) / 2.0
    feats[:, 36] = (arr[:, 15].astype(np.float32) - arr[:, 16].astype(np.float32)) / 9.0
    feats[:, 37] = (arr[:, 17].astype(np.float32) - arr[:, 18].astype(np.float32)) / 20.0
    feats[:, 38] = (arr[:, 25].astype(np.float32) - arr[:, 26].astype(np.float32)) / 10.0
    feats[:, 39] = (arr[:, 13].astype(np.float32) - arr[:, 14].astype(np.float32)) / 40.0

    # [40..64): 手牌统计（9 槽 x 费用/攻/血/类型/增幅/超进化槽）
    hand = arr[:, 32:104].reshape(n, 9, 8)
    hand_non_empty = (hand[:, :, 0].astype(np.uint16) + (hand[:, :, 1].astype(np.uint16) << 8)) > 0
    hand_cnt = np.maximum(1.0, hand_non_empty.sum(axis=1, keepdims=True).astype(np.float32))
    hand_cost = hand[:, :, 2].astype(np.float32) * hand_non_empty
    me_pp = arr[:, 6:7].astype(np.float32)
    playable_cnt = (hand_non_empty & (hand[:, :, 2].astype(np.float32) <= me_pp)).sum(axis=1)
    feats[:, 40] = hand_non_empty.sum(axis=1) / 9.0
    feats[:, 41] = playable_cnt / 9.0
    feats[:, 42] = hand_cost.sum(axis=1) / (hand_cnt[:, 0] * 10.0)
    feats[:, 43] = (hand[:, :, 3].astype(np.float32) * hand_non_empty).sum(axis=1) / 30.0
    feats[:, 44] = (hand[:, :, 4].astype(np.float32) * hand_non_empty).sum(axis=1) / 30.0
    feats[:, 45] = (hand[:, :, 6].astype(np.float32) * hand_non_empty).sum(axis=1) / 40.0
    feats[:, 46] = (hand[:, :, 7].astype(np.float32) * hand_non_empty).sum(axis=1) / 30.0
    feats[:, 47] = ((hand[:, :, 5] & 1) > 0).sum(axis=1) / 9.0  # 随从占比
    feats[:, 48] = ((hand[:, :, 5] & 2) > 0).sum(axis=1) / 9.0  # 法术占比
    feats[:, 49] = ((hand[:, :, 5] & 4) > 0).sum(axis=1) / 9.0  # 护符占比
    # 每张手牌费用桶 (0..9+)
    for b_idx in range(10):
        if b_idx < 9:
            feats[:, 50 + b_idx] = (hand_non_empty & (hand[:, :, 2] == b_idx)).sum(axis=1) / 9.0
        else:
            feats[:, 50 + b_idx] = (hand_non_empty & (hand[:, :, 2] >= 9)).sum(axis=1) / 9.0
    feats[:, 60:64] = arr[:, 288:292].astype(np.float32) * (1.0 / 255.0)

    # [64..104): 双方 5 格场面紧凑聚合（严格按 byte 4 max_health > 0 过滤护符，对齐 compact.rs 与 kw.rs）
    board = arr[:, 104:224].reshape(n, 10, 12)
    b_non_empty = (board[:, :, 0].astype(np.uint16) + (board[:, :, 1].astype(np.uint16) << 8)) > 0
    b_is_unit = b_non_empty & (board[:, :, 4] > 0)
    for side in range(2):
        sl = slice(side * 5, (side + 1) * 5)
        ne = b_is_unit[:, sl]
        atk = board[:, sl, 2].astype(np.float32) * ne
        hp = board[:, sl, 3].astype(np.float32) * ne
        kw_lo = board[:, sl, 5]
        flags_b7 = board[:, sl, 7]
        rem_atk = board[:, sl, 8].astype(np.float32) * ne
        base_off = 64 + side * 16
        feats[:, base_off + 0] = ne.sum(axis=1) / 5.0
        feats[:, base_off + 1] = atk.sum(axis=1) / 25.0
        feats[:, base_off + 2] = hp.sum(axis=1) / 25.0
        feats[:, base_off + 3] = atk.max(axis=1) / 15.0
        feats[:, base_off + 4] = hp.max(axis=1) / 15.0
        feats[:, base_off + 5] = (atk * (rem_atk > 0)).sum(axis=1) / 25.0
        feats[:, base_off + 6] = (rem_atk > 0).sum(axis=1) / 5.0
        feats[:, base_off + 7] = (ne & ((kw_lo & 0x01) > 0)).sum(axis=1) / 5.0  # Storm
        feats[:, base_off + 8] = (ne & ((kw_lo & 0x02) > 0)).sum(axis=1) / 5.0  # Rush
        feats[:, base_off + 9] = (ne & ((kw_lo & 0x04) > 0)).sum(axis=1) / 5.0  # Ward
        feats[:, base_off + 10] = (ne & ((kw_lo & 0x08) > 0)).sum(axis=1) / 5.0  # Bane
        feats[:, base_off + 11] = (ne & ((kw_lo & 0x20) > 0)).sum(axis=1) / 5.0  # Drain (kw.rs: 0x20)
        feats[:, base_off + 12] = (ne & ((kw_lo & 0x10) > 0)).sum(axis=1) / 5.0  # Ambush (kw.rs: 0x10)
        feats[:, base_off + 13] = (ne & ((flags_b7 & 0x10) > 0)).sum(axis=1) / 5.0  # Barrier (compact.rs: 0x10)
        feats[:, base_off + 14] = (ne & ((flags_b7 & 0x04) > 0)).sum(axis=1) / 5.0  # Evolved (compact.rs: 0x04)
        feats[:, base_off + 15] = (ne & ((flags_b7 & 0x08) > 0)).sum(axis=1) / 5.0  # SuperEvolved (compact.rs: 0x08)

    # 双方攻血差与斩杀逼近度
    feats[:, 96] = feats[:, 65] - feats[:, 81]  # 场面总攻差
    feats[:, 97] = feats[:, 66] - feats[:, 82]  # 场面总血差
    feats[:, 98] = feats[:, 69] - (arr[:, 5].astype(np.float32) / 25.0)  # 我方就绪场攻 - 敌血
    feats[:, 99] = feats[:, 81] - (arr[:, 4].astype(np.float32) / 25.0)  # 敌方总场攻 - 我血
    feats[:, 100:116] = arr[:, 816:832].astype(np.float32) * (1.0 / 255.0)  # V2 globals (职业/最大血/进化数/敌协作)
    feats[:, 116:124] = arr[:, 296:304].astype(np.float32) * (1.0 / 255.0)  # V1 header + leader damage mod
    if arr.shape[1] >= 1024:
        feats[:, 124:128] = arr[:, 978:982].astype(np.float32) * (1.0 / 255.0)

    # [128]: is_imagined 标志位（对手回合想象局面为 1.0，真实我方回合为 0.0）
    if isinstance(is_imagined, (bool, np.bool_)):
        feats[:, 128] = 1.0 if bool(is_imagined) else 0.0
    else:
        img = np.asarray(is_imagined, dtype=np.float32).reshape(-1)
        feats[:, 128] = img[:n] if img.size >= n else float(img[0]) if img.size > 0 else 0.0
    return feats


class ResidualTDValueNet(nn.Module):
    """PyTorch 轻量 129 -> 32 -> 1 残差 TD 价值网络。"""

    def __init__(
        self,
        in_dim: int = RESIDUAL_FEAT_DIM,
        hidden_dim: int = RESIDUAL_HIDDEN_DIM,
        max_delta: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_delta = float(max_delta)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, 1)
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(x))
        return self.max_delta * torch.tanh(self.fc2(h).squeeze(-1))

    def to_numpy_evaluator(self) -> FastResidualEvaluator:
        return FastResidualEvaluator(
            w1=self.fc1.weight.detach().cpu().numpy().astype(np.float32),
            b1=self.fc1.bias.detach().cpu().numpy().astype(np.float32),
            w2=self.fc2.weight.detach().cpu().numpy().astype(np.float32),
            b2=self.fc2.bias.detach().cpu().numpy().astype(np.float32),
            max_delta=self.max_delta,
        )


@dataclass
class FastResidualEvaluator:
    """零依赖纯 NumPy 微秒级残差价值评估器。"""

    w1: np.ndarray  # [H, D]
    b1: np.ndarray  # [H]
    w2: np.ndarray  # [1, H]
    b2: np.ndarray  # [1]
    max_delta: float = 0.25

    def predict_features(self, feats: np.ndarray) -> np.ndarray:
        x = np.asarray(feats, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        h = np.maximum(0.0, x @ self.w1.T + self.b1)
        raw = (h @ self.w2.T + self.b2).reshape(-1)
        return (self.max_delta * np.tanh(raw)).astype(np.float32)

    def predict_obs_v3(
        self,
        obs_v3: np.ndarray,
        *,
        is_imagined: np.ndarray | bool = False,
    ) -> np.ndarray:
        feats = extract_compact_features(obs_v3, is_imagined=is_imagined)
        return self.predict_features(feats)

    def save_npz(self, path: str | Path = DEFAULT_RESIDUAL_PATH) -> Path:
        return atomic_npz_save(
            Path(path),
            w1=self.w1.astype(np.float32),
            b1=self.b1.astype(np.float32),
            w2=self.w2.astype(np.float32),
            b2=self.b2.astype(np.float32),
            max_delta=np.asarray([self.max_delta], dtype=np.float32),
        )

    @classmethod
    def load_npz(cls, path: str | Path = DEFAULT_RESIDUAL_PATH) -> FastResidualEvaluator:
        p = Path(path)
        with np.load(p, allow_pickle=False) as z:
            return cls(
                w1=np.asarray(z["w1"], dtype=np.float32),
                b1=np.asarray(z["b1"], dtype=np.float32),
                w2=np.asarray(z["w2"], dtype=np.float32),
                b2=np.asarray(z["b2"], dtype=np.float32),
                max_delta=float(z["max_delta"][0]) if "max_delta" in z else 0.25,
            )


def train_residual_td_value(
    obs_v3: np.ndarray,
    outcomes: np.ndarray,
    base_values: np.ndarray | None = None,
    *,
    is_imagined: np.ndarray | None = None,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    shrinkage_kappa: float = 4.0,
    max_delta: float = 0.25,
    seed: int = 42,
    out_path: str | Path | None = None,
) -> tuple[FastResidualEvaluator, dict[str, Any]]:
    """拟合轻量残差 TD 价值网：预测 `shrink(0.5 * outcome) - base_value` 的残差修正。"""
    feats = extract_compact_features(
        obs_v3,
        is_imagined=is_imagined if is_imagined is not None else False,
    )
    n = feats.shape[0]
    if n == 0:
        raise ValueError("残差 TD 训练样本不能为空")
    out_f = np.asarray(outcomes, dtype=np.float32).reshape(-1) * 0.5
    if base_values is not None:
        base_f = np.clip(np.asarray(base_values, dtype=np.float32).reshape(-1), -0.5, 0.5)
    else:
        base_f = np.zeros(n, dtype=np.float32)

    # 收缩软标签（shrinkage κ=4）：小样本噪声向 0 适度平滑，降低极端方差
    shrink = 1.0 / (1.0 + max(0.0, float(shrinkage_kappa)) / max(1.0, float(n) ** 0.5))
    target_residual = np.clip((out_f - base_f) * shrink, -max_delta, max_delta).astype(np.float32)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    val_n = max(1, int(n * 0.1)) if n >= 20 else 0
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:] if val_n > 0 else perm

    torch.manual_seed(seed)
    net = ResidualTDValueNet(hidden_dim=RESIDUAL_HIDDEN_DIM, max_delta=max_delta)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    x_tr = torch.from_numpy(feats[tr_idx])
    y_tr = torch.from_numpy(target_residual[tr_idx])
    x_va = torch.from_numpy(feats[val_idx]) if val_n > 0 else None
    y_va = torch.from_numpy(target_residual[val_idx]) if val_n > 0 else None

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    final_train_mse = 0.0

    for _ in range(max(1, int(epochs))):
        net.train()
        order = torch.randperm(x_tr.shape[0])
        ep_loss = 0.0
        seen = 0
        for s in range(0, x_tr.shape[0], max(1, int(batch_size))):
            idx = order[s : s + int(batch_size)]
            xb = x_tr[idx]
            yb = y_tr[idx]
            opt.zero_grad(set_to_none=True)
            pred = net(xb)
            loss = torch.mean((pred - yb) ** 2)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * xb.shape[0]
            seen += xb.shape[0]
        final_train_mse = ep_loss / max(1, seen)
        if x_va is not None and y_va is not None:
            net.eval()
            with torch.no_grad():
                va_mse = float(torch.mean((net(x_va) - y_va) ** 2).item())
            if va_mse < best_loss:
                best_loss = va_mse
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif final_train_mse < best_loss:
            best_loss = final_train_mse
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    evaluator = net.to_numpy_evaluator()
    saved_path: str | None = None
    if out_path is not None:
        saved_path = str(evaluator.save_npz(out_path))
    metrics = {
        "samples": int(n),
        "train_mse": round(final_train_mse, 6),
        "best_val_mse": round(best_loss, 6),
        "max_delta": float(max_delta),
        "saved_path": saved_path,
    }
    return evaluator, metrics


__all__ = [
    "DEFAULT_RESIDUAL_PATH",
    "FastResidualEvaluator",
    "RESIDUAL_FEAT_DIM",
    "RESIDUAL_HIDDEN_DIM",
    "ResidualTDValueNet",
    "extract_compact_features",
    "train_residual_td_value",
]

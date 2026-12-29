"""非对称实体注意力网络（EntityActionNet）、ONNX 导出与 NetServer 推理桥接。"""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path, PosixPath, PurePath, WindowsPath
import secrets
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from svwb_ai import swb_core
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.utils.atomic_io import atomic_torch_save

OBS_V3_BYTES = 1024
ORACLE_OBS_BYTES = 256
ACTION_DIM = 112
DEFAULT_VOCAB_SIZE = 2048
ILLEGAL_LOGIT_FILL = -1e38


def sanitize_checkpoint_value(val: Any) -> Any:
    """将元数据递归转换为纯 Python 内置类型与 Tensor，确保 weights_only=True 安全加载。"""
    if isinstance(val, PurePath):
        return str(val)
    if isinstance(val, torch.Tensor):
        return val.detach().cpu()
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, dict):
        return {
            str(k) if isinstance(k, PurePath) else sanitize_checkpoint_value(k): sanitize_checkpoint_value(v)
            for k, v in val.items()
        }
    if isinstance(val, (list, deque, set)):
        return [sanitize_checkpoint_value(x) for x in val]
    if isinstance(val, tuple):
        return tuple(sanitize_checkpoint_value(x) for x in val)
    return val


def safe_torch_load(path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    """使用 weights_only=True 安全加载检查点，杜绝任意 pickle 代码执行。"""
    ckpt_path = Path(path)
    with torch.serialization.safe_globals([Path, PosixPath, WindowsPath]):
        return torch.load(ckpt_path, map_location=map_location, weights_only=True)


def _resolve_nhead(d_model: int, nhead: int | None) -> int:
    if nhead is not None:
        return int(nhead)
    for cand in (6, 4, 2, 1):
        if d_model % cand == 0:
            return cand
    return 1


def _decode_u16_le(raw_pairs: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """将末尾维为 2 的 uint8 张量安全解码为 [0, vocab_size-1] 索引。"""
    lo = raw_pairs[..., 0].to(torch.long)
    hi = raw_pairs[..., 1].to(torch.long)
    idx = lo + hi * 256
    return torch.clamp(idx, min=0, max=vocab_size - 1)


class _OnnxExportWrapper(nn.Module):
    """ONNX 导出专用包装器：固定输出 (value, logits) 二元组。"""

    def __init__(self, net: EntityActionNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, obs_v3: torch.Tensor, action_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(obs_v3, action_mask=action_mask, oracle_obs=None)
        return out["value"], out["logits"]


class EntityActionNet(nn.Module):
    """结构化解析 obs_v3 实体序列的 Pre-LN Transformer 策略-价值网络（含训练期特权 Oracle 价值头）。"""

    def __init__(
        self,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        d_model: int = 192,
        n_layers: int = 3,
        nhead: int | None = None,
        action_dim: int = ACTION_DIM,
        use_discrete_hand_emb: bool = False,
        card_id_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.nhead = _resolve_nhead(self.d_model, nhead)
        self.action_dim = int(action_dim)
        self.use_discrete_hand_emb = bool(use_discrete_hand_emb)
        self.card_id_dropout = float(max(0.0, min(0.5, card_id_dropout)))

        # 所有卡牌槽位共享同一份词表嵌入（0 = 空槽）
        self.card_emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=0)
        # 7 类实体类型嵌入：CLS/Globals, Hand, Board, Choice, Emblem, Faith, DeckSummary
        self.type_emb = nn.Embedding(7, self.d_model)
        # 55 个固定实体槽位的位置嵌入
        self.pos_emb = nn.Parameter(torch.zeros(1, 55, self.d_model))

        if self.use_discrete_hand_emb:
            # V5 离散手牌费用(0..24)、魔力增幅(0..31)、当回合可用性(0/1)与当前可用 PP(0..15) 嵌入
            self.hand_cost_emb = nn.Embedding(25, self.d_model)
            self.hand_sb_emb = nn.Embedding(32, self.d_model)
            self.hand_playable_emb = nn.Embedding(2, self.d_model)
            self.mana_emb = nn.Embedding(16, self.d_model)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
        # Globals 字节：[0..32] + [288..304] + [816..832] + [978..984] = 70 bytes
        self.global_proj = nn.Linear(70, self.d_model)
        self.hand_proj = nn.Linear(6, self.d_model)
        self.board_proj = nn.Linear(10, self.d_model)
        self.choice_proj = nn.Linear(2, self.d_model)
        self.emblem_proj = nn.Linear(1, self.d_model)
        self.faith_proj = nn.Linear(1, self.d_model)
        self.deck_proj = nn.Linear(self.d_model * 2 + 8, self.d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.n_layers,
            norm=nn.LayerNorm(self.d_model),
            enable_nested_tensor=False,
        )

        self.policy_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.action_dim),
        )
        self.value_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 1),
        )

        # 训练期特权 Oracle Critic（仅接收 oracle_obs 256B 时启用）
        self.oracle_hand_proj = nn.Linear(6, self.d_model)
        self.oracle_scalar_proj = nn.Linear(12, self.d_model)
        self.oracle_head = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )

        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        if self.use_discrete_hand_emb:
            nn.init.normal_(self.hand_cost_emb.weight, std=0.02)
            nn.init.normal_(self.hand_sb_emb.weight, std=0.02)
            nn.init.normal_(self.hand_playable_emb.weight, std=0.02)
            nn.init.normal_(self.mana_emb.weight, std=0.02)

    def config_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "nhead": self.nhead,
            "action_dim": self.action_dim,
            "use_discrete_hand_emb": self.use_discrete_hand_emb,
            "card_id_dropout": float(self.card_id_dropout),
        }

    def _apply_card_id_dropout(self, card_ids: torch.Tensor) -> torch.Tensor:
        """训练期随机遮蔽非零卡牌 ID 为 0（迫使模型同时利用费用/身材/关键词等显式特征，缓解新卡泛化塌缩）。"""
        if not self.training or self.card_id_dropout <= 0.0:
            return card_ids
        keep = (torch.rand(card_ids.shape, device=card_ids.device) >= self.card_id_dropout) | (card_ids == 0)
        return torch.where(keep, card_ids, torch.zeros_like(card_ids))

    def expand_vocab(self, new_vocab_size: int = DEFAULT_VOCAB_SIZE) -> EntityActionNet:
        """向后兼容扩充词表（例如 1024 -> 2048）：完整保留旧索引权重，新槽位初始化为零。"""
        target = int(new_vocab_size)
        if target <= self.vocab_size:
            return self
        old_weight = self.card_emb.weight.detach()
        new_emb = nn.Embedding(target, self.d_model, padding_idx=0).to(
            device=old_weight.device,
            dtype=old_weight.dtype,
        )
        with torch.no_grad():
            new_emb.weight.zero_()
            new_emb.weight[: self.vocab_size].copy_(old_weight)
        self.card_emb = new_emb
        self.vocab_size = target
        return self

    def _masked_card_pool(self, card_ids: torch.Tensor) -> torch.Tensor:
        """对 [B, K] 卡牌索引做非零掩码均值池化，返回 [B, d_model]。"""
        emb = self.card_emb(card_ids)
        non_empty = (card_ids > 0).to(emb.dtype).unsqueeze(-1)
        denom = torch.clamp(non_empty.sum(dim=1), min=1.0)
        return (emb * non_empty).sum(dim=1) / denom

    def _encode_tokens(self, obs_v3: torch.Tensor) -> torch.Tensor:
        bsz = obs_v3.shape[0]
        obs_f = obs_v3.float() * (1.0 / 255.0)

        # 1. CLS/Globals (1 token)
        g_vec = torch.cat(
            [obs_f[:, 0:32], obs_f[:, 288:304], obs_f[:, 816:832], obs_f[:, 978:984]],
            dim=-1,
        )
        choice_src_id = self._apply_card_id_dropout(_decode_u16_le(obs_v3[:, 976:978], self.vocab_size))
        cls_tok = (
            self.cls_token.expand(bsz, 1, -1)
            + self.global_proj(g_vec).unsqueeze(1)
            + self.card_emb(choice_src_id).unsqueeze(1)
            + self.type_emb.weight[0].view(1, 1, -1)
        )
        if self.use_discrete_hand_emb:
            me_mana = obs_v3[:, 6].to(torch.long)
            cls_tok = cls_tok + self.mana_emb(torch.clamp(me_mana, min=0, max=15)).unsqueeze(1)

        # 2. 9xHand: [32, 104) -> (B, 9, 8)
        hand_raw = obs_v3[:, 32:104].view(bsz, 9, 8)
        hand_ids_raw = _decode_u16_le(hand_raw[..., 0:2], self.vocab_size)
        hand_ids = self._apply_card_id_dropout(hand_ids_raw)
        hand_tok = (
            self.card_emb(hand_ids)
            + self.hand_proj(hand_raw[..., 2:8].float() * (1.0 / 255.0))
            + self.type_emb.weight[1].view(1, 1, -1)
        )
        if self.use_discrete_hand_emb:
            hand_cost_raw = hand_raw[..., 2].to(torch.long)
            hand_cost_idx = torch.clamp(hand_cost_raw, min=0, max=24)
            hand_sb_idx = torch.clamp(hand_raw[..., 6].to(torch.long), min=0, max=31)
            hand_non_empty = hand_ids_raw > 0
            hand_playable_idx = (
                hand_non_empty & (hand_cost_raw <= me_mana.unsqueeze(1))
            ).to(torch.long)
            hand_disc = (
                self.hand_cost_emb(hand_cost_idx)
                + self.hand_sb_emb(hand_sb_idx)
                + self.hand_playable_emb(hand_playable_idx)
            )
            hand_tok = hand_tok + hand_disc * hand_non_empty.to(hand_disc.dtype).unsqueeze(-1)

        # 3. 10xBoard: [104, 224) -> (B, 10, 12)
        board_raw = obs_v3[:, 104:224].view(bsz, 10, 12)
        board_ids = self._apply_card_id_dropout(_decode_u16_le(board_raw[..., 0:2], self.vocab_size))
        board_tok = (
            self.card_emb(board_ids)
            + self.board_proj(board_raw[..., 2:12].float() * (1.0 / 255.0))
            + self.type_emb.weight[2].view(1, 1, -1)
        )

        # 4. 16xChoice: [224, 288) -> (B, 16, 4)
        choice_raw = obs_v3[:, 224:288].view(bsz, 16, 4)
        choice_ids = self._apply_card_id_dropout(_decode_u16_le(choice_raw[..., 2:4], self.vocab_size))
        choice_tok = (
            self.card_emb(choice_ids)
            + self.choice_proj(choice_raw[..., 0:2].float() * (1.0 / 255.0))
            + self.type_emb.weight[3].view(1, 1, -1)
        )

        # 5. 10xEmblem: [832, 862) -> (B, 10, 3)
        emb_raw = obs_v3[:, 832:862].view(bsz, 10, 3)
        emb_ids = self._apply_card_id_dropout(_decode_u16_le(emb_raw[..., 0:2], self.vocab_size))
        emb_tok = (
            self.card_emb(emb_ids)
            + self.emblem_proj(emb_raw[..., 2:3].float() * (1.0 / 255.0))
            + self.type_emb.weight[4].view(1, 1, -1)
        )

        # 6. 8xFaith: [862, 886) -> (B, 8, 3)
        faith_raw = obs_v3[:, 862:886].view(bsz, 8, 3)
        faith_ids = self._apply_card_id_dropout(_decode_u16_le(faith_raw[..., 0:2], self.vocab_size))
        faith_tok = (
            self.card_emb(faith_ids)
            + self.faith_proj(faith_raw[..., 2:3].float() * (1.0 / 255.0))
            + self.type_emb.weight[5].view(1, 1, -1)
        )

        # 7. DeckSummary (1 token): remaining deck [896, 976) + recent GY [304, 496) + v1 header counts
        deck_ids = self._apply_card_id_dropout(_decode_u16_le(obs_v3[:, 896:976].view(bsz, 40, 2), self.vocab_size))
        deck_pool = self._masked_card_pool(deck_ids)
        gy_raw = obs_v3[:, 304:496].view(bsz, 64, 3)
        gy_ids = self._apply_card_id_dropout(_decode_u16_le(gy_raw[..., 0:2], self.vocab_size))
        gy_pool = self._masked_card_pool(gy_ids)
        deck_tok = (
            self.deck_proj(torch.cat([deck_pool, gy_pool, obs_f[:, 296:304]], dim=-1)).unsqueeze(1)
            + self.type_emb.weight[6].view(1, 1, -1)
        )

        tokens = torch.cat([cls_tok, hand_tok, board_tok, choice_tok, emb_tok, faith_tok, deck_tok], dim=1)
        return tokens + self.pos_emb

    def _encode_oracle(self, oracle_obs: torch.Tensor, cls_feat: torch.Tensor) -> torch.Tensor:
        bsz = oracle_obs.shape[0]
        opp_hand_raw = oracle_obs[:, 0:72].view(bsz, 9, 8)
        opp_hand_ids = _decode_u16_le(opp_hand_raw[..., 0:2], self.vocab_size)
        opp_hand_feats = self.card_emb(opp_hand_ids) + self.oracle_hand_proj(
            opp_hand_raw[..., 2:8].float() * (1.0 / 255.0)
        )
        opp_hand_mask = (opp_hand_ids > 0).to(opp_hand_feats.dtype).unsqueeze(-1)
        opp_hand_pool = (opp_hand_feats * opp_hand_mask).sum(dim=1) / torch.clamp(opp_hand_mask.sum(dim=1), min=1.0)

        opp_deck_ids = _decode_u16_le(oracle_obs[:, 72:152].view(bsz, 40, 2), self.vocab_size)
        opp_deck_pool = self._masked_card_pool(opp_deck_ids)

        top_cards_ids = _decode_u16_le(oracle_obs[:, 152:164].view(bsz, 6, 2), self.vocab_size)
        top_pool = self._masked_card_pool(top_cards_ids)
        threat_feat = self.oracle_scalar_proj(oracle_obs[:, 164:176].float() * (1.0 / 255.0))

        joined = torch.cat([cls_feat.float(), opp_hand_pool.float(), opp_deck_pool.float(), (top_pool + threat_feat).float()], dim=-1)
        return 0.5 * torch.tanh(self.oracle_head(joined).squeeze(-1))

    def forward(
        self,
        obs_v3: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        oracle_obs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        tokens = self._encode_tokens(obs_v3)
        encoded = self.encoder(tokens)
        # 聚合全局 CLS token 与实体的残差均值特征
        cls_feat = encoded[:, 0, :] + 0.25 * encoded[:, 1:, :].mean(dim=1)

        logits = self.policy_head(cls_feat).float()
        if action_mask is not None:
            mask_bool = action_mask.to(torch.bool)
            logits = torch.where(mask_bool, logits, logits.new_full((), ILLEGAL_LOGIT_FILL))

        value = 0.5 * torch.tanh(self.value_head(cls_feat).float().squeeze(-1))
        oracle_value = self._encode_oracle(oracle_obs, cls_feat) if oracle_obs is not None else None
        return {
            "logits": logits,
            "value": value,
            "oracle_value": oracle_value,
            "features": cls_feat,
        }

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        out_path = Path(path)
        payload: dict[str, Any] = {
            "config": self.config_dict(),
            "model_state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        if extra:
            payload["extra"] = sanitize_checkpoint_value(extra)
        return atomic_torch_save(payload, out_path)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> EntityActionNet:
        payload = safe_torch_load(path, map_location="cpu")
        if not isinstance(payload, dict):
            raise ValueError(f"检查点格式非法（非 dict）: {path}")
        cfg = payload.get("config", {})
        net = cls(
            vocab_size=int(cfg.get("vocab_size", 1024)),
            d_model=int(cfg.get("d_model", 192)),
            n_layers=int(cfg.get("n_layers", 3)),
            nhead=cfg.get("nhead"),
            action_dim=int(cfg.get("action_dim", ACTION_DIM)),
            use_discrete_hand_emb=bool(cfg.get("use_discrete_hand_emb", False)),
            card_id_dropout=float(cfg.get("card_id_dropout", 0.0)),
        )
        state = payload.get("model_state", payload)
        net.load_state_dict(state)
        net.to(device)
        net.eval()
        return net

    def export_onnx(self, path: str | Path, opset_version: int = 17) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}.onnx"
        was_training = self.training
        prev_device = next(self.parameters()).device
        prev_mha_fastpath = torch.backends.mha.get_fastpath_enabled()
        self.cpu()
        self.eval()
        wrapper = _OnnxExportWrapper(self).cpu().eval()
        dummy_obs = torch.zeros((2, OBS_V3_BYTES), dtype=torch.uint8)
        dummy_mask = torch.ones((2, self.action_dim), dtype=torch.bool)
        try:
            torch.backends.mha.set_fastpath_enabled(False)
            with torch.no_grad():
                torch.onnx.export(
                    wrapper,
                    (dummy_obs, dummy_mask),
                    str(tmp_path),
                    export_params=True,
                    opset_version=int(opset_version),
                    do_constant_folding=True,
                    input_names=["obs_v3", "action_mask"],
                    output_names=["value", "logits"],
                    dynamic_axes={
                        "obs_v3": {0: "batch"},
                        "action_mask": {0: "batch"},
                        "value": {0: "batch"},
                        "logits": {0: "batch"},
                    },
                    dynamo=False,
                )
            os.replace(tmp_path, out_path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)
            self.to(prev_device)
            self.train(was_training)
        return out_path


class LocalInferenceEngine:
    """支持 PyTorch (CUDA/CPU) 与 ONNXRuntime 后端的本地高速批量推理引擎。"""

    def __init__(
        self,
        *,
        model: EntityActionNet | None = None,
        ort_session: Any | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if model is None and ort_session is None:
            raise ValueError("必须提供 PyTorch model 或 ONNXRuntime session")
        self._model = model
        self._ort = ort_session
        self._device = torch.device(device)
        self._active_buffers: list[tuple[np.ndarray, np.ndarray, np.ndarray, Any]] = []

    @classmethod
    def from_model(
        cls,
        model: EntityActionNet,
        device: str | torch.device | None = None,
    ) -> LocalInferenceEngine:
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model.to(dev)
        model.eval()
        return cls(model=model, device=dev)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device | None = None,
    ) -> LocalInferenceEngine:
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        net = EntityActionNet.from_checkpoint(path, device=dev)
        return cls(model=net, device=dev)

    @classmethod
    def from_onnx(
        cls,
        path: str | Path,
        providers: list[str] | None = None,
    ) -> LocalInferenceEngine:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(path), providers=providers)
        return cls(ort_session=sess, device="cpu")

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device | None = None,
    ) -> LocalInferenceEngine:
        p = Path(path)
        if p.suffix.lower() == ".onnx":
            return cls.from_onnx(p)
        return cls.from_checkpoint(p, device=device)

    def predict_batch(
        self,
        obs_v3: np.ndarray,
        action_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(obs_v3, dtype=np.uint8)
        if not arr.flags.writeable:
            arr = arr.copy()
        if arr.ndim == 1:
            arr = arr.reshape(-1, OBS_V3_BYTES)
        bsz = arr.shape[0]
        if action_mask is None:
            mask_arr = np.ones((bsz, ACTION_DIM), dtype=np.bool_)
        else:
            mask_arr = np.ascontiguousarray(action_mask, dtype=np.bool_).reshape(bsz, ACTION_DIM)
            if not mask_arr.flags.writeable:
                mask_arr = mask_arr.copy()

        if self._ort is not None:
            vals, logits = self._ort.run(
                ["value", "logits"],
                {"obs_v3": arr, "action_mask": mask_arr},
            )
            return np.asarray(vals, dtype=np.float32), np.asarray(logits, dtype=np.float32)

        assert self._model is not None
        with torch.no_grad():
            obs_t = torch.from_numpy(arr).to(self._device, non_blocking=False)
            mask_t = torch.from_numpy(mask_arr).to(self._device, non_blocking=False)
            out = self._model(obs_t, action_mask=mask_t, oracle_obs=None)
            vals = out["value"].detach().cpu().numpy().astype(np.float32, copy=False)
            logits = out["logits"].detach().cpu().numpy().astype(np.float32, copy=False)
            return vals, logits

    def bind_net_server(
        self,
        max_batch: int = 1024,
        min_rows: int = 64,
        max_wait_us: int = 1500,
    ) -> swb_core.NetServer:
        """创建绑定至本引擎的 swb_core.NetServer（保持底层缓冲强引用以防悬空）。"""
        ensure_bundle_loaded()
        cap = max(1, int(max_batch))
        obs_buf = np.zeros(cap * OBS_V3_BYTES, dtype=np.uint8)
        val_buf = np.zeros(cap, dtype=np.float32)
        logits_buf = np.zeros(cap * ACTION_DIM, dtype=np.float32)

        def _serve_fn(n: int) -> None:
            if n <= 0:
                return
            batch_obs = obs_buf[: n * OBS_V3_BYTES].reshape(n, OBS_V3_BYTES)
            vals, logits = self.predict_batch(batch_obs, action_mask=None)
            val_buf[:n] = vals
            logits_buf[: n * ACTION_DIM] = logits.reshape(-1)

        # 保持缓冲和回调引用存活
        self._active_buffers.append((obs_buf, val_buf, logits_buf, _serve_fn))
        return swb_core.NetServer(
            _serve_fn,
            obs_buf,
            val_buf,
            logits_buf,
            min_rows=int(min_rows),
            max_wait_us=int(max_wait_us),
            obs_size=OBS_V3_BYTES,
        )

    def close(self) -> None:
        self._active_buffers.clear()


def verify_onnx_parity(
    model: EntityActionNet,
    onnx_path: str | Path,
    *,
    num_samples: int = 8,
    max_abs_tol: float = 1e-4,
    min_corr: float = 0.999,
    seed: int = 2026,
) -> dict[str, Any]:
    """严密对拍 PyTorch 权重与导出的 ONNX 模型：校验绝对误差、相关系数与合法动作 Argmax 一致率。"""
    rng = np.random.default_rng(int(seed))
    n = max(2, int(num_samples))
    obs = rng.integers(0, 256, size=(n, OBS_V3_BYTES), dtype=np.uint8)
    mask = np.zeros((n, model.action_dim), dtype=np.bool_)
    for i in range(n):
        legal_cnt = int(rng.integers(2, min(16, model.action_dim)))
        mask[i, rng.choice(model.action_dim, size=legal_cnt, replace=False)] = True

    pt_eng = LocalInferenceEngine.from_model(model, device="cpu")
    ort_eng = LocalInferenceEngine.from_onnx(onnx_path, providers=["CPUExecutionProvider"])
    pt_val, pt_logits = pt_eng.predict_batch(obs, action_mask=mask)
    ort_val, ort_logits = ort_eng.predict_batch(obs, action_mask=mask)

    val_max_diff = float(np.max(np.abs(pt_val - ort_val)))
    legal_pt = pt_logits[mask]
    legal_ort = ort_logits[mask]
    logits_max_diff = float(np.max(np.abs(legal_pt - legal_ort))) if legal_pt.size > 0 else 0.0

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 2 or float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
            return 1.0 if float(np.max(np.abs(a - b))) <= max_abs_tol else 0.0
        return float(np.corrcoef(a.reshape(-1), b.reshape(-1))[0, 1])

    val_corr = _safe_corr(pt_val, ort_val)
    logits_corr = _safe_corr(legal_pt, legal_ort)
    pt_arg = np.argmax(pt_logits, axis=-1)
    ort_arg = np.argmax(ort_logits, axis=-1)
    argmax_parity = float(np.mean(pt_arg == ort_arg))
    passed = bool(
        val_max_diff <= max_abs_tol
        and logits_max_diff <= max_abs_tol
        and val_corr >= min_corr
        and logits_corr >= min_corr
        and argmax_parity >= 1.0
    )
    return {
        "passed": passed,
        "num_samples": n,
        "val_max_diff": val_max_diff,
        "logits_max_diff": logits_max_diff,
        "val_corr": val_corr,
        "logits_corr": logits_corr,
        "argmax_parity": argmax_parity,
        "max_abs_tol": float(max_abs_tol),
        "min_corr": float(min_corr),
    }

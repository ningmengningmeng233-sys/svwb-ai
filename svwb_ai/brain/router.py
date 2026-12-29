"""实战精算模型路由器、双回合混合搜索与全量 0..111 动作中文翻译器。"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from svwb_ai import swb_core
from svwb_ai.brain.mulligan_weights import load_mulligan_weights
from svwb_ai.brain.profiler import OpponentProfiler
from svwb_ai.brain.ward_combat import estimate_board_threat
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import DeckRegistry, _cosine_multiset
from svwb_ai.rl import ensure_bundle_loaded

_LOGGER = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = _REPO_ROOT / "models"
PURE_SEARCH_MODEL_ID = "pure_search"
LEGACY_PURE_SEARCH_MODEL_ID = "heuristic_teacher_fallback"

OBS_V3_BYTES = 1024
ACTION_DIM = 112

# swb-core action-112-v2 固定分段常量（与 vendor/swb-core/src/env.rs 严格对齐）
END_TURN = 0
PLAY_OFFSET = 1
ATTACK_OFFSET = 10
TARGETS_PER_ATTACKER = 6
EVOLVE_OFFSET = 40
CHOICE_OFFSET = 45
GRAVEYARD_PREV_PAGE = 61
GRAVEYARD_NEXT_PAGE = 62
GRAVEYARD_SLOT_OFFSET = 63
MODE_PLAY_OFFSET = 79
MAX_SPECIAL_MODES = 3
SUPER_EVOLVE_OFFSET = 106
USE_EXTRA_PP = 111

_MODE_TYPE_CN: dict[str, str] = {
    "enhance": "增效",
    "accelerate": "激奏",
    "crystallize": "结晶",
    "fusion": "融合",
    "earth_rite": "土之秘术",
    "spellboost": "魔力增幅",
    "necromancy": "唤灵",
    "combo": "连击",
}

# 同体系跨变体平滑兜底分组：优先命中自身已训练模型；自身尚未训练时，允许复用同组已过门禁的兄弟模型
_CROSS_VARIANT_FALLBACK_GROUPS: tuple[tuple[str, ...], ...] = (
    (
        "u_rune_sylva_spell_s11",
        "u_rune_atao_spellboost_s11",
        "u_rune_pure_spellboost_s11",
        "u_rune_water_dragon_sb_s11",
    ),
)


class InferenceEngineLike(Protocol):
    """本地推理引擎最小鸭子类型协议（兼容 LocalInferenceEngine、ONNX 封装与测试桩）。"""

    def predict_batch(
        self,
        obs_v3: np.ndarray,
        action_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def bind_net_server(
        self,
        max_batch: int = 512,
        min_rows: int = 4,
        max_wait_us: int = 300,
    ) -> swb_core.NetServer: ...


class _OnnxInferenceAdapter:
    """无 torch 依赖的纯 ONNXRuntime 轻量推理适配器，规避低内存 Windows 加载 CUDA DLL 抖动。"""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        self._using_cuda = "CUDAExecutionProvider" in avail
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self._using_cuda
            else ["CPUExecutionProvider"]
        )
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        if not self._using_cuda:
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
        self._active_buffers: list[tuple[np.ndarray, np.ndarray, np.ndarray, Any]] = []
        self.callback_errors: int = 0
        self.callback_error_rows: int = 0
        self.callback_nan_rows: int = 0
        self.callback_rows: int = 0
        self.callback_calls: int = 0

    def predict_batch(
        self,
        obs_v3: np.ndarray,
        action_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        arr = np.ascontiguousarray(obs_v3, dtype=np.uint8)
        if arr.ndim == 1:
            arr = arr.reshape(-1, OBS_V3_BYTES)
        bsz = arr.shape[0]
        if action_mask is None:
            mask_arr = np.ones((bsz, ACTION_DIM), dtype=np.bool_)
        else:
            mask_arr = np.ascontiguousarray(action_mask, dtype=np.bool_).reshape(bsz, ACTION_DIM)
        vals, logits = self._sess.run(
            ["value", "logits"],
            {"obs_v3": arr, "action_mask": mask_arr},
        )
        return np.asarray(vals, dtype=np.float32), np.asarray(logits, dtype=np.float32)

    def bind_net_server(
        self,
        max_batch: int = 512,
        min_rows: int = 4,
        max_wait_us: int = 300,
    ) -> swb_core.NetServer:
        cap = max(1, int(max_batch))
        obs_buf = np.zeros(cap * OBS_V3_BYTES, dtype=np.uint8)
        val_buf = np.zeros(cap, dtype=np.float32)
        logits_buf = np.zeros(cap * ACTION_DIM, dtype=np.float32)

        def _serve(n: int) -> None:
            if n <= 0:
                return
            self.callback_calls += 1
            self.callback_rows += int(n)
            try:
                vals, logits = self.predict_batch(obs_buf[: n * OBS_V3_BYTES].reshape(n, OBS_V3_BYTES))
                vals_arr = np.asarray(vals, dtype=np.float32).reshape(n)
                logits_arr = np.asarray(logits, dtype=np.float32).reshape(n, ACTION_DIM)
                bad_mask = (~np.isfinite(vals_arr)) | (~np.isfinite(logits_arr).all(axis=1))
                if np.any(bad_mask):
                    self.callback_nan_rows += int(np.count_nonzero(bad_mask))
                    vals_arr = np.nan_to_num(vals_arr, nan=0.0, posinf=0.0, neginf=0.0)
                    logits_arr = np.nan_to_num(logits_arr, nan=0.0, posinf=0.0, neginf=0.0)
                val_buf[:n] = vals_arr
                logits_buf[: n * ACTION_DIM] = logits_arr.reshape(-1)
            except Exception as exc:
                self.callback_errors += 1
                self.callback_error_rows += int(n)
                val_buf[:n] = 0.0
                logits_buf[: n * ACTION_DIM] = 0.0
                _LOGGER.warning("ONNX NetServer 推理回调异常（n=%d）：%s", n, exc)

        self._active_buffers.append((obs_buf, val_buf, logits_buf, _serve))
        return swb_core.NetServer(
            _serve,
            obs_buf,
            val_buf,
            logits_buf,
            min_rows=int(min_rows),
            max_wait_us=int(max_wait_us),
            obs_size=OBS_V3_BYTES,
        )


@dataclass(frozen=True)
class TurnStepAdvice:
    """单步推荐动作与估值。"""

    action_id: int
    text_cn: str
    q_value: float


@dataclass(frozen=True)
class RouteResolution:
    """路由决议三元组 + 权重版本指纹。"""

    routed_model: str
    candidate_model: str
    fallback_reason: str
    model_version: str


@dataclass
class BrainDecision:
    """精算大脑路由与双回合混合搜索最终输出。"""

    recommended_action: int
    win_prob: float
    is_lethal: bool
    steps_cn: list[TurnStepAdvice]
    routed_model: str
    opp_top_archetypes: list[tuple[str, float]]
    opp_warnings_cn: list[str]
    elapsed_ms: float
    candidate_model: str = ""
    fallback_reason: str = ""
    action_q: dict[int, float] = field(default_factory=dict)


def _card_label(card_id: int | None, norm: CardNormalizer, fallback: str = "目标") -> str:
    if card_id is None:
        return fallback
    return f"【{norm.card_name_cn(int(card_id))}】"


def _describe_safe(game: swb_core.Game, action_id: int) -> dict[str, Any]:
    try:
        raw = swb_core.describe_action(game, int(action_id))
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return {}


def action_to_chinese(
    game: swb_core.Game,
    action_id: int,
    normalizer: CardNormalizer | None = None,
) -> str:
    """将 swb-core action-112-v2 全部 0..111 动作编码翻译为玩家一眼看懂的大白话。"""
    norm = normalizer or CardNormalizer.default()
    aid = int(action_id)
    if aid < 0 or aid >= ACTION_DIM:
        return f"未知动作(#{aid})"

    if aid == END_TURN:
        return "结束回合"
    if aid == USE_EXTRA_PP:
        return "点击【+1 额外能量点】"
    if aid == GRAVEYARD_PREV_PAGE:
        return "墓地选择：上一页"
    if aid == GRAVEYARD_NEXT_PAGE:
        return "墓地选择：下一页"

    desc = _describe_safe(game, aid)
    dtype = desc.get("type")

    # 待选择弹窗（开局换牌 / 指定目标 / 抉择 / 墓地，仅限 45..60 与 63..78 分段）
    if (CHOICE_OFFSET <= aid < GRAVEYARD_PREV_PAGE) or (
        GRAVEYARD_SLOT_OFFSET <= aid < MODE_PLAY_OFFSET
    ):
        opt = desc.get("option") or {}
        label = str(opt.get("label") or "").strip()
        target = opt.get("target") or {}
        prompt = str(desc.get("prompt") or "")
        if "重新抽取" in prompt or str(opt.get("option_id") or "").startswith("mulligan:"):
            return f"开局换牌：{label}" if label else f"开局换牌（方案 #{aid - CHOICE_OFFSET + 1}）"
        if isinstance(target, dict) and target:
            zone = target.get("zone")
            owner_cn = "我方" if target.get("owner") == "self" else "敌方"
            if zone == "leader":
                return f"选择目标：{owner_cn}主战者"
            cid = target.get("card")
            if cid is not None:
                return f"选择{owner_cn}目标{_card_label(int(cid), norm)}"
        if GRAVEYARD_SLOT_OFFSET <= aid < MODE_PLAY_OFFSET:
            slot = aid - GRAVEYARD_SLOT_OFFSET + 1
            return f"从墓地选择第 {slot} 项：{label}" if label else f"从墓地选择第 {slot} 项"
        if label:
            return f"选择：{label}"
        oi = aid - CHOICE_OFFSET + 1
        return f"选择第 {oi} 个选项"

    # 1..9: 普通打出手牌
    if PLAY_OFFSET <= aid < ATTACK_OFFSET:
        hi = aid - PLAY_OFFSET
        cid = desc.get("card")
        if cid is not None:
            return f"打出第 {hi + 1} 张手牌{_card_label(int(cid), norm)}"
        return f"打出第 {hi + 1} 张手牌"

    # 10..39: 攻击（主战者或敌方场上 1..5 格）
    if ATTACK_OFFSET <= aid < EVOLVE_OFFSET:
        rel = aid - ATTACK_OFFSET
        ai = rel // TARGETS_PER_ATTACKER
        ts = rel % TARGETS_PER_ATTACKER
        att_cid = desc.get("attacker")
        att_txt = _card_label(int(att_cid), norm) if att_cid is not None else f"第 {ai + 1} 格随从"
        if ts == 0:
            return f"用{att_txt}攻击敌方主战者"
        tgt = desc.get("target") or {}
        tgt_cid = tgt.get("card") if isinstance(tgt, dict) else None
        if tgt_cid is not None:
            return f"用{att_txt}攻击敌方第 {ts} 格{_card_label(int(tgt_cid), norm)}"
        return f"用{att_txt}攻击敌方第 {ts} 格随从"

    # 40..44: 进化 / 启动护符
    if EVOLVE_OFFSET <= aid < CHOICE_OFFSET:
        bi = aid - EVOLVE_OFFSET
        cid = desc.get("card")
        card_txt = _card_label(int(cid), norm) if cid is not None else f"第 {bi + 1} 格"
        if dtype == "activate":
            return f"启动场上第 {bi + 1} 格护符{card_txt}"
        return f"进化场上第 {bi + 1} 格{card_txt}"

    # 79..105: 特殊模式打出手牌（增效 / 激奏 / 结晶 / 融合）
    if MODE_PLAY_OFFSET <= aid < SUPER_EVOLVE_OFFSET:
        rel = aid - MODE_PLAY_OFFSET
        hi = rel // MAX_SPECIAL_MODES
        mode_slot = rel % MAX_SPECIAL_MODES
        cid = desc.get("card")
        card_txt = _card_label(int(cid), norm) if cid is not None else f"第 {hi + 1} 张手牌"
        mode_tag = f"特殊模式#{mode_slot + 1}"
        # 尝试从 live_view 提取融合/增效模式中文标签
        try:
            view = json.loads(swb_core.live_view(game, game.decision_player))
            hand = (view.get("me") or {}).get("hand") or []
            if 0 <= hi < len(hand) and isinstance(hand[hi], dict):
                # 兜底检查牌名与可用模式
                pass
        except Exception:
            pass
        return f"以{mode_tag}打出第 {hi + 1} 张手牌{card_txt}"

    # 106..110: 超进化
    if SUPER_EVOLVE_OFFSET <= aid < USE_EXTRA_PP:
        bi = aid - SUPER_EVOLVE_OFFSET
        cid = desc.get("card")
        card_txt = _card_label(int(cid), norm) if cid is not None else f"第 {bi + 1} 格"
        return f"超进化场上第 {bi + 1} 格{card_txt}"

    return f"执行动作(#{aid})"


def _q_to_win_prob(q_val: float, is_lethal: bool = False) -> float:
    if is_lethal:
        return 1.0
    if not math.isfinite(q_val):
        return 0.5
    # Teacher/Net 价值输出主区间在 [-0.5, 0.5]（终局 ±1.0），用温和 Logistic 映射为直观胜率
    clamped = max(-3.0, min(3.0, float(q_val)))
    prob = 1.0 / (1.0 + math.exp(-4.0 * clamped))
    return float(max(0.01, min(0.99, prob)))


def _extract_opp_state_hints(game: swb_core.Game) -> tuple[int, int, dict[str, Any] | None]:
    """仅读取对手公开可见的 max_pp、暗手张数与公开 live_view，绝不偷看未知手牌 ID。"""
    try:
        me = game.decision_player
        view = json.loads(swb_core.live_view(game, me))
        opp = view.get("opp") or {}
        return int(opp.get("max_pp", 0)), int(opp.get("hand_hidden", 0)), view
    except Exception:
        return 0, 0, None


def _is_proven_all_lethal(an: Mapping[str, Any]) -> bool:
    """严格判定是否全部模拟世界均已证明斩杀（部分世界斩杀绝不报必胜）。"""
    if an.get("all_lethal") is True:
        return True
    if "all_lethal" in an and not an.get("all_lethal"):
        return False
    worlds = int(an.get("worlds", 0) or 0)
    lethal_worlds = int(an.get("lethal_worlds", 0) or 0)
    return worlds > 0 and lethal_worlds >= worlds


def _append_fallback_reason(existing: str, tag: str) -> str:
    """无损拼接多项降级/提示原因，避免覆盖既有路由降级信息。"""
    if not tag:
        return existing
    if not existing:
        return tag
    parts = [p.strip() for p in existing.split(";") if p.strip()]
    if tag in parts:
        return existing
    return f"{existing};{tag}"


def _deck_id_format(deck_id: str) -> str:
    """推断模型/构筑 ID 所属赛制（r_* / arena_s11_* 为指定 rotation_s11，其余为无限制 unlimited）。"""
    if deck_id.startswith(("r_", "arena_s11_")):
        return "rotation_s11"
    return "unlimited"


class _MonitoredEngineProxy:
    """包装任意推理引擎的回调异常与 NaN 清洗监控器（兼容旧 swb_core.pyd 无 NetServer.stats 场景）。"""

    def __init__(self, model_id: str, inner: InferenceEngineLike) -> None:
        self.model_id = model_id
        self.inner = inner
        self.errors: int = 0
        self.error_rows: int = 0
        self.nan_rows: int = 0
        self.total_rows: int = 0
        self.total_calls: int = 0
        self._active_buffers: list[tuple[np.ndarray, np.ndarray, np.ndarray, Any]] = []

    def predict_batch(
        self,
        obs_v3: np.ndarray,
        action_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.inner.predict_batch(obs_v3, action_mask)

    def bind_net_server(
        self,
        max_batch: int = 512,
        min_rows: int = 4,
        max_wait_us: int = 300,
    ) -> swb_core.NetServer:
        cap = max(1, int(max_batch))
        obs_buf = np.zeros(cap * OBS_V3_BYTES, dtype=np.uint8)
        val_buf = np.zeros(cap, dtype=np.float32)
        logits_buf = np.zeros(cap * ACTION_DIM, dtype=np.float32)

        def _serve(n: int) -> None:
            if n <= 0:
                return
            self.total_calls += 1
            self.total_rows += int(n)
            try:
                batch_obs = obs_buf[: n * OBS_V3_BYTES].reshape(n, OBS_V3_BYTES)
                vals, logits = self.inner.predict_batch(batch_obs)
                vals_arr = np.asarray(vals, dtype=np.float32).reshape(n)
                logits_arr = np.asarray(logits, dtype=np.float32).reshape(n, ACTION_DIM)
                bad_mask = (~np.isfinite(vals_arr)) | (~np.isfinite(logits_arr).all(axis=1))
                if np.any(bad_mask):
                    self.nan_rows += int(np.count_nonzero(bad_mask))
                    vals_arr = np.nan_to_num(vals_arr, nan=0.0, posinf=0.0, neginf=0.0)
                    logits_arr = np.nan_to_num(logits_arr, nan=0.0, posinf=0.0, neginf=0.0)
                val_buf[:n] = vals_arr
                logits_buf[: n * ACTION_DIM] = logits_arr.reshape(-1)
            except Exception as exc:
                self.errors += 1
                self.error_rows += int(n)
                val_buf[:n] = 0.0
                logits_buf[: n * ACTION_DIM] = 0.0
                _LOGGER.warning("模型 %s 推理回调异常（n=%d）：%s", self.model_id, n, exc)

        self._active_buffers.append((obs_buf, val_buf, logits_buf, _serve))
        return swb_core.NetServer(
            _serve,
            obs_buf,
            val_buf,
            logits_buf,
            min_rows=int(min_rows),
            max_wait_us=int(max_wait_us),
            obs_size=OBS_V3_BYTES,
        )


class BrainRouter:
    """弹性模型路由器 + 贝叶斯对手画像 + <=1.5s 双回合混合搜索大脑。"""

    def __init__(
        self,
        registry: DeckRegistry | None = None,
        normalizer: CardNormalizer | None = None,
        profiler: OpponentProfiler | None = None,
        models_dir: Path | str | None = None,
        model_engines: dict[str, InferenceEngineLike] | None = None,
        ace_similarity_threshold: float = 0.75,
        threads: int = 4,
        seed: int = 2026,
        opponent_pool: str = "all",
        high_strength: bool = False,
    ) -> None:
        ensure_bundle_loaded()
        self._norm = normalizer or CardNormalizer.default()
        self._reg = registry or DeckRegistry.default()
        self._opponent_pool = str(opponent_pool or "all")
        self._high_strength = bool(high_strength)
        self._profiler = profiler or OpponentProfiler(
            registry=self._reg,
            normalizer=self._norm,
            opponent_pool=self._opponent_pool,
        )
        self._models_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
        self._ace_threshold = float(ace_similarity_threshold)
        self._threads = max(1, int(threads))
        self._seed = int(seed)

        self._has_initial_injected_engines = bool(model_engines)
        self._injected_engines: set[str] = set((model_engines or {}).keys())
        self._engines: dict[str, InferenceEngineLike] = dict(model_engines or {})
        self._monitored_proxies: dict[str, _MonitoredEngineProxy] = {}
        self._net_servers: dict[str, swb_core.NetServer] = {}
        self._unhealthy_models: set[str] = set()
        self._unhealthy_reasons: dict[str, str] = {}
        self._consecutive_net_failures: dict[str, int] = {}
        self._consecutive_nan_strikes: dict[str, int] = {}
        self._teacher_cache: dict[tuple[str, str, int, int, bool, bool, bool], swb_core.Teacher] = {}
        self._plan_cache: dict[
            tuple[str, str, str, tuple[int, int, bool, bool], bytes],
            tuple[float, bool, list[TurnStepAdvice]],
        ] = {}
        self._model_file_cache: dict[str, Path | None] = {}
        self._blend_cache: dict[str, tuple[float, int]] = {}
        self._warned_missing_belief_classes: bool = False
        self._game_epoch: int = 0
        self._game_id: str = "game-0"
        self._last_turn: int | None = None

        # 专用 1 线程急速斩杀探针，避免冷启动线程池抖动并把斩杀响应压在几毫秒内
        self._lethal_probe = swb_core.Teacher(
            worlds=1,
            beam=16,
            reply=False,
            threads=1,
            seed=self._seed,
        )
        self._fast_lethal_teacher = swb_core.Teacher(
            worlds=2,
            beam=16,
            reply=False,
            threads=1,
            seed=self._seed,
        )
        self._bind_teacher_belief(self._fast_lethal_teacher)

    def reset_game(self, game_id: str | None = None) -> None:
        """切换新对局时重置跨局连招缓存与回合游标，杜绝新局复用旧局残留建议。"""
        self._game_epoch += 1
        self._game_id = str(game_id) if game_id is not None else f"game-{self._game_epoch}"
        self._plan_cache.clear()
        self._last_turn = None

    def refresh_beliefs(self) -> None:
        """当卡组注册表或对手池更新时清空 Teacher 缓存并重新绑定全职业信念。"""
        self._teacher_cache.clear()
        self._warned_missing_belief_classes = False
        self._bind_teacher_belief(self._fast_lethal_teacher)

    def _pure_search_label(self, fallback_reason: str = "") -> str:
        if self._has_initial_injected_engines and fallback_reason == "no_trained_model":
            return LEGACY_PURE_SEARCH_MODEL_ID
        return PURE_SEARCH_MODEL_ID

    def register_model(self, model_id: str, engine: InferenceEngineLike) -> None:
        """动态注册推理引擎并清理旧缓存。"""
        self._injected_engines.add(model_id)
        self._engines[model_id] = engine
        self._unhealthy_models.discard(model_id)
        self._unhealthy_reasons.pop(model_id, None)
        self._consecutive_net_failures.pop(model_id, None)
        self._consecutive_nan_strikes.pop(model_id, None)
        self._evict_model_runtime(model_id)

    def _evict_model_runtime(self, model_id: str) -> None:
        self._monitored_proxies.pop(model_id, None)
        self._net_servers.pop(model_id, None)
        self._blend_cache.pop(model_id, None)
        self._model_file_cache.pop(model_id, None)
        stale = [k for k in self._teacher_cache if k[0] == model_id]
        for k in stale:
            self._teacher_cache.pop(k, None)
        stale_plans = [k for k in self._plan_cache if k[1] == model_id]
        for k in stale_plans:
            self._plan_cache.pop(k, None)

    def _find_model_file(self, model_id: str) -> Path | None:
        cached = self._model_file_cache.get(model_id)
        if cached is not None and cached.is_file():
            return cached
        self._model_file_cache.pop(model_id, None)
        if not self._models_dir.is_dir():
            return None
        sub = self._models_dir / model_id
        candidates = [
            sub / "model.onnx",
            sub / "stage_b.onnx",
            sub / "model.pt",
            sub / "stage_b.pt",
            sub / "stage_a.pt",
            self._models_dir / f"{model_id}.onnx",
            self._models_dir / f"{model_id}.pt",
        ]
        found: Path | None = None
        for cand in candidates:
            if cand.is_file():
                found = cand
                break
        if found is not None:
            self._model_file_cache[model_id] = found
        return found

    def _model_version_tag(self, model_id: str) -> str:
        if model_id in self._injected_engines:
            return f"injected:{id(self._engines.get(model_id))}"
        p = self._find_model_file(model_id)
        if p is None:
            return "none"
        try:
            st = p.stat()
            return f"{p.name}:{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            return p.name

    def _check_model_admission(
        self,
        model_id: str,
        *,
        allow_missing_deck_id: bool = False,
    ) -> tuple[bool, str]:
        """严格准入复核：每次解析均实时核查报告存在性、JSON 合法性、passed===True、权重存在与 deck_id 一致性。"""
        if model_id in self._unhealthy_models:
            return False, self._unhealthy_reasons.get(model_id, f"net_callback_failed:{model_id}")

        rep_path = self._models_dir / model_id / "eval_report.json"
        is_injected = model_id in self._injected_engines

        if is_injected and not rep_path.is_file():
            return True, ""

        model_file = self._find_model_file(model_id)
        if model_file is None and not is_injected:
            if model_id in self._engines or model_id in self._net_servers:
                self._engines.pop(model_id, None)
                self._evict_model_runtime(model_id)
            return False, f"missing_weights:{model_id}"

        if not rep_path.is_file():
            if not is_injected and (model_id in self._engines or model_id in self._net_servers):
                self._engines.pop(model_id, None)
                self._evict_model_runtime(model_id)
            return False, f"missing_eval_report:{model_id}"

        try:
            raw = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:
            if not is_injected:
                self._engines.pop(model_id, None)
                self._evict_model_runtime(model_id)
            return False, f"invalid_eval_report:{model_id}"

        if not isinstance(raw, dict):
            if not is_injected:
                self._engines.pop(model_id, None)
                self._evict_model_runtime(model_id)
            return False, f"invalid_eval_report:{model_id}"

        rep_deck_id = raw.get("deck_id")
        if rep_deck_id is None or not str(rep_deck_id).strip():
            if not is_injected and not allow_missing_deck_id:
                self._engines.pop(model_id, None)
                self._evict_model_runtime(model_id)
                return False, f"missing_deck_id:{model_id}"
        elif str(rep_deck_id).strip() != model_id:
            if not is_injected:
                self._engines.pop(model_id, None)
                self._evict_model_runtime(model_id)
            return False, f"deck_id_mismatch:{model_id}!={rep_deck_id}"

        if raw.get("passed") is not True:
            if not is_injected:
                self._engines.pop(model_id, None)
                self._evict_model_runtime(model_id)
            return False, f"gate_failed:{model_id}"

        return True, ""

    def _model_format(self, model_id: str) -> str:
        rep_path = self._models_dir / model_id / "eval_report.json"
        if rep_path.is_file():
            try:
                raw = json.loads(rep_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    pool = str((raw.get("details") or {}).get("opponent_pool") or "").strip().lower()
                    if pool in ("rotation_s11", "unlimited"):
                        return pool
            except Exception:
                pass
        return _deck_id_format(model_id)

    def _infer_query_format(
        self,
        cls_id: int,
        norm_cards: list[int],
        matched_ace_id: str | None,
    ) -> str | None:
        if self._opponent_pool in ("rotation_s11", "unlimited"):
            return self._opponent_pool
        if matched_ace_id is not None:
            return _deck_id_format(matched_ace_id)
        # 若含有已退环境卡包（102..106 -> card_set_id 10002..10006），明确归为无限制
        for cid in norm_cards:
            info = self._norm.card_info(cid)
            if info is not None:
                set_id = int(info.get("card_set_id", 0))
                if 10002 <= set_id <= 10006:
                    return "unlimited"
        return None

    def available_models(self) -> list[str]:
        """列出当前已通过准入（或显式注入）的可挂载专精模型 ID。"""
        candidates = set(self._injected_engines)
        if self._models_dir.is_dir():
            for ace_id in self._reg.ace_decks():
                if self._find_model_file(ace_id) is not None:
                    candidates.add(ace_id)
            for spec in self._reg.meta_archetypes():
                if self._find_model_file(spec.id) is not None:
                    candidates.add(spec.id)
        return sorted(mid for mid in candidates if self._check_model_admission(mid)[0])

    def _has_any_eval_report_on_disk(self) -> bool:
        if not self._models_dir.is_dir():
            return False
        try:
            return any(self._models_dir.glob("*/eval_report.json"))
        except OSError:
            return False

    def _evaluate_route_candidates(
        self,
        my_class: int,
        my_deck_cards: list[int],
        *,
        allow_reportless_match_only: bool = False,
        allow_missing_deck_id: bool = False,
    ) -> tuple[str | None, str, str]:
        """先按（同职业 + 同赛制 + 严格准入通过）过滤候选，再计算余弦相似度与同赛制兄弟兜底。

        返回 `(admitted_model_id, rejected_candidate_id, fallback_reason)`。
        """
        cls_id = int(my_class)
        norm_cards = [
            self._norm.to_base_id(int(c), fallback_class_id=cls_id)[0]
            for c in my_deck_cards
        ]
        matched_ace_id, _ = self._reg.match_ace_archetype(
            cls_id,
            norm_cards,
            threshold=self._ace_threshold,
        )
        query_fmt = self._infer_query_format(cls_id, norm_cards, matched_ace_id)

        candidates = list(self._reg.ace_decks().values()) + list(self._reg.meta_archetypes())
        spec_by_id: dict[str, Any] = {}
        unique_specs = []
        for spec in candidates:
            if spec.id not in spec_by_id:
                spec_by_id[spec.id] = spec
                unique_specs.append(spec)

        def _format_compatible(cand_id: str) -> bool:
            if query_fmt is None:
                return True
            return self._model_format(cand_id) == query_fmt

        def _candidate_admitted(cand_id: str) -> tuple[bool, str]:
            ok, reason = self._check_model_admission(
                cand_id,
                allow_missing_deck_id=allow_missing_deck_id,
            )
            if ok:
                return True, ""
            if (
                allow_reportless_match_only
                and reason.startswith("missing_eval_report:")
                and self._find_model_file(cand_id) is not None
            ):
                return True, ""
            return False, reason

        best_id: str | None = None
        best_sim = -1.0
        best_rejected_id = ""
        best_rejected_sim = -1.0
        best_rejected_reason = ""

        # 1. 先过滤（同职业 + 赛制兼容 + 权重存在 + 准入通过），再按余弦相似度挑最优模型
        for spec in unique_specs:
            if spec.class_id != cls_id:
                continue
            has_artifact = (
                spec.id in self._injected_engines
                or self._find_model_file(spec.id) is not None
                or (self._models_dir / spec.id / "eval_report.json").is_file()
            )
            if not has_artifact:
                continue
            sim = _cosine_multiset(norm_cards, spec.cards)
            if sim < self._ace_threshold:
                continue
            if not _format_compatible(spec.id):
                if sim > best_rejected_sim:
                    best_rejected_sim = sim
                    best_rejected_id = spec.id
                    best_rejected_reason = f"format_mismatch:{spec.id}"
                continue
            admitted, reason = _candidate_admitted(spec.id)
            if admitted:
                # 若同分或极接近时，精确命中自身 Ace 优先
                effective_sim = sim + (1e-6 if spec.id == matched_ace_id else 0.0)
                if effective_sim > best_sim:
                    best_sim = effective_sim
                    best_id = spec.id
            else:
                if sim > best_rejected_sim:
                    best_rejected_sim = sim
                    best_rejected_id = spec.id
                    best_rejected_reason = reason

        if best_id is not None:
            return best_id, best_rejected_id, ""

        # 2. 同赛制跨变体兄弟模型兜底（绝不允许跨赛制借模型，也绝不被未过门禁候选阻断）
        if matched_ace_id is not None:
            ace_fmt = _deck_id_format(matched_ace_id)
            for group in _CROSS_VARIANT_FALLBACK_GROUPS:
                if matched_ace_id not in group:
                    continue
                sib_best_id: str | None = None
                sib_best_sim = -1.0
                for sib_id in group:
                    if sib_id == matched_ace_id:
                        continue
                    sib_spec = spec_by_id.get(sib_id)
                    if sib_spec is None or sib_spec.class_id != cls_id:
                        continue
                    if _deck_id_format(sib_id) != ace_fmt or not _format_compatible(sib_id):
                        continue
                    admitted, reason = _candidate_admitted(sib_id)
                    if not admitted:
                        if not best_rejected_id and (
                            self._find_model_file(sib_id) is not None
                            or (self._models_dir / sib_id / "eval_report.json").is_file()
                        ):
                            best_rejected_id = sib_id
                            best_rejected_reason = reason
                        continue
                    sim = _cosine_multiset(norm_cards, sib_spec.cards)
                    if sim > sib_best_sim:
                        sib_best_sim = sim
                        sib_best_id = sib_id
                if sib_best_id is not None:
                    return sib_best_id, best_rejected_id, ""

        if best_rejected_id:
            return None, best_rejected_id, best_rejected_reason
        return None, (matched_ace_id or ""), "no_trained_model"

    def _match_trained_model_id(
        self,
        my_class: int,
        my_deck_cards: list[int],
        *,
        require_eval_report: bool | None = None,
    ) -> str | None:
        """在已通过准入的同职业、同赛制模型中寻找余弦相似度最高的专精模型。"""
        if require_eval_report is None:
            allow_reportless = not self._has_any_eval_report_on_disk()
        else:
            allow_reportless = not bool(require_eval_report)
        matched, _cand, _reason = self._evaluate_route_candidates(
            my_class,
            my_deck_cards,
            allow_reportless_match_only=allow_reportless,
            allow_missing_deck_id=True,
        )
        return matched

    def _bind_monitored_server(
        self,
        model_id: str,
        engine: InferenceEngineLike,
    ) -> swb_core.NetServer:
        if isinstance(engine, _OnnxInferenceAdapter):
            return engine.bind_net_server(max_batch=512, min_rows=4, max_wait_us=300)
        proxy = _MonitoredEngineProxy(model_id, engine)
        self._monitored_proxies[model_id] = proxy
        return proxy.bind_net_server(max_batch=512, min_rows=4, max_wait_us=300)

    def _callback_error_snapshot(self, model_id: str, srv: swb_core.NetServer | None) -> tuple[int, int, int, int]:
        """汇总 Rust NetServer.stats() 与 Python 监控层回调错误/NaN 行/总行数/调用次计数（兼容旧 swb_core.pyd）。"""
        py_err = 0
        py_nan = 0
        py_rows = 0
        py_calls = 0
        eng = self._engines.get(model_id)
        if isinstance(eng, _OnnxInferenceAdapter):
            py_err += int(getattr(eng, "callback_errors", 0))
            py_nan += int(getattr(eng, "callback_nan_rows", 0))
            py_rows += int(getattr(eng, "callback_rows", 0))
            py_calls += int(getattr(eng, "callback_calls", 0))
        proxy = self._monitored_proxies.get(model_id)
        if proxy is not None:
            py_err += int(proxy.errors)
            py_nan += int(proxy.nan_rows)
            py_rows += int(proxy.total_rows)
            py_calls += int(proxy.total_calls)

        rust_err = 0
        rust_nan = 0
        rust_rows = 0
        rust_calls = 0
        if srv is not None:
            stats_fn = getattr(srv, "stats", None)
            if callable(stats_fn):
                try:
                    st = stats_fn()
                    if isinstance(st, Mapping):
                        rust_err = int(st.get("errors", 0) or 0)
                        rust_nan = int(st.get("nan_rows", 0) or 0)
                        rust_rows = int(st.get("rows", 0) or 0)
                        rust_calls = int(st.get("calls", 0) or 0)
                except Exception:
                    pass
        return (
            max(py_err, rust_err),
            max(py_nan, rust_nan),
            max(py_rows, rust_rows),
            max(py_calls, rust_calls),
        )

    def _resolve_route(
        self,
        my_class: int,
        my_deck_cards: list[int],
    ) -> tuple[RouteResolution, swb_core.NetServer | None]:
        """解析实际执行模型、最佳候选与降级原因；无合格报告或加载失败时一律返回纯搜索实际执行者。"""
        model_id, rejected_cand, reason = self._evaluate_route_candidates(
            my_class,
            my_deck_cards,
            allow_reportless_match_only=False,
        )
        if model_id is None:
            fb_label = self._pure_search_label(reason)
            return (
                RouteResolution(
                    routed_model=fb_label,
                    candidate_model=rejected_cand,
                    fallback_reason=reason,
                    model_version="pure_search",
                ),
                None,
            )

        # 实时复核准入（防止运行期报告被撤销或改成 passed=false 后旧 _engines/_net_servers 缓存绕过校验）
        ok, adm_reason = self._check_model_admission(model_id)
        if not ok:
            fb_label = self._pure_search_label(adm_reason)
            return (
                RouteResolution(
                    routed_model=fb_label,
                    candidate_model=model_id,
                    fallback_reason=adm_reason,
                    model_version="pure_search",
                ),
                None,
            )

        ver = self._model_version_tag(model_id)
        if model_id in self._net_servers:
            return (
                RouteResolution(
                    routed_model=model_id,
                    candidate_model=model_id,
                    fallback_reason="",
                    model_version=ver,
                ),
                self._net_servers[model_id],
            )

        engine = self._engines.get(model_id)
        if engine is None:
            model_path = self._find_model_file(model_id)
            if model_path is None:
                miss_reason = f"missing_weights:{model_id}"
                return (
                    RouteResolution(
                        routed_model=self._pure_search_label(miss_reason),
                        candidate_model=model_id,
                        fallback_reason=miss_reason,
                        model_version="pure_search",
                    ),
                    None,
                )
            try:
                if model_path.suffix.lower() == ".onnx":
                    engine = _OnnxInferenceAdapter(model_path)
                else:
                    # 仅在确需加载 .pt 检查点时才延迟导入 torch
                    from svwb_ai.rl.model import LocalInferenceEngine

                    engine = LocalInferenceEngine.load(model_path, device="cpu")
                self._engines[model_id] = engine
            except Exception as exc:
                _LOGGER.warning("加载专精模型 %s (%s) 失败，自动平滑降级为纯搜索：%s", model_id, model_path, exc)
                load_reason = f"load_failed:{model_id}"
                return (
                    RouteResolution(
                        routed_model=self._pure_search_label(load_reason),
                        candidate_model=model_id,
                        fallback_reason=load_reason,
                        model_version="pure_search",
                    ),
                    None,
                )

        try:
            srv = self._bind_monitored_server(model_id, engine)
            self._net_servers[model_id] = srv
            return (
                RouteResolution(
                    routed_model=model_id,
                    candidate_model=model_id,
                    fallback_reason="",
                    model_version=ver,
                ),
                srv,
            )
        except Exception as exc:
            _LOGGER.warning("绑定模型 %s NetServer 失败，自动平滑降级为纯搜索：%s", model_id, exc)
            bind_reason = f"bind_failed:{model_id}"
            return (
                RouteResolution(
                    routed_model=self._pure_search_label(bind_reason),
                    candidate_model=model_id,
                    fallback_reason=bind_reason,
                    model_version="pure_search",
                ),
                None,
            )

    def _resolve_model(
        self,
        my_class: int,
        my_deck_cards: list[int],
    ) -> tuple[str, swb_core.NetServer | None]:
        route, srv = self._resolve_route(my_class, my_deck_cards)
        return route.routed_model, srv

    def _detect_inflection_tier(
        self,
        game: swb_core.Game,
        legal_count: int,
        live_view_dict: Mapping[str, Any] | None,
    ) -> str:
        """Cost Guard 高价值拐点探测器：识别进化/抉择/低血/强场面交火等关键拐点以分配更深搜索预算。"""
        try:
            obs = np.frombuffer(game.observation_v3(game.decision_player), dtype=np.uint8)
            phase = int(obs[1])
            my_hp = int(obs[4])
            opp_hp = int(obs[5])
            turn = int(obs[0])
            me_evo = int(obs[9]) + int(obs[10])
        except Exception:
            return "normal"

        if phase == 2 or my_hp <= 12 or opp_hp <= 12:
            return "inflection"

        if isinstance(live_view_dict, Mapping):
            threat = estimate_board_threat(live_view_dict)
            if (
                threat["opp_board_lethal_threat"]
                or threat["my_board_lethal"]
                or threat["opp_board_counter_damage"] >= 8
                or (me_evo > 0 and turn >= 4 and (threat["opp_ward_count"] > 0 or legal_count >= 10))
            ):
                return "inflection"

        if turn <= 2 and legal_count <= 3 and my_hp >= 18 and opp_hp >= 18:
            return "trivial"
        return "normal"

    def _select_budget(
        self,
        time_budget_ms: int,
        legal_count: int,
        has_net: bool,
        *,
        is_mulligan: bool = False,
        inflection_tier: str = "normal",
    ) -> tuple[int, int, bool]:
        """根据剩余预算、开局换牌与 Cost Guard 拐点级别自适应缩放，确保模型在 CPU 下稳控延迟且关键回合深搜。"""
        budget = max(200, int(time_budget_ms))
        if is_mulligan:
            if has_net:
                return (2, 6, False) if budget <= 700 else (3, 8, False)
            return (4, 8, False) if budget <= 700 else (6, 10, False)
        if inflection_tier == "trivial" and budget <= 1500:
            return (3, 8, False) if has_net else (4, 10, False)
        if has_net:
            if budget <= 650:
                w, b, r = 3, 8, False
            elif budget <= 1150:
                w, b, r = 4, 10, True
            elif budget <= 1450:
                w, b, r = (4, 10, True) if legal_count >= 10 else (5, 10, True)
            else:
                w, b, r = 6, 12, True
            if inflection_tier == "inflection" and budget >= 900:
                return min(8, w + 2), min(16, b + 4), True
            return w, b, r
        if budget <= 500:
            w, b, r = 6, 12, False
        elif budget <= 950:
            w, b, r = 6, 12, True
        elif budget <= 1350:
            w, b, r = (6, 12, True) if legal_count >= 12 else (8, 16, True)
        elif legal_count >= 16:
            w, b, r = 8, 14, True
        else:
            w, b, r = 10, 20, True
        if inflection_tier == "inflection" and budget >= 900:
            return min(12, w + 2), min(24, b + 4), True
        return w, b, r

    def _model_gate_failed(self, model_id: str) -> bool:
        """无报告、报告损坏、deck_id 不匹配、权重缺失或 passed!=True 一律判定未通过准入。"""
        ok, _reason = self._check_model_admission(model_id)
        return not ok

    def _model_net_blend(self, routed_model: str) -> tuple[float, int]:
        """按 eval_report.json 实测门禁状态与测试口径对齐融合权重，不截断关键合法招法。"""
        if routed_model in self._blend_cache:
            return self._blend_cache[routed_model]
        res = (0.35, 12)
        rep_path = self._models_dir / routed_model / "eval_report.json"
        if rep_path.is_file():
            try:
                raw = json.loads(rep_path.read_text(encoding="utf-8"))
                details = raw.get("details") or {}
                if raw.get("passed") is True:
                    alpha = float(details.get("crn_net_alpha", 0.35))
                    prior_k = int(details.get("crn_net_prior_k", 12))
                    # 实战若未指定 prior_k 或指定 0，保留 12 防止极端 25+ 动作局面超时，同时覆盖全部常见招法
                    res = (alpha, 12 if prior_k == 0 else prior_k)
                else:
                    res = (0.20, 12)
            except Exception:
                pass
        self._blend_cache[routed_model] = res
        return res

    def _bind_teacher_belief(self, teacher: swb_core.Teacher, *, uncertain_opp_class: bool = False) -> bool:
        """为 Teacher 绑定信念：职业确定时一次绑定 1..7 全职业 Arch 后验；职业未明时绑定全职业+中立均匀 Pool，绝不锁死错猜职业。"""
        if uncertain_opp_class:
            uncertain_pool = self._profiler.uncertain_pool_belief_all_classes()
            if uncertain_pool:
                try:
                    teacher.set_belief("pool", uncertain_pool)
                    return True
                except Exception as exc:
                    _LOGGER.warning("设置 Teacher 多职业未明均匀 pool 信念失败，尝试标准 pool 回退：%s", exc)
        missing_cls = self._profiler.missing_pool_classes
        if missing_cls and not self._warned_missing_belief_classes:
            self._warned_missing_belief_classes = True
            _LOGGER.warning(
                "当前对手池 (%s) 缺失职业 %s 原型，已启用本职业+中立卡池信念兜底",
                self._opponent_pool,
                sorted(missing_cls),
            )
        all_arch = self._profiler.arch_belief_all_classes(include_pool_fallback=True)
        if all_arch:
            try:
                teacher.set_belief("arch", all_arch)
                return True
            except Exception as exc:
                _LOGGER.warning("设置 Teacher 全职业 arch 信念失败，尝试显式回退至 pool 信念：%s", exc)
        pool_all = self._profiler.pool_belief_all_classes()
        if pool_all:
            try:
                teacher.set_belief("pool", pool_all)
                _LOGGER.warning("Teacher 已降级为全职业 pool 信念（避免静默退回 Oracle 白板占位卡）")
                return True
            except Exception as exc:
                _LOGGER.warning("设置 Teacher 全职业 pool 兜底信念失败：%s", exc)
        return False

    def _get_teacher(
        self,
        routed_model: str,
        net_server: swb_core.NetServer | None,
        worlds: int,
        beam: int,
        reply: bool,
        opp_class: int,
        *,
        full_depth: bool = False,
        model_version: str = "",
        uncertain_opp_class: bool = False,
        deck_hint: str | None = None,
    ) -> swb_core.Teacher:
        del opp_class  # 全职业信念已在创建时一次性绑定，不再按单职业覆盖整表
        use_full = bool(full_depth or self._high_strength)
        use_uncertain = bool(uncertain_opp_class)
        ver = model_version or self._model_version_tag(routed_model)
        resolved_hint = (
            deck_hint
            if deck_hint and deck_hint not in (PURE_SEARCH_MODEL_ID, LEGACY_PURE_SEARCH_MODEL_ID)
            else (routed_model if routed_model not in (PURE_SEARCH_MODEL_ID, LEGACY_PURE_SEARCH_MODEL_ID) else None)
        )
        key = (routed_model, ver, worlds, beam, reply, use_full, use_uncertain, resolved_hint or "")
        teacher = self._teacher_cache.get(key)
        if teacher is None:
            has_net = net_server is not None
            if use_full:
                # 竞技满血模式（SV AiRENA / 高预算）：完全对齐 gates.py 黄金门禁默认深度，零 leaf_top/prior_k 截断，
                # 并启用 mulligan_keep_cost=3 防止开局贪留高费牌导致前 4 回合空过
                teacher = swb_core.Teacher(
                    worlds=worlds,
                    beam=beam,
                    per_root=2,
                    max_depth=40,
                    node_cap=20_000,
                    reply=reply,
                    reply_beam=6,
                    reply_depth=30,
                    reply_node_cap=4_000,
                    reply_firsts=6,
                    reply_per_first=3,
                    reply_cap=14,
                    lethal_budget=4_000,
                    threads=self._threads,
                    seed=self._seed,
                    mulligan_keep_cost=3,
                )
            else:
                teacher = swb_core.Teacher(
                    worlds=worlds,
                    beam=beam,
                    per_root=2,
                    max_depth=36,
                    node_cap=10_000 if has_net else 14_000,
                    reply=reply,
                    reply_beam=4 if has_net else 6,
                    reply_depth=20 if has_net else 24,
                    reply_node_cap=2_000 if has_net else 3_000,
                    reply_firsts=3 if has_net else 5,
                    reply_per_first=1 if has_net else 2,
                    reply_cap=5 if has_net else 10,
                    lethal_budget=3_000,
                    threads=self._threads,
                    seed=self._seed,
                    mulligan_keep_cost=-1,
                )
            if net_server is not None:
                alpha, prior_k = self._model_net_blend(routed_model)
                if use_full:
                    # 保留零根节点截断 (prior_k=0) 与高叶子覆盖 (leaf_top=4/2)，避免 CPU ONNX 14s/步触碰回合计时上限
                    teacher.set_net(
                        net_server,
                        alpha=alpha,
                        prior_k=0,
                        leaf_top=4,
                        reply_leaf_top=2,
                    )
                else:
                    teacher.set_net(
                        net_server,
                        alpha=alpha,
                        prior_k=prior_k,
                        leaf_top=1,
                        reply_leaf_top=1,
                    )
            bound = (
                self._bind_teacher_belief(teacher, uncertain_opp_class=True)
                if use_uncertain
                else self._bind_teacher_belief(teacher)
            )
            if bound:
                set_mw = getattr(teacher, "set_mulligan_weights", None)
                if callable(set_mw):
                    mw = load_mulligan_weights(resolved_hint)
                    if mw:
                        try:
                            if getattr(teacher, "mulligan_keep_cost", 3) < 0:
                                teacher.mulligan_keep_cost = 3
                            set_mw(mw)
                        except Exception:
                            pass
                self._teacher_cache[key] = teacher
        return teacher

    def _translate_and_cache_line(
        self,
        game: swb_core.Game,
        line: list[int],
        q_map: dict[int, float],
        fallback_q: float,
        *,
        routed_model: str,
        model_version: str,
        search_cfg_fp: tuple[int, int, bool, bool],
        win_prob: float,
        is_lethal: bool,
    ) -> list[TurnStepAdvice]:
        if not line:
            return []
        steps: list[TurnStepAdvice] = []
        state_keys: list[bytes] = []
        sim = game.clone_game()
        dp0 = sim.decision_player
        for idx, raw_act in enumerate(line):
            aid = int(raw_act)
            if sim.terminated or sim.decision_player != dp0:
                break
            legal = sim.legal_actions()
            if aid not in legal:
                break
            state_keys.append(bytes(sim.observation_v3(dp0)))
            txt = action_to_chinese(sim, aid, normalizer=self._norm)
            qv = float(q_map.get(aid, fallback_q)) if idx == 0 else float(fallback_q)
            steps.append(TurnStepAdvice(action_id=aid, text_cn=txt, q_value=qv))
            try:
                sim.step(aid)
            except Exception:
                break
        # 仅缓存全模拟世界已证实的斩杀确定性步骤，并按 (game_id, 实际执行模型, 权重版本, 搜索配置, 状态指纹) 严格隔离
        if is_lethal and len(steps) > 1:
            if len(self._plan_cache) > 64:
                self._plan_cache.clear()
            for idx in range(1, len(steps)):
                cache_key = (
                    self._game_id,
                    routed_model,
                    model_version,
                    search_cfg_fp,
                    state_keys[idx],
                )
                self._plan_cache[cache_key] = (
                    win_prob,
                    is_lethal,
                    steps[idx:],
                )
        return steps

    def _peek_route(self, my_class: int, my_deck_cards: list[int]) -> RouteResolution:
        """零冷加载预判实际路由决议，与 _resolve_route 口径 100% 一致，避免必杀快路径冷加载 ONNX。"""
        model_id, rejected_cand, reason = self._evaluate_route_candidates(
            my_class,
            my_deck_cards,
            allow_reportless_match_only=False,
        )
        if model_id is None:
            return RouteResolution(
                routed_model=self._pure_search_label(reason),
                candidate_model=rejected_cand,
                fallback_reason=reason,
                model_version="pure_search",
            )
        ok, adm_reason = self._check_model_admission(model_id)
        if not ok:
            return RouteResolution(
                routed_model=self._pure_search_label(adm_reason),
                candidate_model=model_id,
                fallback_reason=adm_reason,
                model_version="pure_search",
            )
        return RouteResolution(
            routed_model=model_id,
            candidate_model=model_id,
            fallback_reason="",
            model_version=self._model_version_tag(model_id),
        )

    def _peek_routed_model(self, my_class: int, my_deck_cards: list[int]) -> str:
        return self._peek_route(my_class, my_deck_cards).routed_model

    def _check_turn_regression(self, game: swb_core.Game) -> None:
        cur_turn: int | None = None
        try:
            t_attr = getattr(game, "turn", None)
            if t_attr is not None:
                cur_turn = int(t_attr)
            else:
                summ = swb_core.summary(game)
                if isinstance(summ, Mapping) and "turn" in summ:
                    cur_turn = int(summ["turn"])
        except Exception:
            cur_turn = None
        if cur_turn is not None:
            if self._last_turn is not None and cur_turn < self._last_turn:
                # 仅清理连招缓存并推进 epoch，保留调用方显式指定的 _game_id 不被合成名覆盖
                self.reset_game(self._game_id)
            self._last_turn = cur_turn

    def decide(
        self,
        game: swb_core.Game,
        my_deck_cards: list[int],
        my_class: int,
        opp_class: int,
        opp_revealed: dict[int, int] | None = None,
        time_budget_ms: int = 1200,
        *,
        opp_class_confident: bool = True,
        live_spec: Mapping[str, Any] | None = None,
        game_id: str | None = None,
    ) -> BrainDecision:
        """执行模型路由、对手贝叶斯画像与 <=1.5s 双回合混合精算决策。"""
        t0 = time.perf_counter()

        if game_id is not None and str(game_id) != self._game_id:
            self.reset_game(str(game_id))
        self._check_turn_regression(game)

        opp_max_pp, opp_hand_cnt, live_view_dict = _extract_opp_state_hints(game)
        effective_spec = live_spec if live_spec is not None else live_view_dict
        opp_profile = self._profiler.profile(
            opp_class=opp_class,
            opp_revealed=opp_revealed,
            opp_max_pp=opp_max_pp,
            opp_hand_count=opp_hand_cnt,
            top_k=3,
            opp_class_confident=opp_class_confident,
            live_spec=effective_spec,
        )

        if game.terminated:
            peek = self._peek_route(my_class, my_deck_cards)
            elapsed = (time.perf_counter() - t0) * 1000.0
            win_p = 1.0 if game.winner == game.decision_player else 0.0
            return BrainDecision(
                recommended_action=END_TURN,
                win_prob=win_p,
                is_lethal=False,
                steps_cn=[],
                routed_model=peek.routed_model,
                opp_top_archetypes=opp_profile.top_archetypes,
                opp_warnings_cn=opp_profile.warnings_cn,
                elapsed_ms=elapsed,
                candidate_model=peek.candidate_model,
                fallback_reason=peek.fallback_reason,
            )

        legal = game.legal_actions()
        if not legal:
            peek = self._peek_route(my_class, my_deck_cards)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return BrainDecision(
                recommended_action=END_TURN,
                win_prob=0.5,
                is_lethal=False,
                steps_cn=[],
                routed_model=peek.routed_model,
                opp_top_archetypes=opp_profile.top_archetypes,
                opp_warnings_cn=opp_profile.warnings_cn,
                elapsed_ms=elapsed,
                candidate_model=peek.candidate_model,
                fallback_reason=peek.fallback_reason,
            )

        if len(legal) == 1:
            only_act = int(legal[0])
            peek = self._peek_route(my_class, my_deck_cards)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return BrainDecision(
                recommended_action=only_act,
                win_prob=0.5,
                is_lethal=False,
                steps_cn=[
                    TurnStepAdvice(
                        action_id=only_act,
                        text_cn=action_to_chinese(game, only_act, self._norm),
                        q_value=0.0,
                    )
                ],
                routed_model=peek.routed_model,
                opp_top_archetypes=opp_profile.top_archetypes,
                opp_warnings_cn=opp_profile.warnings_cn,
                elapsed_ms=elapsed,
                candidate_model=peek.candidate_model,
                fallback_reason=peek.fallback_reason,
            )

        fast_lethal_cfg = (2, 16, False, False)

        # 0.5 同局已证实全模拟世界必杀连招缓存命中（按 game_id + 实际执行模型 + 版本 + 配置严格隔离）
        if self._plan_cache:
            peek = self._peek_route(my_class, my_deck_cards)
            obs_bytes = bytes(game.observation_v3(game.decision_player))
            hit_key: tuple[str, str, str, tuple[int, int, bool, bool], bytes] | None = None
            for k in list(self._plan_cache.keys()):
                if (
                    k[0] == self._game_id
                    and k[1] == peek.routed_model
                    and k[2] == peek.model_version
                    and k[4] == obs_bytes
                ):
                    hit_key = k
                    break
            if hit_key is not None:
                c_wp, c_lethal, c_steps = self._plan_cache.pop(hit_key)
                if c_lethal and c_steps and c_steps[0].action_id in legal:
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    return BrainDecision(
                        recommended_action=c_steps[0].action_id,
                        win_prob=c_wp,
                        is_lethal=c_lethal,
                        steps_cn=c_steps,
                        routed_model=peek.routed_model,
                        opp_top_archetypes=opp_profile.top_archetypes,
                        opp_warnings_cn=opp_profile.warnings_cn,
                        elapsed_ms=elapsed,
                        candidate_model=peek.candidate_model,
                        fallback_reason=peek.fallback_reason,
                    )

        # 1. 急速必杀剪枝路径（仅在全部模拟世界均证明斩杀时触发，部分世界斩杀绝不谎报必胜）
        try:
            lethal_found, _bound, _opp_hp = self._lethal_probe.lethal_check(game, budget=4000)
        except Exception:
            lethal_found = False

        if lethal_found:
            an = self._fast_lethal_teacher.analyze(game)
            if _is_proven_all_lethal(an):
                best_act = int(an["action"])
                line = [int(a) for a in (an.get("line") or [best_act])]
                q_map = {int(a): float(v) for a, v in (an.get("q") or [])}
                peek = self._peek_route(my_class, my_deck_cards)
                steps_cn = self._translate_and_cache_line(
                    game,
                    line,
                    q_map,
                    fallback_q=1.0,
                    routed_model=peek.routed_model,
                    model_version=peek.model_version,
                    search_cfg_fp=fast_lethal_cfg,
                    win_prob=1.0,
                    is_lethal=True,
                )
                if not steps_cn:
                    steps_cn = [
                        TurnStepAdvice(
                            action_id=best_act,
                            text_cn=action_to_chinese(game, best_act, self._norm),
                            q_value=1.0,
                        )
                    ]
                elapsed = (time.perf_counter() - t0) * 1000.0
                return BrainDecision(
                    recommended_action=steps_cn[0].action_id,
                    win_prob=1.0,
                    is_lethal=True,
                    steps_cn=steps_cn,
                    routed_model=peek.routed_model,
                    opp_top_archetypes=opp_profile.top_archetypes,
                    opp_warnings_cn=opp_profile.warnings_cn,
                    elapsed_ms=elapsed,
                    candidate_model=peek.candidate_model,
                    fallback_reason=peek.fallback_reason,
                )

        route, net_server = self._resolve_route(my_class, my_deck_cards)
        routed_model = route.routed_model
        candidate_model = route.candidate_model
        fallback_reason = route.fallback_reason
        model_version = route.model_version

        # 2. 弹性双回合混合搜索路径（根据时间预算与换牌阶段自适应缩放 worlds & beam）
        is_mulligan = (
            len(legal) == 16
            and min(legal) == CHOICE_OFFSET
            and max(legal) == GRAVEYARD_PREV_PAGE - 1
        )
        remaining_budget = max(200, int(time_budget_ms) - int((time.perf_counter() - t0) * 1000.0))
        inflection_tier = (
            "normal"
            if is_mulligan
            else self._detect_inflection_tier(game, len(legal), effective_spec)
        )
        worlds, beam, use_reply = self._select_budget(
            remaining_budget,
            legal_count=len(legal),
            has_net=(net_server is not None),
            is_mulligan=is_mulligan,
            inflection_tier=inflection_tier,
        )
        use_full = bool(self._high_strength or remaining_budget >= 2000)
        uncertain_opp_class = bool(opp_profile.class_uncertain)
        search_cfg_fp = (worlds, beam, use_reply, use_full)
        try:
            teacher = self._get_teacher(
                routed_model=routed_model,
                net_server=net_server,
                worlds=worlds,
                beam=beam,
                reply=use_reply,
                opp_class=opp_class,
                full_depth=use_full,
                model_version=model_version,
                uncertain_opp_class=uncertain_opp_class,
                deck_hint=candidate_model,
            )
        except TypeError:
            # 兼容测试桩对 _get_teacher 进行 monkeypatch 且未声明新增参数的场景
            teacher = self._get_teacher(
                routed_model=routed_model,
                net_server=net_server,
                worlds=worlds,
                beam=beam,
                reply=use_reply,
                opp_class=opp_class,
                full_depth=use_full,
                model_version=model_version,
            )

        err_before, nan_before, rows_before, calls_before = (
            self._callback_error_snapshot(routed_model, net_server)
            if net_server is not None
            else (0, 0, 0, 0)
        )
        an = teacher.analyze(game)
        if net_server is not None:
            err_after, nan_after, rows_after, calls_after = self._callback_error_snapshot(routed_model, net_server)
            err_delta = max(0, err_after - err_before)
            nan_delta = max(0, nan_after - nan_before)
            rows_delta = max(0, rows_after - rows_before)
            calls_delta = max(0, calls_after - calls_before)
            if err_delta > 0:
                failed_model = routed_model
                all_calls_failed = calls_delta > 0 and err_delta >= calls_delta
                strikes = self._consecutive_net_failures.get(failed_model, 0) + err_delta
                self._consecutive_net_failures[failed_model] = strikes
                should_trip = all_calls_failed or strikes >= 3
                if should_trip:
                    self._unhealthy_models.add(failed_model)
                    self._unhealthy_reasons[failed_model] = f"net_callback_failed:{failed_model}"
                    self._evict_model_runtime(failed_model)
                _LOGGER.warning(
                    "检测到模型 %s NetServer 回调异常（新增失败批数=%d，累计=%d，已熔断=%s），立即切换纯搜索保底！",
                    failed_model,
                    err_delta,
                    strikes,
                    should_trip,
                )
                candidate_model = failed_model
                fallback_reason = "net_callback_failed"
                routed_model = self._pure_search_label(fallback_reason)
                model_version = "pure_search"
                net_server = None
                pure_teacher = self._get_teacher(
                    routed_model=routed_model,
                    net_server=None,
                    worlds=worlds,
                    beam=beam,
                    reply=use_reply,
                    opp_class=opp_class,
                    full_depth=use_full,
                    model_version=model_version,
                    uncertain_opp_class=uncertain_opp_class,
                    deck_hint=candidate_model,
                )
                an = pure_teacher.analyze(game)
            elif nan_delta > 0:
                nan_ratio = nan_delta / max(1, rows_delta)
                all_rows_nan = rows_delta > 0 and nan_delta >= rows_delta
                high_nan = all_rows_nan or nan_ratio >= 0.25 or nan_delta >= 16
                if high_nan:
                    failed_model = routed_model
                    nan_strikes = self._consecutive_nan_strikes.get(failed_model, 0) + 1
                    self._consecutive_nan_strikes[failed_model] = nan_strikes
                    should_trip = all_rows_nan or nan_strikes >= 2
                    if should_trip:
                        self._unhealthy_models.add(failed_model)
                        self._unhealthy_reasons[failed_model] = f"net_nan_rows:{failed_model}"
                        self._evict_model_runtime(failed_model)
                    _LOGGER.warning(
                        "检测到模型 %s 推理输出高占比 NaN/Inf（增量=%d/%d, 占比=%.1f%%, 连续=%d, 已熔断=%s），立即降级并切纯搜索保底！",
                        failed_model,
                        nan_delta,
                        rows_delta,
                        nan_ratio * 100.0,
                        nan_strikes,
                        should_trip,
                    )
                    candidate_model = failed_model
                    fallback_reason = "net_nan_rows"
                    routed_model = self._pure_search_label(fallback_reason)
                    model_version = "pure_search"
                    net_server = None
                    pure_teacher = self._get_teacher(
                        routed_model=routed_model,
                        net_server=None,
                        worlds=worlds,
                        beam=beam,
                        reply=use_reply,
                        opp_class=opp_class,
                        full_depth=use_full,
                        model_version=model_version,
                        uncertain_opp_class=uncertain_opp_class,
                        deck_hint=candidate_model,
                    )
                    an = pure_teacher.analyze(game)
                else:
                    _LOGGER.warning(
                        "检测到模型 %s 推理输出含少量非有限值（NaN/Inf 行数增量=%d/%d），已清洗为 0.0",
                        routed_model,
                        nan_delta,
                        rows_delta,
                    )
            else:
                # 正常无错误无 NaN 推理后清零连续异常计数
                self._consecutive_net_failures.pop(routed_model, None)
                self._consecutive_nan_strikes.pop(routed_model, None)

        if uncertain_opp_class:
            fallback_reason = _append_fallback_reason(fallback_reason, "opp_class_uncertain_pool_belief")

        stats_dict = an.get("stats")
        belief_fb = int(
            (stats_dict.get("belief_fallbacks", 0) if isinstance(stats_dict, Mapping) else 0)
            or an.get("belief_fallbacks", 0)
            or 0
        )
        if belief_fb > 0:
            _LOGGER.warning(
                "Teacher 搜索期间触发了 %d 次信念回退（opp_class=%s），请核对对手池原型覆盖！",
                belief_fb,
                opp_class,
            )

        raw_q_pairs = an.get("q") or []
        has_non_finite_q = any(not math.isfinite(float(v)) for _, v in raw_q_pairs)
        is_degraded = bool(an.get("degraded", False)) or has_non_finite_q

        best_act = int(an.get("action", legal[0]))
        if best_act not in legal:
            best_act = legal[0]

        q_map: dict[int, float] = {}
        for a, v in raw_q_pairs:
            fv = float(v)
            if math.isfinite(fv):
                q_map[int(a)] = fv

        if is_degraded:
            _LOGGER.warning("Teacher 搜索结果处于降级状态（degraded=%s, non_finite_q=%s）", an.get("degraded"), has_non_finite_q)
            fallback_reason = _append_fallback_reason(fallback_reason, "search_degraded")
            raw_an_act = an.get("action")
            rust_act_valid = raw_an_act is not None and int(raw_an_act) in legal
            has_informative_q = bool(q_map) and (len(set(q_map.values())) > 1)
            if an.get("degraded") and rust_act_valid:
                best_act = int(raw_an_act)
                if best_act == END_TURN:
                    non_end = [int(a) for a in legal if int(a) != END_TURN]
                    if non_end:
                        best_act = non_end[0]
            elif has_informative_q:
                best_act = max(
                    (a for a in legal if a in q_map),
                    key=lambda a: (q_map[a], -a),
                    default=best_act,
                )
            elif best_act == END_TURN:
                non_end = [int(a) for a in legal if int(a) != END_TURN]
                if non_end:
                    best_act = non_end[0]
            best_q = float(q_map.get(best_act, 0.0))
            is_lethal = False
            win_prob = 0.5 if not has_informative_q else min(0.65, _q_to_win_prob(best_q, is_lethal=False))
        else:
            best_q = float(q_map.get(best_act, 0.0))
            is_lethal = _is_proven_all_lethal(an)
            win_prob = _q_to_win_prob(best_q, is_lethal=is_lethal)

        line = [int(a) for a in (an.get("line") or [best_act])]
        if not line or line[0] != best_act:
            line = [best_act]
        steps_cn = self._translate_and_cache_line(
            game,
            line,
            q_map,
            fallback_q=best_q,
            routed_model=routed_model,
            model_version=model_version,
            search_cfg_fp=search_cfg_fp,
            win_prob=win_prob,
            is_lethal=is_lethal,
        )
        if not steps_cn:
            steps_cn = [
                TurnStepAdvice(
                    action_id=best_act,
                    text_cn=action_to_chinese(game, best_act, self._norm),
                    q_value=best_q,
                )
            ]

        elapsed = (time.perf_counter() - t0) * 1000.0
        return BrainDecision(
            recommended_action=best_act,
            win_prob=win_prob,
            is_lethal=is_lethal,
            steps_cn=steps_cn,
            routed_model=routed_model,
            opp_top_archetypes=opp_profile.top_archetypes,
            opp_warnings_cn=opp_profile.warnings_cn,
            elapsed_ms=elapsed,
            candidate_model=candidate_model,
            fallback_reason=fallback_reason,
            action_q=dict(q_map),
        )

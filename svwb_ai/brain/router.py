"""实战精算模型路由器、双回合混合搜索与全量 0..111 动作中文翻译器。"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from svwb_ai import swb_core
from svwb_ai.brain.profiler import OpponentProfiler
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import DeckRegistry, _cosine_multiset
from svwb_ai.rl import ensure_bundle_loaded

_LOGGER = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = _REPO_ROOT / "models"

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
            vals, logits = self.predict_batch(obs_buf[: n * OBS_V3_BYTES].reshape(n, OBS_V3_BYTES))
            val_buf[:n] = vals
            logits_buf[: n * ACTION_DIM] = logits.reshape(-1)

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


def _extract_opp_state_hints(game: swb_core.Game) -> tuple[int, int]:
    """仅读取对手公开可见的 max_pp 与手牌张数，绝不偷看未知手牌 ID。"""
    try:
        me = game.decision_player
        view = json.loads(swb_core.live_view(game, me))
        opp = view.get("opp") or {}
        return int(opp.get("max_pp", 0)), int(opp.get("hand_hidden", 0))
    except Exception:
        return 0, 0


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

        self._engines: dict[str, InferenceEngineLike] = dict(model_engines or {})
        self._net_servers: dict[str, swb_core.NetServer] = {}
        self._teacher_cache: dict[tuple[str, int, int, bool, bool], swb_core.Teacher] = {}
        self._configured_beliefs: set[tuple[str, int, int, bool, bool, int]] = set()
        self._plan_cache: dict[tuple[str, bytes], tuple[float, bool, list[TurnStepAdvice]]] = {}
        self._model_file_cache: dict[str, Path | None] = {}
        self._blend_cache: dict[str, tuple[float, int]] = {}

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

    def register_model(self, model_id: str, engine: InferenceEngineLike) -> None:
        """动态注册推理引擎并清理旧缓存。"""
        self._engines[model_id] = engine
        self._net_servers.pop(model_id, None)
        stale = [k for k in self._teacher_cache if k[0] == model_id]
        for k in stale:
            self._teacher_cache.pop(k, None)

    def _find_model_file(self, model_id: str) -> Path | None:
        if model_id in self._model_file_cache:
            return self._model_file_cache[model_id]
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
        self._model_file_cache[model_id] = found
        return found

    def available_models(self) -> list[str]:
        """列出当前已加载或磁盘上存在的模型 ID（覆盖王牌卡组与已训练的主流构筑）。"""
        found = set(self._engines.keys())
        if self._models_dir.is_dir():
            for ace_id in self._reg.ace_decks():
                if self._find_model_file(ace_id) is not None:
                    found.add(ace_id)
            for spec in self._reg.meta_archetypes():
                if self._find_model_file(spec.id) is not None:
                    found.add(spec.id)
        return sorted(found)

    def _match_trained_model_id(
        self,
        my_class: int,
        my_deck_cards: list[int],
    ) -> str | None:
        """在王牌卡组与已有权重的主流构筑中寻找同职业余弦相似度最高的专精模型。"""
        cls_id = int(my_class)
        norm_cards = [
            self._norm.to_base_id(int(c), fallback_class_id=cls_id)[0]
            for c in my_deck_cards
        ]
        best_id, best_sim = self._reg.match_ace_archetype(
            cls_id,
            norm_cards,
            threshold=self._ace_threshold,
        )
        matched_ace_id = best_id
        # 优先保留命中且本地有权重/已注册的 Ace；同时扫描已训练的 Meta 构筑（如剑宗增幅）
        best_has_model = best_id is not None and (
            best_id in self._net_servers
            or best_id in self._engines
            or self._find_model_file(best_id) is not None
        )
        if not best_has_model:
            best_id = None
            best_sim = 0.0

        candidates = list(self._reg.ace_decks().values()) + list(self._reg.meta_archetypes())
        spec_by_id = {spec.id: spec for spec in candidates}
        seen_ids: set[str] = set()
        for spec in candidates:
            if spec.id in seen_ids or spec.class_id != cls_id:
                continue
            seen_ids.add(spec.id)
            has_model = (
                spec.id in self._net_servers
                or spec.id in self._engines
                or self._find_model_file(spec.id) is not None
            )
            if not has_model:
                continue
            sim = _cosine_multiset(norm_cards, spec.cards)
            if sim >= self._ace_threshold and sim > best_sim:
                best_sim = sim
                best_id = spec.id

        # 若自身尚未训练模型且余弦未达默认阈值，则在同一体系变体组内寻找已过门禁的兄弟模型兜底
        if best_id is None and matched_ace_id is not None:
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
                    has_sib_model = (
                        sib_id in self._net_servers
                        or sib_id in self._engines
                        or self._find_model_file(sib_id) is not None
                    )
                    if not has_sib_model:
                        continue
                    if sib_id not in self._engines and self._model_gate_failed(sib_id):
                        continue
                    sim = _cosine_multiset(norm_cards, sib_spec.cards)
                    if sim > sib_best_sim:
                        sib_best_sim = sim
                        sib_best_id = sib_id
                if sib_best_id is not None:
                    best_id = sib_best_id
                    break
        return best_id

    def _resolve_model(
        self,
        my_class: int,
        my_deck_cards: list[int],
    ) -> tuple[str, swb_core.NetServer | None]:
        model_id = self._match_trained_model_id(my_class, my_deck_cards)
        if model_id is None:
            return "heuristic_teacher_fallback", None

        # 实测未能净胜纯搜索老师的模型（eval_report passed=False）不挂网，直接用已证实更强的纯搜索
        if model_id not in self._engines and self._model_gate_failed(model_id):
            return model_id, None

        if model_id in self._net_servers:
            return model_id, self._net_servers[model_id]

        engine = self._engines.get(model_id)
        if engine is None:
            model_path = self._find_model_file(model_id)
            if model_path is None:
                return "heuristic_teacher_fallback", None
            try:
                if model_path.suffix.lower() == ".onnx":
                    engine = _OnnxInferenceAdapter(model_path)
                else:
                    # 仅在确需加载 .pt 检查点时才延迟导入 torch
                    from svwb_ai.rl.model import LocalInferenceEngine

                    engine = LocalInferenceEngine.load(model_path, device="cpu")
                self._engines[model_id] = engine
            except Exception as exc:
                _LOGGER.warning("加载专精模型 %s (%s) 失败，自动平滑降级为启发式搜索：%s", model_id, model_path, exc)
                return "heuristic_teacher_fallback", None

        try:
            srv = engine.bind_net_server(max_batch=512, min_rows=4, max_wait_us=300)
            self._net_servers[model_id] = srv
            return model_id, srv
        except Exception as exc:
            _LOGGER.warning("绑定模型 %s NetServer 失败，自动平滑降级：%s", model_id, exc)
            return "heuristic_teacher_fallback", None

    def _select_budget(
        self,
        time_budget_ms: int,
        legal_count: int,
        has_net: bool,
        *,
        is_mulligan: bool = False,
    ) -> tuple[int, int, bool]:
        """根据剩余预算、开局换牌与分支复杂度自适应缩放，确保 256x4 模型在 CPU 下仍严控在 1.5s 内。"""
        budget = max(200, int(time_budget_ms))
        if is_mulligan:
            if has_net:
                return (2, 6, False) if budget <= 700 else (3, 8, False)
            return (4, 8, False) if budget <= 700 else (6, 10, False)
        if has_net:
            if budget <= 650:
                return 3, 8, False
            if budget <= 1150:
                return 4, 10, True
            if budget <= 1450:
                return (4, 10, True) if legal_count >= 10 else (5, 10, True)
            return 6, 12, True
        if budget <= 500:
            return 6, 12, False
        if budget <= 950:
            return 6, 12, True
        if budget <= 1350:
            if legal_count >= 12:
                return 6, 12, True
            return 8, 16, True
        if legal_count >= 16:
            return 8, 14, True
        return 10, 20, True

    def _model_gate_failed(self, model_id: str) -> bool:
        rep_path = self._models_dir / model_id / "eval_report.json"
        if not rep_path.is_file():
            return False
        try:
            return json.loads(rep_path.read_text(encoding="utf-8")).get("passed") is not True
        except Exception:
            return True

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
    ) -> swb_core.Teacher:
        use_full = bool(full_depth or self._high_strength)
        key = (routed_model, worlds, beam, reply, use_full)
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
            self._teacher_cache[key] = teacher

        belief_key = (*key, int(opp_class))
        if belief_key not in self._configured_beliefs:
            belief_dict = self._profiler.arch_belief_for_teacher(opp_class)
            if belief_dict:
                try:
                    teacher.set_belief("arch", belief_dict)
                except Exception as exc:
                    _LOGGER.debug("设置 Teacher arch 信念失败（保持默认）：%s", exc)
            self._configured_beliefs.add(belief_key)
        return teacher

    def _translate_and_cache_line(
        self,
        game: swb_core.Game,
        line: list[int],
        q_map: dict[int, float],
        fallback_q: float,
        *,
        routed_model: str,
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
        # 缓存同回合后续确定性步骤（若遇抽牌/随机导致状态指纹变化则自动 miss 重搜）
        if len(steps) > 1:
            if len(self._plan_cache) > 64:
                self._plan_cache.clear()
            for idx in range(1, len(steps)):
                self._plan_cache[(routed_model, state_keys[idx])] = (
                    win_prob,
                    is_lethal,
                    steps[idx:],
                )
        return steps

    def _peek_routed_model(self, my_class: int, my_deck_cards: list[int]) -> str:
        """零 IO 预判路由模型名，避免必杀快路径触发冷加载 ONNX 拖慢 <=50ms 延迟。"""
        model_id = self._match_trained_model_id(my_class, my_deck_cards)
        return model_id if model_id is not None else "heuristic_teacher_fallback"

    def decide(
        self,
        game: swb_core.Game,
        my_deck_cards: list[int],
        my_class: int,
        opp_class: int,
        opp_revealed: dict[int, int] | None = None,
        time_budget_ms: int = 1200,
    ) -> BrainDecision:
        """执行模型路由、对手贝叶斯画像与 <=1.5s 双回合混合精算决策。"""
        t0 = time.perf_counter()

        opp_max_pp, opp_hand_cnt = _extract_opp_state_hints(game)
        opp_profile = self._profiler.profile(
            opp_class=opp_class,
            opp_revealed=opp_revealed,
            opp_max_pp=opp_max_pp,
            opp_hand_count=opp_hand_cnt,
            top_k=3,
        )

        if game.terminated:
            routed_model = self._peek_routed_model(my_class, my_deck_cards)
            elapsed = (time.perf_counter() - t0) * 1000.0
            win_p = 1.0 if game.winner == game.decision_player else 0.0
            return BrainDecision(
                recommended_action=END_TURN,
                win_prob=win_p,
                is_lethal=False,
                steps_cn=[],
                routed_model=routed_model,
                opp_top_archetypes=opp_profile.top_archetypes,
                opp_warnings_cn=opp_profile.warnings_cn,
                elapsed_ms=elapsed,
            )

        legal = game.legal_actions()
        if not legal:
            routed_model = self._peek_routed_model(my_class, my_deck_cards)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return BrainDecision(
                recommended_action=END_TURN,
                win_prob=0.5,
                is_lethal=False,
                steps_cn=[],
                routed_model=routed_model,
                opp_top_archetypes=opp_profile.top_archetypes,
                opp_warnings_cn=opp_profile.warnings_cn,
                elapsed_ms=elapsed,
            )

        if len(legal) == 1:
            only_act = int(legal[0])
            routed_model = self._peek_routed_model(my_class, my_deck_cards)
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
                routed_model=routed_model,
                opp_top_archetypes=opp_profile.top_archetypes,
                opp_warnings_cn=opp_profile.warnings_cn,
                elapsed_ms=elapsed,
            )

        # 1. 急速必杀剪枝路径（先于 ONNX 冷加载执行，确保 <= 50ms 瞬时出招）
        try:
            lethal_found, _bound, _opp_hp = self._lethal_probe.lethal_check(game, budget=4000)
        except Exception:
            lethal_found = False

        if lethal_found:
            an = self._fast_lethal_teacher.analyze(game)
            if an.get("all_lethal") or int(an.get("lethal_worlds", 0)) > 0:
                best_act = int(an["action"])
                line = [int(a) for a in (an.get("line") or [best_act])]
                q_map = {int(a): float(v) for a, v in (an.get("q") or [])}
                routed_model = self._peek_routed_model(my_class, my_deck_cards)
                steps_cn = self._translate_and_cache_line(
                    game,
                    line,
                    q_map,
                    fallback_q=1.0,
                    routed_model=routed_model,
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
                    routed_model=routed_model,
                    opp_top_archetypes=opp_profile.top_archetypes,
                    opp_warnings_cn=opp_profile.warnings_cn,
                    elapsed_ms=elapsed,
                )

        # 1.5 同回合确定性连招缓存命中（无随机偏差时 <2ms 瞬时给出下一步）
        peek_model = self._peek_routed_model(my_class, my_deck_cards)
        obs_key = (peek_model, bytes(game.observation_v3(game.decision_player)))
        cached = self._plan_cache.pop(obs_key, None)
        if cached is not None:
            c_wp, c_lethal, c_steps = cached
            if c_steps and c_steps[0].action_id in legal:
                elapsed = (time.perf_counter() - t0) * 1000.0
                return BrainDecision(
                    recommended_action=c_steps[0].action_id,
                    win_prob=c_wp,
                    is_lethal=c_lethal,
                    steps_cn=c_steps,
                    routed_model=peek_model,
                    opp_top_archetypes=opp_profile.top_archetypes,
                    opp_warnings_cn=opp_profile.warnings_cn,
                    elapsed_ms=elapsed,
                )

        routed_model, net_server = self._resolve_model(my_class, my_deck_cards)

        # 2. 弹性双回合混合搜索路径（根据时间预算与换牌阶段自适应缩放 worlds & beam）
        is_mulligan = (
            len(legal) == 16
            and min(legal) == CHOICE_OFFSET
            and max(legal) == GRAVEYARD_PREV_PAGE - 1
        )
        remaining_budget = max(200, int(time_budget_ms) - int((time.perf_counter() - t0) * 1000.0))
        worlds, beam, use_reply = self._select_budget(
            remaining_budget,
            legal_count=len(legal),
            has_net=(net_server is not None),
            is_mulligan=is_mulligan,
        )
        use_full = bool(self._high_strength or remaining_budget >= 2000)
        teacher = self._get_teacher(
            routed_model=routed_model,
            net_server=net_server,
            worlds=worlds,
            beam=beam,
            reply=use_reply,
            opp_class=opp_class,
            full_depth=use_full,
        )
        an = teacher.analyze(game)
        best_act = int(an.get("action", legal[0]))
        if best_act not in legal:
            best_act = legal[0]

        q_pairs = an.get("q") or []
        q_map = {int(a): float(v) for a, v in q_pairs}
        best_q = float(q_map.get(best_act, 0.0))
        is_lethal = bool(an.get("all_lethal", False))
        win_prob = _q_to_win_prob(best_q, is_lethal=is_lethal)

        line = [int(a) for a in (an.get("line") or [best_act])]
        if not line:
            line = [best_act]
        steps_cn = self._translate_and_cache_line(
            game,
            line,
            q_map,
            fallback_q=best_q,
            routed_model=routed_model,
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
        )

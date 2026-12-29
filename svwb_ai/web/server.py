"""本地 127.0.0.1:8765 中文 SVWB 人机试炼台服务端。"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field, replace
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Callable, Literal, Mapping, TypedDict
from urllib.parse import parse_qs, urlparse
import uuid

from svwb_ai import swb_core
from svwb_ai.actuator.executor import ActuatorController
from svwb_ai.brain.profiler import OpponentProfiler
from svwb_ai.brain.remote_client import RemoteBrainClient, serialize_decision
from svwb_ai.brain.router import BrainDecision, BrainRouter, action_to_chinese
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks import DeckRegistry, DeckSpec, decode_any_deckcode
from svwb_ai.decks.registry import CLASS_NAMES_CN
from svwb_ai.decks.svlabo_sync import (
    load_cached_meta,
    records_to_deck_specs,
    sync_high_cr_meta,
)
from svwb_ai.missions.models import (
    AutomationMode,
    AutopilotConfig,
    AutopilotDecision,
    AutopilotSummary,
    ChestFarmConfig,
    ChestFarmState,
    MissionPlan,
    to_jsonable,
    to_plain_dict,
)
from svwb_ai.missions.scheduler import MissionScheduler
from svwb_ai.observer.ledger import MatchLedger
from svwb_ai.overlay.multi_windows import MultiWindowOverlayManager
from svwb_ai.overlay.view_model import MissionOverlayInfo
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.web.studio_api import StudioService

_LOGGER = logging.getLogger(__name__)
_STATIC_DIR = Path(__file__).resolve().parent / "static"
UiState = Literal["loading", "empty", "error", "normal"]


class LobbySnapshot(TypedDict):
    """后台大厅同步线程发布给 ZeroOcrLobbyDriver 的强类型缓存快照。"""

    read_ok: bool
    error: str
    screen: str
    missions: list[dict[str, Any]]
    chest_popup_open: bool
    selected_deck_id: int | str | None
    updated_at: float
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_CHEST_STATE_ALLOWED_KEYS = frozenset(
    {
        "campaign_active",
        "chests_opened_today",
        "reward_count",
        "box_number_text",
        "daily_box_text",
        "gold_box_text",
        "games_farmed",
        "last_chest_opened",
    }
)


@dataclass
class MatchSession:
    """单局试炼台会话状态。"""

    match_id: str
    game: swb_core.Game
    my_deck: list[int]
    my_class: int
    my_name: str
    opp_deck: list[int]
    opp_class: int
    opp_name: str
    seed: int
    logs: list[str] = field(default_factory=list)


class WorkbenchState:
    """试炼台共享状态与对局管理（线程安全）。"""

    def __init__(
        self,
        router: BrainRouter | None = None,
        registry: DeckRegistry | None = None,
        normalizer: CardNormalizer | None = None,
        actuator: ActuatorController | None = None,
        ledger: MatchLedger | None = None,
        studio: StudioService | None = None,
    ) -> None:
        ensure_bundle_loaded()
        self._norm = normalizer or CardNormalizer.default()
        self._reg = registry or DeckRegistry.default()
        self._router = router or BrainRouter(registry=self._reg, normalizer=self._norm)
        self._lock = threading.Lock()
        self._matches: dict[str, MatchSession] = {}
        self._actuator = actuator or ActuatorController()
        self._ledger = ledger or MatchLedger(normalizer=self._norm)
        self._scheduler = MissionScheduler(
            config=AutopilotConfig(
                enabled=False,
                automation_mode=AutomationMode.STOP_WHEN_MISSIONS_DONE,
                max_games=20,
                max_consecutive_losses=6,
                chest_farm=ChestFarmConfig(enabled=False, chest_daily_limit=5),
            )
        )
        self._remote_brain_url: str = ""
        self._master_memory_path: str = ""
        self._missions_raw: list[dict[str, Any]] = []
        self._missions_loading: bool = False
        self._missions_error: str | None = None
        self._last_plan_obj: MissionPlan | None = None
        self._last_decision_obj: AutopilotDecision | None = None
        self._last_summary_obj: AutopilotSummary | None = None
        self._chest_state_obj: ChestFarmState = ChestFarmState()
        self._live_decks: list[dict[str, Any]] = []
        self._active_deck: dict[str, Any] | None = None
        self._live_decks_source: str = "not_synced"
        self._disk_cache_checked: bool = False
        self._master_memory_info: dict[str, Any] = {
            "available": False,
            "path": "",
            "source": "builtin_fallback",
        }
        self._brain_auth_token: str | None = None
        self._lobby_snapshot: LobbySnapshot = {
            "read_ok": False,
            "error": "大厅状态尚未同步",
            "screen": "lobby",
            "missions": [],
            "chest_popup_open": False,
            "selected_deck_id": None,
            "updated_at": 0.0,
        }
        self._load_disk_deck_cache_once()
        self._studio_csrf_token: str = secrets.token_urlsafe(32)
        self._studio = studio or StudioService(
            router=self._router,
            registry=self._reg,
            normalizer=self._norm,
        )
        self._profiler = OpponentProfiler(registry=self._reg, normalizer=self._norm)
        self._multi_overlay: MultiWindowOverlayManager = MultiWindowOverlayManager(headless=True)
        self._meta_cache_path: Path = self._studio.data.repo_root / "data" / "decks" / "svlabo_meta_cache.json"
        self._merge_cached_meta_into_profiler()

    def _merge_cached_meta_into_profiler(self) -> int:
        cached = load_cached_meta(self._meta_cache_path)
        specs = records_to_deck_specs(cached.get("archetypes") or ())
        if not specs:
            return 0
        with self._lock:
            return self._profiler.merge_extra_specs(specs)

    def attach_multi_overlay(self, manager: MultiWindowOverlayManager) -> None:
        with self._lock:
            self._multi_overlay = manager

    def get_studio_opponent_intel(self) -> dict[str, Any]:
        """返回对手手牌分层账本 + Key 牌换牌 DP 概率 + 下回合直伤红警 + 三浮窗状态 JSON（线程安全）。"""
        hand_summary = self._ledger.get_opponent_hand_summary()
        snap = self._ledger.latest_snapshot()
        threat_dict: dict[str, Any]
        archetypes: list[dict[str, Any]] = []
        if snap is not None and isinstance(snap.live_spec_dict, dict) and snap.live_spec_dict:
            known_ids = [
                int(c["card_id"])
                for c in (hand_summary.get("known_cards") or ())
                if c.get("card_id")
            ]
            mull_est = int(hand_summary.get("mulligan_replaced_est", 2))
            with self._lock:
                prof, threat = self._profiler.profile_with_threat(
                    live_spec=snap.live_spec_dict,
                    known_opp_hand_cards=known_ids,
                    mulligan_replaced=mull_est,
                )
            threat_dict = threat.to_dict()
            archetypes = [{"name": name, "prob": round(float(p), 4)} for name, p in prof.top_archetypes]
        else:
            threat_dict = {
                "my_hp": 20,
                "opp_next_pp": 1,
                "board_guaranteed_damage": 0,
                "evolve_bonus_damage": 0,
                "expected_hand_burst": 0.0,
                "expected_total_damage": 0.0,
                "max_plausible_damage": 0,
                "lethal_risk_prob": 0.0,
                "lethal_alert_level": "safe",
                "alert_cn": "待命中 · 等待对局开始",
                "key_probabilities": [],
                "threat_cards": [],
            }
        with self._lock:
            overlays_payload = self._multi_overlay.to_studio_payload()
        return {
            "ok": True,
            "opponent_hand": hand_summary,
            "opponent_archetypes": archetypes,
            "opponent_threat": threat_dict,
            "overlays": overlays_payload,
        }

    def get_studio_replay_timeline(self, *, limit: Any = 120) -> dict[str, Any]:
        """返回纯只读内存 / 实时帧差分对局回放时间线 JSON。"""
        try:
            lim = max(1, min(500, int(limit)))
        except (TypeError, ValueError):
            lim = 120
        return self._ledger.get_replay_timeline_payload(limit=lim)

    def get_studio_meta_cache(self) -> dict[str, Any]:
        """返回本地缓存的 Svlabo + Beyond Dexel 高段位（CR >= 1850）Meta 快照。"""
        return load_cached_meta(self._meta_cache_path)

    def trigger_studio_meta_sync(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """显式触发高段位 Meta 同步（受 AiRENA 联网安全锁 allow_network 严格门控），成功后自动热合并进 OpponentProfiler。"""
        allow_net, _allow_rated, _drills = self._studio.jobs.get_lock_summary()
        if not allow_net:
            raise ValueError("联网安全锁未开启（allow_network=false），请先开启联网锁再同步外部天梯 Meta")
        body = payload or {}
        raw_cr = body.get("min_cr", 1850)
        if isinstance(raw_cr, bool) or not isinstance(raw_cr, int) or not (0 <= raw_cr <= 5000):
            raise ValueError("min_cr 必须为 0..5000 之间的整数")
        res = sync_high_cr_meta(
            min_cr=raw_cr,
            cache_path=self._meta_cache_path,
            normalizer=self._norm,
        )
        if res.get("ok"):
            res["profiler_merged"] = self._merge_cached_meta_into_profiler()
        return res

    def update_studio_overlays(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """控制三联独立桌面浮窗的开关与位置（opponent_hand / opponent_threat / replay_timeline）。"""
        if not isinstance(payload, Mapping):
            raise ValueError("请求体必须为 JSON 对象")

        def _req_px(src: Mapping[str, Any], key: str, default: int, lo: int, hi: int) -> int:
            raw = src.get(key, default)
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"{key} 必须为整数")
            if raw < lo or raw > hi:
                raise ValueError(f"{key} 超出合理像素范围 [{lo}, {hi}]")
            return raw

        with self._lock:
            mgr = self._multi_overlay
            window_key = payload.get("window")
            if window_key is not None:
                key = str(window_key).strip()
                if "visible" in payload:
                    if not isinstance(payload["visible"], bool):
                        raise ValueError("visible 必须为布尔值")
                    mgr.set_visible(key, payload["visible"])
                elif payload.get("toggle") is True:
                    mgr.toggle_window(key)
                if "x" in payload and "y" in payload:
                    x_v = _req_px(payload, "x", 0, -8192, 8192)
                    y_v = _req_px(payload, "y", 0, -8192, 8192)
                    mgr.get_window(key).move_to(x_v, y_v, user_initiated=True)
            snap_rect = payload.get("snap_rect")
            if snap_rect is not None:
                if not isinstance(snap_rect, Mapping):
                    raise ValueError("snap_rect 必须为 JSON 对象")
                mgr.snap_to_game_rect(
                    _req_px(snap_rect, "left", 0, -8192, 8192),
                    _req_px(snap_rect, "top", 0, -8192, 8192),
                    _req_px(snap_rect, "width", 1920, 160, 8192),
                    _req_px(snap_rect, "height", 1080, 160, 8192),
                    force=True,
                )
            return {"ok": True, "overlays": mgr.to_studio_payload()}

    @property
    def studio(self) -> StudioService:
        """返回挂载在试炼台状态上的 SVWB Studio 控制台服务单例。"""
        return self._studio

    @property
    def studio_csrf_token(self) -> str:
        """返回当前服务实例的 SVWB Studio 写接口 CSRF 防护令牌。"""
        return self._studio_csrf_token

    def verify_studio_csrf(self, supplied: str) -> bool:
        tok = str(supplied or "").strip()
        if not tok:
            return False
        return secrets.compare_digest(tok, self._studio_csrf_token)

    def shutdown(self) -> None:
        """回收挂载的 Studio 后台子进程并清理内存敏感状态。"""
        self._studio.shutdown()

    def _load_disk_deck_cache_once(self) -> None:
        if self._disk_cache_checked:
            return
        self._disk_cache_checked = True
        try:
            from svwb_ai.observer.mem_reflection import DeckTrackerCache

            cache = DeckTrackerCache()
            loaded = [to_plain_dict(d) for d in cache.list_decks()]
            if loaded:
                self._live_decks = loaded
                self._live_decks_source = "disk_cache"
        except (ImportError, OSError, ValueError):
            pass

    @property
    def scheduler(self) -> MissionScheduler:
        return self._scheduler

    def get_remote_brain_url(self) -> str:
        with self._lock:
            return self._remote_brain_url

    def get_last_decision(self) -> AutopilotDecision | None:
        """线程安全获取最近一次每日任务/宝箱调度决策。"""
        with self._lock:
            return self._last_decision_obj

    def get_brain_auth_token(self) -> str | None:
        """线程安全获取当前生效的写接口/远程大脑访问令牌。"""
        with self._lock:
            return self._brain_auth_token

    def set_brain_auth_token(self, token: str | None) -> str | None:
        """线程安全设置写接口/远程大脑访问令牌。"""
        cleaned = str(token).strip() if token is not None else ""
        val = cleaned or None
        with self._lock:
            self._brain_auth_token = val
            return self._brain_auth_token

    def verify_auth_token(self, supplied: str | None) -> bool:
        """线程安全校验访问令牌；未启用令牌时直接放行。"""
        with self._lock:
            expected = self._brain_auth_token
        if not expected:
            return True
        if not supplied:
            return False
        return hmac.compare_digest(str(supplied), expected)

    def get_lobby_snapshot(self) -> LobbySnapshot:
        """线程安全读取后台同步线程写入的最新大厅状态缓存（绝不触发堆扫描）。"""
        with self._lock:
            cur = self._lobby_snapshot
            return LobbySnapshot(
                read_ok=bool(cur["read_ok"]),
                error=str(cur["error"]),
                screen=str(cur["screen"]),
                missions=list(cur["missions"]),
                chest_popup_open=bool(cur["chest_popup_open"]),
                selected_deck_id=cur["selected_deck_id"],
                updated_at=float(cur["updated_at"]),
            )

    def update_lobby_snapshot(self, snapshot: LobbySnapshot | Mapping[str, Any]) -> None:
        """线程安全更新后台大厅状态缓存。"""
        with self._lock:
            cur = self._lobby_snapshot
            missions_raw = snapshot.get("missions", cur["missions"])
            missions_list = list(missions_raw) if isinstance(missions_raw, list) else list(cur["missions"])
            self._lobby_snapshot = LobbySnapshot(
                read_ok=bool(snapshot.get("read_ok", cur["read_ok"])),
                error=str(snapshot.get("error", cur["error"]) or ""),
                screen=str(snapshot.get("screen", cur["screen"]) or "lobby"),
                missions=missions_list,
                chest_popup_open=bool(snapshot.get("chest_popup_open", cur["chest_popup_open"])),
                selected_deck_id=snapshot.get("selected_deck_id", cur["selected_deck_id"]),
                updated_at=float(snapshot.get("updated_at", time.monotonic())),
            )

    def is_missions_enabled(self) -> bool:
        with self._lock:
            return bool(self._scheduler.config.enabled)

    def is_guard_paused(self) -> bool:
        with self._lock:
            return bool(self._scheduler.guard.paused)

    def set_missions_loading(self, loading: bool) -> None:
        with self._lock:
            self._missions_loading = bool(loading)

    def record_emergency_stop(self) -> None:
        with self._lock:
            self._scheduler.record_emergency_stop()

    def record_read_failure(self, reason: str) -> None:
        with self._lock:
            if self._scheduler.config.enabled:
                self._scheduler.record_read_failure(reason)

    def record_match_outcome(self, won: bool, *, chest_opened: bool = False) -> bool:
        """在锁内记录对局胜负，更新连败熔断器与宝箱续打计数器。"""
        with self._lock:
            if not self._scheduler.config.enabled:
                return False
            self._scheduler.record_match_result(won, chest_opened=chest_opened)
            if (
                self._scheduler.config.automation_mode == AutomationMode.CONTINUE_CHEST_FARM
                or self._scheduler.config.chest_farm.enabled
            ):
                self._scheduler.chest_hook.on_match_finished(
                    won,
                    chest_opened,
                    self._chest_state_obj,
                )
            return True

    def _missions_config_dict_locked(self) -> dict[str, Any]:
        cfg = self._scheduler.config
        return {
            "enabled": bool(cfg.enabled),
            "automation_mode": cfg.automation_mode.value,
            "chest_daily_limit": int(cfg.chest_farm.chest_daily_limit),
            "max_games": int(cfg.max_games),
            "max_consecutive_losses": int(cfg.max_consecutive_losses),
            "remote_brain_url": self._remote_brain_url,
            "master_memory_path": self._master_memory_path,
        }

    def attach_ledger(self, ledger: MatchLedger) -> None:
        with self._lock:
            self._ledger = ledger

    def get_actuator_status(self) -> dict[str, Any]:
        with self._lock:
            return self._actuator.status_dict(self._ledger)

    def configure_actuator(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._actuator.update_config(
                risk_acknowledged=payload.get("risk_acknowledged"),
                max_games=payload.get("max_games"),
                max_losses=payload.get("max_losses"),
                skip_reward_overlay=payload.get("skip_reward_overlay"),
            )
            if "enabled" in payload:
                want_enable = bool(payload["enabled"])
                if want_enable:
                    ok, msg = self._actuator.enable(
                        self._ledger,
                        risk_acknowledged=payload.get("risk_acknowledged"),
                    )
                    if not ok:
                        raise ValueError(msg)
                else:
                    self._actuator.disable("总控台手动关闭")
            return {
                "ok": True,
                "actuator": self._actuator.status_dict(self._ledger),
            }

    def _deck_lookup(self) -> dict[str, DeckSpec]:
        by_id: dict[str, DeckSpec] = {}
        for d in self._reg.ace_decks().values():
            by_id[d.id] = d
        for d in self._reg.meta_archetypes():
            by_id.setdefault(d.id, d)
        return by_id

    def _resolve_deck_input(
        self,
        deck_id: str | None,
        deck_code: str | None,
        default_id: str,
    ) -> tuple[int, list[int], str]:
        if deck_code and deck_code.strip():
            cls_id, cards = decode_any_deckcode(deck_code.strip(), normalizer=self._norm)
            errs = self._reg.validate_unlimited(cls_id, cards)
            if errs:
                raise ValueError("；".join(errs))
            matched, _sim = self._reg.match_ace_archetype(cls_id, cards)
            label = f"自定义{CLASS_NAMES_CN.get(cls_id, '')}" + (f"（命中 {matched}）" if matched else "")
            return cls_id, cards, label

        lookup = self._deck_lookup()
        target_id = (deck_id or default_id).strip()
        spec = lookup.get(target_id)
        if spec is None:
            raise ValueError(f"未找到指定卡组：{target_id}")
        return spec.class_id, list(spec.cards), spec.name

    def _enrich_view(self, game: swb_core.Game) -> dict[str, Any]:
        """将 live_view 与卡牌中文名、合法动作描述融合，严格遵守隐藏信息边界。"""
        view = json.loads(swb_core.live_view(game, 0))
        me = view.get("me") or {}
        opp = view.get("opp") or {}

        # 丰富我方手牌信息
        hand_ids = me.get("hand") or []
        hand_info = me.get("hand_info") or []
        hand_cards: list[dict[str, Any]] = []
        for idx, cid in enumerate(hand_ids):
            info = self._norm.card_info(int(cid)) or {}
            hi = hand_info[idx] if idx < len(hand_info) else {}
            hand_cards.append(
                {
                    "slot": idx,
                    "card_id": int(cid),
                    "name": self._norm.card_name_cn(int(cid)),
                    "cost": int(hi.get("cost", info.get("cost", 0))),
                    "base_cost": int(info.get("cost", 0)),
                    "card_type": str(info.get("card_type", "")),
                    "attack": info.get("attack"),
                    "life": info.get("life"),
                    "keywords": list(info.get("keywords") or []),
                    "spellboost": int(hi.get("spellboost", 0)),
                }
            )
        me["hand_cards"] = hand_cards
        me["class_name"] = CLASS_NAMES_CN.get(int(me.get("class_id", 0)), "未知")

        # 丰富双方场上单位信息
        for side in (me, opp):
            side["class_name"] = CLASS_NAMES_CN.get(int(side.get("class_id", 0)), "未知")
            rich_board = []
            for idx, item in enumerate(side.get("board") or []):
                cid = int(item.get("card", 0))
                info = self._norm.card_info(cid) or {}
                enriched = dict(item)
                enriched["slot"] = idx
                enriched["name"] = self._norm.card_name_cn(cid)
                enriched["cost"] = int(info.get("cost", 0))
                enriched["keywords"] = list(info.get("keywords") or [])
                rich_board.append(enriched)
            side["board_cards"] = rich_board

        legal = game.legal_actions() if not game.terminated else []
        legal_cn = [
            {"action_id": int(aid), "text_cn": action_to_chinese(game, int(aid), self._norm)}
            for aid in legal
        ]

        # 从公开可见区域提取对手已亮出卡牌计数
        opp_rev_counts = Counter(int(c) for c in (opp.get("revealed") or []))
        opp["revealed_summary"] = [
            {
                "card_id": cid,
                "name": self._norm.card_name_cn(cid),
                "count": cnt,
                "cost": int((self._norm.card_info(cid) or {}).get("cost", 0)),
            }
            for cid, cnt in opp_rev_counts.most_common()
        ]

        view["terminated"] = bool(game.terminated)
        view["winner"] = game.winner
        view["decision_player"] = int(game.decision_player)
        view["legal_actions"] = [int(a) for a in legal]
        view["legal_actions_cn"] = legal_cn
        return view

    def get_status(self) -> dict[str, Any]:
        aces = [
            {
                "id": d.id,
                "name": d.name,
                "class_id": d.class_id,
                "class_name": CLASS_NAMES_CN.get(d.class_id, ""),
                "archetype": d.archetype,
                "description": d.description,
            }
            for d in self._reg.ace_decks().values()
        ]
        metas = [
            {
                "id": d.id,
                "name": d.name,
                "class_id": d.class_id,
                "class_name": CLASS_NAMES_CN.get(d.class_id, ""),
                "archetype": d.archetype,
                "description": d.description,
            }
            for d in self._reg.meta_archetypes()
        ]
        with self._lock:
            active_matches = len(self._matches)
        return {
            "ok": True,
            "ace_decks": aces,
            "meta_decks": metas,
            "available_models": self._router.available_models(),
            "classes": {str(k): v for k, v in CLASS_NAMES_CN.items() if k >= 1},
            "active_matches": active_matches,
            "actuator": self.get_actuator_status(),
        }

    def get_brain_health(self, *, probe_remote: bool = False) -> dict[str, Any]:
        with self._lock:
            remote_url = self._remote_brain_url
        remote_health: dict[str, Any] | None = None
        if probe_remote and remote_url:
            try:
                client = RemoteBrainClient(remote_url, timeout_sec=2.0)
                remote_health = client.health()
            except (OSError, ValueError, RuntimeError) as exc:
                remote_health = {"ok": False, "error": str(exc), "remote_url": remote_url}
        return {
            "ok": True,
            "status": "ready",
            "backend": "local_router",
            "available_models": self._router.available_models(),
            "remote_brain_url": remote_url,
            "remote_health": remote_health,
        }

    def remote_brain_decide(self, payload: dict[str, Any]) -> dict[str, Any]:
        live_spec = payload.get("live_spec")
        if live_spec is None:
            live_spec = payload.get("game_spec")
        if live_spec is None:
            raise ValueError("缺少 live_spec 参数")

        if isinstance(live_spec, str):
            spec_json = live_spec
            try:
                spec_dict = json.loads(live_spec)
            except json.JSONDecodeError as exc:
                raise ValueError(f"live_spec JSON 格式错误: {exc}") from exc
            if not isinstance(spec_dict, dict):
                raise ValueError("live_spec 必须为 JSON 对象")
        elif isinstance(live_spec, dict):
            spec_dict = live_spec
            spec_json = json.dumps(live_spec, ensure_ascii=False)
        else:
            raise ValueError("live_spec 必须为 JSON 对象或字符串")

        me = spec_dict.get("me") if isinstance(spec_dict.get("me"), dict) else {}
        opp = spec_dict.get("opp") if isinstance(spec_dict.get("opp"), dict) else {}

        raw_cards = payload.get("my_deck_cards")
        if raw_cards is None:
            raw_cards = me.get("deck_list") or me.get("deck") or []
        if not isinstance(raw_cards, list):
            raise ValueError("my_deck_cards 必须为整数列表")
        try:
            my_deck_cards = [int(c) for c in raw_cards]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"my_deck_cards 包含非法卡牌 ID: {exc}") from exc

        try:
            my_class = int(
                payload["my_class"]
                if payload.get("my_class") is not None
                else me.get("class_id", 0)
            )
            opp_class = int(
                payload["opp_class"]
                if payload.get("opp_class") is not None
                else opp.get("class_id", 0)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"my_class / opp_class 必须为整数: {exc}") from exc

        raw_rev = payload.get("opp_revealed")
        if raw_rev is not None:
            if not isinstance(raw_rev, dict):
                raise ValueError("opp_revealed 必须为字典对象")
            try:
                opp_rev = {int(k): int(v) for k, v in raw_rev.items()}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"opp_revealed 键值必须为整数: {exc}") from exc
        else:
            try:
                opp_rev = dict(Counter(int(c) for c in (opp.get("revealed") or [])))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"opp.revealed 包含非法值: {exc}") from exc

        try:
            budget_raw = payload.get("time_budget_ms", 1200)
            if isinstance(budget_raw, bool):
                raise ValueError("time_budget_ms 不能为布尔值")
            budget = int(budget_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"time_budget_ms 必须为整数: {exc}") from exc
        if budget < 1 or budget > 30000:
            raise ValueError("time_budget_ms 须在 1..30000 ms 之间")

        try:
            game = swb_core.live_build(spec_json)
        except Exception as exc:
            raise ValueError(f"live_spec 无法构建合法对局状态: {exc}") from exc

        dec = self._router.decide(
            game=game,
            my_deck_cards=my_deck_cards,
            my_class=my_class,
            opp_class=opp_class,
            opp_revealed=opp_rev,
            time_budget_ms=budget,
        )
        return {"ok": True, **serialize_decision(dec)}

    def get_missions_config(self) -> dict[str, Any]:
        with self._lock:
            return {"ok": True, "config": self._missions_config_dict_locked()}

    def configure_missions(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cfg = self._scheduler.config
            if "enabled" in payload:
                if not isinstance(payload["enabled"], bool):
                    raise ValueError("enabled 必须为布尔值")
                cfg.enabled = payload["enabled"]
            if "automation_mode" in payload and payload["automation_mode"] is not None:
                mode = str(payload["automation_mode"]).strip().lower()
                if mode not in ("stop_when_missions_done", "continue_chest_farm"):
                    raise ValueError(
                        "automation_mode 仅支持 stop_when_missions_done 或 continue_chest_farm"
                    )
                cfg.automation_mode = AutomationMode(mode)
                cfg.chest_farm.enabled = mode == AutomationMode.CONTINUE_CHEST_FARM.value
            if "chest_daily_limit" in payload and payload["chest_daily_limit"] is not None:
                if isinstance(payload["chest_daily_limit"], bool):
                    raise ValueError("chest_daily_limit 必须为整数")
                limit = int(payload["chest_daily_limit"])
                if limit < 0 or limit > 100:
                    raise ValueError("chest_daily_limit 须在 0..100 之间")
                cfg.chest_farm.chest_daily_limit = limit
            if "max_games" in payload and payload["max_games"] is not None:
                if isinstance(payload["max_games"], bool):
                    raise ValueError("max_games 必须为整数")
                mg = int(payload["max_games"])
                if mg < 1 or mg > 500:
                    raise ValueError("max_games 须在 1..500 之间")
                cfg.max_games = mg
            if (
                "max_consecutive_losses" in payload
                and payload["max_consecutive_losses"] is not None
            ):
                if isinstance(payload["max_consecutive_losses"], bool):
                    raise ValueError("max_consecutive_losses 必须为整数")
                mcl = int(payload["max_consecutive_losses"])
                if mcl < 1 or mcl > 50:
                    raise ValueError("max_consecutive_losses 须在 1..50 之间")
                cfg.max_consecutive_losses = mcl
            if "remote_brain_url" in payload and payload["remote_brain_url"] is not None:
                rurl = str(payload["remote_brain_url"]).strip()
                if rurl and not (rurl.startswith("http://") or rurl.startswith("https://")):
                    raise ValueError("remote_brain_url 必须以 http:// 或 https:// 开头")
                self._remote_brain_url = rurl.rstrip("/")
            if "master_memory_path" in payload and payload["master_memory_path"] is not None:
                self._master_memory_path = str(payload["master_memory_path"]).strip()
            if payload.get("reset_guard"):
                self._scheduler.reset_guard()
                self._missions_error = None

            cfg_out = self._missions_config_dict_locked()
        return {
            "ok": True,
            "config": cfg_out,
            "status": self.get_missions_status(),
        }

    def _compute_ui_state_locked(self) -> tuple[UiState, str]:
        if self._missions_error:
            return "error", self._missions_error
        if self._missions_loading:
            return "loading", "正在读取内存任务与主数据..."
        if not self._missions_raw:
            return "empty", "尚未检测到每日任务（请先启动游戏进入大厅，或所有每日任务已清空）"
        return "normal", f"已同步 {len(self._missions_raw)} 项每日任务"

    def get_missions_status(self) -> dict[str, Any]:
        with self._lock:
            ui_state, status_msg = self._compute_ui_state_locked()
            chest_dict = self._chest_state_obj.to_dict()
            chest_dict["chest_daily_limit"] = int(self._scheduler.config.chest_farm.chest_daily_limit)
            return {
                "ok": True,
                "ui_state": ui_state,
                "status_message": status_msg,
                "config": self._missions_config_dict_locked(),
                "missions": list(self._missions_raw),
                "plan": to_jsonable(self._last_plan_obj) if self._last_plan_obj is not None else None,
                "decision": to_jsonable(self._last_decision_obj) if self._last_decision_obj is not None else None,
                "summary": to_jsonable(self._last_summary_obj) if self._last_summary_obj is not None else None,
                "chest_state": chest_dict,
                "guard": self._scheduler.guard.to_dict(),
                "master_memory": dict(self._master_memory_info),
            }

    def get_missions_plan_readonly(self) -> dict[str, Any]:
        """只读返回当前已生成的调度计划（供 GET /api/missions/plan 调用，零副作用）。"""
        return self.get_missions_status()

    def plan_missions(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        if not isinstance(body, dict):
            raise ValueError("请求体必须为 JSON 对象")

        parsed_missions: list[dict[str, Any]] | None = None
        if "missions" in body and body["missions"] is not None:
            if not isinstance(body["missions"], list):
                raise ValueError("missions 必须为列表")
            parsed_missions = [to_plain_dict(m) for m in body["missions"]]

        parsed_decks: list[dict[str, Any]] | None = None
        if "owned_decks" in body and body["owned_decks"] is not None:
            if not isinstance(body["owned_decks"], list):
                raise ValueError("owned_decks 必须为列表")
            parsed_decks = [to_plain_dict(d) for d in body["owned_decks"]]

        chest_patch: dict[str, Any] | None = None
        if "chest_state" in body and body["chest_state"] is not None:
            if not isinstance(body["chest_state"], dict):
                raise ValueError("chest_state 必须为对象")
            unknown_keys = set(body["chest_state"].keys()) - _CHEST_STATE_ALLOWED_KEYS
            if unknown_keys:
                raise ValueError(f"chest_state 包含非法字段: {sorted(unknown_keys)}")
            chest_patch = dict(body["chest_state"])

        with self._lock:
            if parsed_missions is not None:
                self._missions_raw = parsed_missions
            if parsed_decks is not None:
                self._live_decks = parsed_decks
                self._live_decks_source = "api_payload"
            if chest_patch is not None:
                for k, v in chest_patch.items():
                    setattr(self._chest_state_obj, k, v)

            raw_missions = list(self._missions_raw)
            owned_decks = list(self._live_decks)
            reroll_available = bool(body.get("reroll_available", True))
            chest_snapshot = replace(self._chest_state_obj)
            scheduler = self._scheduler

        ace_models = self._router.available_models()
        plan_obj = scheduler.build_plan(
            raw_missions,
            owned_decks,
            ace_models,
            reroll_available=reroll_available,
        )
        dec_obj = scheduler.next_decision(plan_obj, chest_state=chest_snapshot)
        sum_obj = scheduler.summary(plan_obj, chest_state=chest_snapshot)

        with self._lock:
            self._missions_error = None
            self._missions_loading = False
            self._last_plan_obj = plan_obj
            self._last_decision_obj = dec_obj
            self._last_summary_obj = sum_obj

        return self.get_missions_status()

    def get_live_decks(self, *, refresh_disk: bool = False) -> dict[str, Any]:
        if refresh_disk:
            with self._lock:
                self._disk_cache_checked = False
                self._load_disk_deck_cache_once()
        with self._lock:
            decks = list(self._live_decks)
            active = dict(self._active_deck) if self._active_deck else None
            source = self._live_decks_source

        ui_state: UiState = "normal" if decks else "empty"
        msg = (
            f"已缓存 {len(decks)} 套大厅卡组"
            if decks
            else "尚未缓存大厅卡组（进入游戏卡组界面后自动同步）"
        )
        return {
            "ok": True,
            "ui_state": ui_state,
            "status_message": msg,
            "decks": decks,
            "active_deck": active,
            "cache_source": source,
        }

    def overlay_mission_info_snapshot(self) -> MissionOverlayInfo:
        """纯内存快照读取悬浮窗强类型 MissionOverlayInfo（区分 loading/empty/error/normal，零磁盘 IO）。"""
        with self._lock:
            ui_state, status_msg = self._compute_ui_state_locked()
            missions = self._missions_raw
            plan = self._last_plan_obj
            summary = self._last_summary_obj
            cfg = self._scheduler.config
            guard = self._scheduler.guard
            chest = self._chest_state_obj
            active_deck = self._active_deck
            has_decks = bool(self._live_decks)

            if missions:
                if summary is not None:
                    cleared = int(summary.cleared_count) + int(summary.claimable_count)
                elif plan is not None:
                    cleared = len(plan.cleared_items) + len(plan.claimable_items)
                else:
                    cleared = 0
                mission_summary = f"每日任务 {cleared}/{len(missions)}"
            elif ui_state == "loading":
                mission_summary = "每日任务：同步中..."
            elif ui_state == "error":
                mission_summary = status_msg
            elif cfg.enabled:
                mission_summary = "每日任务：等待大厅读取"
            else:
                mission_summary = ""

            if cfg.automation_mode == AutomationMode.CONTINUE_CHEST_FARM:
                chest_farm_text = f"宝箱续打 {int(chest.chests_opened_today)}/{int(cfg.chest_farm.chest_daily_limit)}"
            else:
                chest_farm_text = ""

            if isinstance(active_deck, dict) and active_deck.get("name"):
                deck_sync_hint = f"出战卡组：{active_deck['name']}"
            elif not has_decks and cfg.enabled:
                deck_sync_hint = "未缓存卡组（下局进大厅自动补齐）"
            else:
                deck_sync_hint = ""

            guard_alert = str(guard.pause_reason or "") if guard.paused else ""

            return MissionOverlayInfo(
                ui_state=ui_state,
                mission_summary=mission_summary,
                chest_farm_text=chest_farm_text,
                deck_sync_hint=deck_sync_hint,
                guard_alert=guard_alert,
            )

    def overlay_hints_snapshot(self) -> tuple[str, str, str, str]:
        """纯内存快照读取悬浮窗 4 项任务/宝箱/卡组/熔断提示（向后兼容元组视图）。"""
        info = self.overlay_mission_info_snapshot()
        return (
            info.mission_summary,
            info.chest_farm_text,
            info.deck_sync_hint,
            info.guard_alert,
        )

    def update_live_decks(self, payload: dict[str, Any]) -> dict[str, Any]:
        decks = payload.get("decks")
        if decks is not None and not isinstance(decks, list):
            raise ValueError("decks 必须为列表")
        with self._lock:
            if decks is not None:
                self._live_decks = [to_plain_dict(d) for d in decks]
                self._live_decks_source = str(payload.get("cache_source") or "live_memory")
            if "active_deck" in payload:
                act = payload.get("active_deck")
                self._active_deck = to_plain_dict(act) if act is not None else None
        return self.get_live_decks(refresh_disk=False)

    def update_missions_runtime(
        self,
        *,
        missions: list[Any] | None = None,
        live_decks: list[Any] | None = None,
        active_deck: Any | None = None,
        chest_state: Any | None = None,
        guard_state: dict[str, Any] | None = None,
        plan: MissionPlan | None = None,
        decision: AutopilotDecision | None = None,
        summary: AutopilotSummary | None = None,
        error: str | None = None,
        master_memory_info: dict[str, Any] | None = None,
    ) -> None:
        """供 run_advisor 主循环同步实机任务、卡组、宝箱、熔断与主数据状态。"""
        with self._lock:
            if missions is not None:
                self._missions_raw = [to_plain_dict(m) for m in missions]
                if not self._missions_raw and plan is None:
                    self._last_plan_obj = None
                    self._last_decision_obj = None
                    self._last_summary_obj = None
            if live_decks is not None:
                self._live_decks = [to_plain_dict(d) for d in live_decks]
                self._live_decks_source = "live_memory"
            if active_deck is not None:
                self._active_deck = to_plain_dict(active_deck)
            if chest_state is not None:
                cs_dict = to_plain_dict(chest_state)
                for k in _CHEST_STATE_ALLOWED_KEYS:
                    if k in cs_dict and cs_dict[k] is not None:
                        setattr(self._chest_state_obj, k, cs_dict[k])
            if guard_state is not None:
                for k, v in guard_state.items():
                    if hasattr(self._scheduler.guard, k):
                        setattr(self._scheduler.guard, k, v)
            if plan is not None:
                self._last_plan_obj = plan
            if decision is not None:
                self._last_decision_obj = decision
            if summary is not None:
                self._last_summary_obj = summary
            if error is not None:
                self._missions_error = error or None
            if master_memory_info is not None:
                self._master_memory_info.update(master_memory_info)
            self._missions_loading = False

    def import_deck(self, payload: dict[str, Any]) -> dict[str, Any]:
        code = str(payload.get("deck_code") or payload.get("code") or "").strip()
        if not code:
            raise ValueError("请输入卡组码、分享链接或卡牌 ID 列表")
        fb_cls = payload.get("fallback_class_id")
        cls_id, cards = decode_any_deckcode(
            code,
            normalizer=self._norm,
            fallback_class_id=int(fb_cls) if fb_cls is not None else None,
        )
        errors = self._reg.validate_unlimited(cls_id, cards)
        matched_ace, sim = self._reg.match_ace_archetype(cls_id, cards)

        counts = Counter(cards)
        card_details = []
        for cid, qty in sorted(
            counts.items(),
            key=lambda kv: (int((self._norm.card_info(kv[0]) or {}).get("cost", 99)), kv[0]),
        ):
            info = self._norm.card_info(cid) or {}
            card_details.append(
                {
                    "card_id": cid,
                    "name": self._norm.card_name_cn(cid),
                    "cost": int(info.get("cost", 0)),
                    "card_type": str(info.get("card_type", "")),
                    "qty": qty,
                }
            )

        return {
            "ok": True,
            "class_id": cls_id,
            "class_name": CLASS_NAMES_CN.get(cls_id, "中立"),
            "cards": cards,
            "card_details": card_details,
            "errors": errors,
            "valid": len(errors) == 0,
            "matched_ace": matched_ace,
            "similarity": round(float(sim), 4),
        }

    def new_match(self, payload: dict[str, Any]) -> dict[str, Any]:
        my_cls, my_cards, my_name = self._resolve_deck_input(
            payload.get("my_deck_id"),
            payload.get("my_deck_code"),
            default_id="dragon_ramp",
        )
        opp_cls, opp_cards, opp_name = self._resolve_deck_input(
            payload.get("opp_deck_id"),
            payload.get("opp_deck_code"),
            default_id="sword_midrange",
        )
        seed = int(payload.get("seed", int(time.time()) & 0xFFFF_FFFF))
        first = int(payload.get("first", 0))
        if first not in (0, 1):
            first = 0

        game = swb_core.new_game(my_cards, my_cls, opp_cards, opp_cls, seed, first)
        match_id = uuid.uuid4().hex[:12]
        session = MatchSession(
            match_id=match_id,
            game=game,
            my_deck=my_cards,
            my_class=my_cls,
            my_name=my_name,
            opp_deck=opp_cards,
            opp_class=opp_cls,
            opp_name=opp_name,
            seed=seed,
            logs=[f"新对局已创建：{my_name} vs {opp_name}（{'我方先手' if first == 0 else '敌方先手'}）"],
        )

        # 若敌方先进入决策（如敌方先手换牌），可选立即自动帮敌方换牌
        opp_actions_cn: list[str] = []
        if bool(payload.get("auto_opp", True)):
            opp_actions_cn = self._advance_opponent_turns(session)

        with self._lock:
            self._matches[match_id] = session
            view = self._enrich_view(session.game)
            logs = list(session.logs[-30:])

        return {
            "ok": True,
            "match_id": match_id,
            "my_deck_name": my_name,
            "opp_deck_name": opp_name,
            "state": view,
            "legal_actions": view["legal_actions"],
            "legal_actions_cn": view["legal_actions_cn"],
            "opp_actions_cn": opp_actions_cn,
            "logs": logs,
        }

    def _get_session(self, match_id: str) -> MatchSession:
        with self._lock:
            sess = self._matches.get(match_id)
        if sess is None:
            raise KeyError(f"对局不存在或已过期：{match_id}")
        return sess

    def _opp_revealed_from_game(self, game: swb_core.Game) -> dict[int, int]:
        view = json.loads(swb_core.live_view(game, 0))
        opp = view.get("opp") or {}
        return dict(Counter(int(c) for c in (opp.get("revealed") or [])))

    def _advance_opponent_turns(self, session: MatchSession, max_steps: int = 40) -> list[str]:
        """当轮到 AI 对手（seat 1）行动时，用精算大脑自动代打直到轮回我方或终局。"""
        opp_actions_cn: list[str] = []
        g = session.game
        steps = 0
        while not g.terminated and g.decision_player == 1 and steps < max_steps:
            # 仅传入对我方公开可见的线索（我方亮出牌，避免泄密）
            view_opp = json.loads(swb_core.live_view(g, 1))
            my_rev = dict(Counter(int(c) for c in ((view_opp.get("opp") or {}).get("revealed") or [])))
            dec = self._router.decide(
                game=g,
                my_deck_cards=session.opp_deck,
                my_class=session.opp_class,
                opp_class=session.my_class,
                opp_revealed=my_rev,
                time_budget_ms=500,
            )
            act = dec.recommended_action
            legal = g.legal_actions()
            if not legal:
                break
            if act not in legal:
                act = legal[0]
            txt = action_to_chinese(g, act, self._norm)
            g.step(act)
            msg = f"【敌方 AI】{txt}"
            opp_actions_cn.append(msg)
            session.logs.append(msg)
            steps += 1
        return opp_actions_cn

    def ai_analyze(self, payload: dict[str, Any]) -> dict[str, Any]:
        match_id = str(payload.get("match_id") or "")
        budget = int(payload.get("time_budget_ms", 1200))
        with self._lock:
            sess = self._matches.get(match_id)
            if sess is None:
                raise KeyError(f"对局不存在或已过期：{match_id}")
            game_copy = sess.game.clone_game()
            my_deck = list(sess.my_deck)
            my_cls = sess.my_class
            opp_cls = sess.opp_class

        opp_rev = self._opp_revealed_from_game(game_copy)
        dec: BrainDecision = self._router.decide(
            game=game_copy,
            my_deck_cards=my_deck,
            my_class=my_cls,
            opp_class=opp_cls,
            opp_revealed=opp_rev,
            time_budget_ms=budget,
        )
        return {
            "ok": True,
            "recommended_action": int(dec.recommended_action),
            "win_prob": round(float(dec.win_prob), 4),
            "is_lethal": bool(dec.is_lethal),
            "steps_cn": [
                {
                    "action_id": int(s.action_id),
                    "text_cn": s.text_cn,
                    "q_value": round(float(s.q_value), 4),
                }
                for s in dec.steps_cn
            ],
            "routed_model": dec.routed_model,
            "opp_top_archetypes": [
                {"name": name, "prob": round(float(prob), 4)}
                for name, prob in dec.opp_top_archetypes
            ],
            "opp_warnings_cn": list(dec.opp_warnings_cn),
            "elapsed_ms": round(float(dec.elapsed_ms), 2),
        }

    def step_match(self, payload: dict[str, Any]) -> dict[str, Any]:
        match_id = str(payload.get("match_id") or "")
        if "action_id" not in payload:
            raise ValueError("缺少 action_id 参数")
        action_id = int(payload["action_id"])
        auto_opp = bool(payload.get("auto_opp", True))

        with self._lock:
            sess = self._matches.get(match_id)
            if sess is None:
                raise KeyError(f"对局不存在或已过期：{match_id}")
            g = sess.game
            if g.terminated:
                raise ValueError("当前对局已结束，请开启新对局")
            legal = g.legal_actions()
            if action_id not in legal:
                raise ValueError(f"动作 {action_id} 在当前状态下不合法")

            actor = "我方" if g.decision_player == 0 else "敌方"
            txt = action_to_chinese(g, action_id, self._norm)
            g.step(action_id)
            sess.logs.append(f"【{actor}】{txt}")

            opp_actions_cn: list[str] = []
            if auto_opp and not g.terminated and g.decision_player == 1:
                opp_actions_cn = self._advance_opponent_turns(sess)

            if g.terminated:
                win_msg = "我方获胜！" if g.winner == 0 else "敌方获胜！"
                sess.logs.append(f"对局结束：{win_msg}")

            view = self._enrich_view(g)
            opp_rev = self._opp_revealed_from_game(g)
            logs = list(sess.logs[-30:])

        return {
            "ok": True,
            "state": view,
            "legal_actions": view["legal_actions"],
            "legal_actions_cn": view["legal_actions_cn"],
            "opp_actions_cn": opp_actions_cn,
            "opp_revealed": {str(k): v for k, v in opp_rev.items()},
            "logs": logs,
        }


def _query_param(qs: dict[str, list[str]], key: str, default: str = "") -> str:
    vals = qs.get(key)
    return vals[0] if vals else default


def _parse_host_header(raw_host: str) -> tuple[str, int | None]:
    cleaned = str(raw_host or "").strip()
    if not cleaned:
        return "", None
    parsed = urlparse(f"http://{cleaned}")
    host = (parsed.hostname or "").strip().lower()
    try:
        port = parsed.port
    except ValueError:
        return "", None
    return host, port


StudioGetHandler = Callable[[dict[str, list[str]]], Mapping[str, object]]
StudioPostHandler = Callable[[dict[str, Any]], Mapping[str, object]]


def _make_handler(
    state: WorkbenchState,
    *,
    bound_host: str = "127.0.0.1",
) -> type[BaseHTTPRequestHandler]:
    allowed_hosts: set[str] = set(_LOOPBACK_HOSTS)
    norm_bound = str(bound_host or "").strip().lower()
    if norm_bound and norm_bound not in ("0.0.0.0", "::", "*"):
        allowed_hosts.add(norm_bound)

    studio_data = state.studio.data
    studio_jobs = state.studio.jobs

    studio_get_routes: dict[str, StudioGetHandler] = {
        "/api/studio/overview": lambda _qs: state.studio.get_overview(),
        "/api/studio/models": lambda _qs: studio_data.get_models(),
        "/api/studio/airena/state": lambda _qs: studio_jobs.get_airena_state(),
        "/api/studio/replays": lambda qs: studio_data.get_replays(
            deck_id=_query_param(qs, "deck_id"),
            result=_query_param(qs, "result"),
            q=_query_param(qs, "q"),
        ),
        "/api/studio/replays/detail": lambda qs: studio_data.get_replay_detail(
            game_id=_query_param(qs, "game_id"),
            source_file=_query_param(qs, "source_file"),
        ),
        "/api/studio/engine": lambda _qs: studio_data.get_engine_overview(),
        "/api/studio/engine/cards": lambda qs: studio_data.search_engine_cards(
            q=_query_param(qs, "q"),
            class_id=_query_param(qs, "class_id"),
            set_id=_query_param(qs, "set_id"),
            limit=_query_param(qs, "limit", "80"),
        ),
        "/api/studio/engine/unknown_todo": lambda _qs: studio_data.get_unknown_todo_view(),
        "/api/studio/ops/diagnostics": lambda _qs: studio_data.get_ops_diagnostics(),
        "/api/studio/intel/opponent": lambda _qs: state.get_studio_opponent_intel(),
        "/api/studio/intel/timeline": lambda qs: state.get_studio_replay_timeline(
            limit=_query_param(qs, "limit", "120"),
        ),
        "/api/studio/intel/meta": lambda _qs: state.get_studio_meta_cache(),
    }

    studio_post_routes: dict[str, StudioPostHandler] = {
        "/api/studio/airena/locks": lambda p: studio_jobs.update_airena_locks(p),
        "/api/studio/airena/preflight": lambda p: studio_jobs.run_airena_preflight(p),
        "/api/studio/airena/drill": lambda p: studio_jobs.run_airena_drill(p),
        "/api/studio/airena/start": lambda p: studio_jobs.start_airena_job(p),
        "/api/studio/airena/stop": lambda p: studio_jobs.stop_airena_job(p),
        "/api/studio/intel/meta/sync": lambda p: state.trigger_studio_meta_sync(p),
        "/api/studio/intel/overlays": lambda p: state.update_studio_overlays(p),
        "/api/studio/ops/export_bundle": lambda p: studio_data.export_ops_diagnostic_bundle(p),
    }

    class WorkbenchHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # 保持测试与控制台输出整洁
            return

        def _send_json(self, status: int, body: Mapping[str, object]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "资源不存在"})
                return
            mime, _ = mimetypes.guess_type(str(path))
            if path.suffix == ".js":
                mime = "application/javascript; charset=utf-8"
            elif path.suffix == ".css":
                mime = "text/css; charset=utf-8"
            elif path.suffix == ".html":
                mime = "text/html; charset=utf-8"
            raw = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def _send_index_html(self, path: Path) -> None:
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "首页资源不存在"})
                return
            html = path.read_text(encoding="utf-8")
            meta_tag = f'<meta name="svwb-studio-csrf" content="{state.studio_csrf_token}" />\n</head>'
            if "</head>" in html:
                html = html.replace("</head>", meta_tag, 1)
            else:
                html = meta_tag + html
            raw = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "same-origin")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            if length > 1024 * 1024:
                raise ValueError("请求体过大")
            raw = self.rfile.read(length)
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON 请求体必须为对象")
            return obj

        def _extract_supplied_token(self) -> str:
            auth_hdr = str(self.headers.get("Authorization") or "")
            bearer = (
                auth_hdr[7:].strip()
                if auth_hdr.lower().startswith("bearer ")
                else ""
            )
            x_tok = str(self.headers.get("X-Brain-Token") or "").strip()
            return bearer or x_tok

        def _require_auth_if_configured(self) -> bool:
            """当启用访问令牌（显式配置或非回环绑定）时，统一校验 Authorization Bearer / X-Brain-Token。"""
            if state.verify_auth_token(self._extract_supplied_token()):
                return True
            self.close_connection = True
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"ok": False, "error": "缺少或无效的访问令牌（需提供 Authorization: Bearer 或 X-Brain-Token）"},
            )
            return False

        def _require_allowed_host(self) -> bool:
            """校验 Host 请求头属于回环或本机绑定白名单，防止 DNS Rebinding 攻击。"""
            raw_host = str(self.headers.get("Host") or "").strip()
            host_name, _ = _parse_host_header(raw_host)
            if host_name and host_name in allowed_hosts:
                return True
            self.close_connection = True
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"ok": False, "error": "非法的 Host 请求头（仅允许回环地址访问 Studio 接口）"},
            )
            return False

        def _require_studio_post_guards(self) -> bool:
            """对 /api/studio/* 写接口强制执行 Host + Origin + Content-Type + X-Studio-CSRF 四重防跨站门禁。"""
            if not self._require_allowed_host():
                return False

            sec_fetch_site = str(self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch_site and sec_fetch_site not in ("same-origin", "same-site", "none"):
                self.close_connection = True
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"ok": False, "error": "拒绝跨站请求（Sec-Fetch-Site 校验未通过）"},
                )
                return False

            origin_hdr = str(self.headers.get("Origin") or "").strip()
            if origin_hdr:
                parsed_origin = urlparse(origin_hdr)
                orig_host = (parsed_origin.hostname or "").strip().lower()
                _, req_port = _parse_host_header(str(self.headers.get("Host") or ""))
                try:
                    orig_port = parsed_origin.port
                except ValueError:
                    orig_port = None
                if (
                    parsed_origin.scheme not in ("http", "https")
                    or orig_host not in allowed_hosts
                    or (req_port is not None and orig_port is not None and orig_port != req_port)
                ):
                    self.close_connection = True
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"ok": False, "error": "拒绝跨源请求（Origin 不在本地回环白名单内）"},
                    )
                    return False

            raw_ct = str(self.headers.get("Content-Type") or "").strip()
            media_type = raw_ct.split(";", 1)[0].strip().lower()
            if media_type != "application/json":
                self.close_connection = True
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"ok": False, "error": "Studio 写接口仅接受 Content-Type: application/json"},
                )
                return False

            csrf_hdr = str(self.headers.get("X-Studio-CSRF") or "").strip()
            if not state.verify_studio_csrf(csrf_hdr):
                self.close_connection = True
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"ok": False, "error": "缺少或无效的 X-Studio-CSRF 令牌"},
                )
                return False

            return True

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/" or path == "/index.html":
                if not self._require_allowed_host():
                    return
                self._send_index_html(_STATIC_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                target = (_STATIC_DIR / rel).resolve()
                if _STATIC_DIR.resolve() not in target.parents:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "非法路径"})
                    return
                self._send_file(target)
                return
            if path == "/api/status":
                self._send_json(HTTPStatus.OK, state.get_status())
                return
            if path == "/api/actuator/status":
                self._send_json(HTTPStatus.OK, {"ok": True, **state.get_actuator_status()})
                return
            if path == "/api/brain/health":
                probe = "probe=1" in (parsed.query or "")
                if probe and not self._require_auth_if_configured():
                    return
                self._send_json(HTTPStatus.OK, state.get_brain_health(probe_remote=probe))
                return
            if path == "/api/missions/status":
                self._send_json(HTTPStatus.OK, state.get_missions_status())
                return
            if path == "/api/missions/plan":
                self._send_json(HTTPStatus.OK, state.get_missions_plan_readonly())
                return
            if path == "/api/missions/config":
                self._send_json(HTTPStatus.OK, state.get_missions_config())
                return
            if path == "/api/decks/live":
                self._send_json(HTTPStatus.OK, state.get_live_decks())
                return
            if path.startswith("/api/studio/"):
                if not self._require_allowed_host():
                    return
                if not self._require_auth_if_configured():
                    return
                handler_fn = studio_get_routes.get(path)
                if handler_fn is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知路由：{path}"})
                    return
                try:
                    qs = parse_qs(parsed.query or "", keep_blank_values=True)
                    self._send_json(HTTPStatus.OK, handler_fn(qs))
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                except Exception:
                    req_id = uuid.uuid4().hex[:10]
                    _LOGGER.exception("Studio GET 异常 [%s] %s", req_id, path)
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {
                            "ok": False,
                            "error": f"服务端内部异常（错误编号：{req_id}）",
                            "request_id": req_id,
                        },
                    )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知路由：{path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if not self._require_auth_if_configured():
                return
            if path.startswith("/api/studio/"):
                if not self._require_studio_post_guards():
                    return
                handler_fn = studio_post_routes.get(path)
                if handler_fn is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知路由：{path}"})
                    return
                try:
                    payload = self._read_json_body()
                    self._send_json(HTTPStatus.OK, handler_fn(payload))
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                except Exception:
                    req_id = uuid.uuid4().hex[:10]
                    _LOGGER.exception("Studio POST 异常 [%s] %s", req_id, path)
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {
                            "ok": False,
                            "error": f"服务端内部异常（错误编号：{req_id}）",
                            "request_id": req_id,
                        },
                    )
                return
            try:
                payload = self._read_json_body()
                if path == "/api/decks/import":
                    res = state.import_deck(payload)
                elif path == "/api/match/new":
                    res = state.new_match(payload)
                elif path == "/api/match/ai_analyze":
                    res = state.ai_analyze(payload)
                elif path == "/api/match/step":
                    res = state.step_match(payload)
                elif path in ("/api/actuator/config", "/api/actuator/toggle"):
                    res = state.configure_actuator(payload)
                elif path == "/api/brain/decide":
                    res = state.remote_brain_decide(payload)
                elif path == "/api/missions/plan":
                    res = state.plan_missions(payload)
                elif path == "/api/missions/config":
                    res = state.configure_missions(payload)
                elif path == "/api/decks/live":
                    res = state.update_live_decks(payload)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知路由：{path}"})
                    return
                self._send_json(HTTPStatus.OK, res)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"服务端异常：{exc}"})

    return WorkbenchHandler


class WorkbenchHTTPServer(ThreadingHTTPServer):
    """带子进程与敏感内存状态自动清理的试炼台 HTTP 服务器。"""

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        wb_state: WorkbenchState,
    ) -> None:
        self.wb_state = wb_state
        super().__init__(server_address, handler_cls)

    def server_close(self) -> None:
        try:
            self.wb_state.shutdown()
        finally:
            super().server_close()


def create_workbench_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    state: WorkbenchState | None = None,
    brain_token: str | None = None,
) -> WorkbenchHTTPServer:
    """创建本地中文 SVWB 人机对战与 AI 透视试炼台 HTTP 服务。"""
    wb_state = state or WorkbenchState()
    norm_host = str(host or "127.0.0.1").strip().lower()
    if brain_token is not None:
        wb_state.set_brain_auth_token(brain_token)
    if norm_host not in _LOOPBACK_HOSTS and not wb_state.get_brain_auth_token():
        generated = wb_state.set_brain_auth_token(secrets.token_urlsafe(24))
        _LOGGER.warning(
            "非回环地址绑定 (%s)，已自动生成写接口访问令牌（Authorization: Bearer / X-Brain-Token）：%s",
            host,
            generated,
        )
    handler_cls = _make_handler(wb_state, bound_host=norm_host)
    return WorkbenchHTTPServer((host, int(port)), handler_cls, wb_state)


def main() -> None:
    parser = argparse.ArgumentParser(description="SVWB 本地中文 AI 对战试炼台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--brain-token", default=None, help="可选写接口 / 远程大脑访问令牌")
    args = parser.parse_args()

    srv = create_workbench_server(host=args.host, port=args.port, brain_token=args.brain_token)
    actual_host, actual_port = srv.server_address
    print(f"SVWB 本地中文 AI 试炼台已启动：http://{actual_host}:{actual_port}")
    tok = srv.wb_state.get_brain_auth_token()
    if tok:
        print(f"写接口 / 远程大脑访问令牌（Authorization: Bearer / X-Brain-Token）：{tok}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()

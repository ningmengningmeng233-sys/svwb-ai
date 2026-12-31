"""一键启动本地 8765 对战试炼台与真机「影子参谋悬浮窗」CLI（含自动附着、零注入根扫描与 DPI 适配）。"""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import ctypes.wintypes as wt
import json
import logging
from pathlib import Path
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

from svwb_ai import swb_core
from svwb_ai.actuator.coords import BoardCoordMapper, load_coord_overrides
from svwb_ai.actuator.executor import ActuatorController
from svwb_ai.brain.remote_client import BrainBackend, RemoteBrainClient
from svwb_ai.brain.router import BrainDecision, BrainRouter, END_TURN
from svwb_ai.decks import DeckRegistry, decode_any_deckcode
from svwb_ai.missions.lobby_driver import ZeroOcrLobbyDriver
from svwb_ai.missions.models import AutopilotDecision, to_plain_dict
from svwb_ai.observer.il2cpp_readonly import DualClientReader, RawBattleFrame, enumerate_processes
from svwb_ai.observer.ledger import MatchLedger
from svwb_ai.observer.mem_reflection import DynamicIl2CppReader, LayoutError, ReflectionError
from svwb_ai.overlay.advisor_window import ShadowAdvisorOverlay
from svwb_ai.overlay.multi_windows import MultiWindowOverlayManager
from svwb_ai.overlay.view_model import AdvisorViewModel
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.utils.win_guards import (
    SingleInstanceMutex,
    WindowRectFollower,
    check_elevation_preflight,
)
from svwb_ai.web.server import LobbySnapshot, WorkbenchState, create_workbench_server

if TYPE_CHECKING:
    from svwb_ai.observer.master_memory import MasterMemoryReader

_LOGGER = logging.getLogger(__name__)


def _enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        # Per-Monitor V2 DPI Awareness (-4)，防止高分屏缩放导致坐标整体偏移
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


_MUMU_RENDERER_EXE_NAMES: tuple[str, ...] = (
    "mumuplayer.exe",
    "mumunxmain.exe",
    "mumuplayerglobal.exe",
)


def _find_visible_hwnd_for_pids(target_pids: set[int], *, min_w: int = 640, min_h: int = 360) -> int | None:
    if sys.platform != "win32" or not target_pids:
        return None
    found: list[tuple[int, int]] = []  # (area, hwnd)
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        user32.EnumWindows.argtypes = (WNDENUMPROC, wt.LPARAM)
        user32.EnumWindows.restype = wt.BOOL
        user32.IsWindowVisible.argtypes = (wt.HWND,)
        user32.IsWindowVisible.restype = wt.BOOL
        user32.IsIconic.argtypes = (wt.HWND,)
        user32.IsIconic.restype = wt.BOOL
        user32.GetWindowThreadProcessId.argtypes = (wt.HWND, ctypes.POINTER(wt.DWORD))
        user32.GetWindowThreadProcessId.restype = wt.DWORD
        user32.GetClientRect.argtypes = (wt.HWND, ctypes.POINTER(wt.RECT))
        user32.GetClientRect.restype = wt.BOOL

        def _cb(hwnd: int, _lparam: int) -> bool:
            h = wt.HWND(int(hwnd))
            if not user32.IsWindowVisible(h) or user32.IsIconic(h):
                return True
            proc_id = wt.DWORD(0)
            user32.GetWindowThreadProcessId(h, ctypes.byref(proc_id))
            if int(proc_id.value) in target_pids:
                rc = wt.RECT()
                if user32.GetClientRect(h, ctypes.byref(rc)):
                    w = int(rc.right - rc.left)
                    h_px = int(rc.bottom - rc.top)
                    if w >= min_w and h_px >= min_h:
                        found.append((w * h_px, int(hwnd)))
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)
    except Exception:
        return None
    if not found:
        return None
    found.sort(key=lambda item: item[0], reverse=True)
    return found[0][1]


def _find_game_hwnd(pid: int, client_profile: str = "") -> int | None:
    """按 64 位安全 Win32 签名定位游戏主渲染窗（过滤 <640x360 辅窗，MuMu 无头 VMM 回退渲染器进程）。"""
    if sys.platform != "win32" or pid <= 0:
        return None
    hwnd = _find_visible_hwnd_for_pids({int(pid)})
    if hwnd is not None:
        return hwnd
    if str(client_profile or "").strip().lower() == "mumu_android":
        renderer_pids = {
            int(p) for p, name in enumerate_processes() if name.lower() in _MUMU_RENDERER_EXE_NAMES
        }
        if renderer_pids:
            return _find_visible_hwnd_for_pids(renderer_pids)
    return None


def build_ranked_candidates(decision: BrainDecision, phase: str) -> list[int]:
    """从 BrainDecision.action_q 构建有序 Top-K 候选列表，并在 main 阶段末尾追加 END_TURN 兜底防烧绳。"""
    ranked: list[int] = [int(decision.recommended_action)]
    action_q = getattr(decision, "action_q", None)
    if isinstance(action_q, dict) and action_q:
        ordered = sorted(action_q.items(), key=lambda kv: float(kv[1]), reverse=True)
        for aid, _q in ordered:
            aid_i = int(aid)
            if aid_i not in ranked:
                ranked.append(aid_i)
    if str(phase or "").strip().lower() == "main" and END_TURN not in ranked:
        ranked.append(END_TURN)
    return ranked


def _extract_follow_up_choices(
    game: Any,
    root_aid: int,
    decision: Any,
) -> list[tuple[int, dict[str, Any]]]:
    """当 root_aid 在引擎内触发模式/目标子选择（45..76）时，提取大脑规划好的后续选择序列。"""
    if game is None:
        return []
    try:
        sim = game.clone_game()
        dp0 = sim.decision_player
        sim.step(int(root_aid))
    except Exception:
        return []
    planned = [int(s.action_id) for s in (getattr(decision, "steps_cn", None) or [])]
    planned_tail = planned[1:] if (planned and planned[0] == int(root_aid)) else []
    tail_idx = 0
    out: list[tuple[int, dict[str, Any]]] = []
    for _ in range(4):
        if sim.terminated or sim.decision_player != dp0:
            break
        legals = [int(a) for a in sim.legal_actions()]
        if not legals or not all(45 <= a < 79 for a in legals):
            break
        real_opt_cnt = 0
        for a in legals:
            d_cnt = _describe_action_safe(sim, a) or {}
            if d_cnt.get("choice_kind") not in ("cancel", "confirm"):
                real_opt_cnt += 1
        picked: int | None = None
        if tail_idx < len(planned_tail) and planned_tail[tail_idx] in legals:
            picked = planned_tail[tail_idx]
            tail_idx += 1
        else:
            for a in legals:
                d_probe = _describe_action_safe(sim, a) or {}
                if d_probe.get("choice_kind") not in ("cancel",):
                    picked = a
                    break
            if picked is None:
                picked = legals[0]
        desc = dict(_describe_action_safe(sim, picked) or {})
        if desc.get("choice_kind") in ("cancel", "confirm"):
            break
        if real_opt_cnt >= 2:
            desc.setdefault("_real_option_count", real_opt_cnt)
            desc.setdefault("option_count", real_opt_cnt)
        out.append((picked, desc))
        try:
            sim.step(int(picked))
        except Exception:
            break
    return out


def _describe_action_safe(game: Any, action_id: int) -> dict[str, Any] | None:
    """同时兼容模块函数 `swb_core.describe_action(game, aid)` 与实例方法 `game.describe_action(aid)`。"""
    if game is None:
        return None
    raw: Any = None
    try:
        if hasattr(swb_core, "describe_action"):
            raw = swb_core.describe_action(game, int(action_id))
        elif hasattr(game, "describe_action"):
            raw = game.describe_action(int(action_id))
    except Exception:
        try:
            if hasattr(game, "describe_action"):
                raw = game.describe_action(int(action_id))
        except Exception:
            return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw:
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def _resolve_initial_deck(deck_arg: str | None) -> list[int]:
    if not deck_arg:
        return []
    reg = DeckRegistry.default()
    aces = reg.ace_decks()
    if deck_arg in aces:
        return list(aces[deck_arg].cards)
    for m in reg.meta_archetypes():
        if m.id == deck_arg:
            return list(m.cards)
    _, cards = decode_any_deckcode(deck_arg)
    return list(cards)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="一键启动 SVWB 本地 8765 试炼台与真机影子参谋悬浮窗"
    )
    parser.add_argument("--host", default="127.0.0.1", help="本地试炼台绑定地址")
    parser.add_argument("--port", type=int, default=8765, help="本地试炼台端口")
    parser.add_argument("--deck", default=None, help="己方卡组 ID（如 dragon_ramp）或国服/BYD1 卡组码")
    parser.add_argument("--headless", action="store_true", help="无头模式运行悬浮窗（不创建 GUI）")
    parser.add_argument("--hide-hud", action="store_true", help="隐藏桌面置顶悬浮窗（保留实机读盘、网页总控台与自动代打）")
    parser.add_argument("--allow-mid-match", action="store_true", help="允许私人房中途接入直接代打（跳过 mid_match_degraded 锁）")
    parser.add_argument("--no-overlay", action="store_true", help="仅启动本地试炼台，不启动悬浮窗")
    parser.add_argument("--poll-ms", type=int, default=120, help="内存轮询间隔（毫秒）")
    parser.add_argument("--once", action="store_true", help="执行单次刷新后退出（用于冒烟检查）")
    parser.add_argument(
        "--missions-auto",
        action="store_true",
        help="启用零 OCR 每日任务自动调度与托管（默认排无限天梯）",
    )
    parser.add_argument(
        "--chest-farm",
        action="store_true",
        help="每日任务清完后切至最高胜率主力卡组续打无限天梯刷宝箱",
    )
    parser.add_argument(
        "--chest-limit",
        type=int,
        default=5,
        help="每日刷宝箱上限（默认 5）",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=20,
        help="单次托管最大对局数（默认 20）",
    )
    parser.add_argument(
        "--max-consecutive-losses",
        type=int,
        default=6,
        help="连续失败熔断停机阈值（默认 6）",
    )
    parser.add_argument(
        "--remote-brain-url",
        default="",
        help="可选远程精算大脑 HTTP 地址（如 http://192.168.1.100:8765）",
    )
    parser.add_argument(
        "--brain-token",
        default=None,
        help="可选写接口与远程大脑访问令牌（绑定非回环地址且未提供时将自动生成并打印）",
    )
    parser.add_argument(
        "--master-memory",
        default=None,
        help="可选本地 MasterMemory 主数据文件路径（mastermemory.bytes）",
    )
    parser.add_argument(
        "--coords-file",
        default=None,
        help="可选 16:9 归一化大厅/任务校准坐标 JSON 覆盖文件路径",
    )
    return parser


class _DynamicBrainBackend:
    """支持运行期在 Web 控制台热切换 Remote Brain URL 的动态推理后端。"""

    def __init__(self, local_router: BrainRouter, wb_state: WorkbenchState) -> None:
        self._local_router = local_router
        self._wb_state = wb_state
        self._cached_url: str = ""
        self._cached_token: str | None = None
        self._remote_client: RemoteBrainClient | None = None

    def decide(
        self,
        game: swb_core.Game,
        my_deck_cards: list[int],
        my_class: int,
        opp_class: int,
        opp_revealed: dict[int, int] | None = None,
        time_budget_ms: int = 1200,
    ) -> BrainDecision:
        url = self._wb_state.get_remote_brain_url()
        if not url:
            self._cached_url = ""
            self._cached_token = None
            self._remote_client = None
            return self._local_router.decide(
                game=game,
                my_deck_cards=my_deck_cards,
                my_class=my_class,
                opp_class=opp_class,
                opp_revealed=opp_revealed,
                time_budget_ms=time_budget_ms,
            )
        auth_tok = self._wb_state.get_brain_auth_token()
        if self._remote_client is None or self._cached_url != url or self._cached_token != auth_tok:
            self._cached_url = url
            self._cached_token = auth_tok
            self._remote_client = RemoteBrainClient(
                base_url=url,
                fallback_router=self._local_router,
                auth_token=auth_tok,
            )
        return self._remote_client.decide(
            game=game,
            my_deck_cards=my_deck_cards,
            my_class=my_class,
            opp_class=opp_class,
            opp_revealed=opp_revealed,
            time_budget_ms=time_budget_ms,
        )


def _init_master_memory(
    explicit_path: str | None,
    *,
    discover_local: bool,
) -> tuple[MasterMemoryReader | None, dict[str, Any]]:
    try:
        from svwb_ai.observer.master_memory import MasterMemoryReader
    except ImportError:
        return None, {"available": False, "path": "", "source": "builtin_fallback"}

    try:
        if explicit_path:
            mm = MasterMemoryReader.from_file(explicit_path)
            return mm, {"available": True, "path": str(explicit_path), "source": "explicit_path"}
        if discover_local:
            discovered = MasterMemoryReader.discover_with_xor()
            if discovered is not None:
                found_path, xor_key = discovered
                mm = MasterMemoryReader.from_file(found_path, xor_key=xor_key)
                return mm, {"available": True, "path": str(found_path), "source": "auto_discovered"}
    except (OSError, ValueError, RuntimeError) as exc:
        _LOGGER.warning("加载 MasterMemory 失败，降级使用内置字典：%s", exc)
    return None, {"available": False, "path": str(explicit_path or ""), "source": "builtin_fallback"}


def record_battle_frame_outcome(
    frame: RawBattleFrame,
    wb_state: WorkbenchState,
    *,
    already_recorded: bool = False,
) -> bool:
    """根据 `RawBattleFrame.me_result`（1=胜, 2=负, None/0=未决）精确记账，未知结果绝不记为失败。"""
    if already_recorded:
        return True
    if frame.phase != "ended":
        return False
    res_code = frame.me_result
    if res_code not in (1, 2):
        return False
    won = res_code == 1
    wb_state.record_match_outcome(won)
    return True


def update_battle_lifecycle_state(
    frame: RawBattleFrame | None,
    wb_state: WorkbenchState,
    *,
    in_battle_event: threading.Event,
    match_result_recorded: bool,
) -> bool:
    """统一维护对局中/已结束/大厅生命周期：终局记账后立即解除 in_battle_event，恢复大厅托管。"""
    if frame is None:
        in_battle_event.clear()
        return False
    if frame.phase == "ended" or frame.me_result in (1, 2):
        recorded = record_battle_frame_outcome(
            frame,
            wb_state,
            already_recorded=match_result_recorded,
        )
        in_battle_event.clear()
        return recorded
    in_battle_event.set()
    if frame.phase in ("mulligan", "main"):
        return False
    return match_result_recorded


def _publish_lobby_snapshot(
    wb_state: WorkbenchState,
    *,
    read_ok: bool,
    screen: str,
    missions_payload: list[dict[str, Any]] | None = None,
    chest_payload: dict[str, Any] | None = None,
    error: str = "",
) -> LobbySnapshot:
    decks_info = wb_state.get_live_decks(refresh_disk=False)
    active = decks_info.get("active_deck")
    status = wb_state.get_missions_status()
    missions_list = (
        list(missions_payload)
        if missions_payload is not None
        else list(status.get("missions") or [])
    )
    chest_dict = (
        chest_payload
        if chest_payload is not None
        else (status.get("chest_state") if isinstance(status.get("chest_state"), dict) else {})
    )
    chest_popup_open = bool(
        chest_dict.get("campaign_active") and int(chest_dict.get("reward_count", 0)) > 0
    )
    snapshot: LobbySnapshot = {
        "read_ok": bool(read_ok),
        "error": str(error or ""),
        "screen": str(screen or "lobby"),
        "missions": missions_list,
        "chest_popup_open": chest_popup_open,
        "selected_deck_id": active.get("deck_id") if isinstance(active, dict) else None,
        "updated_at": time.monotonic(),
    }
    wb_state.update_lobby_snapshot(snapshot)
    return snapshot


def _collect_lobby_state(
    *,
    read_decks_fn: Callable[[], Sequence[Any] | None] | None,
    read_missions_fn: Callable[[], Sequence[Any] | None] | None,
    read_chest_fn: Callable[[], Any] | None,
    wb_state: WorkbenchState,
    screen_fn: Callable[[], str] | None = None,
    error_prefix: str = "大厅任务/卡组同步失败",
    stop_event: threading.Event | None = None,
) -> bool:
    """单一真源大厅数据采集器：严格区分 None（未读/不可用）与 []（真实清空），更新缓存快照。"""
    try:
        decks_payload: list[dict[str, Any]] | None = None
        if callable(read_decks_fn):
            raw_decks = read_decks_fn()
            if raw_decks is not None:
                decks_payload = [to_plain_dict(d) for d in raw_decks]

        missions_payload: list[dict[str, Any]] | None = None
        if callable(read_missions_fn):
            raw_missions = read_missions_fn()
            if raw_missions is not None:
                missions_payload = [to_plain_dict(m) for m in raw_missions]

        chest_payload: dict[str, Any] | None = None
        if callable(read_chest_fn):
            chest_raw = read_chest_fn()
            if chest_raw is not None:
                chest_payload = to_plain_dict(chest_raw)

        wb_state.update_missions_runtime(
            live_decks=decks_payload,
            missions=missions_payload,
            chest_state=chest_payload,
            error="",
        )
        _publish_lobby_snapshot(
            wb_state,
            read_ok=True,
            screen=screen_fn() if callable(screen_fn) else "lobby",
            missions_payload=missions_payload,
            chest_payload=chest_payload,
            error="",
        )
        return True
    except (OSError, ReflectionError, LayoutError, RuntimeError, ValueError, TypeError) as exc:
        if stop_event is not None and stop_event.is_set():
            return False
        err_msg = f"{error_prefix}：{exc}"
        _LOGGER.warning("%s", err_msg)
        wb_state.record_read_failure(str(exc))
        wb_state.update_missions_runtime(error=err_msg)
        _publish_lobby_snapshot(wb_state, read_ok=False, screen="lobby", error=str(exc))
        return False


def _step_autopilot_from_cached_state(
    *,
    wb_state: WorkbenchState,
    actuator: ActuatorController,
    lobby_driver: ZeroOcrLobbyDriver | None = None,
    drive_lobby: bool = False,
) -> AutopilotDecision | None:
    """仅基于内存缓存状态推进每日任务规划与大厅驱动（绝不触发同步全堆扫描）。"""
    if not wb_state.is_missions_enabled():
        return None

    if actuator.mouse.is_emergency_stopped():
        wb_state.record_emergency_stop()
        wb_state.update_missions_runtime()
        return None

    if wb_state.is_guard_paused():
        return None

    status = wb_state.plan_missions({})
    if not (status.get("missions") or []):
        return None

    decision = wb_state.get_last_decision()
    if decision is None:
        return None

    if decision.action == "stop_done":
        wb_state.configure_missions({"enabled": False})
        return decision
    if decision.action in ("stop_paused", "wait_manual"):
        return decision

    if drive_lobby and lobby_driver is not None:
        res = lobby_driver.execute_decision(decision, scheduler=wb_state.scheduler)
        if not res.ok:
            wb_state.update_missions_runtime(error=res.message_cn)
        else:
            wb_state.update_missions_runtime(error="")
    return decision


class _LobbySyncWorker:
    """后台守护线程：节流执行大厅全堆扫描并刷新 WorkbenchState 缓存快照，零阻塞 120ms 主循环。"""

    def __init__(
        self,
        *,
        reader: DualClientReader,
        wb_state: WorkbenchState,
        mm_reader: Any = None,
        interval_sec: float = 3.0,
        in_battle_event: threading.Event | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._reader = reader
        self._wb_state = wb_state
        self._mm_reader = mm_reader
        self._interval_sec = max(0.05, float(interval_sec))
        self._in_battle_event = in_battle_event or threading.Event()
        self._stop_event = stop_event or threading.Event()
        self._wake_event = threading.Event()
        self._last_sync_ts: float = 0.0
        self._worker_backend: Any = None
        self._worker_dyn: DynamicIl2CppReader | None = None
        self._thread: threading.Thread | None = None

    def trigger_refresh(self) -> None:
        """唤醒后台大厅同步线程执行按需轻量刷新（用于大厅点击后即时核验）。"""
        self._wake_event.set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run,
            name="svwb-lobby-sync",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 1.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _ensure_worker_reader(self) -> DynamicIl2CppReader | None:
        backend = self._reader.backend
        if backend is None or not backend.is_alive():
            self._worker_backend = None
            self._worker_dyn = None
            return None
        if backend is not self._worker_backend or self._worker_dyn is None:
            self._worker_backend = backend
            self._worker_dyn = DynamicIl2CppReader(backend, stop_fn=self._stop_event.is_set)
        return self._worker_dyn

    def sync_once(self) -> bool:
        """执行一次后台大厅反射读取并更新 wb_state 缓存快照。"""
        if self._stop_event.is_set():
            return False
        if self._in_battle_event.is_set():
            _publish_lobby_snapshot(self._wb_state, read_ok=True, screen="battle")
            return False

        dyn = self._ensure_worker_reader()
        if dyn is None:
            return False

        self._wb_state.set_missions_loading(True)
        base_map = self._mm_reader.card_base_map() if self._mm_reader is not None else {}
        hash_map = self._mm_reader.card_hash_map() if self._mm_reader is not None else None
        base_of = (lambda cid: base_map.get(cid, cid)) if base_map else None

        def _read_decks() -> list[Any]:
            decks = dyn.read_decks(base_of=base_of, hash_of=hash_map) or []
            if decks:
                self._reader.deck_cache.update(decks)
            return decks

        return _collect_lobby_state(
            read_decks_fn=_read_decks,
            read_missions_fn=lambda: dyn.read_missions(master=self._mm_reader),
            read_chest_fn=dyn.read_victory_chest,
            wb_state=self._wb_state,
            screen_fn=lambda: self._reader.detect_ui_screen(
                in_battle=self._in_battle_event.is_set(),
                missions=self._wb_state.get_missions_status().get("missions"),
                chest_state=self._wb_state.get_missions_status().get("chest_state"),
                dynamic_reader=dyn,
            ),
            error_prefix="后台大厅任务/卡组同步失败",
            stop_event=self._stop_event,
        )

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.clear()
            now = time.monotonic()
            if now - self._last_sync_ts >= 0.15:
                self._last_sync_ts = now
                self.sync_once()
            self._wake_event.wait(self._interval_sec)


def sync_lobby_and_step_autopilot(
    *,
    reader: Any,
    wb_state: WorkbenchState,
    actuator: ActuatorController,
    mm_reader: Any = None,
    lobby_driver: ZeroOcrLobbyDriver | None = None,
    drive_lobby: bool = False,
) -> AutopilotDecision | None:
    """同步大厅卡组/任务/宝箱，并在「一键托管」开启且非对局状态时执行一步核验驱动。"""
    read_decks_fn = getattr(reader, "read_lobby_decks", None)
    read_missions_fn = getattr(reader, "read_daily_missions", None)
    read_chest_fn = getattr(reader, "read_victory_chest", None)
    detect_screen_fn = getattr(reader, "detect_ui_screen", None)
    ok = _collect_lobby_state(
        read_decks_fn=read_decks_fn if callable(read_decks_fn) else None,
        read_missions_fn=(lambda: read_missions_fn(master=mm_reader)) if callable(read_missions_fn) else None,
        read_chest_fn=read_chest_fn if callable(read_chest_fn) else None,
        wb_state=wb_state,
        screen_fn=(
            (
                lambda: detect_screen_fn(
                    in_battle=False,
                    missions=wb_state.get_missions_status().get("missions"),
                    chest_state=wb_state.get_missions_status().get("chest_state"),
                )
            )
            if callable(detect_screen_fn)
            else None
        ),
        error_prefix="大厅任务/卡组同步失败",
    )
    if not ok:
        return None
    return _step_autopilot_from_cached_state(
        wb_state=wb_state,
        actuator=actuator,
        lobby_driver=lobby_driver,
        drive_lobby=drive_lobby,
    )


def run_advisor_loop(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    deck: str | None = None,
    headless: bool = False,
    hide_hud: bool = False,
    allow_mid_match: bool = False,
    no_overlay: bool = False,
    poll_ms: int = 120,
    once: bool = False,
    missions_auto: bool = False,
    chest_farm: bool = False,
    chest_limit: int = 5,
    max_games: int = 20,
    max_consecutive_losses: int = 6,
    remote_brain_url: str = "",
    brain_token: str | None = None,
    master_memory: str | None = None,
    coords_file: str | None = None,
) -> None:
    """同时拉起本地试炼台、影子参谋悬浮窗、每日任务托管与闭环自动出牌控制器。"""
    if not headless:
        _enable_dpi_awareness()
        elev_info = check_elevation_preflight()
        if not elev_info.get("is_elevated"):
            _LOGGER.info("权限预检：%s", elev_info.get("message_cn"))
    instance_mutex: SingleInstanceMutex | None = None
    if not once and not headless:
        instance_mutex = SingleInstanceMutex(Path(__file__).resolve().parents[1], tag=f"advisor_{port}")
        if not instance_mutex.acquire():
            raise RuntimeError(
                f"检测到同目录已存在运行中的 SVWB 参谋实例（端口 {port}），已拒绝重复双开"
            )
    ensure_bundle_loaded()
    coord_overrides = load_coord_overrides(coords_file) if coords_file else None
    deck_cards = _resolve_initial_deck(deck)
    ledger = MatchLedger(deck_list=deck_cards)
    actuator = ActuatorController()
    actuator.config.allow_mid_match = bool(allow_mid_match)
    actuator.config.expand_hand_before_play = not bool(headless)
    if coord_overrides:
        actuator.coords = actuator.coords.with_overrides(coord_overrides)
    router = BrainRouter()
    wb_state = WorkbenchState(router=router, ledger=ledger, actuator=actuator)

    automation_mode = "continue_chest_farm" if chest_farm else "stop_when_missions_done"
    wb_state.configure_missions(
        {
            "enabled": bool(missions_auto or chest_farm),
            "automation_mode": automation_mode,
            "chest_daily_limit": int(chest_limit),
            "max_games": int(max_games),
            "max_consecutive_losses": int(max_consecutive_losses),
            "remote_brain_url": str(remote_brain_url or "").strip(),
            "master_memory_path": str(master_memory or ""),
        }
    )
    mm_reader, mm_info = _init_master_memory(
        master_memory,
        discover_local=bool((missions_auto or chest_farm) and not once),
    )
    wb_state.update_missions_runtime(master_memory_info=mm_info)

    decision_backend: BrainBackend = _DynamicBrainBackend(router, wb_state)

    server = create_workbench_server(
        host=host,
        port=port,
        state=wb_state,
        brain_token=brain_token,
    )
    actual_host, actual_port = server.server_address
    srv_thread = threading.Thread(
        target=server.serve_forever,
        name="svwb-workbench-http",
        daemon=True,
    )
    srv_thread.start()
    print(f"SVWB 本地中文 AI 试炼台已启动：http://{actual_host}:{actual_port}")
    active_token = wb_state.get_brain_auth_token()
    if active_token:
        print(f"写接口 / 远程大脑访问令牌（Authorization: Bearer / X-Brain-Token）：{active_token}")

    if no_overlay:
        try:
            if not once:
                while True:
                    time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            actuator.close()
            server.shutdown()
            server.server_close()
            if instance_mutex is not None:
                instance_mutex.release()
        return

    reader = DualClientReader()
    in_battle_event = threading.Event()
    lobby_stop_event = threading.Event()
    lobby_worker = _LobbySyncWorker(
        reader=reader,
        wb_state=wb_state,
        mm_reader=mm_reader,
        interval_sec=3.0,
        in_battle_event=in_battle_event,
        stop_event=lobby_stop_event,
    )
    if not once:
        lobby_worker.start()

    def _read_lobby_snapshot_with_wake() -> LobbySnapshot:
        lobby_worker.trigger_refresh()
        return wb_state.get_lobby_snapshot()

    lobby_driver = ZeroOcrLobbyDriver(
        actuator.coords,
        actuator.mouse,
        emergency_stop=actuator.mouse.is_emergency_stopped,
        state_reader=_read_lobby_snapshot_with_wake,
        verify_timeout_sec=4.0,
    )
    view_model = AdvisorViewModel()
    overlay_headless = bool(headless or hide_hud)
    overlay = ShadowAdvisorOverlay(view_model=view_model, headless=overlay_headless)
    overlay_layout_path = Path(__file__).resolve().parents[1] / "data" / "overlay_layout.json"
    multi_overlay = MultiWindowOverlayManager(
        headless=overlay_headless,
        master=getattr(overlay, "_root", None),
        layout_path=None if (once or overlay_headless) else overlay_layout_path,
    )
    wb_state.attach_multi_overlay(multi_overlay)
    last_mpo_timeline_try = 0.0
    sleep_sec = max(0.02, float(poll_ms) / 1000.0)
    last_attach_try = 0.0
    last_scan_try = 0.0
    last_lobby_step = 0.0
    last_rect_sync = 0.0
    last_hwnd_rebind = 0.0
    active_hwnd: int | None = None
    last_spec_sig: str | None = None
    last_game: Any = None
    last_decision: Any = None
    last_action_desc: dict[str, Any] | None = None
    match_result_recorded = False

    def _query_active_client_rect() -> tuple[int, int, int, int] | None:
        if not active_hwnd:
            return None
        try:
            mapped = BoardCoordMapper.from_hwnd(
                active_hwnd,
                overrides=coord_overrides,
                client_profile=actuator.config.client_profile,
            )
            return (mapped.client_left, mapped.client_top, mapped.client_width, mapped.client_height)
        except Exception:
            return None

    def _apply_followed_rect(rect: tuple[int, int, int, int]) -> None:
        l_px, t_px, w_px, h_px = rect
        updated_coords = BoardCoordMapper.from_client_rect(
            l_px,
            t_px,
            w_px,
            h_px,
            overrides=coord_overrides,
            client_profile=actuator.config.client_profile,
        )
        actuator.coords = updated_coords
        lobby_driver.coords = updated_coords
        multi_overlay.snap_to_game_rect(l_px, t_px, w_px, h_px)

    rect_follower = WindowRectFollower(_query_active_client_rect, _apply_followed_rect)

    def _poll_latest_snap():
        nxt = reader.read_frame()
        if nxt is None:
            return None
        return ledger.ingest_frame(nxt)

    try:
        while True:
            now = time.monotonic()
            # 1. 自动只读附着国服/国际服/MuMu 12 全端客户端，并在附着后动态绑定窗口真实坐标
            if reader.session is None and not once and (now - last_attach_try >= 2.0):
                last_attach_try = now
                sess = reader.attach_any()
                if sess is not None:
                    actuator.config.client_profile = sess.profile
                    if not headless:
                        active_hwnd = _find_game_hwnd(sess.pid, sess.profile)
                        if active_hwnd:
                            rect_follower.poll_once()
                            last_rect_sync = now
                    if reader.dynamic_reader is not None:
                        print("[AI] 正在一次性预热对局类内存地址缓存（约 30 秒，后续每局秒连）...", flush=True)
                        try:
                            reader.dynamic_reader.find_classes(
                                ("BattleViewServerData", "BattleStatePlayerMpo"),
                                max_scan_bytes=8192 * 1024 * 1024,
                                deadline=time.monotonic() + 60.0,
                            )
                            print(
                                f"[AI] 类地址预热完成：{sorted(reader.dynamic_reader.klass.keys())}",
                                flush=True,
                            )
                        except Exception as exc:
                            _LOGGER.warning("预热对局类地址跳过：%s", exc)

            # 1.5 500ms 动态窗口尺寸与位置跟随（含窗口失焦/最小化恢复后的定期重绑）
            if not headless and reader.session is not None:
                if active_hwnd is None and (now - last_hwnd_rebind >= 2.0):
                    last_hwnd_rebind = now
                    active_hwnd = _find_game_hwnd(reader.session.pid, reader.session.profile)
                if active_hwnd is not None and (now - last_rect_sync >= 0.5):
                    last_rect_sync = now
                    if _query_active_client_rect() is None:
                        active_hwnd = None
                    else:
                        rect_follower.poll_once()

            # 2. 读取当前帧、25s 停滞/牌库突跳检测与终局记账，再在需要时节流重扫根指针
            frame = reader.read_frame()
            reader.note_frame_progress(frame, now)
            force_rescan, rescan_reason = reader.should_force_rescan(now)
            if force_rescan:
                _LOGGER.info("触发对局内存根指针自动重扫（原因：%s）", rescan_reason)
                reader.battle_view_server_data_address = None
                reader.root_address = None
                reader.me_mpo_address = None
                reader.opp_mpo_address = None
            match_result_recorded = update_battle_lifecycle_state(
                frame,
                wb_state,
                in_battle_event=in_battle_event,
                match_result_recorded=match_result_recorded,
            )
            is_ended_frame = frame is not None and (
                frame.phase == "ended" or frame.me_result in (1, 2)
            )
            if (
                reader.session is not None
                and not once
                and (
                    force_rescan
                    or (not reader.root_address and not reader.me_mpo_address and not reader.battle_view_server_data_address)
                    or is_ended_frame
                )
                and (force_rescan or (now - last_scan_try >= 3.0))
            ):
                last_scan_try = now
                if reader.discover_battle_roots(max_scan_mb=8192, timeout_sec=60.0):
                    print("[AI] 已成功定位实时对局内存根指针，开始读盘！", flush=True)
                    frame = reader.read_frame()
                    match_result_recorded = update_battle_lifecycle_state(
                        frame,
                        wb_state,
                        in_battle_event=in_battle_event,
                        match_result_recorded=match_result_recorded,
                    )
                    is_ended_frame = frame is not None and (
                        frame.phase == "ended" or frame.me_result in (1, 2)
                    )

            # 2.5 非阻塞大厅托管：无对局或刚终局时读取后台缓存快照推进任务/续排
            if (
                (frame is None or is_ended_frame)
                and reader.session is not None
                and not once
                and wb_state.is_missions_enabled()
                and (now - last_lobby_step >= 3.0)
            ):
                last_lobby_step = now
                _step_autopilot_from_cached_state(
                    wb_state=wb_state,
                    actuator=actuator,
                    lobby_driver=lobby_driver,
                    drive_lobby=(not headless),
                )

            mission_info = wb_state.overlay_mission_info_snapshot()
            if frame is None:
                state = view_model.update_from_snapshot(
                    None,
                    None,
                    mission_info=mission_info,
                )
            else:
                snap = ledger.ingest_frame(frame)

                if snap.mid_match_degraded and actuator.is_enabled and not allow_mid_match:
                    actuator.disable("检测到中途接入降级态，自动锁定只读参谋")

                decision = None
                action_desc = None
                if snap.live_spec_dict and not snap.desync_need_cancel and snap.phase in ("mulligan", "main"):
                    spec_json = json.dumps(snap.live_spec_dict, sort_keys=True, ensure_ascii=False)
                    if spec_json == last_spec_sig and last_decision is not None:
                        decision = last_decision
                        action_desc = last_action_desc
                    else:
                        try:
                            game = swb_core.live_build(spec_json)
                            me_spec = snap.live_spec_dict.get("me") or {}
                            opp_spec = snap.live_spec_dict.get("opp") or {}
                            my_class = int(me_spec.get("class_id", 0))
                            opp_class = int(opp_spec.get("class_id", 0))
                            my_deck = list(ledger._raw_deck_list) or list(me_spec.get("deck_list") or [])
                            opp_rev = dict(
                                Counter(int(c) for c in (opp_spec.get("revealed") or []))
                            )
                            decision = decision_backend.decide(
                                game,
                                my_deck_cards=my_deck,
                                my_class=my_class,
                                opp_class=opp_class,
                                opp_revealed=opp_rev,
                            )
                            action_desc = _describe_action_safe(game, decision.recommended_action)
                            last_spec_sig = spec_json
                            last_game = game
                            last_decision = decision
                            last_action_desc = action_desc
                        except Exception as exc:  # pragma: no cover - 实机异常容错
                            _LOGGER.warning("实时推演跳过本帧：%s", exc)
                state = view_model.update_from_snapshot(
                    snap,
                    decision,
                    mission_info=mission_info,
                )
                if actuator.is_enabled and not headless:
                    if snap.desync_need_cancel:
                        actuator.dispatch_right_click_cancel()
                    elif decision is not None and snap.phase in ("mulligan", "main") and not snap.is_animating:
                        ranked_candidates = build_ranked_candidates(decision, snap.phase)
                        chosen_aid = actuator.select_non_blacklisted_action(snap.turn, ranked_candidates)
                        if chosen_aid is not None:
                            chosen_desc = (
                                action_desc
                                if chosen_aid == decision.recommended_action
                                else _describe_action_safe(last_game, chosen_aid)
                            )
                            follow_ups = _extract_follow_up_choices(last_game, chosen_aid, decision)
                            exec_res = actuator.execute_single_action_closed_loop(
                                chosen_aid,
                                snap,
                                _poll_latest_snap,
                                lifecycle=snap.phase,
                                action_desc=chosen_desc,
                                follow_up_choices=follow_ups,
                            )
                            fu_tag = f" +choices={[f[0] for f in follow_ups]}" if follow_ups else ""
                            print(
                                f"[AI] T{snap.turn} {snap.phase} act={chosen_aid}{fu_tag} ({chosen_desc}) -> {exec_res.status}: {exec_res.message_cn}",
                                flush=True,
                            )

            overlay.render(state)
            multi_overlay.poll_hotkeys()
            multi_overlay.pump_gui()
            if frame is not None:
                if reader.backend is not None and (now - last_mpo_timeline_try >= 5.0):
                    last_mpo_timeline_try = now
                    ledger.replay_timeline.try_sync_from_dynamic_reader(
                        reader.backend,
                        reader.dynamic_reader,
                        inspector=reader.inspector,
                    )
                intel = wb_state.get_studio_opponent_intel()
                multi_overlay.update_all(
                    hand_summary=intel.get("opponent_hand"),
                    threat_payload=intel.get("opponent_threat"),
                    timeline_payload=wb_state.get_studio_replay_timeline(limit=60),
                )
            if once:
                break
            time.sleep(sleep_sec)
    except KeyboardInterrupt:
        pass
    finally:
        lobby_worker.stop(timeout=1.0)
        actuator.close()
        multi_overlay.close()
        overlay.close()
        server.shutdown()
        server.server_close()
        if instance_mutex is not None:
            instance_mutex.release()


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_advisor_loop(
        host=args.host,
        port=args.port,
        deck=args.deck,
        headless=args.headless,
        hide_hud=args.hide_hud,
        allow_mid_match=args.allow_mid_match,
        no_overlay=args.no_overlay,
        poll_ms=args.poll_ms,
        once=args.once,
        missions_auto=args.missions_auto,
        chest_farm=args.chest_farm,
        chest_limit=args.chest_limit,
        max_games=args.max_games,
        max_consecutive_losses=args.max_consecutive_losses,
        remote_brain_url=args.remote_brain_url,
        brain_token=args.brain_token,
        master_memory=args.master_memory,
        coords_file=args.coords_file,
    )


if __name__ == "__main__":
    main()

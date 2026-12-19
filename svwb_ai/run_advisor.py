"""一键启动本地 8765 对战试炼台与真机「影子参谋悬浮窗」CLI（含自动附着、零注入根扫描与 DPI 适配）。"""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import json
import logging
import sys
import threading
import time
from typing import Any

from svwb_ai import swb_core
from svwb_ai.actuator.coords import BoardCoordMapper
from svwb_ai.actuator.executor import ActuatorController
from svwb_ai.brain.router import BrainRouter
from svwb_ai.decks import DeckRegistry, decode_any_deckcode
from svwb_ai.observer.il2cpp_readonly import DualClientReader
from svwb_ai.observer.ledger import MatchLedger
from svwb_ai.overlay.advisor_window import ShadowAdvisorOverlay
from svwb_ai.overlay.view_model import AdvisorViewModel
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.web.server import WorkbenchState, create_workbench_server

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


def _find_game_hwnd(pid: int) -> int | None:
    if sys.platform != "win32" or pid <= 0:
        return None
    found: list[int] = []
    try:
        user32 = ctypes.windll.user32
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            proc_id = ctypes.c_ulong(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(proc_id))
            if int(proc_id.value) == pid:
                found.append(int(hwnd))
                return False
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)
    except Exception:
        return None
    return found[0] if found else None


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
    parser.add_argument("--no-overlay", action="store_true", help="仅启动本地试炼台，不启动悬浮窗")
    parser.add_argument("--poll-ms", type=int, default=120, help="内存轮询间隔（毫秒）")
    parser.add_argument("--once", action="store_true", help="执行单次刷新后退出（用于冒烟检查）")
    return parser


def run_advisor_loop(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    deck: str | None = None,
    headless: bool = False,
    no_overlay: bool = False,
    poll_ms: int = 120,
    once: bool = False,
) -> None:
    """同时拉起本地试炼台、影子参谋悬浮窗与闭环自动出牌控制器（默认关闭）。"""
    if not headless:
        _enable_dpi_awareness()
    ensure_bundle_loaded()
    deck_cards = _resolve_initial_deck(deck)
    ledger = MatchLedger(deck_list=deck_cards)
    actuator = ActuatorController()
    wb_state = WorkbenchState(ledger=ledger, actuator=actuator)
    server = create_workbench_server(host=host, port=port, state=wb_state)
    actual_host, actual_port = server.server_address
    srv_thread = threading.Thread(
        target=server.serve_forever,
        name="svwb-workbench-http",
        daemon=True,
    )
    srv_thread.start()
    print(f"SVWB 本地中文 AI 试炼台已启动：http://{actual_host}:{actual_port}")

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
        return

    reader = DualClientReader()
    router = BrainRouter()
    view_model = AdvisorViewModel()
    overlay = ShadowAdvisorOverlay(view_model=view_model, headless=headless)
    sleep_sec = max(0.02, float(poll_ms) / 1000.0)
    last_attach_try = 0.0
    last_scan_try = 0.0
    last_spec_sig: str | None = None
    last_decision: Any = None
    last_action_desc: dict[str, Any] | None = None

    def _poll_latest_snap():
        nxt = reader.read_frame()
        if nxt is None:
            return None
        return ledger.ingest_frame(nxt)

    try:
        while True:
            now = time.monotonic()
            # 1. 自动只读附着国服或国际服客户端，并在附着后动态绑定窗口真实坐标
            if reader.session is None and not once and (now - last_attach_try >= 2.0):
                last_attach_try = now
                sess = reader.attach_any()
                if sess is not None and not headless:
                    hwnd = _find_game_hwnd(sess.pid)
                    if hwnd:
                        try:
                            actuator.coords = BoardCoordMapper.from_hwnd(hwnd)
                        except Exception:
                            pass

            # 2. 附着后若尚无对局根指针，节流执行零注入只读堆扫描
            if (
                reader.session is not None
                and not reader.root_address
                and not reader.me_mpo_address
                and not once
                and (now - last_scan_try >= 3.0)
            ):
                last_scan_try = now
                reader.discover_battle_roots(max_scan_mb=256, timeout_sec=1.5)

            frame = reader.read_frame()
            if frame is None:
                state = view_model.update_from_snapshot(None, None)
            else:
                snap = ledger.ingest_frame(frame)
                if snap.mid_match_degraded and actuator.is_enabled:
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
                            decision = router.decide(
                                game,
                                my_deck_cards=my_deck,
                                my_class=my_class,
                                opp_class=opp_class,
                                opp_revealed=opp_rev,
                            )
                            try:
                                desc_raw = game.describe_action(decision.recommended_action)
                                action_desc = json.loads(desc_raw) if isinstance(desc_raw, str) else None
                            except Exception:
                                action_desc = None
                            last_spec_sig = spec_json
                            last_decision = decision
                            last_action_desc = action_desc
                        except Exception as exc:  # pragma: no cover - 实机异常容错
                            _LOGGER.warning("实时推演跳过本帧：%s", exc)
                state = view_model.update_from_snapshot(snap, decision)
                if actuator.is_enabled and not headless:
                    if snap.desync_need_cancel:
                        actuator.mouse.right_click_cancel()
                    elif decision is not None and snap.phase in ("mulligan", "main") and not snap.is_animating:
                        actuator.execute_single_action_closed_loop(
                            decision.recommended_action,
                            snap,
                            _poll_latest_snap,
                            lifecycle=snap.phase,
                            action_desc=action_desc,
                        )

            overlay.render(state)
            if once:
                break
            time.sleep(sleep_sec)
    except KeyboardInterrupt:
        pass
    finally:
        actuator.close()
        overlay.close()
        server.shutdown()
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_advisor_loop(
        host=args.host,
        port=args.port,
        deck=args.deck,
        headless=args.headless,
        no_overlay=args.no_overlay,
        poll_ms=args.poll_ms,
        once=args.once,
    )


if __name__ == "__main__":
    main()

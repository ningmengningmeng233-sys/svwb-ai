"""一键启动本地 8765 对战试炼台与真机「影子参谋悬浮窗」CLI。"""

from __future__ import annotations

import argparse
import logging
import threading
import time

from svwb_ai import swb_core
from svwb_ai.brain.router import BrainRouter
from svwb_ai.observer.il2cpp_readonly import DualClientReader
from svwb_ai.observer.ledger import MatchLedger
from svwb_ai.overlay.advisor_window import ShadowAdvisorOverlay
from svwb_ai.overlay.view_model import AdvisorViewModel
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.web.server import create_workbench_server

_LOGGER = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="一键启动 SVWB 本地 8765 试炼台与真机影子参谋悬浮窗"
    )
    parser.add_argument("--host", default="127.0.0.1", help="本地试炼台绑定地址")
    parser.add_argument("--port", type=int, default=8765, help="本地试炼台端口")
    parser.add_argument("--headless", action="store_true", help="无头模式运行悬浮窗（不创建 GUI）")
    parser.add_argument("--no-overlay", action="store_true", help="仅启动本地试炼台，不启动悬浮窗")
    parser.add_argument("--poll-ms", type=int, default=120, help="内存轮询间隔（毫秒）")
    parser.add_argument("--once", action="store_true", help="执行单次刷新后退出（用于冒烟检查）")
    return parser


def run_advisor_loop(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    headless: bool = False,
    no_overlay: bool = False,
    poll_ms: int = 120,
    once: bool = False,
) -> None:
    """同时拉起本地试炼台与影子参谋悬浮窗主循环。"""
    ensure_bundle_loaded()
    server = create_workbench_server(host=host, port=port)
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
            server.shutdown()
            server.server_close()
        return

    reader = DualClientReader()
    ledger = MatchLedger()
    router = BrainRouter()
    view_model = AdvisorViewModel()
    overlay = ShadowAdvisorOverlay(view_model=view_model, headless=headless)
    sleep_sec = max(0.02, float(poll_ms) / 1000.0)

    try:
        while True:
            frame = reader.read_frame()
            if frame is None:
                state = view_model.update_from_snapshot(None, None)
            else:
                snap = ledger.ingest(frame)
                decision = None
                if snap.live_spec_dict and not snap.desync_need_cancel:
                    try:
                        game = swb_core.live_build(snap.live_spec_dict)
                        me_spec = snap.live_spec_dict.get("me") or {}
                        opp_spec = snap.live_spec_dict.get("opp") or {}
                        my_class = int(me_spec.get("class_id", 0))
                        opp_class = int(opp_spec.get("class_id", 0))
                        my_deck = list(ledger._raw_deck_list)
                        opp_rev = {int(c): 1 for c in (opp_spec.get("revealed") or [])}
                        decision = router.decide(
                            game,
                            my_deck_cards=my_deck,
                            my_class=my_class,
                            opp_class=opp_class,
                            opp_revealed=opp_rev,
                        )
                    except Exception as exc:  # pragma: no cover - 实机异常容错
                        _LOGGER.debug("实时推演跳过本帧：%s", exc)
                state = view_model.update_from_snapshot(snap, decision)

            overlay.render(state)
            if once:
                break
            time.sleep(sleep_sec)
    except KeyboardInterrupt:
        pass
    finally:
        overlay.close()
        server.shutdown()
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    run_advisor_loop(
        host=args.host,
        port=args.port,
        headless=args.headless,
        no_overlay=args.no_overlay,
        poll_ms=args.poll_ms,
        once=args.once,
    )


if __name__ == "__main__":
    main()

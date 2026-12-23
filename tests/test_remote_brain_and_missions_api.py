"""远程大脑 HTTP 客户端/服务端协议、每日任务与刷宝箱 Web API、悬浮窗扩展字段与 CLI 参数测试。"""

from __future__ import annotations

import json
import socket
import threading
import urllib.error
import urllib.request

import pytest

from svwb_ai import swb_core
from svwb_ai.brain.remote_client import (
    BrainBackend,
    RemoteBrainClient,
    deserialize_decision,
    serialize_decision,
)
from svwb_ai.brain.router import BrainDecision, BrainRouter, TurnStepAdvice
from svwb_ai.decks import DeckRegistry
from svwb_ai.observer.il2cpp_readonly import (
    DualClientReader,
    MockBufferMemoryBackend,
    RawBattleFrame,
    RawPlayerSnapshot,
)
from svwb_ai.observer.ledger import LedgerSnapshot
from svwb_ai.observer.mem_reflection import (
    RawDeckInfo,
    RawMissionItem,
    RawVictoryChestState,
    ReflectionError,
)
from svwb_ai.overlay.view_model import AdvisorViewModel, MissionOverlayInfo, OverlayRenderState
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.run_advisor import (
    _LobbySyncWorker,
    _step_autopilot_from_cached_state,
    build_arg_parser,
    record_battle_frame_outcome,
    run_advisor_loop,
    sync_lobby_and_step_autopilot,
    update_battle_lifecycle_state,
)
from svwb_ai.web.server import WorkbenchState, create_workbench_server


@pytest.fixture(scope="module", autouse=True)
def _init_bundle():
    ensure_bundle_loaded()


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    data = None
    req_headers = dict(headers or {})
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_serialize_and_deserialize_decision_roundtrip() -> None:
    dec = BrainDecision(
        recommended_action=10,
        win_prob=0.875,
        is_lethal=True,
        steps_cn=[
            TurnStepAdvice(action_id=10, text_cn="用【水龙神巫女】攻击敌方主战者", q_value=1.0),
            TurnStepAdvice(action_id=0, text_cn="结束回合", q_value=0.0),
        ],
        routed_model="dragon_ramp",
        opp_top_archetypes=[("增幅法", 0.72), ("土片法", 0.28)],
        opp_warnings_cn=["对手下回合注意 9 费直伤"],
        elapsed_ms=23.45,
    )
    encoded = serialize_decision(dec)
    raw_json = json.dumps(encoded, ensure_ascii=False)
    decoded = deserialize_decision(json.loads(raw_json))

    assert decoded.recommended_action == 10
    assert decoded.win_prob == pytest.approx(0.875, abs=1e-4)
    assert decoded.is_lethal is True
    assert decoded.routed_model == "dragon_ramp"
    assert len(decoded.steps_cn) == 2
    assert decoded.steps_cn[0].text_cn == "用【水龙神巫女】攻击敌方主战者"
    assert decoded.opp_top_archetypes == [("增幅法", 0.72), ("土片法", 0.28)]
    assert decoded.opp_warnings_cn == ["对手下回合注意 9 费直伤"]

    # 同时兼容列表二元组形式的 opp_top_archetypes 反序列化
    tuple_payload = dict(encoded)
    tuple_payload["opp_top_archetypes"] = [["中速皇", 0.65]]
    decoded2 = deserialize_decision(tuple_payload)
    assert decoded2.opp_top_archetypes == [("中速皇", 0.65)]


def test_remote_brain_http_roundtrip_and_health() -> None:
    server = create_workbench_server("127.0.0.1", 0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = RemoteBrainClient(base_url=base_url, timeout_sec=5.0)
        assert isinstance(client, BrainBackend)

        health = client.health()
        assert health["ok"] is True
        assert health["status"] == "ready"
        assert isinstance(health["available_models"], list)

        reg = DeckRegistry.default()
        dragon = reg.ace_decks()["dragon_ramp"]
        sword = reg.ace_decks()["sword_midrange"]
        game = swb_core.new_game(dragon.cards, 4, sword.cards, 2, 2026, 0)
        game.step(45)
        game.step(45)

        dec = client.decide(
            game=game,
            my_deck_cards=dragon.cards,
            my_class=4,
            opp_class=2,
            opp_revealed={},
            time_budget_ms=900,
        )
        assert isinstance(dec, BrainDecision)
        assert dec.recommended_action in game.legal_actions()
        assert 0.0 <= dec.win_prob <= 1.0
        assert len(dec.steps_cn) >= 1
        assert client.last_used_fallback is False
        assert client.last_error is None
    finally:
        server.shutdown()
        server.server_close()


def test_remote_brain_fallback_on_unreachable_url() -> None:
    dead_port = _unused_local_port()
    dead_url = f"http://127.0.0.1:{dead_port}"
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]
    game = swb_core.new_game(dragon.cards, 4, sword.cards, 2, 77, 0)
    game.step(45)
    game.step(45)

    local_router = BrainRouter(registry=reg)
    client_with_fb = RemoteBrainClient(
        base_url=dead_url,
        timeout_sec=0.3,
        fallback_router=local_router,
    )
    health = client_with_fb.health()
    assert health["ok"] is False
    assert health["status"] == "unreachable"

    dec = client_with_fb.decide(
        game=game,
        my_deck_cards=dragon.cards,
        my_class=4,
        opp_class=2,
        opp_revealed={},
        time_budget_ms=600,
    )
    assert client_with_fb.last_used_fallback is True
    assert client_with_fb.last_error is not None
    assert dec.recommended_action in game.legal_actions()

    # 未配置 fallback_router 时明确抛出异常
    client_no_fb = RemoteBrainClient(base_url=dead_url, timeout_sec=0.3, fallback_router=None)
    with pytest.raises(RuntimeError):
        client_no_fb.decide(
            game=game,
            my_deck_cards=dragon.cards,
            my_class=4,
            opp_class=2,
        )


def test_missions_api_status_plan_config_and_live_decks() -> None:
    wb_state = WorkbenchState()
    server = create_workbench_server("127.0.0.1", 0, state=wb_state)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. HTML 与静态资源均包含新控制台入口
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "每日任务" in html and "刷宝箱" in html
        with urllib.request.urlopen(f"{base_url}/static/app.js", timeout=5) as resp:
            assert resp.status == 200
            assert "missionsMode" in resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{base_url}/static/style.css", timeout=5) as resp:
            assert resp.status == 200
            assert "missions-table" in resp.read().decode("utf-8")

        # 2. 初始空状态
        code, st0 = _http_json(f"{base_url}/api/missions/status")
        assert code == 200
        assert st0["ok"] is True
        assert st0["ui_state"] == "empty"
        assert st0["config"]["automation_mode"] == "stop_when_missions_done"

        # 3. 更新配置与校验异常分支
        code, bad_cfg = _http_json(
            f"{base_url}/api/missions/config",
            method="POST",
            payload={"automation_mode": "invalid_mode"},
        )
        assert code == 400
        assert bad_cfg["ok"] is False

        code, cfg_res = _http_json(
            f"{base_url}/api/missions/config",
            method="POST",
            payload={
                "enabled": True,
                "automation_mode": "continue_chest_farm",
                "chest_daily_limit": 8,
                "max_games": 30,
                "max_consecutive_losses": 6,
                "remote_brain_url": "http://127.0.0.1:9999/",
            },
        )
        assert code == 200
        assert cfg_res["config"]["enabled"] is True
        assert cfg_res["config"]["automation_mode"] == "continue_chest_farm"
        assert cfg_res["config"]["chest_daily_limit"] == 8
        assert cfg_res["config"]["remote_brain_url"] == "http://127.0.0.1:9999"

        # 4. 推送并读取缓存大厅卡组
        sample_decks = [
            {
                "deck_id": 101,
                "name": "主力跳费龙",
                "class_id": 4,
                "class_name": "龙族",
                "deck_format_id": 2,
                "is_own": True,
                "cards": [10411101] * 40,
            }
        ]
        code, decks_res = _http_json(
            f"{base_url}/api/decks/live",
            method="POST",
            payload={"decks": sample_decks, "active_deck": sample_decks[0]},
        )
        assert code == 200
        assert decks_res["ui_state"] == "normal"
        assert len(decks_res["decks"]) == 1
        assert decks_res["active_deck"]["deck_id"] == 101

        code, decks_get = _http_json(f"{base_url}/api/decks/live")
        assert code == 200
        assert len(decks_get["decks"]) == 1

        # 5. 任务调度规划（含可自动完成对战任务 + 非对战乐园任务）
        sample_missions = [
            {
                "mission_id": 1,
                "title": "在对战中胜利2次",
                "progress": 1,
                "require": 2,
                "can_reroll": True,
                "required_class_id": 4,
            },
            {
                "mission_id": 2,
                "title": "创建【影之诗乐园】的虚拟形象",
                "progress": 0,
                "require": 1,
                "can_reroll": True,
                "is_non_battle": True,
            },
        ]
        code, plan_res = _http_json(
            f"{base_url}/api/missions/plan",
            method="POST",
            payload={"missions": sample_missions, "reroll_available": True},
        )
        assert code == 200
        assert plan_res["ui_state"] == "normal"
        assert plan_res["plan"] is not None
        items = plan_res["plan"]["items"]
        assert len(items) == 2
        statuses = {int(item["mission_id"]): str(item["status"]).upper() for item in items}
        assert statuses[2] == "NEEDS_MANUAL"

        # 6. 模拟熔断告警后重置
        wb_state.update_missions_runtime(
            guard_state={"paused": True, "pause_reason": "连续失败 6 局触发安全熔断"}
        )
        code, paused_st = _http_json(f"{base_url}/api/missions/status")
        assert paused_st["guard"]["paused"] is True

        code, reset_st = _http_json(
            f"{base_url}/api/missions/config",
            method="POST",
            payload={"reset_guard": True},
        )
        assert code == 200
        assert reset_st["status"]["guard"]["paused"] is False

        # 7. GET /api/missions/plan 只读无副作用，且修改配置保留 scheduler.guard 计数
        wb_state.scheduler.record_match_result(False)
        assert wb_state.scheduler.guard.consecutive_losses == 1
        code, _ = _http_json(
            f"{base_url}/api/missions/config",
            method="POST",
            payload={"chest_daily_limit": 4},
        )
        assert code == 200
        assert wb_state.scheduler.guard.consecutive_losses == 1

        code, ro_plan = _http_json(f"{base_url}/api/missions/plan")
        assert code == 200
        assert ro_plan["ok"] is True

        # 8. 非法配置/chest_state 字段返回 400
        code, bad_enabled = _http_json(
            f"{base_url}/api/missions/config",
            method="POST",
            payload={"enabled": "yes"},
        )
        assert code == 400
        assert bad_enabled["ok"] is False

        code, bad_chest = _http_json(
            f"{base_url}/api/missions/plan",
            method="POST",
            payload={"chest_state": {"unknown_field": 1}},
        )
        assert code == 400
        assert bad_chest["ok"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_remote_brain_decide_rejects_invalid_inputs_and_checks_token() -> None:
    server = create_workbench_server("127.0.0.1", 0, brain_token="secret-brain-tok")
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        reg = DeckRegistry.default()
        dragon = reg.ace_decks()["dragon_ramp"]
        sword = reg.ace_decks()["sword_midrange"]
        game = swb_core.new_game(dragon.cards, 4, sword.cards, 2, 11, 0)
        game.step(45)
        game.step(45)
        spec = json.loads(swb_core.live_view(game, 0))

        # 无 token 请求 -> 401
        code, unauth = _http_json(
            f"{base_url}/api/brain/decide",
            method="POST",
            payload={"live_spec": spec},
        )
        assert code == 401
        assert unauth["ok"] is False

        # 携带合法 token 的客户端正常通行
        authed_client = RemoteBrainClient(base_url=base_url, auth_token="secret-brain-tok")
        dec = authed_client.decide(game, dragon.cards, 4, 2)
        assert dec.recommended_action in game.legal_actions()

        # 携带合法 token 但入参非法 -> 400
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": "Bearer secret-brain-tok",
        }
        bad_payloads = [
            {"live_spec": spec, "my_deck_cards": ["not_an_int"]},
            {"live_spec": spec, "my_class": "bad_cls"},
            {"live_spec": spec, "time_budget_ms": 999999},
            {"live_spec": spec, "time_budget_ms": True},
            {"my_class": 4},
        ]
        for bp in bad_payloads:
            req = urllib.request.Request(
                f"{base_url}/api/brain/decide",
                data=json.dumps(bp).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5)
            assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_slots_dataclass_sync_and_lobby_autopilot_step() -> None:
    from svwb_ai.actuator.coords import BoardCoordMapper
    from svwb_ai.actuator.executor import ActuatorController
    from svwb_ai.actuator.human_mouse import HumanMouseDriver, MockMouseBackend
    from svwb_ai.missions.lobby_driver import ZeroOcrLobbyDriver

    wb_state = WorkbenchState()
    wb_state.configure_missions({"enabled": True, "automation_mode": "stop_when_missions_done"})

    raw_decks = [
        RawDeckInfo(
            deck_id=77,
            name="龙族实机卡组",
            class_id=4,
            deck_format_id=2,
            cards=[(10411101, 40)],
            order=[10411101] * 40,
            is_own=True,
        )
    ]
    raw_missions = [
        RawMissionItem(
            mission_id=9,
            section_type=1,
            achieve_condition=101,
            status=1,
            progress=1,
            require=2,
            title="使用龙族对战胜利2次",
            can_reroll=False,
        )
    ]
    raw_chest = RawVictoryChestState(campaign_active=True, reward_count=1, box_number_text="1/5")

    class _FakeReader:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail

        def read_lobby_decks(self):
            if self.fail:
                raise ReflectionError("模拟读内存失败")
            return raw_decks

        def read_daily_missions(self, master=None):
            return raw_missions

        def read_victory_chest(self):
            return raw_chest

    state_seq = iter(
        [
            {"read_ok": True, "screen": "lobby", "missions": []},
            {"read_ok": True, "screen": "lobby", "missions": []},
            {"read_ok": True, "screen": "mode_select", "missions": []},
            {"read_ok": True, "screen": "mode_select", "missions": []},
            {"read_ok": True, "screen": "ranked_unlimited", "missions": []},
            {"read_ok": True, "screen": "ranked_unlimited", "missions": []},
            {"read_ok": True, "screen": "matching", "missions": []},
        ]
    )

    coords = BoardCoordMapper.from_client_rect(0, 0, 1920, 1080)
    mouse = HumanMouseDriver(
        backend=MockMouseBackend(start_pos=(960, 540)),
        duration_range_ms=(5, 10),
        steps=2,
        sleep_fn=lambda _: None,
    )
    actuator = ActuatorController(coords=coords, mouse=mouse)
    driver = ZeroOcrLobbyDriver(
        coords,
        mouse,
        state_reader=lambda: next(state_seq, {"read_ok": True, "screen": "matching"}),
        poll_interval_sec=0.005,
        verify_timeout_sec=0.2,
        sleep_fn=lambda _: None,
    )

    # 1. 验证 slots=True dataclass 同步 + 驱动推进
    dec = sync_lobby_and_step_autopilot(
        reader=_FakeReader(),
        wb_state=wb_state,
        actuator=actuator,
        lobby_driver=driver,
        drive_lobby=True,
    )
    assert dec is not None
    assert dec.action == "queue_match"
    status = wb_state.get_missions_status()
    assert status["ui_state"] == "normal"
    assert len(status["missions"]) == 1
    assert status["chest_state"]["reward_count"] == 1

    # 2. 验证读内存失败写入 wb_state error 态并计数，不静默吞掉
    dec_err = sync_lobby_and_step_autopilot(
        reader=_FakeReader(fail=True),
        wb_state=wb_state,
        actuator=actuator,
        lobby_driver=driver,
        drive_lobby=False,
    )
    assert dec_err is None
    err_status = wb_state.get_missions_status()
    assert err_status["ui_state"] == "error"
    assert "模拟读内存失败" in err_status["status_message"]
    assert err_status["guard"]["consecutive_read_failures"] == 1


def test_overlay_viewmodel_four_states_and_mission_fields() -> None:
    vm = AdvisorViewModel()
    dec = BrainDecision(
        recommended_action=1,
        win_prob=0.71,
        is_lethal=False,
        steps_cn=[TurnStepAdvice(action_id=1, text_cn="打出第 1 张手牌", q_value=0.3)],
        routed_model="dragon_ramp",
        opp_top_archetypes=[("超越法", 0.8)],
        opp_warnings_cn=[],
        elapsed_ms=42.0,
    )
    lethal_dec = BrainDecision(
        recommended_action=10,
        win_prob=1.0,
        is_lethal=True,
        steps_cn=[TurnStepAdvice(action_id=10, text_cn="攻击敌方主战者", q_value=1.0)],
        routed_model="dragon_ramp",
        opp_top_archetypes=[],
        opp_warnings_cn=[],
        elapsed_ms=12.0,
    )

    def _snap(phase: str = "main", degraded: bool = False, desync: bool = False) -> LedgerSnapshot:
        return LedgerSnapshot(
            timestamp_ms=100,
            turn=3,
            phase=phase,
            mid_match_degraded=degraded,
            in_popup_shadow_mode=desync,
            desync_need_cancel=desync,
            desync_reason="弹窗超时" if desync else None,
            live_spec_dict={"turn": 3, "phase": phase, "me": {"played": []}, "opp": {}},
        )

    # 1. standby + 新字段透传
    s_standby = vm.update_from_snapshot(
        None,
        None,
        mission_summary="每日任务 1/3",
        chest_farm_text="宝箱续打 2/5",
        deck_sync_hint="出战卡组：跳费龙",
        guard_alert="",
    )
    assert isinstance(s_standby, OverlayRenderState)
    assert s_standby.mode == "standby"
    assert s_standby.mission_summary == "每日任务 1/3"
    assert s_standby.chest_farm_text == "宝箱续打 2/5"
    assert s_standby.deck_sync_hint == "出战卡组：跳费龙"

    # 2. playing + guard_alert
    s_play = vm.update_from_snapshot(_snap(), dec, guard_alert="连败接近阈值")
    assert s_play.mode == "playing"
    assert s_play.guard_alert == "连败接近阈值"

    # 3. lethal
    s_lethal = vm.update_from_snapshot(_snap(), lethal_dec, mission_summary="每日任务 2/3")
    assert s_lethal.mode == "lethal"
    assert s_lethal.mission_summary == "每日任务 2/3"

    # 4. degraded & desync + 向后兼容默认空串
    s_deg = vm.update_from_snapshot(_snap(degraded=True), dec)
    assert s_deg.mode == "degraded"
    assert s_deg.mission_summary == ""

    s_desync = vm.update_from_snapshot(_snap(desync=True), None, guard_alert="暂停确认")
    assert s_desync.mode == "desync"
    assert s_desync.guard_alert == "暂停确认"


def test_run_advisor_cli_flags_and_smoke() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--headless",
            "--no-overlay",
            "--once",
            "--missions-auto",
            "--chest-farm",
            "--chest-limit",
            "7",
            "--max-games",
            "35",
            "--max-consecutive-losses",
            "6",
            "--remote-brain-url",
            "http://127.0.0.1:8765",
            "--brain-token",
            "cli-secret-tok",
            "--master-memory",
            "C:/tmp/mastermemory.bytes",
            "--coords-file",
            "C:/tmp/coords.json",
        ]
    )
    assert args.missions_auto is True
    assert args.chest_farm is True
    assert args.chest_limit == 7
    assert args.max_games == 35
    assert args.max_consecutive_losses == 6
    assert args.remote_brain_url == "http://127.0.0.1:8765"
    assert args.brain_token == "cli-secret-tok"
    assert args.master_memory == "C:/tmp/mastermemory.bytes"
    assert args.coords_file == "C:/tmp/coords.json"

    # 冒烟启动（带新标志与 --once）必须正常退出
    run_advisor_loop(
        host="127.0.0.1",
        port=0,
        headless=True,
        no_overlay=True,
        once=True,
        missions_auto=True,
        chest_farm=True,
        chest_limit=5,
        max_games=10,
        max_consecutive_losses=6,
        brain_token="cli-secret-tok",
    )


def test_seven_consecutive_wins_do_not_trip_loss_breaker_and_unknown_result_not_loss() -> None:
    """Blocker 1 回归：7 连胜 (me_result=1) 不触发 6 连败熔断且累加宝箱对局计数；None/0 不误记为失败。"""
    wb_state = WorkbenchState()
    wb_state.configure_missions(
        {
            "enabled": True,
            "automation_mode": "continue_chest_farm",
            "max_games": 20,
            "max_consecutive_losses": 6,
        }
    )

    def _ended_frame(me_result: int | None) -> RawBattleFrame:
        return RawBattleFrame(
            client_profile="steam_intl",
            timestamp_ms=1000,
            turn=6,
            first=0,
            phase="ended",
            is_my_turn=False,
            is_awaiting_choice=False,
            me=RawPlayerSnapshot(hp=14),
            opp=RawPlayerSnapshot(hp=0 if me_result == 1 else 10),
            me_result=me_result,
        )

    # 1. me_result=None 或 0 绝不误记为失败，且允许后续真实结果补记
    assert record_battle_frame_outcome(_ended_frame(None), wb_state, already_recorded=False) is False
    assert record_battle_frame_outcome(_ended_frame(0), wb_state, already_recorded=False) is False
    st0 = wb_state.get_missions_status()
    assert st0["guard"]["games_played"] == 0
    assert st0["guard"]["total_losses"] == 0
    assert st0["guard"]["consecutive_losses"] == 0

    # 2. 连续 7 局胜利 (me_result=1)：绝不触发 6 连败熔断，且正确递增胜场与刷宝箱局数
    for _ in range(7):
        rec = record_battle_frame_outcome(_ended_frame(1), wb_state, already_recorded=False)
        assert rec is True
        # 同局重复帧不再重复记账
        assert record_battle_frame_outcome(_ended_frame(1), wb_state, already_recorded=True) is True

    st7 = wb_state.get_missions_status()
    assert st7["guard"]["paused"] is False
    assert st7["guard"]["total_wins"] == 7
    assert st7["guard"]["total_losses"] == 0
    assert st7["guard"]["consecutive_losses"] == 0
    assert st7["guard"]["games_played"] == 7
    assert st7["chest_state"]["games_farmed"] == 7

    # 3. 显式 me_result=2 才记为败场
    assert record_battle_frame_outcome(_ended_frame(2), wb_state, already_recorded=False) is True
    st8 = wb_state.get_missions_status()
    assert st8["guard"]["total_losses"] == 1
    assert st8["guard"]["consecutive_losses"] == 1
    assert st8["guard"]["games_played"] == 8


def test_non_loopback_server_enforces_token_on_all_mutating_post_routes(caplog: pytest.LogCaptureFixture) -> None:
    """Blocker 2 回归：非回环绑定自动生成并记录可见令牌，统一拦截全部写 POST 路由返回 401。"""
    wb_state = WorkbenchState()
    with caplog.at_level("WARNING"):
        server = create_workbench_server("0.0.0.0", 0, state=wb_state)
    tok = wb_state.get_brain_auth_token()
    assert tok is not None and len(tok) >= 16
    assert any(tok in rec.getMessage() for rec in caplog.records)

    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        reg = DeckRegistry.default()
        dragon = reg.ace_decks()["dragon_ramp"]
        sword = reg.ace_decks()["sword_midrange"]
        game = swb_core.new_game(dragon.cards, 4, sword.cards, 2, 55, 0)
        game.step(45)
        game.step(45)
        spec = json.loads(swb_core.live_view(game, 0))

        routes_and_payloads = [
            ("/api/missions/config", {"enabled": False}),
            ("/api/missions/plan", {"missions": []}),
            ("/api/actuator/config", {"enabled": False}),
            ("/api/decks/live", {"decks": []}),
            ("/api/brain/decide", {"live_spec": spec, "my_deck_cards": dragon.cards, "my_class": 4, "opp_class": 2}),
        ]

        # 无令牌与错误令牌一律 401
        for path, payload in routes_and_payloads:
            code, body = _http_json(f"{base_url}{path}", method="POST", payload=payload)
            assert code == 401, f"{path} 未鉴权应返回 401，实际 {code}"
            assert body["ok"] is False

            code_bad, _ = _http_json(
                f"{base_url}{path}",
                method="POST",
                payload=payload,
                headers={"Authorization": "Bearer wrong-token"},
            )
            assert code_bad == 401

        # 合法 Bearer 与 X-Brain-Token 均可正常通过
        for idx, (path, payload) in enumerate(routes_and_payloads):
            hdr = (
                {"Authorization": f"Bearer {tok}"}
                if idx % 2 == 0
                else {"X-Brain-Token": tok}
            )
            code_ok, body_ok = _http_json(
                f"{base_url}{path}",
                method="POST",
                payload=payload,
                headers=hdr,
            )
            assert code_ok == 200, f"{path} 合法令牌应返回 200，实际 {code_ok}: {body_ok}"
            assert body_ok["ok"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_background_lobby_sync_worker_updates_snapshot_and_stops_cleanly() -> None:
    """Major 1 & 2 回归：后台守护线程异步刷新缓存快照，主线程/lobby_driver 仅读缓存且可干净停止。"""
    backend = MockBufferMemoryBackend()
    reader = DualClientReader(backend=backend)
    wb_state = WorkbenchState()
    in_battle = threading.Event()
    stop_ev = threading.Event()

    worker = _LobbySyncWorker(
        reader=reader,
        wb_state=wb_state,
        interval_sec=0.05,
        in_battle_event=in_battle,
        stop_event=stop_ev,
    )
    worker.start()
    try:
        # 后台线程在短时间内完成至少一次非阻塞同步并写入 lobby snapshot
        deadline = threading.Event()
        for _ in range(40):
            snap = wb_state.get_lobby_snapshot()
            if snap["updated_at"] > 0:
                break
            deadline.wait(0.02)
        snap = wb_state.get_lobby_snapshot()
        assert snap["read_ok"] is True
        assert snap["screen"] == "lobby"

        # 对局中 in_battle=True 时自动切 screen="battle" 且跳过大厅扫描
        in_battle.set()
        assert worker.sync_once() is False
        assert wb_state.get_lobby_snapshot()["screen"] == "battle"
    finally:
        worker.stop(timeout=1.0)
    assert stop_ev.is_set() is True


def test_post_game_ended_frame_clears_in_battle_and_resumes_lobby_autopilot_for_game2(
    tmp_path,
) -> None:
    """#76 Item 2 & 4 回归：对局 main -> ended 后必须解除 in_battle_event 并恢复第 2 局大厅托管，同时验证 --coords-file 接线。"""
    from svwb_ai.actuator.coords import BoardCoordMapper, load_coord_overrides
    from svwb_ai.actuator.executor import ActuatorController
    from svwb_ai.actuator.human_mouse import HumanMouseDriver, MockMouseBackend
    from svwb_ai.missions.lobby_driver import ZeroOcrLobbyDriver

    # 1. 验证 --coords-file 覆盖文件加载与 run_advisor_loop 接线
    coords_file = tmp_path / "custom_coords.json"
    coords_file.write_text(
        json.dumps({"lobby_battle_button": [0.70, 0.80]}),
        encoding="utf-8",
    )
    loaded = load_coord_overrides(coords_file)
    assert loaded["lobby_battle_button"] == (0.70, 0.80)
    run_advisor_loop(
        host="127.0.0.1",
        port=0,
        headless=True,
        no_overlay=True,
        once=True,
        coords_file=str(coords_file),
    )

    # 2. 模拟第 1 局 main -> ended(me_result=1) -> 解除 in_battle_event -> 恢复大厅同步与第 2 局排位
    wb_state = WorkbenchState()
    wb_state.configure_missions({"enabled": True, "automation_mode": "stop_when_missions_done"})
    wb_state.update_missions_runtime(
        live_decks=[
            RawDeckInfo(
                deck_id=88,
                name="跳费龙主力",
                class_id=4,
                deck_format_id=2,
                cards=[(10411101, 40)],
                order=[10411101] * 40,
                is_own=True,
            )
        ],
        missions=[
            RawMissionItem(
                mission_id=10,
                section_type=1,
                achieve_condition=101,
                status=1,
                progress=1,
                require=2,
                title="使用龙族对战胜利2次",
                can_reroll=False,
            )
        ],
    )

    in_battle = threading.Event()
    recorded = False

    main_frame = RawBattleFrame(
        client_profile="steam_intl",
        timestamp_ms=1000,
        turn=4,
        first=0,
        phase="main",
        is_my_turn=True,
        is_awaiting_choice=False,
        me=RawPlayerSnapshot(hp=18),
        opp=RawPlayerSnapshot(hp=12),
        me_result=None,
    )
    recorded = update_battle_lifecycle_state(
        main_frame,
        wb_state,
        in_battle_event=in_battle,
        match_result_recorded=recorded,
    )
    assert in_battle.is_set() is True
    assert recorded is False

    ended_frame = RawBattleFrame(
        client_profile="steam_intl",
        timestamp_ms=2000,
        turn=6,
        first=0,
        phase="ended",
        is_my_turn=False,
        is_awaiting_choice=False,
        me=RawPlayerSnapshot(hp=14),
        opp=RawPlayerSnapshot(hp=0),
        me_result=1,
    )
    recorded = update_battle_lifecycle_state(
        ended_frame,
        wb_state,
        in_battle_event=in_battle,
        match_result_recorded=recorded,
    )
    assert recorded is True
    # 关键断言：终局后立刻解除 in_battle_event，绝不锁死大厅同步与下一局排位
    assert in_battle.is_set() is False
    assert wb_state.get_missions_status()["guard"]["total_wins"] == 1

    # 同局陈旧 ended 帧重复到达时不重复记账且保持 in_battle 为 False
    recorded = update_battle_lifecycle_state(
        ended_frame,
        wb_state,
        in_battle_event=in_battle,
        match_result_recorded=recorded,
    )
    assert wb_state.get_missions_status()["guard"]["total_wins"] == 1
    assert in_battle.is_set() is False

    # 后台同步线程在终局后能重新同步大厅并推进第 2 局 queue_match
    worker = _LobbySyncWorker(
        reader=DualClientReader(backend=MockBufferMemoryBackend()),
        wb_state=wb_state,
        in_battle_event=in_battle,
    )
    assert worker.sync_once() is True
    assert wb_state.get_lobby_snapshot()["screen"] == "lobby"

    # 模拟大厅刷新出剩余的未完成任务与卡组，推进第 2 局排位
    wb_state.update_missions_runtime(
        live_decks=[
            RawDeckInfo(
                deck_id=88,
                name="跳费龙主力",
                class_id=4,
                deck_format_id=2,
                cards=[(10411101, 40)],
                order=[10411101] * 40,
                is_own=True,
            )
        ],
        missions=[
            RawMissionItem(
                mission_id=10,
                section_type=1,
                achieve_condition=101,
                status=1,
                progress=1,
                require=2,
                title="使用龙族对战胜利2次",
                can_reroll=False,
            )
        ],
    )

    coords = BoardCoordMapper.from_client_rect(0, 0, 1920, 1080, overrides=loaded)
    mouse = HumanMouseDriver(
        backend=MockMouseBackend(start_pos=(960, 540)),
        duration_range_ms=(5, 10),
        steps=2,
        sleep_fn=lambda _: None,
    )
    actuator = ActuatorController(coords=coords, mouse=mouse)
    state_seq = iter(
        [
            {"read_ok": True, "screen": "lobby", "missions": []},
            {"read_ok": True, "screen": "lobby", "missions": []},
            {"read_ok": True, "screen": "mode_select", "missions": []},
            {"read_ok": True, "screen": "mode_select", "missions": []},
            {"read_ok": True, "screen": "ranked_unlimited", "missions": []},
            {"read_ok": True, "screen": "ranked_unlimited", "missions": []},
            {"read_ok": True, "screen": "matching", "missions": []},
        ]
    )
    driver = ZeroOcrLobbyDriver(
        coords,
        mouse,
        state_reader=lambda: next(state_seq, {"read_ok": True, "screen": "matching"}),
        poll_interval_sec=0.005,
        verify_timeout_sec=0.2,
        sleep_fn=lambda _: None,
    )
    dec_g2 = _step_autopilot_from_cached_state(
        wb_state=wb_state,
        actuator=actuator,
        lobby_driver=driver,
        drive_lobby=True,
    )
    assert dec_g2 is not None
    assert dec_g2.action == "queue_match"


def test_empty_missions_list_clears_previous_missions_while_none_preserves() -> None:
    """#82 Item 2 回归：raw_missions=[] 必须清空旧任务并切回 empty 态；raw_missions=None 保留旧任务。"""
    from svwb_ai.actuator.executor import ActuatorController

    wb_state = WorkbenchState()
    wb_state.configure_missions({"enabled": True, "automation_mode": "stop_when_missions_done"})
    actuator = ActuatorController()

    class _ConfigurableReader:
        def __init__(self, missions_val, decks_val) -> None:
            self._missions = missions_val
            self._decks = decks_val

        def read_lobby_decks(self):
            return self._decks

        def read_daily_missions(self, master=None):
            return self._missions

        def read_victory_chest(self):
            return RawVictoryChestState(campaign_active=False, reward_count=0)

    sample_deck = [
        RawDeckInfo(
            deck_id=5,
            name="龙族",
            class_id=4,
            deck_format_id=2,
            cards=[(10411101, 40)],
            order=[10411101] * 40,
            is_own=True,
        )
    ]
    sample_mission = [
        RawMissionItem(
            mission_id=1,
            section_type=1,
            achieve_condition=101,
            status=1,
            progress=1,
            require=2,
            title="使用龙族对战胜利2次",
        )
    ]

    # 1. 先同步到 1 条任务 -> normal 态
    sync_lobby_and_step_autopilot(
        reader=_ConfigurableReader(sample_mission, sample_deck),
        wb_state=wb_state,
        actuator=actuator,
        drive_lobby=False,
    )
    st1 = wb_state.get_missions_status()
    assert st1["ui_state"] == "normal"
    assert len(st1["missions"]) == 1

    # 2. read_daily_missions 返回 None（未就绪/跳过）-> 保留原有任务
    sync_lobby_and_step_autopilot(
        reader=_ConfigurableReader(None, None),
        wb_state=wb_state,
        actuator=actuator,
        drive_lobby=False,
    )
    st2 = wb_state.get_missions_status()
    assert st2["ui_state"] == "normal"
    assert len(st2["missions"]) == 1

    # 3. read_daily_missions 返回 []（全部任务已清空）-> 清空旧任务并进入 empty 态
    sync_lobby_and_step_autopilot(
        reader=_ConfigurableReader([], sample_deck),
        wb_state=wb_state,
        actuator=actuator,
        drive_lobby=False,
    )
    st3 = wb_state.get_missions_status()
    assert st3["missions"] == []
    assert st3["ui_state"] == "empty"
    assert wb_state.get_lobby_snapshot()["missions"] == []

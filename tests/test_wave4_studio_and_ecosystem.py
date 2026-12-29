"""波次 4（Wave 4）Studio 2.0 可视化棋盘复盘、多端体检、日志轮转脱敏、`swbai-protocol` 与可选众包模板全量单测。"""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
import threading
import urllib.error
import urllib.request
import zipfile
from typing import Any

import pytest

from svwb_ai.arena.swbai_protocol import (
    PROTOCOL_VERSION,
    RiichiLabTimebank,
    SwbaiProtocolAdapter,
)
from svwb_ai.observer.client_updater import (
    LogRedactor,
    discover_all_clients,
    export_redacted_diagnostic_bundle,
    inspect_log_budget,
    is_valid_pe_file,
    parse_epic_manifests,
    parse_steam_library_folders,
    rotate_logs,
)
from svwb_ai.utils.telemetry_uploader import (
    DailyGzipTelemetryQueue,
    TelemetryConfig,
    strip_pii_record,
    validate_telemetry_endpoint,
)
from svwb_ai.web.server import WorkbenchState, create_workbench_server
from svwb_ai.web.studio_data import StudioDataStore


def test_multi_client_discovery_sha256_pe_log_rotation_and_redacted_bundle(tmp_path: Path) -> None:
    """校验 Steam VDF / Epic Manifest / 国服 .o PE 直启自动发现、GameAssembly SHA-256、日志轮转与脱敏诊断包。"""
    # 1. 构造 Steam libraryfolders.vdf + ShadowverseWB.exe + GameAssembly.dll
    steam_lib = tmp_path / "SteamLib"
    steam_game = steam_lib / "steamapps" / "common" / "Shadowverse Worlds Beyond"
    steam_game.mkdir(parents=True)
    (steam_game / "ShadowverseWB.exe").write_bytes(b"MZ" + b"\x00" * 64)
    (steam_game / "GameAssembly.dll").write_bytes(b"TEST_GAME_ASSEMBLY_V220")
    vdf_file = tmp_path / "libraryfolders.vdf"
    vdf_file.write_text(f'"libraryfolders"\n{{\n  "0"\n  {{\n    "path" "{str(steam_lib).replace(chr(92), chr(92)*2)}"\n  }}\n}}\n', encoding="utf-8")

    # 2. 构造 Epic Manifest JSON
    epic_dir = tmp_path / "EpicManifests"
    epic_dir.mkdir()
    epic_game = tmp_path / "EpicSVWB"
    epic_game.mkdir()
    (epic_game / "ShadowverseWB.exe").write_bytes(b"MZ" + b"\x00" * 32)
    (epic_dir / "svwb.item").write_text(
        json.dumps({"DisplayName": "Shadowverse: Worlds Beyond", "InstallLocation": str(epic_game)}),
        encoding="utf-8",
    )

    # 3. 构造国服 .o 伪装 PE 直启目录
    cn_dir = tmp_path / "CN_HD"
    cn_dir.mkdir()
    (cn_dir / "ShadowverseWB.o").write_bytes(b"MZ" + b"\x00" * 64)
    (cn_dir / "GameAssembly.dll").write_bytes(b"CN_GAME_ASSEMBLY_BYTES")

    assert len(parse_steam_library_folders(vdf_file)) == 1
    assert len(parse_epic_manifests(epic_dir)) == 1
    assert is_valid_pe_file(cn_dir / "ShadowverseWB.o") is True

    clients = discover_all_clients(
        repo_root=tmp_path,
        steam_vdf_paths=[vdf_file],
        epic_manifest_dirs=[epic_dir],
        cn_search_dirs=[cn_dir],
    )
    types = {c.client_type for c in clients}
    assert types == {"steam", "epic", "cn_direct"}
    steam_cli = next(c for c in clients if c.client_type == "steam")
    assert len(steam_cli.game_assembly_sha256) == 64
    assert steam_cli.direct_launch_supported is True

    # 4. 日志轮转（<=10 文件 / <=50MB）与敏感信息彻底脱敏
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    fake_api_key = "sva" + "_dummy_fixture_123456"
    fake_proxy = "http://127.0.0.1:" + "18999"
    for i in range(13):
        p = logs_dir / f"run_{i:02d}.log"
        p.write_text(
            f"line {i} email=alice.tester@example.com key={fake_api_key} path=C:\\Users\\Alice\\svwb proxy={fake_proxy}\n",
            encoding="utf-8",
        )
    (logs_dir / "unknown_cards_todo.md").write_text("# 未知卡待修\n- 99999999 测试未知卡\n", encoding="utf-8")

    budget_before = inspect_log_budget(logs_dir, max_files=10)
    assert budget_before["over_budget"] is True and budget_before["file_count"] == 13
    rot = rotate_logs(logs_dir, max_files=10)
    assert len(rot["removed"]) == 3 and rot["remaining_files"] == 10

    # 5. 导出脱敏诊断包，逐文件验证绝无邮箱/明文密钥/真实用户名/本地代理残留
    bundle = export_redacted_diagnostic_bundle(tmp_path, out_dir=tmp_path / "out_diag", clients=clients)
    assert bundle["ok"] is True and bundle["redacted"] is True
    zip_path = tmp_path / "out_diag" / bundle["filename"]
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert "diagnostic_summary.json" in names and "unknown_cards_todo.md" in names
        for nm in names:
            txt = zf.read(nm).decode("utf-8", errors="replace")
            assert "alice.tester@example.com" not in txt
            assert fake_api_key not in txt
            assert "Users\\Alice" not in txt
            assert fake_proxy not in txt


def test_swbai_protocol_stdio_websocket_and_riichilab_timebank() -> None:
    """校验 SZBAI/swbai-protocol Stdio/WS 双传输、双赛制与 RiichiLab 宽限期+银行计时器。"""
    tb = RiichiLabTimebank(grace_ms=2000, bank_ms=10_000)
    b_early = tb.allocate_budget_ms(turn=2, legal_count=3, phase="main")
    b_complex = tb.allocate_budget_ms(turn=7, legal_count=15, phase="main")
    assert b_complex > b_early >= tb.min_budget_ms

    # 耗时 <= grace_ms 零扣银行；耗时 3500ms 仅扣 1500ms
    c1 = tb.consume(1800.0)
    assert c1["bank_deducted_ms"] == 0 and tb.remaining_bank_ms == 10_000
    c2 = tb.consume(3500.0)
    assert c2["bank_deducted_ms"] == 1500 and tb.remaining_bank_ms == 8500

    adapter = SwbaiProtocolAdapter(
        decider=lambda msg, budget: {"action": msg["legal_actions"][-1], "win_prob": 0.64, "routed_model": "mock_net"},
        timebank=RiichiLabTimebank(grace_ms=1500, bank_ms=30_000),
    )

    in_lines = "\n".join(
        [
            json.dumps({"type": "hello", "format": "rotation_s11", "grace_ms": 1500, "bank_ms": 30000}),
            json.dumps({"type": "ping"}),
            json.dumps({"type": "request_action", "seq": 7, "turn": 5, "legal_actions": [0, 2, 11]}),
            json.dumps({"type": "game_over", "winner": 0}),
            json.dumps({"type": "shutdown"}),
        ]
    ) + "\n"
    out_buf = io.StringIO()
    count = adapter.serve_stdio(io.StringIO(in_lines), out_buf)
    assert count == 5
    replies = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
    assert replies[0]["type"] == "hello_ack" and replies[0]["protocol"] == PROTOCOL_VERSION
    assert replies[1]["type"] == "pong"
    assert replies[2]["type"] == "action" and replies[2]["action"] == 11 and replies[2]["seq"] == 7
    assert replies[3]["type"] == "game_over_ack" and replies[3]["games_finished"] == 1
    assert replies[4]["type"] == "shutdown_ack"

    # WebSocket 文本帧直接处理非法 JSON 与非法赛制返回标准 error 帧
    err_ws = json.loads(adapter.handle_ws_message("{bad_json"))
    assert err_ws["type"] == "error"
    err_fmt = json.loads(adapter.handle_ws_message(json.dumps({"type": "init", "format": "invalid_fmt"})))
    assert err_fmt["type"] == "error"


def test_default_off_zero_pii_telemetry_queue_and_endpoint_validation(tmp_path: Path) -> None:
    """校验众包遥测默认严格关闭、入队强制剥离全部 PII、防内网 SSRF 与 gzip 持久化上传。"""
    # 默认关闭：零磁盘写入、零上传
    q_off = DailyGzipTelemetryQueue(tmp_path / "tel_off")
    assert q_off.enqueue({"deck": "af", "email": "u@example.com"}) is None
    assert not (tmp_path / "tel_off").exists()
    up_off = q_off.upload_pending(allow_network=True)
    assert up_off["ok"] is False and up_off["skipped_reason"] == "telemetry_disabled_by_default"

    # 校验端点 SSRF 拦截
    with pytest.raises(ValueError):
        validate_telemetry_endpoint("http://127.0.0.1:8765/v1/ingest")
    with pytest.raises(ValueError):
        validate_telemetry_endpoint("https://192.168.1.2/v1/ingest")
    assert validate_telemetry_endpoint("https://telemetry.example.workers.dev/v1/ingest").startswith("https://")

    # 显式开启后入队：必须彻底清除 email/api_key/token/room_key 与路径用户名
    cfg_on = TelemetryConfig(enabled=True, endpoint_url="https://telemetry.example.workers.dev/v1/ingest")
    q_on = DailyGzipTelemetryQueue(tmp_path / "tel_on", config=cfg_on)
    fake_tel_key = "sva" + "_dummy_telemetry_999"
    fake_tel_proxy = "http://127.0.0.1:" + "18998"
    gz_path = q_on.enqueue(
        {
            "deck_id": "r_portal_af1950_s11",
            "result": "WIN",
            "email": "private@example.com",
            "api_key": fake_tel_key,
            "room_key": "secret_room",
            "note": f"loaded from C:\\Users\\Bob\\svwb via {fake_tel_proxy}",
        },
        day_utc="20261229",
    )
    assert gz_path is not None and gz_path.is_file()
    raw_txt = gzip.decompress(gz_path.read_bytes()).decode("utf-8")
    assert "private@example.com" not in raw_txt
    assert fake_tel_key not in raw_txt
    assert "secret_room" not in raw_txt
    assert "Users\\Bob" not in raw_txt
    assert fake_tel_proxy not in raw_txt
    assert "r_portal_af1950_s11" in raw_txt

    # 联网锁关闭时严禁上传
    up_locked = q_on.upload_pending(allow_network=False)
    assert up_locked["ok"] is False and up_locked["skipped_reason"] == "allow_network_locked"

    # 联网锁开启 + 注入模拟发送器：上传成功并清理本地已发队列
    sent_payloads: list[tuple[str, int]] = []

    def _mock_send(url: str, body_gz: bytes) -> int:
        sent_payloads.append((url, len(body_gz)))
        return 202

    up_ok = q_on.upload_pending(allow_network=True, sender=_mock_send)
    assert up_ok["ok"] is True and up_ok["uploaded"] == 1
    assert len(sent_payloads) == 1 and len(q_on.pending_batches()) == 0


def test_studio_wave4_board_replay_frames_and_ops_endpoints(tmp_path: Path) -> None:
    """校验 Studio 2.0 棋盘复盘帧同步、unknown_cards_todo 接口、多端体检与 CSRF 保护的脱敏包导出。"""
    # 创建带中文战报的临时 logs 目录验证 board_frames 构造
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "sample_zh.md").write_text(
        "## 对局 game-demo-01\n"
        "- 卡组: r_portal_af1950_s11 | 结果: WIN | 官网回放: https://sv-ai-arena.dev/games/game-demo-01\n"
        "- `[seq=1]` **我方** (第1回合): 打出【测试随从】\n"
        "- `[seq=2]` **我方** (第4回合): 进化【测试随从】，对敌方主战者造成 4 点伤害\n"
        "- `[seq=3]` **对手** (第4回合): 打出【对手护符】（护符）\n",
        encoding="utf-8",
    )
    (logs_dir / "unknown_cards_todo.md").write_text("# 待补未知卡\n- 12345678 测试新卡\n", encoding="utf-8")

    store = StudioDataStore(repo_root=tmp_path)
    detail = store.get_replay_detail(game_id="game-demo-01", source_file="sample.jsonl")
    assert detail["found_zh"] is True
    frames = detail["board_frames"]
    assert len(frames) == 3
    assert len(frames[0]["me"]["board"]) == 1
    assert frames[0]["me"]["board"][0]["name"] == "测试随从"
    assert frames[1]["me"]["evo"] == 1 and frames[1]["opp"]["hp"] == 16
    assert frames[2]["opp"]["board"][0]["kind"] == "amulet"

    # 校验真实战报格式（无括号卡名 + 【额外PP】修饰标签 + 打脸扣血 + 进化 + 结束回合递增回合）
    real_frames = store.build_replay_board_frames(
        [
            {"seq": 0, "actor": "我方", "text": "先手结束回合"},
            {"seq": 1, "actor": "对手", "text": "恶魔鼓手·拉兹【额外PP】打出"},
            {"seq": 2, "actor": "对手", "text": "后手结束回合"},
            {"seq": 3, "actor": "我方", "text": "你的前辈·欧丝打出"},
            {"seq": 4, "actor": "我方", "text": "你的前辈·欧丝 攻击主战者(打脸)"},
            {"seq": 5, "actor": "我方", "text": "你的前辈·欧丝进化"},
        ],
        header="第 1 局：WIN（我方先手）",
    )
    assert real_frames[1]["opp"]["board"][0]["name"] == "恶魔鼓手·拉兹"
    assert real_frames[2]["turn"] == 2
    assert real_frames[3]["me"]["board"][0]["name"] == "你的前辈·欧丝"
    assert real_frames[4]["opp"]["hp"] < 20
    assert real_frames[5]["me"]["board"][0]["evolved"] is True and real_frames[5]["me"]["evo"] == 1

    # 启动真实 Studio HTTP 服务测试 Wave 4 新增 3 个端点 + CSRF 门禁
    state = WorkbenchState()
    srv = create_workbench_server(host="127.0.0.1", port=0, state=state)
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"{base}/api/studio/engine/unknown_todo", timeout=5) as resp:
            todo_res = json.loads(resp.read().decode("utf-8"))
        assert todo_res["ok"] is True and "markdown" in todo_res

        with urllib.request.urlopen(f"{base}/api/studio/ops/diagnostics", timeout=5) as resp:
            diag_res = json.loads(resp.read().decode("utf-8"))
        assert diag_res["ok"] is True
        assert diag_res["vocab_gauge"]["capacity"] == 2048
        assert diag_res["telemetry"]["enabled"] is False

        # 无 CSRF 导出诊断包必须被 403 拦截
        req_no_csrf = urllib.request.Request(
            f"{base}/api/studio/ops/export_bundle",
            data=json.dumps({"rotate_logs": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req_no_csrf, timeout=5)
        assert ei.value.code == 403

        # 携带合法 CSRF 成功导出（并及时清理临时产物保持仓库干净）
        req_ok = urllib.request.Request(
            f"{base}/api/studio/ops/export_bundle",
            data=json.dumps({"rotate_logs": False}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-Studio-CSRF": state.studio_csrf_token,
            },
            method="POST",
        )
        with urllib.request.urlopen(req_ok, timeout=10) as resp:
            exp_res = json.loads(resp.read().decode("utf-8"))
        assert exp_res["ok"] is True and exp_res["redacted"] is True
        exported_zip = state.studio.data.repo_root / "runs" / "diagnostics" / exp_res["filename"]
        if exported_zip.is_file():
            exported_zip.unlink()

        # 非布尔 rotate_logs 必须被 400 拒绝（防止 "false" 字符串误删日志）
        req_bad_rot = urllib.request.Request(
            f"{base}/api/studio/ops/export_bundle",
            data=json.dumps({"rotate_logs": "false"}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-Studio-CSRF": state.studio_csrf_token,
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as ei_rot:
            urllib.request.urlopen(req_bad_rot, timeout=5)
        assert ei_rot.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_wave4_review_hardening_redaction_ssrf_protocol_and_frames(tmp_path: Path) -> None:
    """回归锁定 Wave 4 审查全部 Blocker/Major/Nit：Bearer/JSONL/局域网代理脱敏、严格 SSRF、协议容错与棋盘解析。"""
    # 1. Blocker-1: Bearer Token / JSONL 敏感键值 / 局域网与 IPv6 与带凭据代理必须全部脱敏
    jwt_tok = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload123.sig456"
    raw_secret = "sk_live_secret_token_987654321"
    sample = (
        f"Authorization: Bearer {jwt_tok}\n"
        f"Bearer {raw_secret}\n"
        f'{{"room_key": "my_secret_room", "token": "tok_999", "api_key": "custom_key_123"}}\n'
        "proxy1=http://192.168.1.50:18080 proxy2=socks5://10.0.0.2:10808 "
        "proxy3=http://172.16.0.5:8080 proxy4=http://[::1]:18081 "
        "proxy5=http://alice:pass123@127.0.0.1:18082\n"
    )
    redacted = LogRedactor.redact(sample)
    for leaked in (
        jwt_tok,
        raw_secret,
        "my_secret_room",
        "tok_999",
        "custom_key_123",
        "192.168.1.50",
        "10.0.0.2",
        "172.16.0.5",
        "[::1]",
        "alice:pass123",
    ):
        assert leaked not in redacted, f"脱敏遗漏: {leaked} in {redacted}"

    # 2. Blocker-2: SSRF 拦截 RFC1918 172.16/12、链路本地 169.254、CGNAT 100.64、IPv6 私网/映射、单标签内网名、.local 与带 query URL
    bad_urls = [
        "https://172.16.0.1/v1/ingest",
        "https://169.254.169.254/latest/meta-data",
        "https://100.64.0.1/v1/ingest",
        "https://[::ffff:127.0.0.1]/v1/ingest",
        "https://[fd00::1]/v1/ingest",
        "https://nas-server/v1/ingest",
        "https://collector.local/v1/ingest",
        "https://telemetry.example.workers.dev/v1/ingest?token=abc",
    ]
    for u in bad_urls:
        with pytest.raises(ValueError, match="遥测端点"):
            validate_telemetry_endpoint(u)

    # 3. Major-1: SwbaiProtocolAdapter 畸形帧永不崩进程 + legal_count==1 走快路径 + grace_ms:true 拒绝 + 剩余时钟硬上限
    tb = RiichiLabTimebank(grace_ms=1000, bank_ms=400, min_budget_ms=120, max_budget_ms=4500)
    assert tb.allocate_budget_ms(turn=5, legal_count=1) == 120
    assert tb.allocate_budget_ms(turn=8, legal_count=15) <= (1000 + 400 - 200)

    adapter = SwbaiProtocolAdapter()
    # grace_ms=True 不应把 grace_ms 改为 1
    ack = adapter.handle_message({"type": "hello", "format": "rotation_s11", "grace_ms": True, "bank_ms": False})
    assert ack["type"] == "hello_ack" and ack["timebank"]["grace_ms"] == 2000

    # 单合法动作必须返回 min_budget_ms
    single_resp = adapter.handle_message({"type": "request_action", "seq": 1, "turn": 6, "legal_actions": [9]})
    assert single_resp["type"] == "action" and single_resp["budget_ms"] == adapter.timebank.min_budget_ms

    # 畸形字段返回标准 error 帧而不崩溃
    for malformed in (
        {"type": "request_action", "legal_actions": "bad"},
        {"type": "request_action", "turn": "not_int", "legal_actions": [0]},
        {"type": "request_action", "turn": True, "legal_actions": [0]},
    ):
        err_resp = adapter.handle_message(malformed)
        assert err_resp["type"] == "error"

    # 畸形 live_spec 自动安全降级返回首个合法动作
    bad_spec_resp = adapter.handle_message(
        {"type": "request_action", "seq": 2, "turn": 2, "legal_actions": [5, 8], "live_spec": {"me": {}, "opp": {}}}
    )
    assert bad_spec_resp["type"] == "action" and bad_spec_resp["action"] == 5

    # 4. Nit-2: 卡名含“纹章”打出必须正常上场，且攻击主战者+伤害文字不重复扣血
    store = StudioDataStore(repo_root=tmp_path)
    frames = store.build_replay_board_frames(
        [
            {"seq": 0, "actor": "我方", "text": "纹章骑士打出"},
            {"seq": 1, "actor": "我方", "text": "纹章骑士 攻击主战者(打脸)，造成 2 点伤害"},
        ]
    )
    assert len(frames[0]["me"]["board"]) == 1 and frames[0]["me"]["board"][0]["name"] == "纹章骑士"
    assert frames[1]["opp"]["hp"] == 18

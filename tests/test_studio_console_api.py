"""SVWB Studio 7 大工作台后端 API、CSRF/Host/Origin、鉴权、SSRF、竞态、契约与离线演练回归测试。"""

from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import pytest

from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.web.server import WorkbenchState, create_workbench_server
from svwb_ai.web.studio_api import StudioService
from svwb_ai.web.studio_types import (
    AIRENA_PREFLIGHT_KEYS,
    AIRENA_STATE_KEYS,
    DRILL_RECORD_KEYS,
    ENGINE_CARD_KEYS,
    JOB_SNAPSHOT_KEYS,
    MODEL_ENTRY_KEYS,
    OVERVIEW_KPI_KEYS,
    REPLAY_DECK_SUMMARY_KEYS,
    REPLAY_ITEM_KEYS,
    UNKNOWN_CARD_KEYS,
)

_CSRF_META_RE = re.compile(r'<meta\s+name="svwb-studio-csrf"\s+content="([^"]+)"')


@pytest.fixture(scope="module", autouse=True)
def _init_bundle() -> None:
    ensure_bundle_loaded()


def _fetch_csrf_token(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/", timeout=10) as resp:
        html = resp.read().decode("utf-8")
    m = _CSRF_META_RE.search(html)
    assert m is not None, "GET / 必须注入 svwb-studio-csrf meta 令牌"
    return m.group(1)


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    csrf_token: str | None = None,
    content_type: str = "application/json; charset=utf-8",
) -> tuple[int, dict[str, Any]]:
    data = None
    req_headers = dict(headers or {})
    if csrf_token is not None:
        req_headers.setdefault("X-Studio-CSRF", csrf_token)
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers.setdefault("Content-Type", content_type)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


@pytest.fixture()
def studio_server(tmp_path: Path):
    svc = StudioService(
        history_path=tmp_path / "studio_history.jsonl",
        persist_history=True,
    )
    wb_state = WorkbenchState(studio=svc)
    srv = create_workbench_server("127.0.0.1", 0, state=wb_state)
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        csrf = _fetch_csrf_token(base_url)
        yield base_url, srv, csrf
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 1. Overview / Models / Replays / Engine 真实磁盘数据与严格单一字段契约验证
# ---------------------------------------------------------------------------


def test_studio_overview_real_data_contract(studio_server) -> None:
    base_url, _, _ = studio_server
    code, body = _http_json(f"{base_url}/api/studio/overview")
    assert code == 200
    assert body["ok"] is True

    proj = body["project"]
    assert proj["name"] == "SVWB Studio"
    assert proj["engine_cards"] == 1064
    assert proj["vocab_capacity"] == 2048
    assert isinstance(proj["git_branch"], str) and proj["git_branch"]
    assert isinstance(proj["git_head"], str) and proj["git_head"]
    assert proj["data_isolated_from_git"] is True

    stages = body["stage_bar"]
    assert len(stages) == 4
    for s in stages:
        assert s["status"] in {"done", "active", "pending"}
        assert set(s.keys()) == {"code", "title", "status", "status_label", "detail"}

    kpis = body["kpis"]
    assert set(kpis.keys()) == OVERVIEW_KPI_KEYS
    assert kpis["engine_cards"] == 1064
    assert kpis["vocab_capacity"] == 2048
    assert kpis["passed_models"] >= 10
    assert kpis["total_model_dirs"] >= 16
    assert kpis["ace_decks"] >= 15
    assert kpis["meta_decks"] >= 20
    assert kpis["live_total_games"] >= 80
    assert kpis["live_wins"] > 0
    assert 0.0 <= kpis["live_winrate"] <= 1.0
    assert 0.0 <= kpis["pure_search_winrate"] <= 1.0
    assert kpis["unknown_card_types"] > 0
    assert kpis["jp_card_names"] == 233

    checklist = body["checklist"]
    assert len(checklist) >= 5
    by_id = {c["id"]: c for c in checklist}
    for c in checklist:
        assert c["status"] in {"done", "blocked", "partial", "pending", "waiting"}
        assert set(c.keys()) == {"id", "title", "metric", "status", "status_label", "detail"}
    assert "60" in by_id["choice_level_defaulted"]["metric"]
    assert "5" in by_id["mulligan_bitmask"]["metric"]


def test_studio_models_real_disk_scan_and_strict_schema(studio_server) -> None:
    base_url, _, _ = studio_server
    code, body = _http_json(f"{base_url}/api/studio/models")
    assert code == 200
    assert body["ok"] is True

    summary = body["summary"]
    assert set(summary.keys()) == {"passed", "protected", "sparring", "rejected_archived"}
    assert summary["passed"] >= 10
    assert summary["protected"] >= 6
    assert summary["sparring"] >= 2
    assert summary["rejected_archived"] >= 1

    models = body["models"]
    by_id = {m["model_id"]: m for m in models}
    assert len(by_id) == len(models), "不应出现重复的 model_id"
    assert "_archive_reports" not in by_id
    assert ".pointers" not in by_id

    for m in models:
        assert m["category"] in {"passed", "protected", "sparring", "rejected"}
        assert set(m.keys()) == MODEL_ENTRY_KEYS

    chimera = by_id["r_witch_chimera2005_s11"]
    assert chimera["category"] == "passed"
    assert chimera["crn_games"] == 200
    assert chimera["ci95_low"] is not None and chimera["ci95_low"] > 0.0
    assert chimera["verdict"] == "pass"

    af1950 = by_id["r_portal_af1950_s11"]
    assert af1950["category"] == "rejected"
    assert af1950["passed"] is False


def test_studio_replays_list_filter_detail_and_strict_schema(studio_server) -> None:
    base_url, _, _ = studio_server
    code, body = _http_json(f"{base_url}/api/studio/replays")
    assert code == 200
    assert body["ok"] is True
    assert body["total"] >= 80
    assert body["wins"] + body["losses"] <= body["total"]
    assert len(body["deck_summaries"]) >= 4
    assert all(not g["source_file"].startswith("unknown") for g in body["games"])

    for d in body["deck_summaries"]:
        assert set(d.keys()) == REPLAY_DECK_SUMMARY_KEYS
    for g in body["games"][:20]:
        assert set(g.keys()) == REPLAY_ITEM_KEYS

    code_f, body_f = _http_json(
        f"{base_url}/api/studio/replays?deck_id=r_portal_af1950_s11&result=WIN"
    )
    assert code_f == 200
    assert body_f["total"] >= 11
    assert all(
        g["deck_id"] == "r_portal_af1950_s11" and g["result"] == "WIN"
        for g in body_f["games"]
    )

    target_game = next(g for g in body["games"] if g["has_zh_replay"])
    qs = urllib.parse.urlencode(
        {"game_id": target_game["game_id"], "source_file": target_game["source_file"]}
    )
    code_d, detail = _http_json(f"{base_url}/api/studio/replays/detail?{qs}")
    assert code_d == 200
    assert detail["ok"] is True
    assert detail["found_zh"] is True
    assert detail["game_id"] == target_game["game_id"]
    assert len(detail["steps"]) >= 5
    assert set(detail["steps"][0].keys()) == {"seq", "actor", "text"}
    assert detail["arena_url"].endswith(target_game["game_id"])


@pytest.mark.parametrize(
    "bad_query",
    [
        "game_id=../pyproject.toml",
        "game_id=",
        "game_id=abc123&source_file=../pyproject.toml",
        "game_id=abc123&source_file=..\\pyproject.toml",
        "game_id=abc123&source_file=sub/af1950.jsonl",
        "game_id=abc123&source_file=..%2F..%2Fetc%2Fpasswd",
    ],
)
def test_studio_replay_detail_blocks_path_traversal(studio_server, bad_query: str) -> None:
    base_url, _, _ = studio_server
    code, body = _http_json(f"{base_url}/api/studio/replays/detail?{bad_query}")
    assert code == 400
    assert body["ok"] is False


def test_studio_engine_and_card_search_strict_schema(studio_server) -> None:
    base_url, _, _ = studio_server
    code, eng = _http_json(f"{base_url}/api/studio/engine")
    assert code == 200
    assert eng["ok"] is True
    assert eng["engine_cards"] == 1064
    assert eng["vocab_capacity"] == 2048
    assert eng["remaining_slots"] == 2048 - 1064
    assert eng["jp_card_names_count"] == 233
    assert len(eng["set_10011_cards"]) >= 78
    assert len(eng["class_distribution"]) == 8
    assert eng["unknown_summary"]["unique_types"] > 0
    assert len(eng["unknown_cards"]) == eng["unknown_summary"]["unique_types"]
    for u in eng["unknown_cards"][:10]:
        assert set(u.keys()) == UNKNOWN_CARD_KEYS
    for c in eng["set_10011_cards"]:
        assert set(c.keys()) == ENGINE_CARD_KEYS

    counts = [u["count"] for u in eng["unknown_cards"]]
    assert counts == sorted(counts, reverse=True)

    code_s, res_s = _http_json(f"{base_url}/api/studio/engine/cards?set_id=10011&limit=20")
    assert code_s == 200
    assert res_s["ok"] is True
    assert res_s["total_matched"] >= 78
    assert len(res_s["cards"]) == 20
    assert all(set(c.keys()) == ENGINE_CARD_KEYS and c["card_set_id"] == 10011 for c in res_s["cards"])

    code_q, res_q = _http_json(
        f"{base_url}/api/studio/engine/cards?" + urllib.parse.urlencode({"q": "桃乐丝", "limit": 10})
    )
    assert code_q == 200
    assert res_q["total_matched"] >= 1
    assert any("桃乐丝" in c["name"] for c in res_q["cards"])

    code_bad, _ = _http_json(f"{base_url}/api/studio/engine/cards?class_id=not_int")
    assert code_bad == 400


# ---------------------------------------------------------------------------
# 2. CSRF / Origin / Host / Content-Type 与 GET+POST 鉴权安全验证
# ---------------------------------------------------------------------------


def test_studio_post_blocks_cross_origin_text_plain_missing_csrf_and_dns_rebinding(studio_server) -> None:
    base_url, srv, csrf = studio_server
    port = srv.server_address[1]

    # 1) 跨源 text/plain 简单请求攻击（无 CSRF、恶意外源 Origin）-> 必须返回 403
    code_ct, body_ct = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"allow_network": True, "allow_rated": True},
        headers={"Origin": "https://evil.example.com"},
        content_type="text/plain; charset=utf-8",
    )
    assert code_ct == 403
    assert body_ct["ok"] is False

    # 2) 同源 text/plain（带 CSRF 也必须拒绝非 application/json）-> 403
    code_tp, _ = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"allow_network": True},
        csrf_token=csrf,
        content_type="text/plain",
    )
    assert code_tp == 403

    # 3) 缺少或错误 X-Studio-CSRF -> 403
    code_no_csrf, _ = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"allow_network": True},
    )
    assert code_no_csrf == 403

    code_bad_csrf, _ = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"allow_network": True},
        csrf_token="forged-token",
    )
    assert code_bad_csrf == 403

    # 4) 跨源 Origin（即使 JSON + 正确 CSRF 也必须拦截）-> 403
    code_orig, _ = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"allow_network": True},
        csrf_token=csrf,
        headers={"Origin": "https://attacker.example"},
    )
    assert code_orig == 403

    # 5) 跨站 Sec-Fetch-Site: cross-site -> 403
    code_sfs, _ = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"allow_network": True},
        csrf_token=csrf,
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert code_sfs == 403

    # 6) DNS Rebinding（Host 为非回环域名）GET 与 POST 均返回 403
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/api/studio/overview", headers={"Host": f"evil.rebind.test:{port}"})
        resp_g = conn.getresponse()
        resp_g.read()
        assert resp_g.status == 403
    finally:
        conn.close()

    conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn2.request(
            "POST",
            "/api/studio/airena/locks",
            body=json.dumps({"allow_network": True}).encode("utf-8"),
            headers={
                "Host": f"evil.rebind.test:{port}",
                "Content-Type": "application/json",
                "X-Studio-CSRF": csrf,
            },
        )
        resp_p = conn2.getresponse()
        resp_p.read()
        assert resp_p.status == 403
    finally:
        conn2.close()

    # 确认状态未被任何上述攻击改动
    _, st = _http_json(f"{base_url}/api/studio/airena/state")
    assert st["locks"]["allow_network"] is False
    assert st["locks"]["allow_rated"] is False


def test_studio_get_and_post_require_auth_token_when_configured(tmp_path: Path) -> None:
    svc = StudioService(history_path=tmp_path / "h.jsonl", persist_history=False)
    srv = create_workbench_server(
        "127.0.0.1",
        0,
        state=WorkbenchState(studio=svc),
        brain_token="tok-studio-secret",
    )
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        csrf = _fetch_csrf_token(base_url)

        # GET /api/studio/* 未带令牌 -> 401
        for ep in (
            "/api/studio/overview",
            "/api/studio/models",
            "/api/studio/airena/state",
            "/api/studio/replays",
            "/api/studio/engine",
        ):
            code_g, _ = _http_json(f"{base_url}{ep}")
            assert code_g == 401, f"{ep} 应拦截未鉴权 GET"

        # 带令牌后 GET -> 200
        code_g_ok, ov = _http_json(
            f"{base_url}/api/studio/overview",
            headers={"Authorization": "Bearer tok-studio-secret"},
        )
        assert code_g_ok == 200
        assert ov["ok"] is True

        # POST 未带令牌 -> 401
        code_unauth, _ = _http_json(
            f"{base_url}/api/studio/airena/locks",
            method="POST",
            payload={"allow_network": True},
            csrf_token=csrf,
        )
        assert code_unauth == 401

        # 带令牌 + CSRF -> 200
        code_ok, res_ok = _http_json(
            f"{base_url}/api/studio/airena/locks",
            method="POST",
            payload={"allow_network": True},
            csrf_token=csrf,
            headers={"Authorization": "Bearer tok-studio-secret"},
        )
        assert code_ok == 200
        assert res_ok["locks"]["allow_network"] is True
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 3. AiRENA 三级安全锁、脱敏防泄密、SSRF 拦截与预检零响应体回显
# ---------------------------------------------------------------------------


def test_airena_locks_defaults_masking_and_triple_refusal(studio_server) -> None:
    base_url, _, csrf = studio_server

    code, st = _http_json(f"{base_url}/api/studio/airena/state")
    assert code == 200
    assert set(st.keys()) == AIRENA_STATE_KEYS
    assert st["ok"] is True
    assert st["locks"]["allow_network"] is False
    assert st["locks"]["allow_rated"] is False
    assert st["api_key_set"] is False
    assert "unset" in st["api_key_masked"]
    assert len(st["strategies"]) >= 10

    # 三重拒绝 1：未开联网锁 -> preflight 与 start 均返回 400
    code_pf, _ = _http_json(
        f"{base_url}/api/studio/airena/preflight", method="POST", payload={}, csrf_token=csrf
    )
    assert code_pf == 400
    code_st1, _ = _http_json(
        f"{base_url}/api/studio/airena/start",
        method="POST",
        payload={"mode": "room", "room_key": "test-room"},
        csrf_token=csrf,
    )
    assert code_st1 == 400

    # 单独开启 allow_rated 而未开 allow_network -> 400
    code_r0, _ = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"allow_rated": True},
        csrf_token=csrf,
    )
    assert code_r0 == 400

    # 三重拒绝 2：开启联网锁但未设 Key -> start 返回 400
    code_l1, st1 = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"allow_network": True},
        csrf_token=csrf,
    )
    assert code_l1 == 200
    assert st1["locks"]["allow_network"] is True
    assert st1["locks"]["allow_rated"] is False

    code_st2, _ = _http_json(
        f"{base_url}/api/studio/airena/start",
        method="POST",
        payload={"mode": "room", "room_key": "test-room"},
        csrf_token=csrf,
    )
    assert code_st2 == 400

    # 写入内存 API Key，严禁响应中出现明文
    secret = "sva_super_secret_key_for_test_9a2b"
    code_k, st_k = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"api_key": secret},
        csrf_token=csrf,
    )
    assert code_k == 200
    assert st_k["api_key_set"] is True
    assert st_k["api_key_masked"] == "sva_****...9a2b"
    assert secret not in json.dumps(st_k, ensure_ascii=False)

    # 房间对战缺 room_key -> 400
    code_nr, _ = _http_json(
        f"{base_url}/api/studio/airena/start",
        method="POST",
        payload={"mode": "room", "room_key": "   "},
        csrf_token=csrf,
    )
    assert code_nr == 400

    # 三重拒绝 3：排位模式未开 allow_rated -> 400
    code_nr1, _ = _http_json(
        f"{base_url}/api/studio/airena/start",
        method="POST",
        payload={"mode": "rated", "confirm_text": "RATED"},
        csrf_token=csrf,
    )
    assert code_nr1 == 400

    # 开启 allow_rated 但缺少精确 RATED 确认口令 -> 400
    code_l2, st2 = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"allow_rated": True},
        csrf_token=csrf,
    )
    assert code_l2 == 200
    assert st2["locks"]["allow_rated"] is True

    for bad_confirm in ("", "rated", "YES", "WRONG"):
        code_bad_c, _ = _http_json(
            f"{base_url}/api/studio/airena/start",
            method="POST",
            payload={"mode": "rated", "confirm_text": bad_confirm},
            csrf_token=csrf,
        )
        assert code_bad_c == 400

    # 关闭 allow_network 必须自动联动关闭 allow_rated
    code_off, st_off = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"allow_network": False},
        csrf_token=csrf,
    )
    assert code_off == 200
    assert st_off["locks"]["allow_network"] is False
    assert st_off["locks"]["allow_rated"] is False

    # clear_key 彻底清空内存 Key
    code_clr, st_clr = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"clear_key": True},
        csrf_token=csrf,
    )
    assert code_clr == 200
    assert st_clr["api_key_set"] is False
    assert "unset" in st_clr["api_key_masked"]


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://169.254.169.254/latest/meta-data",
        "https://evil.example.com/api",
        "https://api.sv-ai-arena.dev.evil.com/api",
        "http://api.sv-ai-arena.dev/api",
        "https://user:pass@api.sv-ai-arena.dev/api",
        "file:///etc/passwd",
        "https://api.sv-ai-arena.dev:8443/api",
        "http://127.0.0.1:8080/api",
        "http://localhost:6379/api",
    ],
)
def test_airena_ssrf_api_base_rejected_including_default_localhost(studio_server, bad_url: str) -> None:
    base_url, _, csrf = studio_server
    code, body = _http_json(
        f"{base_url}/api/studio/airena/locks",
        method="POST",
        payload={"api_base": bad_url},
        csrf_token=csrf,
    )
    assert code == 400
    assert body["ok"] is False


def test_airena_preflight_fallback_on_whitelisted_local_mock_without_body_preview(tmp_path: Path) -> None:
    class _MockArenaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/rules-version"):
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'{"error":"not_found","secret_banner":"INTERNAL_ONLY"}')
                return
            if self.path.startswith("/api/leaderboard"):
                raw = json.dumps({"entries": [{"rank": 1, "name": "MockTop"}], "internal": "LEAK_TEST"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockArenaHandler)
    mock_port = mock_srv.server_address[1]
    mock_th = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    mock_th.start()

    svc = StudioService(
        allow_local_api_base=True,
        allowed_local_ports=frozenset({mock_port}),
        history_path=tmp_path / "h.jsonl",
        persist_history=False,
    )
    srv = create_workbench_server("127.0.0.1", 0, state=WorkbenchState(studio=svc))
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        csrf = _fetch_csrf_token(base_url)

        # 未在白名单内的本地端口依然被拒绝
        code_bad_p, _ = _http_json(
            f"{base_url}/api/studio/airena/locks",
            method="POST",
            payload={"api_base": f"http://127.0.0.1:{mock_port + 1}/api"},
            csrf_token=csrf,
        )
        assert code_bad_p == 400

        code_l, _ = _http_json(
            f"{base_url}/api/studio/airena/locks",
            method="POST",
            payload={
                "allow_network": True,
                "api_base": f"http://127.0.0.1:{mock_port}/api",
            },
            csrf_token=csrf,
        )
        assert code_l == 200

        code_pf, res_pf = _http_json(
            f"{base_url}/api/studio/airena/preflight",
            method="POST",
            payload={},
            csrf_token=csrf,
        )
        assert code_pf == 200
        assert res_pf["ok"] is True
        pf = res_pf["preflight"]
        assert set(pf.keys()) == AIRENA_PREFLIGHT_KEYS
        assert "body_preview" not in pf
        assert "LEAK_TEST" not in json.dumps(pf, ensure_ascii=False)
        assert pf["reachable"] is True
        assert pf["status_code"] == 200
        assert "/leaderboard" in pf["probed_url"]
        assert "leaderboard_ok" in pf["rules_version"]
    finally:
        srv.shutdown()
        srv.server_close()
        mock_srv.shutdown()
        mock_srv.server_close()


# ---------------------------------------------------------------------------
# 4. 离线容错演练、严格入参类型校验与历史持久化
# ---------------------------------------------------------------------------


def test_airena_offline_drill_full_fault_injection_and_strict_validation(studio_server) -> None:
    base_url, _, csrf = studio_server

    # 非法入参必须被严格校验拒绝（防 "false" 被 bool() 误转为 True 及越界 seed）
    for bad_payload in (
        {"inject_400": "false"},
        {"inject_409": 1},
        {"inject_timeout": "yes"},
        {"seed": -1},
        {"seed": 100_000_000},
        {"seed": True},
        {"seed": "2026"},
    ):
        code_bad, body_bad = _http_json(
            f"{base_url}/api/studio/airena/drill",
            method="POST",
            payload=bad_payload,
            csrf_token=csrf,
        )
        assert code_bad == 400, f"应拒绝非法演练参数 {bad_payload}"
        assert body_bad["ok"] is False

    # 联网锁关闭、无 API Key 时也能纯离线跑通全部 5 项校验
    code, res = _http_json(
        f"{base_url}/api/studio/airena/drill",
        method="POST",
        payload={
            "strategy": "r_portal_af1950_s11",
            "inject_400": True,
            "inject_409": True,
            "inject_timeout": True,
            "seed": 20261229,
        },
        csrf_token=csrf,
    )
    assert code == 200
    assert res["ok"] is True
    rec = res["record"]
    assert set(rec.keys()) == DRILL_RECORD_KEYS
    assert rec["mode"] == "offline_drill"
    assert rec["strategy"] == "r_portal_af1950_s11"
    assert rec["seed"] == 20261229
    assert rec["passed"] is True
    assert rec["elapsed_ms"] >= 0.0

    by_name = {c["name"]: c for c in rec["checks"]}
    for req_name in (
        "mulligan_bitmask_4bit",
        "katakana_crest_emblem",
        "fault_400_invalid_choices",
        "fault_409_seq_mismatch",
        "fault_submit_timeout",
    ):
        assert req_name in by_name
        assert by_name[req_name]["injected"] is True
        assert by_name[req_name]["passed"] is True, by_name[req_name]

    code_s, st = _http_json(f"{base_url}/api/studio/airena/state")
    assert code_s == 200
    assert len(st["history"]) >= 1
    assert st["history"][0]["id"] == rec["id"]


def test_studio_history_persists_across_service_restarts(tmp_path: Path) -> None:
    hist_file = tmp_path / "logs" / "studio_history.jsonl"
    svc1 = StudioService(history_path=hist_file, persist_history=True)
    res = svc1.run_airena_drill(
        {
            "strategy": "r_portal_af1950_s11",
            "inject_400": True,
            "inject_409": False,
            "inject_timeout": False,
            "seed": 42,
        }
    )
    rec_id = res["record"]["id"]
    assert hist_file.is_file()

    # 追加一条损坏行，验证重启加载具备容错能力
    with hist_file.open("a", encoding="utf-8") as fh:
        fh.write("{corrupt_line\n")

    svc2 = StudioService(history_path=hist_file, persist_history=True)
    st2 = svc2.get_airena_state()
    assert len(st2["history"]) == 1
    assert st2["history"][0]["id"] == rec_id


# ---------------------------------------------------------------------------
# 5. 子进程密钥/房间口令 env 隔离、threads 透传与 stopping 竞态防护
# ---------------------------------------------------------------------------


def test_airena_start_passes_secrets_only_via_env_forwards_threads_and_redacts_logs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    svc = StudioService(repo_root=tmp_path, history_path=tmp_path / "h.jsonl")
    secret = "sva_only_env_never_cli_7788"
    room_secret = "room-secret-pass-9911"
    svc.update_airena_locks({"allow_network": True, "api_key": secret})

    captured: dict[str, Any] = {}

    class _FakePopen:
        def __init__(self, cmd, *, cwd=None, env=None, stdout=None, stderr=None, **kwargs):
            captured["cmd"] = list(cmd)
            captured["env"] = dict(env or {})
            self.stdout = io.StringIO(
                f"starting series with token {secret} room={room_secret} X-Api-Key: {secret}\ndone\n"
            )
            self._rc = 0

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            return self._rc

        def terminate(self):
            self._rc = -15

        def kill(self):
            self._rc = -9

    monkeypatch.setattr("svwb_ai.web.studio_jobs.subprocess.Popen", _FakePopen)

    res = svc.start_airena_job(
        {
            "mode": "room",
            "strategy": "r_portal_af1950_s11",
            "room_key": room_secret,
            "games": 1,
            "threads": 4,
        }
    )
    assert res["ok"] is True
    assert set(res["active_job"].keys()) == JOB_SNAPSHOT_KEYS
    assert res["active_job"]["threads"] == 4
    # API Key 与 room_key 绝不出现在命令行参数中，仅存在于子进程环境变量
    assert all(secret not in arg for arg in captured["cmd"])
    assert all(room_secret not in arg for arg in captured["cmd"])
    assert "--threads" in captured["cmd"]
    assert captured["cmd"][captured["cmd"].index("--threads") + 1] == "4"
    assert captured["env"]["SV_ARENA_API_KEY"] == secret
    assert captured["env"]["SV_ARENA_ROOM_KEY"] == room_secret

    time.sleep(0.15)
    st = svc.get_airena_state()
    serialized = json.dumps(st, ensure_ascii=False)
    assert secret not in serialized
    assert room_secret not in serialized
    assert st["active_job"]["status"] == "completed"
    assert any("REDACTED" in line for line in st["active_job"]["tail_logs"])


def test_airena_stop_blocks_concurrent_start_and_returns_non_blocking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    svc = StudioService(repo_root=tmp_path, history_path=tmp_path / "h.jsonl")
    svc.update_airena_locks({"allow_network": True, "api_key": "sva_race_test_123456"})

    release_evt = threading.Event()
    terminate_called = threading.Event()

    class _SlowStoppingPopen:
        def __init__(self, cmd, *, cwd=None, env=None, stdout=None, stderr=None, **kwargs):
            self._rc: int | None = None
            self.stdout = self._iter_lines()

        def _iter_lines(self):
            yield "running...\n"
            release_evt.wait(timeout=5.0)
            yield "exiting...\n"

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            finished = release_evt.wait(timeout=timeout if timeout is not None else 5.0)
            if not finished:
                raise subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout or 0)
            self._rc = -15
            return self._rc

        def terminate(self):
            terminate_called.set()

        def kill(self):
            release_evt.set()
            self._rc = -9

    import subprocess

    monkeypatch.setattr("svwb_ai.web.studio_jobs.subprocess.Popen", _SlowStoppingPopen)

    svc.start_airena_job(
        {"mode": "room", "strategy": "r_portal_af1950_s11", "room_key": "rk1", "games": 1}
    )

    # stop 必须非阻塞快速返回（< 1.0s），并将状态置为 stopping
    t0 = time.perf_counter()
    stop_res = svc.stop_airena_job()
    elapsed = time.perf_counter() - t0
    assert stop_res["ok"] is True
    assert stop_res["stopped"] is True
    assert elapsed < 1.0
    assert terminate_called.is_set()
    assert stop_res["state"]["active_job"]["status"] == "stopping"

    # 在旧任务处于 stopping 状态时，并发启动新任务必须被拒绝（防止双子进程竞态）
    with pytest.raises(ValueError, match="正在中止"):
        svc.start_airena_job(
            {"mode": "room", "strategy": "r_portal_af1950_s11", "room_key": "rk2", "games": 1}
        )

    # 放行旧进程退出后，应准确标记为 stopped 并写入历史
    release_evt.set()
    deadline = time.time() + 2.0
    while time.time() < deadline:
        st = svc.get_airena_state()
        if st["active_job"]["status"] != "stopping":
            break
        time.sleep(0.05)

    final_st = svc.get_airena_state()
    assert final_st["active_job"]["status"] == "stopped"
    assert len(final_st["history"]) == 1
    assert "stopped" in final_st["history"][0]["summary"]


# ---------------------------------------------------------------------------
# 6. 损坏/缺失文件优雅降级
# ---------------------------------------------------------------------------


def test_studio_service_graceful_on_missing_and_corrupt_files(tmp_path: Path) -> None:
    (tmp_path / "models" / "broken_model").mkdir(parents=True)
    (tmp_path / "models" / "broken_model" / "eval_report.json").write_text("{broken json", encoding="utf-8")
    (tmp_path / "logs").mkdir(parents=True)
    (tmp_path / "logs" / "broken_live20.jsonl").write_text(
        '{not_json\n{"game_id":"g1","result":"WIN"}\n', encoding="utf-8"
    )
    (tmp_path / "logs" / "unknown_bad.jsonl").write_text("bad_line\n", encoding="utf-8")
    (tmp_path / "vendor" / "swb-core" / "data").mkdir(parents=True)
    (tmp_path / "vendor" / "swb-core" / "data" / "bundle.json").write_text("{corrupt", encoding="utf-8")

    svc = StudioService(repo_root=tmp_path, persist_history=False)
    ov = svc.get_overview()
    assert ov["ok"] is True
    assert ov["kpis"]["engine_cards"] == 0
    assert ov["kpis"]["live_total_games"] == 1

    md = svc.get_models()
    assert md["ok"] is True
    assert len(md["models"]) == 1

    rp = svc.get_replays()
    assert rp["ok"] is True
    assert rp["total"] == 1

    det = svc.get_replay_detail(game_id="g1")
    assert det["ok"] is True
    assert det["found_zh"] is False

    eng = svc.get_engine_overview()
    assert eng["ok"] is True
    assert eng["engine_cards"] == 0

    cards = svc.search_engine_cards(q="anything")
    assert cards["ok"] is True
    assert cards["total_matched"] == 0


def test_server_close_reaps_active_subprocess_and_clears_memory_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    svc = StudioService(repo_root=tmp_path, history_path=tmp_path / "h.jsonl")
    svc.update_airena_locks({"allow_network": True, "api_key": "sva_shutdown_cleanup_8899"})

    release_evt = threading.Event()
    terminated = threading.Event()

    class _OrphanGuardPopen:
        def __init__(self, cmd, *, cwd=None, env=None, stdout=None, stderr=None, **kwargs):
            self._rc: int | None = None
            self.stdout = self._lines()

        def _lines(self):
            yield "started\n"
            release_evt.wait(timeout=5.0)

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            release_evt.wait(timeout=timeout if timeout is not None else 5.0)
            self._rc = -15
            return self._rc

        def terminate(self):
            terminated.set()
            release_evt.set()

        def kill(self):
            release_evt.set()
            self._rc = -9

    monkeypatch.setattr("svwb_ai.web.studio_jobs.subprocess.Popen", _OrphanGuardPopen)

    wb_state = WorkbenchState(studio=svc)
    srv = create_workbench_server("127.0.0.1", 0, state=wb_state)
    svc.start_airena_job(
        {"mode": "room", "strategy": "r_portal_af1950_s11", "room_key": "rk-close", "games": 1}
    )

    # 关闭服务器必须自动终止活动子进程并清空内存 API Key，严防孤儿排位残留
    srv.server_close()
    assert terminated.is_set()
    st = svc.get_airena_state()
    assert st["api_key_set"] is False


def test_studio_error_sanitization_no_keyerror_404_and_root_host_check(
    studio_server, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_url, srv, csrf = studio_server
    port = srv.server_address[1]

    # 1) 首页 GET / 遭遇非法 Host（DNS Rebinding）也返回 403，不泄露 CSRF meta
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/", headers={"Host": f"evil.rebind.test:{port}"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        assert resp.status == 403
        assert csrf not in body
    finally:
        conn.close()

    # 2) Studio POST 内部抛 KeyError 必须返回 500（绝不误判为 404），且不泄露原始异常文案
    def _boom_key(_payload: dict[str, Any]):
        raise KeyError("SECRET_INTERNAL_KEY_C:/private/path")

    monkeypatch.setattr(srv.wb_state.studio.jobs, "run_airena_drill", _boom_key)
    code_k, body_k = _http_json(
        f"{base_url}/api/studio/airena/drill",
        method="POST",
        payload={},
        csrf_token=csrf,
    )
    assert code_k == 500
    assert body_k["ok"] is False
    assert "request_id" in body_k and body_k["request_id"]
    assert "SECRET_INTERNAL_KEY" not in json.dumps(body_k, ensure_ascii=False)

    # 3) Studio GET 内部抛 RuntimeError 同样返回脱敏 500 + request_id
    def _boom_rt():
        raise RuntimeError("LEAKED_INTERNAL_URL_https://secret.local/token")

    monkeypatch.setattr(srv.wb_state.studio.data, "get_models", _boom_rt)
    code_g, body_g = _http_json(f"{base_url}/api/studio/models")
    assert code_g == 500
    assert body_g["ok"] is False
    assert "request_id" in body_g and body_g["request_id"]
    assert "LEAKED_INTERNAL_URL" not in json.dumps(body_g, ensure_ascii=False)

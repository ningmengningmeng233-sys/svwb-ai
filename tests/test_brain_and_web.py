"""Task 5 TDD 测试：贝叶斯对手画像、弹性模型路由、双回合搜索、中文翻译与本地网页对战台。"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from svwb_ai import swb_core
from svwb_ai.brain.profiler import OpponentProfiler
from svwb_ai.brain.router import (
    BrainDecision,
    BrainRouter,
    TurnStepAdvice,
    action_to_chinese,
)
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks import DeckRegistry, encode_byd1_deckcode
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.web.server import create_workbench_server

REPO_ROOT = Path(__file__).resolve().parents[1]
LETHAL_PATH = REPO_ROOT / "data" / "benchmarks" / "lethal_100.json"


@pytest.fixture(scope="module", autouse=True)
def _init_bundle():
    ensure_bundle_loaded()


class _FakeModelEngine:
    """轻量本地推理桩：模拟 ONNX/PT 模型接口，避免测试环境加载 CUDA DLL 内存抖动。"""

    def __init__(self) -> None:
        self.calls = 0

    def predict_batch(
        self,
        obs_v3: np.ndarray,
        action_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.calls += 1
        bsz = obs_v3.shape[0]
        vals = np.clip(
            (obs_v3[:, 4].astype(np.float32) - obs_v3[:, 5].astype(np.float32)) / 40.0,
            -0.5,
            0.5,
        )
        logits = np.zeros((bsz, 112), dtype=np.float32)
        if action_mask is not None:
            logits = np.where(action_mask.astype(np.bool_), logits, -1e38)
        return vals, logits

    def bind_net_server(
        self,
        max_batch: int = 512,
        min_rows: int = 4,
        max_wait_us: int = 300,
    ) -> swb_core.NetServer:
        obs_buf = np.zeros(max_batch * 1024, dtype=np.uint8)
        val_buf = np.zeros(max_batch, dtype=np.float32)
        logits_buf = np.zeros(max_batch * 112, dtype=np.float32)

        def _serve(n: int) -> None:
            if n <= 0:
                return
            v, l = self.predict_batch(obs_buf[: n * 1024].reshape(n, 1024))
            val_buf[:n] = v
            logits_buf[: n * 112] = l.reshape(-1)

        self._keepalive = (obs_buf, val_buf, logits_buf, _serve)
        return swb_core.NetServer(
            _serve,
            obs_buf,
            val_buf,
            logits_buf,
            min_rows=min_rows,
            max_wait_us=max_wait_us,
            obs_size=1024,
        )


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_lethal_fast_path_under_50ms_with_chinese_steps():
    data = json.loads(LETHAL_PATH.read_text(encoding="utf-8"))
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    router = BrainRouter(registry=reg, normalizer=CardNormalizer.default())

    # 先对前 3 道必杀题逐一验证（含冷启动预热后严格 <= 50ms）
    for item in data["items"][:3]:
        g = swb_core.live_build(json.dumps(item["live_spec"]))
        dec = router.decide(
            game=g,
            my_deck_cards=dragon.cards,
            my_class=dragon.class_id,
            opp_class=int(item["live_spec"]["opp"]["class_id"]),
            opp_revealed={},
            time_budget_ms=1200,
        )
        assert isinstance(dec, BrainDecision)
        assert dec.is_lethal is True
        assert dec.win_prob >= 0.99
        assert dec.elapsed_ms <= 50.0, f"{item['id']} took {dec.elapsed_ms:.2f}ms > 50ms"
        assert len(dec.steps_cn) >= 1
        assert all(isinstance(s, TurnStepAdvice) and len(s.text_cn) >= 2 for s in dec.steps_cn)
        assert dec.recommended_action == dec.steps_cn[0].action_id

        # 顺着 steps_cn 实际执行，必须斩杀成功
        sim = g.clone_game()
        for step in dec.steps_cn:
            if sim.terminated:
                break
            assert step.action_id in sim.legal_actions()
            sim.step(step.action_id)
        assert sim.terminated and sim.winner == g.decision_player


def test_elastic_model_routing_and_heuristic_fallback(tmp_path):
    reg = DeckRegistry.default()
    norm = CardNormalizer.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]
    forest = next(m for m in reg.meta_archetypes() if m.class_id == 1)

    # 微调 3 张合法中立卡的跳费龙
    tweaked_dragon = dragon.cards[:37] + [10001120, 10001120, 10001110]
    assert reg.validate_unlimited(4, tweaked_dragon) == []

    # 模拟存在 models/dragon_ramp/model.onnx 目录，并注册本地轻量推理桩
    (tmp_path / "models" / "dragon_ramp").mkdir(parents=True)
    (tmp_path / "models" / "dragon_ramp" / "model.onnx").write_bytes(b"stub-onnx")
    fake_engine = _FakeModelEngine()

    router = BrainRouter(
        registry=reg,
        normalizer=norm,
        models_dir=tmp_path / "models",
        model_engines={"dragon_ramp": fake_engine},
    )

    g_dragon = swb_core.new_game(tweaked_dragon, 4, sword.cards, 2, 42, 0)
    # 完成双方 Mulligan 并推进至有多个合法动作的回合，确保触发网络+搜索推演
    g_dragon.step(45)
    g_dragon.step(45)
    for _ in range(12):
        if len(g_dragon.legal_actions()) > 1:
            break
        g_dragon.step(g_dragon.legal_actions()[0])
    assert len(g_dragon.legal_actions()) > 1
    dec_dragon = router.decide(
        game=g_dragon,
        my_deck_cards=tweaked_dragon,
        my_class=4,
        opp_class=2,
        opp_revealed={},
        time_budget_ms=1200,
    )
    assert dec_dragon.routed_model == "dragon_ramp"
    assert dec_dragon.recommended_action in g_dragon.legal_actions()
    assert dec_dragon.elapsed_ms < 1800.0
    assert fake_engine.calls > 0

    # 未训练的妖精卡组 -> 平滑降级为 heuristic_teacher_fallback 且绝不报错
    g_forest = swb_core.new_game(forest.cards, 1, sword.cards, 2, 77, 0)
    g_forest.step(45)
    g_forest.step(45)
    dec_forest = router.decide(
        game=g_forest,
        my_deck_cards=forest.cards,
        my_class=1,
        opp_class=2,
        opp_revealed={},
        time_budget_ms=1200,
    )
    assert dec_forest.routed_model == "heuristic_teacher_fallback"
    assert dec_forest.recommended_action in g_forest.legal_actions()
    assert dec_forest.elapsed_ms < 1800.0
    assert len(dec_forest.steps_cn) >= 1


def test_bayesian_opponent_profiler_portal_puppet_and_warnings():
    reg = DeckRegistry.default()
    norm = CardNormalizer.default()
    profiler = OpponentProfiler(registry=reg, normalizer=norm)
    router = BrainRouter(registry=reg, normalizer=norm, profiler=profiler)

    # 亮出 2 张纯人偶体系标志卡（包含 1 张 70xxxxxx 异画变体测试兼容性）
    # 10272110: 爱之切斩·菲亚 / 10172130: 魔钢的骑兵（或人偶标志卡）
    portal_pure = next(m for m in reg.meta_archetypes() if m.id == "portal_pure_puppet")
    sig1, sig2 = portal_pure.key_cards[1], portal_pure.key_cards[4]
    revealed = {sig1 + 60_000_000: 1, sig2: 1}

    dragon = reg.ace_decks()["dragon_ramp"]
    g = swb_core.new_game(dragon.cards, 4, portal_pure.cards, 7, 99, 0)
    g.step(45)
    g.step(45)

    dec = router.decide(
        game=g,
        my_deck_cards=dragon.cards,
        my_class=4,
        opp_class=7,
        opp_revealed=revealed,
        time_budget_ms=1200,
    )
    assert len(dec.opp_top_archetypes) >= 1
    top_name, top_prob = dec.opp_top_archetypes[0]
    assert top_prob > 0.6, f"Expected puppet posterior > 0.6, got {dec.opp_top_archetypes}"
    assert ("人偶" in top_name) or ("puppet" in top_name.lower())
    assert len(dec.opp_warnings_cn) >= 1
    assert any("【" in w and "费" in w for w in dec.opp_warnings_cn)
    assert dec.elapsed_ms < 1800.0


def test_action_to_chinese_covers_all_0_to_111_actions():
    reg = DeckRegistry.default()
    norm = CardNormalizer.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]
    g = swb_core.new_game(dragon.cards, 4, sword.cards, 2, 123, 1)

    # 换牌阶段动作 45..60
    assert "开局换牌" in action_to_chinese(g, 45, norm)
    assert "开局换牌" in action_to_chinese(g, 50, norm)

    # 进入主阶段后验证全 0..111 动作编号都能返回可读中文且不崩溃
    g.step(45)
    g.step(45)
    for aid in range(112):
        txt = action_to_chinese(g, aid, normalizer=norm)
        assert isinstance(txt, str) and len(txt.strip()) >= 2

    # 具体动作语义核验
    assert action_to_chinese(g, 0, norm) == "结束回合"
    assert "额外能量点" in action_to_chinese(g, 111, norm)
    assert "超进化" in action_to_chinese(g, 106, norm)
    assert "攻击敌方主战者" in action_to_chinese(g, 10, norm)
    assert "手牌" in action_to_chinese(g, 1, norm)
    assert "特殊模式" in action_to_chinese(g, 79, norm)
    assert "墓地" in action_to_chinese(g, 61, norm)


def test_web_workbench_end_to_end_http():
    server = create_workbench_server("127.0.0.1", 0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. GET /
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "影之诗" in html and "AI" in html

        # 2. GET /api/status
        code, st = _http_json(f"{base_url}/api/status")
        assert code == 200
        assert st["ok"] is True
        assert "dragon_ramp" in [d["id"] for d in st["ace_decks"]]
        assert len(st["meta_decks"]) >= 25

        # 3. POST /api/decks/import
        reg = DeckRegistry.default()
        dragon = reg.ace_decks()["dragon_ramp"]
        byd1_code = encode_byd1_deckcode(dragon.class_id, dragon.cards)
        code, imp = _http_json(
            f"{base_url}/api/decks/import",
            method="POST",
            payload={"deck_code": byd1_code},
        )
        assert code == 200
        assert imp["ok"] is True
        assert imp["class_id"] == 4
        assert len(imp["cards"]) == 40
        assert imp["matched_ace"] == "dragon_ramp"

        # 4. POST /api/match/new
        code, match_res = _http_json(
            f"{base_url}/api/match/new",
            method="POST",
            payload={
                "my_deck_id": "dragon_ramp",
                "opp_deck_id": "sword_midrange",
                "seed": 2026,
                "first": 0,
            },
        )
        assert code == 200
        assert match_res["ok"] is True
        match_id = match_res["match_id"]
        assert len(match_res["legal_actions"]) > 0

        # 5. POST /api/match/ai_analyze
        code, ai_res = _http_json(
            f"{base_url}/api/match/ai_analyze",
            method="POST",
            payload={"match_id": match_id, "time_budget_ms": 1200},
        )
        assert code == 200
        assert ai_res["ok"] is True
        assert isinstance(ai_res["recommended_action"], int)
        assert isinstance(ai_res["win_prob"], float)
        assert isinstance(ai_res["is_lethal"], bool)
        assert isinstance(ai_res["steps_cn"], list) and len(ai_res["steps_cn"]) >= 1
        assert isinstance(ai_res["opp_top_archetypes"], list)
        assert isinstance(ai_res["opp_warnings_cn"], list)
        assert ai_res["elapsed_ms"] < 1800.0

        # 6. POST /api/match/step
        code, step_res = _http_json(
            f"{base_url}/api/match/step",
            method="POST",
            payload={
                "match_id": match_id,
                "action_id": ai_res["recommended_action"],
                "auto_opp": True,
            },
        )
        assert code == 200
        assert step_res["ok"] is True
        assert "state" in step_res
    finally:
        server.shutdown()
        server.server_close()

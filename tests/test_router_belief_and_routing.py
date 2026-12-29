"""工作包 C 专项测试：跨职业信念防串台、模型严格准入与路由三元组、必杀口径、跨局缓存隔离、回调异常降级与多职业先验。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from svwb_ai import swb_core
from svwb_ai.brain.profiler import OpponentProfiler, extract_public_opp_evidence
from svwb_ai.brain.router import BrainRouter, PURE_SEARCH_MODEL_ID
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import DeckRegistry, DeckSpec
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.rl.model import EntityActionNet

REPO_ROOT = Path(__file__).resolve().parents[1]
LETHAL_PATH = REPO_ROOT / "data" / "benchmarks" / "lethal_100.json"


@pytest.fixture(scope="module", autouse=True)
def _init_bundle() -> None:
    ensure_bundle_loaded()


def _advance_to_main_multi_action(game: swb_core.Game) -> swb_core.Game:
    """推进开局换牌至首个拥有 >=2 个合法动作的主阶段决策点。"""
    for _ in range(2):
        legal = game.legal_actions()
        if legal and min(legal) >= 45:
            game.step(legal[0])
    for _ in range(16):
        if game.terminated or len(game.legal_actions()) > 1:
            break
        game.step(game.legal_actions()[0])
    assert not game.terminated and len(game.legal_actions()) > 1
    return game


def test_cross_class_belief_all_classes_bound_once_no_oracle_crosstalk() -> None:
    """T-18 / R-20 / N-09：同一个 BrainRouter 依次对职业 A -> B -> A -> B 决策，set_belief 一次性覆盖全职业 1..7，零串台。"""
    reg = DeckRegistry.default()
    norm = CardNormalizer.default()
    profiler = OpponentProfiler(registry=reg, normalizer=norm)

    all_arch = profiler.arch_belief_all_classes()
    assert set(all_arch.keys()) == {1, 2, 3, 4, 5, 6, 7}
    for cls_id, payload in all_arch.items():
        assert isinstance(payload["alpha"], float)
        assert len(payload["entries"]) >= 1, f"class {cls_id} missing arch entries"

    router = BrainRouter(
        registry=reg,
        normalizer=norm,
        profiler=profiler,
        models_dir=REPO_ROOT / "nonexistent_models_dir",
        threads=1,
    )

    # 跟踪 Teacher.set_belief 调用参数，确保单实例一次性绑定全部 1..7 职业且不被后续单职业覆盖
    set_belief_calls: list[tuple[str, set[int]]] = []
    orig_bind = router._bind_teacher_belief

    def _spy_bind(teacher: swb_core.Teacher) -> bool:
        payload_snapshot = router._profiler.arch_belief_all_classes(include_pool_fallback=True)
        set_belief_calls.append(("arch", set(payload_snapshot.keys())))
        return orig_bind(teacher)

    router._bind_teacher_belief = _spy_bind  # type: ignore[method-assign]

    dragon = reg.ace_decks()["dragon_ramp"]
    opp_a = next(m for m in reg.meta_archetypes() if m.class_id == 1)  # 职业 A = 1 (精灵)
    opp_b = next(m for m in reg.meta_archetypes() if m.class_id == 7)  # 职业 B = 7 (超越者)

    g_a1 = _advance_to_main_multi_action(swb_core.new_game(dragon.cards, 4, opp_a.cards, 1, 101, 0))
    g_b1 = _advance_to_main_multi_action(swb_core.new_game(dragon.cards, 4, opp_b.cards, 7, 102, 0))
    g_a2 = _advance_to_main_multi_action(swb_core.new_game(dragon.cards, 4, opp_a.cards, 1, 103, 0))
    g_b2 = _advance_to_main_multi_action(swb_core.new_game(dragon.cards, 4, opp_b.cards, 7, 104, 0))

    # 固定同一预算配置使其命中同一个缓存 Teacher 实例，依次对 A -> B -> A -> B 决策
    teacher_ab = router._get_teacher(
        routed_model=PURE_SEARCH_MODEL_ID,
        net_server=None,
        worlds=4,
        beam=8,
        reply=False,
        opp_class=1,
    )
    assert len(set_belief_calls) == 1
    assert set_belief_calls[0] == ("arch", {1, 2, 3, 4, 5, 6, 7})

    for cls_id, g in ((1, g_a1), (7, g_b1), (1, g_a2), (7, g_b2)):
        t_same = router._get_teacher(
            routed_model=PURE_SEARCH_MODEL_ID,
            net_server=None,
            worlds=4,
            beam=8,
            reply=False,
            opp_class=cls_id,
        )
        assert t_same is teacher_ab
        an = t_same.analyze(g)
        assert int(an.get("action", -1)) in g.legal_actions()
        # 新版 pyd 暴露 belief_fallbacks 时必须严格为 0
        bf = (an.get("stats") or {}).get("belief_fallbacks", an.get("belief_fallbacks", 0))
        assert int(bf) == 0

    # 整个 A -> B -> A -> B 往返期间 set_belief 仅在创建时调用 1 次全职业表，绝无二次覆盖
    assert len(set_belief_calls) == 1


def test_belief_missing_class_uses_pool_fallback_and_set_belief_failure_not_cached(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """当某职业在对手池无原型时提供职业+中立卡池兜底并告警；若 set_belief 失败显式回退 pool 且不缓存残缺 Teacher。"""
    base = DeckRegistry.default()
    # 构造缺失职业 7 原型的精简注册表
    metas_no_7 = [m for m in base.meta_archetypes() if m.class_id != 7]
    reg_no_7 = DeckRegistry(aces=base.ace_decks(), metas=metas_no_7)
    profiler = OpponentProfiler(registry=reg_no_7)

    assert 7 in profiler.missing_pool_classes
    raw_arch = profiler.arch_belief_all_classes(include_pool_fallback=False)
    assert 7 not in raw_arch
    full_arch = profiler.arch_belief_all_classes(include_pool_fallback=True)
    assert 7 in full_arch and len(full_arch[7]["entries"]) == 1

    router = BrainRouter(
        registry=reg_no_7,
        profiler=profiler,
        models_dir=REPO_ROOT / "nonexistent_models_dir",
        threads=1,
    )
    with caplog.at_level(logging.WARNING):
        _ = router._get_teacher(PURE_SEARCH_MODEL_ID, None, 2, 6, False, 7)
    assert any("缺失职业" in rec.getMessage() for rec in caplog.records)

    # 模拟 arch set_belief 抛错 -> 必须显式回退到 set_belief("pool", ...) 并告警
    class _FakeTeacher:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def set_belief(self, kind: str, data: Any = None) -> None:
            self.calls.append(kind)
            if kind == "arch":
                raise RuntimeError("mock arch failure")
            assert kind == "pool"
            assert set(data.keys()) == {1, 2, 3, 4, 5, 6, 7}

    ft = _FakeTeacher()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        ok = router._bind_teacher_belief(ft)  # type: ignore[arg-type]
    assert ok is True
    assert ft.calls == ["arch", "pool"]
    assert any("pool" in rec.getMessage() for rec in caplog.records)


def test_chimera2005_routes_to_pure_search_and_strict_admission_rules(tmp_path: Path) -> None:
    """R-18 / R-19 / T-17：#5 r_witch_chimera2005_s11 显示 pure_search + 记录门禁失败原因；无报告/错 deck_id/撤销报告一律拒载；gate 失败不截胡同赛制合格兄弟。"""
    reg = DeckRegistry.default()
    aces = reg.ace_decks()
    chimera2005 = aces["r_witch_chimera2005_s11"]

    # 1. 针对仓库真实 models/ 目录核验 #5 r_witch_chimera2005_s11（已晋级过审则路由命中，否则降级 pure_search）
    real_router = BrainRouter(registry=reg, models_dir=REPO_ROOT / "models", threads=1)
    rep_2005 = REPO_ROOT / "models" / "r_witch_chimera2005_s11" / "eval_report.json"
    is_2005_passed = (
        rep_2005.is_file()
        and json.loads(rep_2005.read_text(encoding="utf-8")).get("passed") is True
    )
    route_res, srv = real_router._resolve_route(chimera2005.class_id, chimera2005.cards)
    sword = aces["sword_midrange"]
    g = _advance_to_main_multi_action(
        swb_core.new_game(chimera2005.cards, chimera2005.class_id, sword.cards, sword.class_id, 55, 0)
    )
    dec = real_router.decide(
        game=g,
        my_deck_cards=chimera2005.cards,
        my_class=chimera2005.class_id,
        opp_class=sword.class_id,
        time_budget_ms=400,
    )
    if is_2005_passed:
        assert srv is not None
        assert route_res.routed_model == "r_witch_chimera2005_s11"
        assert dec.routed_model == "r_witch_chimera2005_s11"
    else:
        assert srv is None
        assert route_res.routed_model == PURE_SEARCH_MODEL_ID
        assert route_res.candidate_model == "r_witch_chimera_s11"
        assert "gate_failed:r_witch_chimera_s11" in route_res.fallback_reason
        assert dec.routed_model == PURE_SEARCH_MODEL_ID

    # 2. 无 eval_report.json、deck_id 不匹配、JSON 损坏、以及运行期报告被撤销的已缓存 _engines 一律拒载
    dummy_net = EntityActionNet(vocab_size=1024, d_model=64, n_layers=1, nhead=4)
    models_dir = tmp_path / "models"

    # 2a. 无报告目录 -> 拒绝加载
    no_rep_dir = models_dir / "dragon_ramp"
    no_rep_dir.mkdir(parents=True)
    dummy_net.save_checkpoint(no_rep_dir / "model.pt")
    r_strict = BrainRouter(registry=reg, models_dir=models_dir, threads=1)
    dragon = aces["dragon_ramp"]
    res_no_rep, srv_no_rep = r_strict._resolve_route(dragon.class_id, dragon.cards)
    assert srv_no_rep is None
    assert res_no_rep.routed_model == PURE_SEARCH_MODEL_ID
    assert "missing_eval_report:dragon_ramp" in res_no_rep.fallback_reason

    # 2b. deck_id 与目录名不一致 -> 拒绝加载
    (no_rep_dir / "eval_report.json").write_text(
        json.dumps({"deck_id": "sword_midrange", "passed": True}),
        encoding="utf-8",
    )
    res_mismatch, srv_mismatch = r_strict._resolve_route(dragon.class_id, dragon.cards)
    assert srv_mismatch is None
    assert res_mismatch.routed_model == PURE_SEARCH_MODEL_ID
    assert "deck_id_mismatch" in res_mismatch.fallback_reason

    # 2c. 合法报告通过准入并写入 _engines/_net_servers 缓存；随后报告被改为 passed=False 或删除 -> 已缓存引擎不得绕过校验！
    (no_rep_dir / "eval_report.json").write_text(
        json.dumps({"deck_id": "dragon_ramp", "passed": True}),
        encoding="utf-8",
    )
    res_ok, srv_ok = r_strict._resolve_route(dragon.class_id, dragon.cards)
    assert srv_ok is not None
    assert res_ok.routed_model == "dragon_ramp"
    assert "dragon_ramp" in r_strict._engines

    (no_rep_dir / "eval_report.json").write_text(
        json.dumps({"deck_id": "dragon_ramp", "passed": False}),
        encoding="utf-8",
    )
    res_revoked, srv_revoked = r_strict._resolve_route(dragon.class_id, dragon.cards)
    assert srv_revoked is None
    assert res_revoked.routed_model == PURE_SEARCH_MODEL_ID
    assert "gate_failed:dragon_ramp" in res_revoked.fallback_reason

    # 3. gate 失败的高余弦模型（0.96）绝不截胡同赛制已通过门禁的合格兄弟模型（0.86），且跨赛制模型绝不串入
    base_cards = list(chimera2005.cards)
    # 构造同赛制合格兄弟 C（替换 5 张同职业卡，余弦约 0.87 >= 0.75）与跨赛制模型 U（余弦 0.98 但为 u_ 无限）
    alt_card = 10031310
    cards_sib_ok = base_cards[:35] + [alt_card] * 5
    cards_unl_cross = list(base_cards)

    custom_aces = dict(aces)
    custom_aces["r_witch_chimera_ok_s11"] = DeckSpec(
        id="r_witch_chimera_ok_s11",
        name="巫师 · 指定合格奇美拉兄弟",
        class_id=3,
        cards=cards_sib_ok,
    )
    custom_aces["u_witch_chimera_unl"] = DeckSpec(
        id="u_witch_chimera_unl",
        name="巫师 · 无限同名高相似模型",
        class_id=3,
        cards=cards_unl_cross,
    )
    custom_reg = DeckRegistry(aces=custom_aces, metas=reg.meta_archetypes())

    m2 = tmp_path / "models_hijack"
    # 高相似 (0.9655) 但未过门禁
    d_fail = m2 / "r_witch_chimera_s11"
    d_fail.mkdir(parents=True)
    dummy_net.save_checkpoint(d_fail / "model.pt")
    (d_fail / "eval_report.json").write_text(
        json.dumps({"deck_id": "r_witch_chimera_s11", "passed": False}),
        encoding="utf-8",
    )
    # 跨赛制 (unlimited) 虽 passed=True 但不能被 r_ 指定卡组借用
    d_cross = m2 / "u_witch_chimera_unl"
    d_cross.mkdir(parents=True)
    dummy_net.save_checkpoint(d_cross / "model.pt")
    (d_cross / "eval_report.json").write_text(
        json.dumps({"deck_id": "u_witch_chimera_unl", "passed": True, "details": {"opponent_pool": "unlimited"}}),
        encoding="utf-8",
    )
    # 同赛制合格兄弟 (余弦 ~0.87) -> 必须顺利胜出，不被 r_witch_chimera_s11 截胡！
    d_ok = m2 / "r_witch_chimera_ok_s11"
    d_ok.mkdir(parents=True)
    dummy_net.save_checkpoint(d_ok / "model.pt")
    (d_ok / "eval_report.json").write_text(
        json.dumps({"deck_id": "r_witch_chimera_ok_s11", "passed": True, "details": {"opponent_pool": "rotation_s11"}}),
        encoding="utf-8",
    )

    r_no_hijack = BrainRouter(registry=custom_reg, models_dir=m2, threads=1)
    res_sib, srv_sib = r_no_hijack._resolve_route(chimera2005.class_id, chimera2005.cards)
    assert srv_sib is not None
    assert res_sib.routed_model == "r_witch_chimera_ok_s11"
    assert res_sib.fallback_reason == ""


def test_partial_lethal_not_reported_as_guaranteed_win_and_all_lethal_is() -> None:
    """R-22 / T-24：仅部分世界斩杀（0 < lethal_worlds < worlds）绝不报必胜；全部世界斩杀才报 is_lethal=True & win_prob=1.0。"""
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]
    g = _advance_to_main_multi_action(swb_core.new_game(dragon.cards, 4, sword.cards, 2, 303, 0))
    legal = g.legal_actions()

    router = BrainRouter(registry=reg, models_dir=REPO_ROOT / "nonexistent_models_dir", threads=1)

    class _MockLethalProbe:
        def lethal_check(self, game: swb_core.Game, budget: int = 4000) -> tuple[bool, int, int]:
            return True, 10, 5

    class _PartialLethalTeacher:
        def set_belief(self, *args: Any, **kwargs: Any) -> None:
            pass

        def analyze(self, game: swb_core.Game) -> dict[str, Any]:
            return {
                "action": legal[0],
                "q": [(a, 0.25) for a in legal],
                "lethal_worlds": 1,
                "worlds": 4,
                "all_lethal": False,
                "line": [legal[0]],
                "stats": {"belief_fallbacks": 0},
            }

    router._lethal_probe = _MockLethalProbe()  # type: ignore[assignment]
    router._fast_lethal_teacher = _PartialLethalTeacher()  # type: ignore[assignment]
    # 主搜索 Teacher 同样返回 1/4 世界斩杀
    router._get_teacher = lambda *a, **kw: _PartialLethalTeacher()  # type: ignore[method-assign]

    dec_partial = router.decide(g, dragon.cards, 4, 2, time_budget_ms=500)
    assert dec_partial.is_lethal is False
    assert dec_partial.win_prob < 0.99

    # 当全部世界斩杀（all_lethal=True, lethal_worlds == worlds）时，走必杀快路径且报 win_prob == 1.0
    class _AllLethalTeacher:
        def set_belief(self, *args: Any, **kwargs: Any) -> None:
            pass

        def analyze(self, game: swb_core.Game) -> dict[str, Any]:
            return {
                "action": legal[0],
                "q": [(legal[0], 1.0)],
                "lethal_worlds": 2,
                "worlds": 2,
                "all_lethal": True,
                "line": [legal[0]],
                "stats": {"belief_fallbacks": 0},
            }

    router._fast_lethal_teacher = _AllLethalTeacher()  # type: ignore[assignment]
    dec_all = router.decide(g, dragon.cards, 4, 2, time_budget_ms=500)
    assert dec_all.is_lethal is True
    assert dec_all.win_prob == 1.0


def test_reset_game_and_cross_game_plan_cache_isolation() -> None:
    """R-22 / T-23：非斩杀线路不入 _plan_cache；reset_game() 与 game_id 切换严格清空/隔离跨局连招缓存。"""
    data = json.loads(LETHAL_PATH.read_text(encoding="utf-8"))
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]
    router = BrainRouter(registry=reg, models_dir=REPO_ROOT / "nonexistent_models_dir", threads=1)

    # 1. 普通非斩杀多步局面绝不写入 _plan_cache
    g_norm = _advance_to_main_multi_action(swb_core.new_game(dragon.cards, 4, sword.cards, 2, 404, 0))
    dec_norm = router.decide(g_norm, dragon.cards, 4, 2, time_budget_ms=400, game_id="g-normal")
    assert dec_norm.is_lethal is False
    assert len(router._plan_cache) == 0

    # 2. 找到一道 >=2 步的必杀题，验证同局可写入缓存，但 reset_game() 或切换新 game_id 后立即清空且绝不跨局复用
    multi_step_game: swb_core.Game | None = None
    opp_cls = 2
    for item in data["items"][:15]:
        cand_g = swb_core.live_build(json.dumps(item["live_spec"]))
        router.reset_game("lethal-game-1")
        dec_l = router.decide(
            cand_g,
            dragon.cards,
            4,
            int(item["live_spec"]["opp"]["class_id"]),
            time_budget_ms=800,
        )
        if dec_l.is_lethal and len(dec_l.steps_cn) >= 2:
            multi_step_game = cand_g
            opp_cls = int(item["live_spec"]["opp"]["class_id"])
            break

    assert multi_step_game is not None, "expected at least one >=2-step lethal puzzle"
    assert len(router._plan_cache) >= 1

    # 调用 reset_game() 开启新局后，缓存必须清零
    router.reset_game("lethal-game-2")
    assert len(router._plan_cache) == 0

    # 再次填充后，通过 decide(..., game_id="lethal-game-3") 切换局号也必须自动清空旧局缓存
    _ = router.decide(multi_step_game, dragon.cards, 4, opp_cls, time_budget_ms=800, game_id="lethal-game-2")
    assert len(router._plan_cache) >= 1
    sim_next = multi_step_game.clone_game()
    sim_next.step(multi_step_game.legal_actions()[0])
    # 用伪造旧缓存毒丸验证切到新局 game_id="lethal-game-3" 时绝不会命中旧局毒丸动作
    poison_obs = bytes(multi_step_game.observation_v3(multi_step_game.decision_player))
    router._plan_cache[("lethal-game-2", PURE_SEARCH_MODEL_ID, "pure_search", (2, 16, False, False), poison_obs)] = (
        0.12,
        True,
        [dec_norm.steps_cn[0]],
    )
    dec_new_game = router.decide(
        multi_step_game,
        dragon.cards,
        4,
        opp_cls,
        time_budget_ms=800,
        game_id="lethal-game-3",
    )
    assert dec_new_game.win_prob == 1.0
    assert all(k[0] == "lethal-game-3" for k in router._plan_cache)


def test_net_callback_exception_observable_and_explicit_pure_search_fallback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """N-10 / R-24：推理回调抛异常时可观测（WARNING + 计数），立即熔断并显式降级为 pure_search + fallback_reason='net_callback_failed'。"""
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]

    class _ExplodingEngine:
        def __init__(self) -> None:
            self.calls = 0

        def predict_batch(
            self,
            obs_v3: np.ndarray,
            action_mask: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            self.calls += 1
            raise RuntimeError("injected GPU OOM / ORT failure")

        def bind_net_server(
            self,
            max_batch: int = 512,
            min_rows: int = 4,
            max_wait_us: int = 300,
        ) -> swb_core.NetServer:
            raise AssertionError("router should wrap engine via monitored proxy")

    models_dir = tmp_path / "models"
    d_dir = models_dir / "dragon_ramp"
    d_dir.mkdir(parents=True)
    (d_dir / "eval_report.json").write_text(
        json.dumps({"deck_id": "dragon_ramp", "passed": True}),
        encoding="utf-8",
    )

    exploding = _ExplodingEngine()
    router = BrainRouter(registry=reg, models_dir=models_dir, threads=1)
    router.register_model("dragon_ramp", exploding)

    g = _advance_to_main_multi_action(swb_core.new_game(dragon.cards, 4, sword.cards, 2, 606, 0))
    with caplog.at_level(logging.WARNING):
        dec1 = router.decide(g, dragon.cards, 4, 2, time_budget_ms=600)

    assert exploding.calls > 0
    assert dec1.routed_model == PURE_SEARCH_MODEL_ID
    assert dec1.candidate_model == "dragon_ramp"
    assert dec1.fallback_reason == "net_callback_failed"
    assert dec1.recommended_action in g.legal_actions()
    assert any("回调异常" in rec.getMessage() for rec in caplog.records)

    # 后续决策该模型已被标记熔断，不再重复触发损坏引擎
    calls_after_trip = exploding.calls
    dec2 = router.decide(g, dragon.cards, 4, 2, time_budget_ms=600)
    assert exploding.calls == calls_after_trip
    assert dec2.routed_model == PURE_SEARCH_MODEL_ID
    assert "net_callback_failed" in dec2.fallback_reason


def test_uncertain_opponent_class_preserves_multi_class_prior_and_public_destroyed_evidence() -> None:
    """R-21：对手职业证据不足（opp_class_confident=False 且无职业牌公开）时保留多职业先验；提取公开证据合入 destroyed 且忽略 initialDeck。"""
    reg = DeckRegistry.default()
    norm = CardNormalizer.default()
    profiler = OpponentProfiler(registry=reg, normalizer=norm)
    router = BrainRouter(
        registry=reg,
        normalizer=norm,
        profiler=profiler,
        models_dir=REPO_ROOT / "nonexistent_models_dir",
        threads=1,
    )

    # 1. 首回合对手未出职业牌且 opp_class_confident=False：绝不把单一猜测职业（如 3 或 6）概率锁成 100%
    prof_uncertain = profiler.profile(
        opp_class=3,
        opp_revealed={},
        opp_max_pp=1,
        opp_class_confident=False,
    )
    assert prof_uncertain.class_uncertain is True
    assert len(prof_uncertain.class_priors) == 7
    assert all(0.0 < p < 0.5 for p in prof_uncertain.class_priors.values())
    assert pytest.approx(sum(prof_uncertain.class_priors.values()), abs=1e-5) == 1.0
    assert any("多职业先验" in w for w in prof_uncertain.warnings_cn)

    # 2. live_spec 中包含 destroyed_followers（即使未进 revealed）也能进入公开证据，且 initialDeck / deck 严格不泄露！
    portal_pure = next(m for m in reg.meta_archetypes() if m.id == "portal_pure_puppet")
    portal_cls_card = next(
        cid for cid in portal_pure.cards if (norm.card_info(cid) or {}).get("class_id") == 7
    )
    dragon_leak_card = next(
        cid for cid in reg.ace_decks()["dragon_ramp"].cards if (norm.card_info(cid) or {}).get("class_id") == 4
    )
    synthetic_live_spec = {
        "opp_class_confident": False,
        "opp": {
            "class_id": 3,  # 错误的硬猜职业 3
            "revealed": [],
            "played": [],
            "board": [],
            "destroyed_followers": [portal_cls_card],  # 公开墓地已破坏超越者随从
            "initialDeck": [dragon_leak_card] * 40,  # 严禁读取的私有字段诱饵
            "deck": [dragon_leak_card] * 30,
        },
    }
    pub_ev, spec_conf = extract_public_opp_evidence(synthetic_live_spec, norm)
    assert spec_conf is False
    assert portal_cls_card in pub_ev
    assert dragon_leak_card not in pub_ev

    # 一旦公开墓地出现明确职业 7 卡牌，自动纠偏识别为职业 7 并解除不确定态，且完全不受 initialDeck 龙族诱饵污染
    prof_resolved = profiler.profile(
        opp_class=3,
        opp_revealed={},
        opp_max_pp=3,
        opp_class_confident=False,
        live_spec=synthetic_live_spec,
    )
    assert prof_resolved.class_uncertain is False
    assert prof_resolved.opp_class == 7
    assert prof_resolved.class_priors == {7: 1.0}

    # 3. BrainRouter.decide 透传 opp_class_confident=False（首回合空公开证据）保留多职业先验提示
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]
    g = _advance_to_main_multi_action(swb_core.new_game(dragon.cards, 4, sword.cards, 2, 707, 0))
    dec_u = router.decide(
        g,
        dragon.cards,
        4,
        opp_class=6,
        opp_revealed={},
        time_budget_ms=400,
        opp_class_confident=False,
        live_spec={"opp_class_confident": False, "opp": {"class_id": 6, "revealed": []}},
    )
    assert any("多职业先验" in w for w in dec_u.opp_warnings_cn)


def test_degraded_all_zero_q_preserves_rust_non_end_turn_action() -> None:
    """CD-04：全空 world 降级且 q 全 0.0 时，必须直接采用 Rust 返回的非 END_TURN 动作，不再被 max((q, -a)) 重排回 0。"""
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]
    g = _advance_to_main_multi_action(swb_core.new_game(dragon.cards, 4, sword.cards, 2, 808, 0))
    legal = g.legal_actions()
    non_end = [int(a) for a in legal if int(a) != 0]
    assert non_end, "expected at least one non-END_TURN legal action"
    rust_pick = non_end[0]

    router = BrainRouter(registry=reg, models_dir=REPO_ROOT / "nonexistent_models_dir", threads=1)

    class _DegradedTeacher:
        def analyze(self, game: swb_core.Game) -> dict[str, Any]:
            return {
                "action": rust_pick,
                "q": [(int(a), 0.0) for a in legal],
                "lethal_worlds": 0,
                "worlds": 4,
                "all_lethal": False,
                "degraded": True,
                "line": [rust_pick],
                "stats": {"belief_fallbacks": 0},
            }

    router._get_teacher = lambda *a, **kw: _DegradedTeacher()  # type: ignore[method-assign]
    dec = router.decide(g, dragon.cards, 4, 2, time_budget_ms=400)
    assert dec.recommended_action == rust_pick
    assert dec.recommended_action != 0
    assert "search_degraded" in dec.fallback_reason
    assert dec.is_lethal is False


def test_missing_class_arch_fallback_uses_empty_cards_and_full_uniform_filler() -> None:
    """CD-05：缺失原型的职业在 arch_belief_all_classes 中不得塞入最小 ID 前 40 张假牌，必须 cards=[] + 全量均匀 filler。"""
    reg = DeckRegistry.default()
    only_cls1_metas = [m for m in reg.meta_archetypes() if m.class_id == 1]
    assert only_cls1_metas
    partial_reg = DeckRegistry(aces=reg.ace_decks(), metas=only_cls1_metas)
    profiler = OpponentProfiler(registry=partial_reg)

    assert 2 in profiler.missing_pool_classes
    all_arch = profiler.arch_belief_all_classes(include_pool_fallback=True)
    assert 2 in all_arch
    entries = all_arch[2]["entries"]
    assert len(entries) == 1
    seed_cards, log_prior, filler_ids, filler_w = entries[0]
    assert seed_cards == [], "缺失原型职业应使用空 seed cards，由 Rust determinize 按 filler 均匀采样全池"
    assert log_prior == 0.0
    assert len(filler_ids) > 40
    assert len(filler_w) == len(filler_ids)
    assert all(w == 1.0 for w in filler_w)

    # 确认 Rust Teacher.set_belief('arch', ...) 可直接接收该空 cards + filler 结构并零回退运行
    t = swb_core.Teacher(worlds=2, beam=4, reply=False, threads=1, seed=11)
    t.set_belief("arch", all_arch)
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]
    g = _advance_to_main_multi_action(swb_core.new_game(dragon.cards, 4, sword.cards, 2, 909, 0))
    an = t.analyze(g)
    assert int(an.get("belief_fallbacks", 0)) == 0


def test_net_nan_rows_triggers_explicit_degrade_and_circuit_break(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """CD-07：全 NaN 输出触发显式降级 fallback_reason='net_nan_rows'、切纯搜索保底并熔断该模型。"""
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]

    class _AllNanEngine:
        def __init__(self) -> None:
            self.calls = 0

        def predict_batch(
            self,
            obs_v3: np.ndarray,
            action_mask: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            self.calls += 1
            n = obs_v3.shape[0]
            return (
                np.full((n,), np.nan, dtype=np.float32),
                np.full((n, 112), np.nan, dtype=np.float32),
            )

        def bind_net_server(self, max_batch: int = 512, min_rows: int = 4, max_wait_us: int = 300) -> swb_core.NetServer:
            raise AssertionError("router should wrap via monitored proxy")

    models_dir = tmp_path / "models_nan"
    d_dir = models_dir / "dragon_ramp"
    d_dir.mkdir(parents=True)
    (d_dir / "eval_report.json").write_text(
        json.dumps({"deck_id": "dragon_ramp", "passed": True}),
        encoding="utf-8",
    )

    nan_eng = _AllNanEngine()
    router = BrainRouter(registry=reg, models_dir=models_dir, threads=1)
    router.register_model("dragon_ramp", nan_eng)

    g = _advance_to_main_multi_action(swb_core.new_game(dragon.cards, 4, sword.cards, 2, 616, 0))
    with caplog.at_level(logging.WARNING):
        dec1 = router.decide(g, dragon.cards, 4, 2, time_budget_ms=600)

    assert nan_eng.calls > 0
    assert dec1.routed_model == PURE_SEARCH_MODEL_ID
    assert dec1.candidate_model == "dragon_ramp"
    assert dec1.fallback_reason == "net_nan_rows"
    assert dec1.recommended_action in g.legal_actions()
    assert any("NaN" in rec.getMessage() for rec in caplog.records)

    calls_after = nan_eng.calls
    dec2 = router.decide(g, dragon.cards, 4, 2, time_budget_ms=600)
    assert nan_eng.calls == calls_after
    assert dec2.routed_model == PURE_SEARCH_MODEL_ID
    assert "net_nan_rows" in dec2.fallback_reason


def test_missing_deck_id_rejected_and_turn_regression_preserves_game_id(tmp_path: Path) -> None:
    """CD-12 & CD-02：eval_report 缺 deck_id 时严格拒载；回合回退清缓存但保留显式 _game_id。"""
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    dummy_net = EntityActionNet(vocab_size=1024, d_model=64, n_layers=1, nhead=4)

    models_dir = tmp_path / "models_no_deckid"
    d_dir = models_dir / "dragon_ramp"
    d_dir.mkdir(parents=True)
    dummy_net.save_checkpoint(d_dir / "model.pt")
    (d_dir / "eval_report.json").write_text(json.dumps({"passed": True}), encoding="utf-8")

    router = BrainRouter(registry=reg, models_dir=models_dir, threads=1)
    res, srv = router._resolve_route(dragon.class_id, dragon.cards)
    assert srv is None
    assert res.routed_model == PURE_SEARCH_MODEL_ID
    assert "missing_deck_id:dragon_ramp" in res.fallback_reason

    # CD-02：回合回退清空 _plan_cache，但不把显式 _game_id 覆盖为合成 game-N
    router.reset_game("arena-explicit-777")
    router._plan_cache[("arena-explicit-777", PURE_SEARCH_MODEL_ID, "pure_search", (2, 16, False, False), b"k")] = (
        1.0,
        True,
        [],
    )
    router._last_turn = 5

    class _TurnOneGame:
        turn = 1

    router._check_turn_regression(_TurnOneGame())  # type: ignore[arg-type]
    assert len(router._plan_cache) == 0
    assert router._game_id == "arena-explicit-777"
    assert router._last_turn == 1

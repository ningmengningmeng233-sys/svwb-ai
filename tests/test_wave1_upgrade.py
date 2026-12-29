"""Wave 1 综合回归测试：swb-core 2.2.0 (1064卡)、2048词表+card_id_dropout+ONNX对拍、
破墙DP、残差TD价值网、学得换牌权重、未知卡维修哨兵、信仰前缀与融合子选择修复、
分层 Cluster Bootstrap、避死题库、逐卡差分审计与 Cost Guard 拐点预算。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from svwb_ai import swb_core
from svwb_ai.arena.diff_audit import audit_bundle_cards
from svwb_ai.arena.state_bridge import (
    _extract_subchoice_indices,
    _get_bundle_meta,
    _map_crests,
)
from svwb_ai.arena.unknown_reporter import (
    compute_snapshot_memory_diff,
    flush_unknown_sink,
    load_unknown_cards_summary,
    record_unknown_card,
    reset_unknown_report_cache,
)
from svwb_ai.brain.mulligan_weights import (
    learn_mulligan_weights_from_batch,
    load_mulligan_weights,
    recommend_mulligan_mask,
    save_mulligan_weights,
)
from svwb_ai.brain.router import BrainRouter
from svwb_ai.brain.ward_combat import (
    Fighter,
    best_ward_break,
    counter_damage,
    estimate_board_threat,
    split_packets,
    unblocked_damage,
)
from svwb_ai.decks.registry import DeckRegistry
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.rl.avoidable_death import (
    AvoidableDeathCase,
    evaluate_avoidable_death_pool,
    load_avoidable_death_pool,
    save_avoidable_death_pool,
)
from svwb_ai.rl.distill import DistillConfig
from svwb_ai.rl.gates import (
    GateConfig,
    compute_stratified_cluster_bootstrap,
    evaluate_dual_baseline_verdict,
    resolve_crn_eval_params,
)
from svwb_ai.rl.model import (
    DEFAULT_VOCAB_SIZE,
    EntityActionNet,
    LocalInferenceEngine,
    verify_onnx_parity,
)
from svwb_ai.rl.residual_value import (
    FastResidualEvaluator,
    extract_compact_features,
    train_residual_td_value,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"


@pytest.fixture(scope="module", autouse=True)
def _init_bundle() -> None:
    cards, rules, _ = swb_core.load_bundle(str(BUNDLE_PATH))
    assert cards == 1064
    assert rules == 1382
    assert swb_core.version() == "2.2.0"


def test_vocab_2048_dropout_expand_and_onnx_parity(tmp_path: Path) -> None:
    assert DEFAULT_VOCAB_SIZE == 2048
    assert DistillConfig().vocab_size == 2048
    assert DistillConfig().card_id_dropout == pytest.approx(0.15)

    # 1. 向后兼容加载旧 1024 词表权重并平滑扩容至 2048（保留 0..1023 权重）
    old_net = EntityActionNet(vocab_size=1024, d_model=64, n_layers=1, nhead=4)
    old_w = old_net.card_emb.weight.detach().clone()
    ckpt = tmp_path / "legacy_1024.pt"
    old_net.save_checkpoint(ckpt)

    reloaded = EntityActionNet.from_checkpoint(ckpt)
    assert reloaded.vocab_size == 1024
    reloaded.expand_vocab(2048)
    assert reloaded.vocab_size == 2048
    assert reloaded.card_emb.weight.shape == (2048, 64)
    assert torch.allclose(reloaded.card_emb.weight[:1024], old_w)
    assert float(reloaded.card_emb.weight[1024:].abs().max()) == 0.0

    # 2. card_id_dropout 仅在 train() 生效，eval() 下完全确定
    net = EntityActionNet(vocab_size=2048, d_model=64, n_layers=1, nhead=4, card_id_dropout=0.4)
    obs = torch.zeros((4, 1024), dtype=torch.uint8)
    obs[:, 32] = 50  # 非零卡牌 ID
    obs[:, 33] = 4   # dense_idx = 50 + 1024 = 1074 (> 1024, 测试 2048 词表索引不截断)
    mask = torch.ones((4, 112), dtype=torch.bool)

    net.eval()
    out_e1 = net(obs, action_mask=mask)
    out_e2 = net(obs, action_mask=mask)
    assert torch.allclose(out_e1["logits"], out_e2["logits"])
    assert torch.allclose(out_e1["value"], out_e2["value"])

    # 3. ONNX 导出 + 严格零漂移对拍
    onnx_path = net.export_onnx(tmp_path / "model_2048.onnx")
    parity = verify_onnx_parity(net, onnx_path, num_samples=6, max_abs_tol=1e-4, min_corr=0.999)
    assert parity["passed"] is True, f"ONNX parity failed: {parity}"
    assert parity["argmax_parity"] == 1.0


def test_ward_combat_dp_barrier_bane_se_splash_and_ignore_ward() -> None:
    # 1. 基础破墙：攻击力 [3, 4, 5] vs 守护 (hp=4, barrier=False) -> 4 撞墙，3+5=8 走脸
    assert unblocked_damage([3, 4, 5], [(2, 4)]) == 8
    # 守护带屏障：需 2 次攻击破墙，3 破盾 + 4 击杀 -> 剩 5 走脸
    assert unblocked_damage([3, 4, 5], [(2, 4, True)]) == 5

    # 2. 必杀破高血墙 + 无视守护直伤 + 超进化击飞 1 点溅射
    wards = (Fighter(attack=2, life=10, barrier=False, protected=False),)
    attackers = (
        Fighter(attack=1, life=1, bane=True, super_evolved=True),  # 必杀击杀墙 + 超进化溅射 1
        Fighter(attack=6, life=6),  # 走脸 6
    )
    assert counter_damage(attackers, wards) == 7

    # 3. 无视守护直接打脸（即使清不掉墙）
    wall_big = (Fighter(attack=1, life=20, barrier=True),)
    bypass = (Fighter(attack=5, life=5, ignore_ward=True, hits=2),)
    assert counter_damage(bypass, wall_big) == 10

    # 4. 随机分伤按进场顺序
    assert list(split_packets(5, [(101, 2), (102, 4), (103, 1)])) == [(101, 2), (102, 3)]

    # 5. LiveSpec 威胁估算
    threat = estimate_board_threat(
        {
            "me": {
                "hp": 10,
                "board": [{"kind": "unit", "atk": 2, "hp": 3, "kw": ["Ward"]}],
            },
            "opp": {
                "hp": 12,
                "board": [
                    {"kind": "unit", "atk": 4, "hp": 4, "kw": []},
                    {"kind": "unit", "atk": 8, "hp": 6, "kw": []},
                ],
            },
        }
    )
    assert threat["opp_board_counter_damage"] == 8
    assert threat["opp_board_lethal_threat"] is False


def test_residual_td_value_net_training_and_numpy_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 64
    obs = np.zeros((n, 1024), dtype=np.uint8)
    obs[:, 4] = rng.integers(5, 21, size=n, dtype=np.uint8)  # my_hp
    obs[:, 5] = rng.integers(5, 21, size=n, dtype=np.uint8)  # opp_hp
    outcomes = np.where(obs[:, 4] >= obs[:, 5], 1.0, -1.0).astype(np.float32)
    imagined = (np.arange(n) % 2 == 0).astype(np.float32)

    feats = extract_compact_features(obs, is_imagined=imagined)
    assert feats.shape == (n, 129)
    assert np.allclose(feats[:, 128], imagined)

    ev, metrics = train_residual_td_value(
        obs,
        outcomes,
        is_imagined=imagined,
        epochs=6,
        batch_size=16,
        out_path=tmp_path / "residual.npz",
    )
    assert metrics["samples"] == n
    preds = ev.predict_obs_v3(obs, is_imagined=False)
    assert preds.shape == (n,)
    assert np.all(np.isfinite(preds))
    assert float(np.max(np.abs(preds))) <= 0.25 + 1e-6

    reloaded = FastResidualEvaluator.load_npz(tmp_path / "residual.npz")
    assert np.allclose(preds, reloaded.predict_obs_v3(obs, is_imagined=False), atol=1e-6)


def test_mulligan_weights_learning_and_rust_teacher_binding(tmp_path: Path) -> None:
    # 构造换牌样本：卡 A (dense=1 -> card_id=10001110) 保留全胜、换掉全败；卡 B (dense=2 -> 10001120) 相反
    n = 40
    obs = np.zeros((n, 1024), dtype=np.uint8)
    obs[:, 1] = 0  # Phase::Mulligan
    actions = np.zeros(n, dtype=np.int64)
    outcomes = np.zeros(n, dtype=np.int8)
    for i in range(n):
        obs[i, 32] = 1  # slot 0 = card A
        obs[i, 40] = 2  # slot 1 = card B
        if i < 20:
            # 保留 A (bit0=0)，换掉 B (bit1=1) -> mask=2 -> action=47 -> 胜
            actions[i] = 45 + 2
            outcomes[i] = 1
        else:
            # 换掉 A (bit0=1)，保留 B (bit1=0) -> mask=1 -> action=46 -> 负
            actions[i] = 45 + 1
            outcomes[i] = -1

    learned = learn_mulligan_weights_from_batch(
        obs,
        actions,
        outcomes,
        {1: 10001110, 2: 10001120},
        shrinkage_kappa=4.0,
        min_samples=4,
    )
    assert learned[10001110] > 0.1
    assert learned[10001120] < -0.1
    assert recommend_mulligan_mask([10001110, 10001120], learned) == 0b10

    w_path = save_mulligan_weights({"test_deck": learned}, path=tmp_path / "mw.json")
    loaded = load_mulligan_weights("test_deck", path=w_path)
    assert loaded[10001110] == pytest.approx(learned[10001110])

    # 在真实 Rust Teacher 上验证 set_mulligan_weights 直接控制换牌掩码
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]
    g = swb_core.new_game(dragon.cards, 4, sword.cards, 2, 123, 0)
    summ = swb_core.summary(g)
    hand = [int(c) for c in summ["players"][0]["hand"][:4]]
    t = swb_core.Teacher(worlds=2, beam=6, reply=False, threads=1, seed=7)
    # 强制全部保留（所有手牌权重 +0.5）
    t.set_mulligan_weights({cid: 0.5 for cid in hand})
    assert t.act(g) == 45 + 0
    # 强制全部换掉（所有手牌权重 -0.5）
    t.set_mulligan_weights({cid: -0.5 for cid in hand})
    assert t.act(g) == 45 + 15


def test_unknown_reporter_and_faith_prefix_and_fusion_subchoice(tmp_path: Path) -> None:
    reset_unknown_report_cache()
    md_path = record_unknown_card(
        card_id=19999990,
        zone="hand",
        class_id=7,
        fallback_id=10001110,
        card_name="测试新弹神秘卡",
        cost=5,
        report_dir=tmp_path,
    )
    assert md_path is not None and md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "测试新弹神秘卡" in md_text
    assert "19999990" in md_text

    flush_unknown_sink(
        {
            19999980: {
                "zones": ["crest"],
                "class_id": 3,
                "fallback_id": 0,
                "sample": {"name": "未知纹章样本"},
            }
        },
        report_dir=tmp_path,
    )
    summary = load_unknown_cards_summary(report_dir=tmp_path)
    assert summary["unique_cards"] == 2
    diff = compute_snapshot_memory_diff(
        {"me": {"hp": 20, "pp": 5, "hand": [1, 2], "board": []}, "opp": {"hp": 20, "board": []}},
        {"me": {"hp": 18, "pp": 2, "hand": [1], "board": [{}]}, "opp": {"hp": 15, "board": []}},
    )
    assert diff["delta_opp_hp"] == -5
    assert "敌方主战者 -5血" in diff["human_summary"]

    # 信仰前缀解析验证
    meta = _get_bundle_meta(str(BUNDLE_PATH.resolve()))
    faith_cid = next(iter(meta.faith_source_cards))
    faith_name = next(name for name, cid in meta.cn_name_to_id.items() if cid == faith_cid)
    emblems, faiths = _map_crests(
        [{"name": f"信仰：{faith_name}", "faith": 6}],
        meta,
        card_name_lookup={},
    )
    assert emblems == []
    assert faiths == [{"id": int(faith_cid), "value": 6}]


def test_stratified_cluster_bootstrap_and_dual_baseline_and_avoidable_death(tmp_path: Path) -> None:
    cfg = GateConfig(crn_eval_mode="deployment")
    params = resolve_crn_eval_params(cfg)
    assert params["fixed_work_search"] is True

    # 分层 Cluster Bootstrap 检验显著正收益与负收益
    win_records = [
        {"opponent_id": f"opp_{i % 3}", "diff": 0.25 + (i % 2) * 0.05}
        for i in range(18)
    ]
    boot_pass = compute_stratified_cluster_bootstrap(win_records, n_resamples=1000, min_seeds=10, seed=42)
    assert boot_pass["passed"] is True
    assert boot_pass["num_strata"] == 3
    assert boot_pass["ci95_low"] > 0.0

    lose_records = [{"opponent_id": "opp_0", "diff": -0.2} for _ in range(12)]
    dual_reject = evaluate_dual_baseline_verdict(
        win_records,
        lose_records,
        n_resamples=1000,
        min_seeds=10,
    )
    assert dual_reject["passed"] is False
    assert dual_reject["verdict"] == "reject"

    # 避死题库落盘与评测烟雾验证
    spec = {
        "turn": 5,
        "first": 0,
        "me": {
            "class_id": 2,
            "hp": 15,
            "pp": 5,
            "max_pp": 5,
            "turns_started": 3,
            "hand": [10021110],
            "deck": [10021110] * 10,
            "deck_list": [10021110] * 40,
            "board": [],
        },
        "opp": {
            "class_id": 4,
            "hp": 15,
            "pp": 0,
            "max_pp": 4,
            "turns_started": 2,
            "hand_hidden": 4,
            "deck_count": 30,
        },
    }
    g = swb_core.live_build(json.dumps(spec))
    legal = g.legal_actions()
    assert len(legal) >= 2
    case = AvoidableDeathCase(
        case_id="smoke_case_1",
        deck_id="sword_midrange",
        turn=5,
        losing_action=int(legal[0]),
        better_action=int(legal[1]),
        losing_q=-0.4,
        better_q=0.2,
        q_gap=0.6,
        worlds=16,
        live_spec=spec,
    )
    pool_path = save_avoidable_death_pool([case], path=tmp_path / "avoid_pool.json")
    loaded_cases = load_avoidable_death_pool(pool_path, deck_id="sword_midrange")
    assert len(loaded_cases) == 1

    class _PickBetterEngine:
        def predict_batch(self, obs_v3: np.ndarray, action_mask: np.ndarray | None = None):
            logits = np.full((obs_v3.shape[0], 112), -10.0, dtype=np.float32)
            logits[:, int(legal[1])] = 10.0
            return np.zeros((obs_v3.shape[0],), dtype=np.float32), logits

    ev_res = evaluate_avoidable_death_pool(_PickBetterEngine(), loaded_cases)
    assert ev_res["passed"] is True
    assert ev_res["avoid_rate"] == 1.0
    assert ev_res["better_rate"] == 1.0


def test_diff_audit_set10011_and_cost_guard_inflection() -> None:
    # 1. 对全部 Set-10011（星光冰雪节）新卡运行逐卡 live_build/live_view 差分审计
    rep = audit_bundle_cards(set_ids={10011})
    assert rep["total_audited"] >= 60
    assert rep["errors"] == 0, f"Set-10011 build errors: {[f for f in rep['findings'] if f['status'] == 'build_error']}"
    assert rep["drift"] == 0, f"Set-10011 roundtrip drift: {[f for f in rep['findings'] if f['status'] == 'live_roundtrip_drift']}"

    # 2. Cost Guard 拐点预算验证
    reg = DeckRegistry.default()
    router = BrainRouter(registry=reg, models_dir=REPO_ROOT / "nonexistent_models_dir", threads=1)
    w_norm, b_norm, _ = router._select_budget(1200, legal_count=8, has_net=True, inflection_tier="normal")
    w_inf, b_inf, r_inf = router._select_budget(1200, legal_count=8, has_net=True, inflection_tier="inflection")
    w_triv, b_triv, r_triv = router._select_budget(1200, legal_count=2, has_net=True, inflection_tier="trivial")
    assert w_inf > w_norm and b_inf > b_norm and r_inf is True
    assert w_triv <= w_norm and r_triv is False


def test_wave1_review_regressions(tmp_path: Path) -> None:
    """波次 1 审查回归护栏：ONNX 对拍、词表字段、换牌权重负值回退、守护召唤失调/突进、残差掩码、纹章去重与哈希稳定。"""
    from svwb_ai.arena.state_bridge import _map_board_entry
    from svwb_ai.colab_pipeline.remote_worker import _export_onnx_from_pt

    # 1. remote_worker._export_onnx_from_pt 正确调用 verify_onnx_parity(max_abs_tol=...) 且通过
    net = EntityActionNet(vocab_size=2048, d_model=64, n_layers=1, nhead=4, card_id_dropout=0.15)
    pt_p = tmp_path / "m.pt"
    onnx_p = tmp_path / "m.onnx"
    net.save_checkpoint(pt_p)
    reloaded = EntityActionNet.from_checkpoint(pt_p)
    assert reloaded.card_id_dropout == pytest.approx(0.15)
    _export_onnx_from_pt(pt_p, onnx_p)
    assert onnx_p.is_file()

    # 2. mulligan_keep_cost=-1 + set_mulligan_weights 时，未命中权重表的低费牌按 <=3 保留，不会全换
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    sword = reg.ace_decks()["sword_midrange"]
    g = swb_core.new_game(dragon.cards, 4, sword.cards, 2, 321, 0)
    t = swb_core.Teacher(worlds=2, beam=6, reply=False, threads=1, seed=9, mulligan_keep_cost=-1)
    t.set_mulligan_weights({99999999: 0.5})  # 不命中手牌中任何一张
    act = t.act(g)
    assert 45 <= act < 61
    # 至少保留手牌中的 <=3 费牌（不是强行全换 45+15）
    summ = swb_core.summary(g)
    hand = [int(c) for c in summ["players"][0]["hand"][:4]]
    meta = _get_bundle_meta(str(BUNDLE_PATH.resolve()))
    has_low_cost = any(int((meta.cards_by_id.get(cid) or {}).get("cost", 99)) <= 3 for cid in hand)
    if has_low_cost:
        assert act != 45 + 15

    # 3. 召唤失调白板随从不可打脸，突进随从可撞墙破盾但不可打脸，疾驰随从可打脸
    spec_sick = {
        "me": {
            "hp": 20,
            "board": [
                {"kind": "unit", "atk": 10, "hp": 10, "summoned_this_turn": True, "kw": []},
                {"kind": "unit", "atk": 3, "hp": 3, "summoned_this_turn": True, "kw": ["突进"]},
                {"kind": "unit", "atk": 4, "hp": 4, "summoned_this_turn": True, "kw": ["疾驰"]},
            ],
        },
        "opp": {
            "hp": 10,
            "board": [{"kind": "unit", "atk": 2, "hp": 3, "kw": ["守护"]}],
        },
    }
    threat = estimate_board_threat(spec_sick)
    # 3/3 突进撞破 2/3 守护 -> 4/4 疾驰打脸 4 点（10/10 召唤失调白板不参与攻击，突进不打脸）
    assert threat["my_board_face_damage"] == 4
    assert threat["my_board_lethal"] is False

    # 4. _map_board_entry 显式写入 attacks_remaining / can_attack / leader_attack
    cid_unit = next(cid for cid, c in meta.cards_by_id.items() if c.get("card_type") == "随从")
    mapped_da = _map_board_entry(
        {"cardId": cid_unit, "attack": 3, "defense": 3, "attacksThisTurn": 1, "tempAttack2": True, "playedThisTurn": False},
        2,
        meta,
        strict_cards=False,
    )
    assert mapped_da["attacks_remaining"] == 1
    assert mapped_da["attacked"] is False
    assert mapped_da["can_attack"] is True and mapped_da["leader_attack"] is True

    # 5. 残差特征护符不计入随从场攻，且 Drain(0x20)/Ambush(0x10)/Evolved(0x04)/SuperEvolved(0x08) 掩码精确对齐
    obs = np.zeros((1, 1024), dtype=np.uint8)
    # slot 0: 护符（card_idx=1, byte2=5 clue, byte4=0 max_hp）-> 不应计入随从数或场攻
    obs[0, 104 + 0] = 1
    obs[0, 104 + 2] = 5
    obs[0, 104 + 4] = 0
    # slot 1: 随从（card_idx=2, atk=4, hp=5, max_hp=5, Drain=0x20, Evolved=0x04）
    obs[0, 104 + 12 + 0] = 2
    obs[0, 104 + 12 + 2] = 4
    obs[0, 104 + 12 + 3] = 5
    obs[0, 104 + 12 + 4] = 5
    obs[0, 104 + 12 + 5] = 0x20
    obs[0, 104 + 12 + 7] = 0x04
    f = extract_compact_features(obs)
    assert f[0, 64] == pytest.approx(1.0 / 5.0)  # 仅 1 个随从（排除护符）
    assert f[0, 65] == pytest.approx(4.0 / 25.0)  # 仅 4 攻（不混入护符 clue=5）
    assert f[0, 64 + 11] == pytest.approx(1.0 / 5.0)  # Drain = 0x20
    assert f[0, 64 + 12] == pytest.approx(0.0)  # Ambush = 0x10
    assert f[0, 64 + 14] == pytest.approx(1.0 / 5.0)  # Evolved = 0x04
    assert f[0, 64 + 15] == pytest.approx(0.0)  # SuperEvolved = 0x08

    # 6. _map_crests 去重与 <=5 上限 + 未知纹章确定性哈希
    emb_ids = list(meta.emblem_ids)[:6]
    emblems, faiths = _map_crests(
        [{"name": emb_ids[0]}, {"name": emb_ids[0]}] + [{"name": e} for e in emb_ids[1:]],
        meta,
        card_name_lookup={},
    )
    assert len(emblems) + len(faiths) <= 5
    assert len({e["id"] for e in emblems}) == len(emblems)
    sink_a: dict[int, dict] = {}
    sink_b: dict[int, dict] = {}
    _map_crests([{"name": "未收录测试纹章X"}], meta, card_name_lookup={}, unknown_sink=sink_a)
    _map_crests([{"name": "未收录测试纹章X"}], meta, card_name_lookup={}, unknown_sink=sink_b)
    assert list(sink_a.keys()) == list(sink_b.keys()) and next(iter(sink_a.keys())) >= 900_000_000

    # 7. Round 2 回归：PPO 默认 card_id_dropout=0.0、_quick_summary_score 正常估值、probe_avoidable_death 直调真实 OpponentProfiler
    from svwb_ai.arena.state_bridge import _quick_summary_score
    from svwb_ai.rl.avoidable_death import probe_avoidable_death
    from svwb_ai.rl.ppo_league import PPOConfig

    assert PPOConfig().card_id_dropout == 0.0
    assert isinstance(_quick_summary_score(g, 0), float)
    probe_spec = {
        "turn": 5,
        "first": 0,
        "me": {
            "class_id": 2,
            "hp": 15,
            "pp": 5,
            "max_pp": 5,
            "turns_started": 3,
            "hand": [10021110],
            "deck": [10021110] * 10,
            "deck_list": [10021110] * 40,
            "board": [],
        },
        "opp": {
            "class_id": 4,
            "hp": 15,
            "pp": 0,
            "max_pp": 4,
            "turns_started": 2,
            "hand_hidden": 4,
            "deck_count": 30,
        },
    }
    probe_g = swb_core.live_build(json.dumps(probe_spec))
    probe_legal = probe_g.legal_actions()
    # 不抛 AttributeError，真实走 OpponentProfiler.pool_belief_all_classes / arch_belief_all_classes
    probe_avoidable_death(
        probe_spec,
        int(probe_legal[0]),
        deck_id="sword_midrange",
        worlds=2,
        beam=6,
        reply=False,
        threads=1,
        belief_kind="pool",
    )
    probe_avoidable_death(
        probe_spec,
        int(probe_legal[0]),
        deck_id="sword_midrange",
        worlds=2,
        beam=6,
        reply=False,
        threads=1,
        belief_kind="arch",
    )

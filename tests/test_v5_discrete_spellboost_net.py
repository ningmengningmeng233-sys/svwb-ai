"""V5 离散手牌费用/魔力增幅/可用性与当前可用 PP 嵌入架构完整测试。"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from svwb_ai import swb_core
from svwb_ai.brain.router import _OnnxInferenceAdapter
from svwb_ai.colab_pipeline import remote_worker
from svwb_ai.rl.distill import DistillConfig, _train_distill_model
from svwb_ai.rl.gates import GateReport
from svwb_ai.rl.model import ACTION_DIM, EntityActionNet, LocalInferenceEngine, OBS_V3_BYTES
from svwb_ai.rl.ppo_league import PPOConfig, run_stage_b_ppo_league
from svwb_ai import train_deck

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = str(REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json")
REAL_V4_CKPT = REPO_ROOT / "models" / "u_rune_spellboost_std" / "model.pt"


@pytest.fixture(scope="module", autouse=True)
def _load_bundle():
    cards, rules, _ = swb_core.load_bundle(BUNDLE_PATH)
    assert cards >= 982
    assert rules > 0


def _make_hand_obs(
    *,
    mana: int = 5,
    card_id: int = 123,
    cost: int = 3,
    spellboost: int = 4,
    slot: int = 0,
) -> torch.Tensor:
    obs = torch.zeros((1, OBS_V3_BYTES), dtype=torch.uint8)
    obs[0, 6] = mana
    off = 32 + slot * 8
    obs[0, off] = card_id & 0xFF
    obs[0, off + 1] = (card_id >> 8) & 0xFF
    obs[0, off + 2] = cost
    obs[0, off + 6] = spellboost
    return obs


def test_v5_forward_shapes_masking_and_discrete_sensitivity():
    torch.manual_seed(42)
    net = EntityActionNet(
        vocab_size=1024,
        d_model=128,
        n_layers=2,
        nhead=4,
        use_discrete_hand_emb=True,
    )
    net.eval()

    assert net.use_discrete_hand_emb is True
    assert net.config_dict()["use_discrete_hand_emb"] is True
    assert net.hand_cost_emb.num_embeddings == 25
    assert net.hand_sb_emb.num_embeddings == 32
    assert net.hand_playable_emb.num_embeddings == 2
    assert net.mana_emb.num_embeddings == 16
    # 验证 4 个离散嵌入采用 std=0.02 小幅初始化，避免蒸馏初期幅度过大淹没连续特征
    for emb in (net.hand_cost_emb, net.hand_sb_emb, net.hand_playable_emb, net.mana_emb):
        assert float(emb.weight.std()) < 0.05

    # 1. 形状、越界安全截断（cost>24, sb>31, mana>15, u16=65535）与非法动作掩码
    obs = torch.randint(0, 40, (6, OBS_V3_BYTES), dtype=torch.uint8)
    obs[:, 6] = 200  # > 15
    obs[:, 32] = 255
    obs[:, 33] = 255  # u16 = 65535
    obs[:, 34] = 99   # cost > 24
    obs[:, 38] = 99   # spellboost > 31
    oracle = torch.randint(0, 40, (6, 256), dtype=torch.uint8)
    mask = torch.zeros((6, ACTION_DIM), dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 1] = True

    with torch.no_grad():
        out = net(obs, action_mask=mask, oracle_obs=oracle)
    assert out["logits"].shape == (6, ACTION_DIM)
    assert out["value"].shape == (6,)
    assert out["oracle_value"].shape == (6,)
    assert torch.isfinite(out["logits"][:, :2]).all()
    assert (out["logits"][:, 2:] < -1e30).all()
    assert (out["value"] >= -0.5).all() and (out["value"] <= 0.5).all()
    assert (out["oracle_value"] >= -0.5).all() and (out["oracle_value"] <= 0.5).all()

    # 2. 对 cost=0 vs cost=1、spellboost=4 vs 5、playable=0 vs 1 的敏感性，以及空槽零掩码
    # 将连续 hand_proj / global_proj 清零，确保观测差异完全来自离散嵌入层
    with torch.no_grad():
        net.hand_proj.weight.zero_()
        net.hand_proj.bias.zero_()
        net.global_proj.weight.zero_()
        net.global_proj.bias.zero_()

        # 2a. cost=0 vs cost=1（均满足 cost <= mana=5，单独检验 hand_cost_emb）
        obs_c0 = _make_hand_obs(mana=5, card_id=77, cost=0, spellboost=4)
        obs_c1 = _make_hand_obs(mana=5, card_id=77, cost=1, spellboost=4)
        o_c0 = net(obs_c0)
        o_c1 = net(obs_c1)
        assert float((o_c0["logits"] - o_c1["logits"]).abs().max()) > 1e-5

        # 2b. spellboost=4 vs spellboost=5（检验 hand_sb_emb）
        obs_sb4 = _make_hand_obs(mana=5, card_id=77, cost=3, spellboost=4)
        obs_sb5 = _make_hand_obs(mana=5, card_id=77, cost=3, spellboost=5)
        o_sb4 = net(obs_sb4)
        o_sb5 = net(obs_sb5)
        assert float((o_sb4["logits"] - o_sb5["logits"]).abs().max()) > 1e-5

        # 2c. playable flag 翻转（再清零 mana_emb，单独检验 cost <= me_mana 触发 hand_playable_emb）
        net.mana_emb.weight.zero_()
        obs_unplayable = _make_hand_obs(mana=2, card_id=77, cost=3, spellboost=4)
        obs_playable = _make_hand_obs(mana=3, card_id=77, cost=3, spellboost=4)
        obs_still_playable = _make_hand_obs(mana=4, card_id=77, cost=3, spellboost=4)
        o_unp = net(obs_unplayable)
        o_ply = net(obs_playable)
        o_sply = net(obs_still_playable)
        assert float((o_unp["logits"] - o_ply["logits"]).abs().max()) > 1e-5
        # mana=3 与 mana=4 时 cost=3 均为 playable=1，且 global_proj/mana_emb 已清零 -> 输出应完全一致
        assert torch.allclose(o_ply["logits"], o_sply["logits"], atol=1e-6)

        # 2d. 空槽 (hand_ids == 0) 必须被零掩码，不注入任何离散嵌入
        empty_a = _make_hand_obs(mana=5, card_id=0, cost=0, spellboost=0, slot=0)
        empty_b = _make_hand_obs(mana=5, card_id=0, cost=12, spellboost=20, slot=0)
        assert torch.allclose(net(empty_a)["logits"], net(empty_b)["logits"], atol=1e-6)
        assert torch.allclose(net(empty_a)["value"], net(empty_b)["value"], atol=1e-6)


def test_v5_onnx_export_parity_and_latency(tmp_path):
    torch.manual_seed(123)
    net = EntityActionNet(
        vocab_size=1024,
        d_model=192,
        n_layers=3,
        nhead=6,
        use_discrete_hand_emb=True,
    )
    net.eval()

    onnx_path = tmp_path / "v5_model.onnx"
    net.export_onnx(onnx_path, opset_version=17)
    assert onnx_path.is_file()

    # 校验 ONNX 输入/输出张量名与形状接口与既有 V1-V4 完全一致
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_meta = {i.name: (i.type, i.shape) for i in sess.get_inputs()}
    out_meta = {o.name: (o.type, o.shape) for o in sess.get_outputs()}
    assert list(in_meta.keys()) == ["obs_v3", "action_mask"]
    assert list(out_meta.keys()) == ["value", "logits"]
    assert in_meta["obs_v3"][0] == "tensor(uint8)" and in_meta["obs_v3"][1][1] == OBS_V3_BYTES
    assert in_meta["action_mask"][0] == "tensor(bool)" and in_meta["action_mask"][1][1] == ACTION_DIM

    eng = LocalInferenceEngine.from_onnx(onnx_path, providers=["CPUExecutionProvider"])
    router_adapter = _OnnxInferenceAdapter(onnx_path)

    rng = np.random.default_rng(2026)
    for bsz in (1, 8):
        obs_np = rng.integers(0, 35, size=(bsz, OBS_V3_BYTES), dtype=np.uint8)
        # 混合空槽、高费、高增幅、0费可打出等关键边界状态
        obs_np[:, 6] = np.arange(bsz, dtype=np.uint8) % 18
        obs_np[:, 32:34] = 0  # slot 0 为空槽
        obs_np[:, 40] = 42
        obs_np[:, 41] = 0
        obs_np[:, 42] = np.arange(bsz, dtype=np.uint8) * 4  # cost 含 0 与 >24
        obs_np[:, 46] = np.arange(bsz, dtype=np.uint8) * 6  # sb 含 0 与 >31

        mask_np = np.zeros((bsz, ACTION_DIM), dtype=np.bool_)
        mask_np[:, 0] = True
        mask_np[:, 1:10] = True

        with torch.no_grad():
            pt_out = net(torch.from_numpy(obs_np), action_mask=torch.from_numpy(mask_np))
            pt_vals = pt_out["value"].numpy()
            pt_logits = pt_out["logits"].numpy()

        ort_vals, ort_logits = eng.predict_batch(obs_np, mask_np)
        assert ort_vals.shape == (bsz,)
        assert ort_logits.shape == (bsz, ACTION_DIM)
        assert np.allclose(pt_vals, ort_vals, atol=1e-4)
        assert np.allclose(pt_logits[mask_np], ort_logits[mask_np], atol=1e-4)
        assert (ort_logits[~mask_np] < -1e30).all()

        ad_vals, ad_logits = router_adapter.predict_batch(obs_np, mask_np)
        assert np.allclose(pt_vals, ad_vals, atol=1e-4)
        assert np.allclose(pt_logits[mask_np], ad_logits[mask_np], atol=1e-4)

    # 延迟检查（预热后 CPU 单批 B=1 推理应远低于 100ms）
    probe_obs = rng.integers(0, 20, size=(1, OBS_V3_BYTES), dtype=np.uint8)
    probe_mask = np.ones((1, ACTION_DIM), dtype=np.bool_)
    eng.predict_batch(probe_obs, probe_mask)
    times_ms: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        eng.predict_batch(probe_obs, probe_mask)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(times_ms))
    assert median_ms < 100.0, f"V5 ONNX CPU median latency too high: {median_ms:.2f}ms"


def test_backward_compatibility_synthetic_and_real_v4_checkpoint(tmp_path):
    # 1. 合成旧版 V4 checkpoint（config 字典中完全没有 use_discrete_hand_emb 键）
    torch.manual_seed(7)
    old_net = EntityActionNet(vocab_size=1024, d_model=64, n_layers=2, nhead=4, use_discrete_hand_emb=False)
    old_net.eval()
    legacy_cfg = old_net.config_dict()
    legacy_cfg.pop("use_discrete_hand_emb", None)
    legacy_path = tmp_path / "legacy_v4.pt"
    torch.save(
        {
            "config": legacy_cfg,
            "model_state": {k: v.detach().cpu() for k, v in old_net.state_dict().items()},
        },
        legacy_path,
    )

    loaded = EntityActionNet.from_checkpoint(legacy_path, device="cpu")
    assert loaded.use_discrete_hand_emb is False
    assert not hasattr(loaded, "hand_cost_emb")

    obs = torch.randint(0, 30, (4, OBS_V3_BYTES), dtype=torch.uint8)
    mask = torch.ones((4, ACTION_DIM), dtype=torch.bool)
    with torch.no_grad():
        out_orig = old_net(obs, action_mask=mask)
        out_load = loaded(obs, action_mask=mask)
    assert torch.allclose(out_orig["logits"], out_load["logits"], atol=1e-6)
    assert torch.allclose(out_orig["value"], out_load["value"], atol=1e-6)

    # 2. 加载真实存量 V4 检查点（models/u_rune_spellboost_std/model.pt，如存在）
    if REAL_V4_CKPT.is_file():
        real_net = EntityActionNet.from_checkpoint(REAL_V4_CKPT, device="cpu")
        assert real_net.use_discrete_hand_emb is False
        assert not hasattr(real_net, "hand_cost_emb")
        with torch.no_grad():
            r_out = real_net(obs, action_mask=mask)
        assert r_out["logits"].shape == (4, ACTION_DIM)
        assert r_out["value"].shape == (4,)
        assert torch.isfinite(r_out["logits"]).all()
        assert torch.isfinite(r_out["value"]).all()
        assert (r_out["value"] >= -0.5).all() and (r_out["value"] <= 0.5).all()


def test_mixed_v5_learner_and_v4_sparring_ppo_coexistence(tmp_path):
    # V5 learner（d_model=64, n_layers=2, use_discrete_hand_emb=True）
    # 与 V2/V4 sparring_net（d_model=48, n_layers=1, use_discrete_hand_emb=False）同场 PPO 训练，
    # 并刻意跑满 11 次 update 且 self_play_prob=1.0 以触发快照保存与自博弈切换！
    v5_init = EntityActionNet(
        vocab_size=1024,
        d_model=64,
        n_layers=2,
        nhead=4,
        use_discrete_hand_emb=True,
    )
    v5_init_path = tmp_path / "v5_stage_a.pt"
    v5_init.save_checkpoint(v5_init_path)

    v4_spar = EntityActionNet(
        vocab_size=1024,
        d_model=48,
        n_layers=1,
        nhead=4,
        use_discrete_hand_emb=False,
    )
    v4_spar_path = tmp_path / "v4_sparring.pt"
    v4_spar.save_checkpoint(v4_spar_path)

    out_pt = run_stage_b_ppo_league(
        "sword_midrange",
        init_ckpt=v5_init_path,
        sparring_ckpt=v4_spar_path,
        cfg=PPOConfig(
            num_envs=4,
            rollout_steps=8,
            total_updates=11,
            minibatch_size=16,
            ppo_epochs=1,
            self_play_prob=1.0,
            threads=2,
            device="cpu",
            amp=False,
            out_dir=tmp_path / "ppo_mixed",
            save_onnx=True,
        ),
    )
    assert out_pt.is_file()
    out_onnx = out_pt.with_suffix(".onnx")
    assert out_onnx.is_file()

    reloaded = EntityActionNet.from_checkpoint(out_pt, device="cpu")
    assert reloaded.use_discrete_hand_emb is True
    assert reloaded.d_model == 64
    assert reloaded.n_layers == 2

    eng = LocalInferenceEngine.from_onnx(out_onnx, providers=["CPUExecutionProvider"])
    vals, logits = eng.predict_batch(np.zeros((2, OBS_V3_BYTES), dtype=np.uint8))
    assert vals.shape == (2,) and logits.shape == (2, ACTION_DIM)
    assert np.isfinite(vals).all() and np.isfinite(logits).all()


def test_distill_and_cli_discrete_hand_emb_wiring(tmp_path, monkeypatch):
    # 1. DistillConfig 默认 False，可开启 True 并透传至保存的 checkpoint
    assert DistillConfig().use_discrete_hand_emb is False
    rng = np.random.default_rng(11)
    n = 8
    fake_batch = {
        "n": n,
        "obs_v3": rng.integers(0, 20, size=(n, OBS_V3_BYTES), dtype=np.uint8),
        "oracle": rng.integers(0, 20, size=(n, 256), dtype=np.uint8),
        "mask": np.ones((n, ACTION_DIM), dtype=np.bool_),
        "q": rng.normal(size=(n, ACTION_DIM)).astype(np.float32),
        "outcome": np.ones(n, dtype=np.float32),
        "value": np.zeros(n, dtype=np.float32),
    }
    distill_pt = tmp_path / "distill_v5.pt"
    _train_distill_model(
        fake_batch,
        DistillConfig(
            epochs=1,
            batch_size=4,
            d_model=64,
            n_layers=1,
            nhead=4,
            use_discrete_hand_emb=True,
            amp=False,
            device="cpu",
        ),
        distill_pt,
        tag="unit_v5",
    )
    distilled = EntityActionNet.from_checkpoint(distill_pt, device="cpu")
    assert distilled.use_discrete_hand_emb is True

    # 2. remote_worker CLI 解析 --discrete-hand-emb 并正确透传至 run_remote_training
    parser = remote_worker.build_arg_parser()
    args_off = parser.parse_args(["--decks", "sword_midrange"])
    args_on = parser.parse_args(["--decks", "sword_midrange", "--discrete-hand-emb"])
    assert args_off.discrete_hand_emb is False
    assert args_on.discrete_hand_emb is True

    captured: dict[str, object] = {}

    def _fake_run_remote_training(**kwargs):
        captured.update(kwargs)
        return {
            "sword_midrange": GateReport(
                deck_id="sword_midrange",
                passed=True,
                legality_errors=0,
                legality_games=10,
                lethal_pass_rate=1.0,
                lethal_solved=1,
                lethal_total=1,
                tactical_top1=1.0,
                tactical_q_regret=0.0,
                tactical_total=1,
                candidate_winrate=0.6,
                baseline_winrate=0.5,
                winrate_delta=0.1,
                crn_games=10,
                latency_ms_p95=10.0,
                details={},
            )
        }

    monkeypatch.setattr(remote_worker, "run_remote_training", _fake_run_remote_training)
    rc = remote_worker.main(["--decks", "sword_midrange", "--skip-build", "--discrete-hand-emb"])
    assert rc == 0
    assert captured["use_discrete_hand_emb"] is True

    # 3. build_colab_job_config / train_deck CLI 与 register_and_build_job 统一透传 --discrete-hand-emb
    from svwb_ai.colab_pipeline.orchestrator import build_colab_job_config

    direct_off = build_colab_job_config(["sword_midrange"], preset="fast")
    direct_on = build_colab_job_config(["sword_midrange"], preset="fast", use_discrete_hand_emb=True)
    assert direct_off["use_discrete_hand_emb"] is False
    assert "--discrete-hand-emb" not in direct_off["remote_command"]
    assert direct_on["use_discrete_hand_emb"] is True
    assert "--discrete-hand-emb" in direct_on["remote_command"]

    cfg_off_path = tmp_path / "job_off.json"
    cfg_on_path = tmp_path / "job_on.json"
    _, job_off, _ = train_deck.register_and_build_job(
        "sword_midrange",
        preset="fast",
        out_config_path=cfg_off_path,
        use_discrete_hand_emb=False,
    )
    assert "--discrete-hand-emb" not in job_off["remote_command"]
    assert job_off["use_discrete_hand_emb"] is False

    rc_td = train_deck.main(
        [
            "--deck",
            "sword_midrange",
            "--preset",
            "fast",
            "--discrete-hand-emb",
            "--out-config",
            str(cfg_on_path),
        ]
    )
    assert rc_td == 0
    job_on = json.loads(cfg_on_path.read_text(encoding="utf-8"))
    assert job_on["use_discrete_hand_emb"] is True
    assert "--discrete-hand-emb" in job_on["remote_command"]


def test_multi_variant_s11_spellboost_ppo_and_router_matching(tmp_path):
    """验证 11 弹三套增幅变体联合 PPO 训练、CLI 透传以及 BrainRouter 跨变体自动路由。"""
    from svwb_ai.brain.router import BrainRouter
    from svwb_ai.decks import DeckRegistry

    reg = DeckRegistry.default()
    aces = reg.ace_decks()
    for did in (
        "u_rune_pure_spellboost_s11",
        "u_rune_atao_spellboost_s11",
        "u_rune_water_dragon_sb_s11",
    ):
        assert did in aces
        assert len(reg.validate_unlimited(aces[did].class_id, aces[did].cards)) == 0

    # 1. 多变体 PPOConfig 联合采样烟测 + checkpoint metadata 留存
    v5_init = EntityActionNet(
        vocab_size=1024,
        d_model=64,
        n_layers=1,
        nhead=4,
        use_discrete_hand_emb=True,
    )
    init_pt = tmp_path / "v5_s11_init.pt"
    spar_pt = tmp_path / "v5_s11_spar.pt"
    v5_init.save_checkpoint(init_pt)
    v5_init.save_checkpoint(spar_pt)

    out_pt = run_stage_b_ppo_league(
        "u_rune_pure_spellboost_s11",
        init_ckpt=init_pt,
        sparring_ckpt=spar_pt,
        cfg=PPOConfig(
            num_envs=4,
            rollout_steps=6,
            total_updates=2,
            minibatch_size=8,
            ppo_epochs=1,
            threads=2,
            device="cpu",
            amp=False,
            out_dir=tmp_path / "s11_ppo",
            save_onnx=False,
            extra_train_decks=(
                "u_rune_atao_spellboost_s11",
                "u_rune_water_dragon_sb_s11",
            ),
            primary_deck_weight=0.5,
        ),
    )
    ckpt_payload = torch.load(out_pt, map_location="cpu", weights_only=False)
    assert ckpt_payload["extra"]["extra_train_decks"] == [
        "u_rune_atao_spellboost_s11",
        "u_rune_water_dragon_sb_s11",
    ]

    # 2. BrainRouter 在仅存在纯增模型时，阿桃/水龙变体均自动路由至纯增模型
    models_dir = tmp_path / "models"
    pure_dir = models_dir / "u_rune_pure_spellboost_s11"
    pure_dir.mkdir(parents=True)
    v5_init.save_checkpoint(pure_dir / "model.pt")
    router = BrainRouter(registry=reg, models_dir=models_dir, threads=1)
    for variant_id in (
        "u_rune_pure_spellboost_s11",
        "u_rune_atao_spellboost_s11",
        "u_rune_water_dragon_sb_s11",
    ):
        spec = aces[variant_id]
        matched = router._match_trained_model_id(spec.class_id, spec.cards)
        assert matched == "u_rune_pure_spellboost_s11", f"{variant_id} matched {matched}"


def test_arena_replay_loader_and_mixed_distill_with_cosine_and_best_val(tmp_path):
    """验证 Arena .npz 过滤、合法动作标签平滑掩码安全、余弦退火与最佳验证集权重恢复。"""
    from svwb_ai.rl.distill import (
        _compute_masked_label_smoothed_ce,
        _load_arena_replay_dataset,
    )

    rng = np.random.default_rng(202604)
    n_total = 16
    obs = rng.integers(0, 20, size=(n_total, OBS_V3_BYTES), dtype=np.uint8)
    oracle = rng.integers(0, 20, size=(n_total, 256), dtype=np.uint8)
    mask = np.zeros((n_total, ACTION_DIM), dtype=np.bool_)
    mask[:, 0] = True
    mask[:, 1] = True
    mask[:, 2] = True
    action = np.zeros(n_total, dtype=np.int16)
    action[:10] = 1
    action[10:] = 2
    outcome = np.where(np.arange(n_total) % 2 == 0, 1.0, -1.0).astype(np.float32)
    actor_class = np.array([3] * 10 + [4] * 6, dtype=np.uint8)
    actor_rating = np.array([1700] * 6 + [1400] * 2 + [1800] * 2 + [1750] * 4 + [1500] * 2, dtype=np.int16)
    # 故意构造 1 条非法动作（action=5 不在 mask=True 中），验证防御性过滤
    action[0] = 5

    npz_path = tmp_path / "arena_s11_replays.npz"
    np.savez_compressed(
        npz_path,
        obs_v3=obs,
        oracle=oracle,
        mask=mask,
        action=action,
        outcome=outcome,
        actor_class=actor_class,
        actor_rating=actor_rating,
    )

    cls3 = _load_arena_replay_dataset(npz_path, min_rating=1550, filter_class=3)
    assert cls3 is not None
    # class 3 原始 10 条：index 0 非法动作被剔除，index 6,7 低分(<1550)被剔除 -> 剩 7 条
    assert cls3["n"] == 7
    assert np.all(cls3["actor_class"] == 3)
    assert np.all(cls3["actor_rating"] >= 1550)
    assert np.all(cls3["mask"][np.arange(cls3["n"]), cls3["action"]])

    all_cls = _load_arena_replay_dataset(npz_path, min_rating=1550, filter_class=None)
    assert all_cls is not None
    # class 4 额外保留 4 条 >=1550 -> 共 11 条
    assert all_cls["n"] == 11

    # 校验 masked label-smoothed CE 在非法位为 -inf/-1e38 时有限且非法位梯度严格为 0
    logits = torch.full((4, ACTION_DIM), -1e38, dtype=torch.float32, requires_grad=True)
    legal_mask = torch.zeros((4, ACTION_DIM), dtype=torch.bool)
    legal_mask[:, :3] = True
    masked_logits = torch.where(legal_mask, torch.zeros_like(logits), logits)
    loss_ce = _compute_masked_label_smoothed_ce(
        masked_logits,
        torch.tensor([0, 1, 2, 1], dtype=torch.long),
        legal_mask,
        eps=0.05,
    )
    assert torch.isfinite(loss_ce)
    loss_ce.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad[:, 3:] == 0.0)

    # 420 条 Teacher 样本 + Arena 混合蒸馏 + 3 epoch 验证集择优 + 余弦退火
    n_teacher = 420
    t_mask = np.zeros((n_teacher, ACTION_DIM), dtype=np.bool_)
    t_mask[:, :4] = True
    teacher_batch = {
        "n": n_teacher,
        "obs_v3": rng.integers(0, 20, size=(n_teacher, OBS_V3_BYTES), dtype=np.uint8),
        "oracle": rng.integers(0, 20, size=(n_teacher, 256), dtype=np.uint8),
        "mask": t_mask,
        "q": rng.normal(size=(n_teacher, ACTION_DIM)).astype(np.float32),
        "outcome": np.ones(n_teacher, dtype=np.float32),
        "value": np.zeros(n_teacher, dtype=np.float32),
    }
    out_pt = tmp_path / "distill_arena_best.pt"
    _train_distill_model(
        teacher_batch,
        DistillConfig(
            epochs=3,
            batch_size=64,
            d_model=64,
            n_layers=1,
            nhead=4,
            use_discrete_hand_emb=True,
            amp=False,
            device="cpu",
            arena_bc_weight=0.35,
            cosine_lr=True,
            select_best_val=True,
        ),
        out_pt,
        tag="unit_arena_mix",
        arena_batch=cls3,
    )
    assert out_pt.is_file()
    payload = torch.load(out_pt, map_location="cpu", weights_only=False)
    extra = payload["extra"]
    assert extra["arena_samples"] == 7
    assert extra["select_best_val"] is True
    assert extra["cosine_lr"] is True
    assert 1 <= int(extra["best_epoch"]) <= 3
    assert np.isfinite(float(extra["best_val_loss"]))


def test_ppo_cosine_lr_and_best_ckpt_selection(tmp_path):
    """验证 PPO 余弦学习率与 best-pfsp_wr 检查点跟踪元数据。"""
    net = EntityActionNet(
        vocab_size=1024,
        d_model=64,
        n_layers=1,
        nhead=4,
        use_discrete_hand_emb=True,
    )
    init_pt = tmp_path / "init.pt"
    spar_pt = tmp_path / "spar.pt"
    net.save_checkpoint(init_pt)
    net.save_checkpoint(spar_pt)

    out_pt = run_stage_b_ppo_league(
        "sword_midrange",
        init_ckpt=init_pt,
        sparring_ckpt=spar_pt,
        cfg=PPOConfig(
            num_envs=6,
            rollout_steps=8,
            total_updates=4,
            minibatch_size=16,
            ppo_epochs=1,
            threads=2,
            device="cpu",
            amp=False,
            out_dir=tmp_path / "ppo_cos",
            save_onnx=False,
            cosine_lr=True,
            min_lr_ratio=0.15,
            select_best_ckpt=True,
        ),
    )
    assert out_pt.is_file()
    extra = torch.load(out_pt, map_location="cpu", weights_only=False)["extra"]
    assert extra["cosine_lr"] is True
    assert 1 <= int(extra["best_update"]) <= 4
    assert 0.0 <= float(extra["best_pfsp_wr"]) <= 1.0
    assert 0.0 <= float(extra["final_pfsp_wr"]) <= 1.0
    assert isinstance(extra["selected_best_ckpt"], bool)


def test_sylva_spell_s11_router_fallback_and_own_model_preference(tmp_path):
    """验证 u_rune_sylva_spell_s11 无专属模型时平滑兜底兄弟模型，有专属 PASSED 模型时立即优先使用。"""
    from svwb_ai.brain.router import BrainRouter
    from svwb_ai.decks import DeckRegistry

    reg = DeckRegistry.default()
    aces = reg.ace_decks()
    assert "u_rune_sylva_spell_s11" in aces
    sylva = aces["u_rune_sylva_spell_s11"]

    dummy_net = EntityActionNet(vocab_size=1024, d_model=64, n_layers=1, nhead=4)
    models_dir = tmp_path / "models"

    # 1. 仅存在 u_rune_pure_spellboost_s11（PASSED）时，Sylva 兜底路由至该兄弟模型
    pure_dir = models_dir / "u_rune_pure_spellboost_s11"
    pure_dir.mkdir(parents=True)
    dummy_net.save_checkpoint(pure_dir / "model.pt")
    (pure_dir / "eval_report.json").write_text(json.dumps({"passed": True}), encoding="utf-8")

    router_fb = BrainRouter(registry=reg, models_dir=models_dir, threads=1)
    assert router_fb._match_trained_model_id(sylva.class_id, sylva.cards) == "u_rune_pure_spellboost_s11"

    # 2. 一旦 u_rune_sylva_spell_s11 拥有自身 PASSED 模型，立即优先命中自身
    sylva_dir = models_dir / "u_rune_sylva_spell_s11"
    sylva_dir.mkdir(parents=True)
    dummy_net.save_checkpoint(sylva_dir / "model.pt")
    (sylva_dir / "eval_report.json").write_text(json.dumps({"passed": True}), encoding="utf-8")

    router_own = BrainRouter(registry=reg, models_dir=models_dir, threads=1)
    assert router_own._match_trained_model_id(sylva.class_id, sylva.cards) == "u_rune_sylva_spell_s11"

"""Task 3 TDD 测试：EntityActionNet、ONNX/NetServer、自动重置奖励归属、蒸馏、PPO 与五道门禁。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from svwb_ai import swb_core
from svwb_ai.decks import DeckRegistry
from svwb_ai.rl.distill import DistillConfig, run_stage_a_distillation
from svwb_ai.rl.gates import GateConfig, evaluate_five_gates
from svwb_ai.rl.model import EntityActionNet, LocalInferenceEngine
from svwb_ai.rl.ppo_league import PPOConfig, _compute_gae, attribute_step_rewards, run_stage_b_ppo_league

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = str(REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json")


@pytest.fixture(scope="module", autouse=True)
def _load_bundle():
    cards, rules, _ = swb_core.load_bundle(BUNDLE_PATH)
    assert cards >= 982
    assert rules > 0


def test_entity_action_net_shapes_masking_and_onnx(tmp_path):
    net = EntityActionNet(vocab_size=1000, d_model=128, n_layers=2)
    obs = torch.randint(0, 50, (8, 1024), dtype=torch.uint8)
    # 故意注入超界 u16 卡牌索引（例如 0xFFFF = 65535）验证安全截断不越界
    obs[:, 832] = 255
    obs[:, 833] = 255
    oracle = torch.randint(0, 50, (8, 256), dtype=torch.uint8)
    oracle[:, 0] = 255
    oracle[:, 1] = 255
    mask = torch.zeros((8, 112), dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 1] = True

    out = net(obs, action_mask=mask, oracle_obs=oracle)
    assert out["logits"].shape == (8, 112)
    assert torch.isinf(out["logits"][:, 2]).all() or (out["logits"][:, 2] < -1e30).all()
    assert torch.isfinite(out["logits"][:, 0]).all()
    assert out["value"].shape == (8,) and out["oracle_value"].shape == (8,)
    assert (out["value"] >= -0.5).all() and (out["value"] <= 0.5).all()
    assert (out["oracle_value"] >= -0.5).all() and (out["oracle_value"] <= 0.5).all()

    ckpt_p = tmp_path / "m.pt"
    net.save_checkpoint(ckpt_p)
    assert ckpt_p.stat().st_size <= 30 * 1024 * 1024

    onnx_p = tmp_path / "m.onnx"
    net.export_onnx(onnx_p)
    assert onnx_p.is_file()

    eng = LocalInferenceEngine.from_onnx(onnx_p)
    vals, logits = eng.predict_batch(obs.numpy(), mask.numpy())
    assert vals.shape == (8,) and logits.shape == (8, 112)
    assert np.isfinite(vals).all()
    assert (logits[:, 2] < -1e30).all() or np.isinf(logits[:, 2]).all()


def test_net_server_binding_with_teacher():
    net = EntityActionNet(vocab_size=1024, d_model=128, n_layers=2)
    eng = LocalInferenceEngine.from_model(net, device="cpu")
    srv = eng.bind_net_server(max_batch=64, min_rows=4, max_wait_us=500)
    assert srv.obs_size == 1024

    reg = DeckRegistry.default()
    aces = reg.ace_decks()
    g = swb_core.new_game(aces["sword_midrange"].cards, 2, aces["dragon_ramp"].cards, 4, 7, 0)
    t = swb_core.Teacher(worlds=2, beam=6, reply=False, threads=1, seed=7)
    t.set_net(srv, alpha=0.5, prior_k=6)
    act = t.act(g)
    assert act in g.legal_actions()


def test_ppo_autoreset_terminal_reward_attribution():
    # 环境 0 在本步由 seat 0 打出斩杀 (rew=+1.0, done=1)，但 BatchEnv auto-reset 后新局 next_dp 变成了 seat 1！
    prev_dp = np.array([0, 1, 0], dtype=np.uint8)
    _next_dp = np.array([1, 0, 1], dtype=np.uint8)
    raw_rew = np.array([1.0, -1.0, 0.0], dtype=np.float32)
    done = np.array([1, 1, 0], dtype=np.uint8)
    seat0_r, seat1_r = attribute_step_rewards(prev_dp, raw_rew, done)
    # 必须按步进前的 prev_dp 归属：环境 0 中 seat 0 赢(+1)、seat 1 输(-1)；环境 1 中 seat 1 输(-1)、seat 0 赢(+1)
    assert seat0_r[0] == 1.0 and seat1_r[0] == -1.0
    assert seat1_r[1] == -1.0 and seat0_r[1] == 1.0
    assert seat0_r[2] == 0.0 and seat1_r[2] == 0.0


def test_ppo_per_env_gae_bootstrap_and_terminal_isolation():
    # 环境自身未完局末尾应使用 bootstrap_value；已完局步不应向后续新局或跨环境泄漏价值
    rewards = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    values = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    dones = np.array([False, True, False], dtype=np.bool_)
    adv, ret = _compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95, bootstrap_value=0.4)
    # t=1 为终局：next_val=0 -> delta[1] = 1.0 - 0.2 = 0.8（不受 t=2 新局 0.3 影响）
    assert np.isclose(adv[1], 0.8, atol=1e-5)
    # t=2 为未完局末尾：next_val=0.4 -> delta[2] = 0.0 + 0.99*0.4 - 0.3 = 0.096
    assert np.isclose(adv[2], 0.096, atol=1e-5)
    assert np.all(ret >= -0.5) and np.all(ret <= 0.5)


def test_smoke_distill_and_five_gates(tmp_path):
    ckpt, spar = run_stage_a_distillation(
        "sword_midrange",
        DistillConfig(
            games=12,
            sparring_games=8,
            epochs=1,
            batch_size=32,
            out_dir=tmp_path / "distill",
            threads=4,
            worlds=2,
            beam=6,
            reply=False,
            d_model=128,
            n_layers=2,
        ),
    )
    assert ckpt.is_file() and spar.is_file()
    assert ckpt.stat().st_size <= 30 * 1024 * 1024
    assert spar.stat().st_size <= 30 * 1024 * 1024

    ppo_ckpt = run_stage_b_ppo_league(
        "sword_midrange",
        init_ckpt=ckpt,
        sparring_ckpt=spar,
        cfg=PPOConfig(
            num_envs=8,
            rollout_steps=16,
            total_updates=2,
            minibatch_size=32,
            ppo_epochs=1,
            threads=2,
            out_dir=tmp_path / "ppo",
            save_onnx=True,
        ),
    )
    assert ppo_ckpt.is_file()
    assert (ppo_ckpt.with_suffix(".onnx")).is_file()

    rep = evaluate_five_gates(
        "sword_midrange",
        ppo_ckpt,
        ckpt,
        GateConfig(
            legality_games=12,
            crn_pairs=2,
            crn_teacher_worlds=2,
            crn_teacher_beam=6,
            crn_teacher_reply=False,
            lethal_limit=20,
            tactical_limit=10,
            require_winrate_gain=False,
            require_tactical_gate=False,
        ),
    )
    assert rep.legality_errors == 0
    assert rep.lethal_pass_rate == 1.0
    assert rep.latency_ms_p95 < 600.0
    assert rep.passed is True
    assert rep.details["num_seeds"] == 2
    assert rep.details["games_per_arm"] == 4
    assert rep.details["verdict"] == "insufficient_evidence"
    assert len(rep.details["paired_results"]) == 2
    assert rep.details["config_fingerprint"]["eval_mode"] == "standard"


def test_benchmarks_lethal_100_and_tactical_120_integrity():
    import json

    lethal_path = REPO_ROOT / "data" / "benchmarks" / "lethal_100.json"
    tactical_path = REPO_ROOT / "data" / "benchmarks" / "tactical_120.json"
    assert lethal_path.is_file(), "lethal_100.json missing"
    assert tactical_path.is_file(), "tactical_120.json missing"

    lethal_data = json.loads(lethal_path.read_text(encoding="utf-8"))
    items = lethal_data["items"]
    assert len(items) == 100
    categories = {it["category"] for it in items}
    assert len(categories) >= 4

    t = swb_core.Teacher(worlds=1, beam=24, reply=False, threads=1, seed=1)
    for it in items:
        g = swb_core.live_build(json.dumps(it["live_spec"]))
        found, _bound, _hp = t.lethal_check(g, budget=10000)
        assert found, f"Lethal puzzle {it['id']} not solvable by Teacher!"

    tac_data = json.loads(tactical_path.read_text(encoding="utf-8"))
    tac_items = tac_data["items"]
    assert len(tac_items) == 120
    by_deck = {}
    for it in tac_items:
        by_deck[it["deck_id"]] = by_deck.get(it["deck_id"], 0) + 1
        assert it["q_gap"] >= 0.02
    assert by_deck == {"dragon_ramp": 40, "rune_experiment": 40, "sword_midrange": 40}

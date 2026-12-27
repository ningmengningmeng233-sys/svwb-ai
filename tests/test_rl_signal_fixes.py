"""工作包 B 单元测试（训练信号修复）：覆盖缺陷 #4、#5、#6、#7、#8、#9、#10。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from svwb_ai import swb_core
from svwb_ai.decks import DeckRegistry
from svwb_ai.rl.distill import (
    DistillConfig,
    _build_specialist_specs,
    _compute_arena_replay_loss,
    _filter_valid_games_batch,
    _load_arena_replay_dataset,
    _split_train_val_by_game,
    _train_distill_model,
    run_stage_a_distillation,
)
from svwb_ai.rl.model import ACTION_DIM, EntityActionNet, OBS_V3_BYTES, ORACLE_OBS_BYTES, safe_torch_load
from svwb_ai.rl.ppo_league import (
    PPOConfig,
    _RolloutTrajectoryTracker,
    _compute_bootstrap_values,
    _compute_gae,
    _select_bootstrap_head_values,
    run_stage_b_ppo_league,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = str(REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json")


@pytest.fixture(scope="module", autouse=True)
def _load_bundle():
    cards, rules, _ = swb_core.load_bundle(BUNDLE_PATH)
    assert cards >= 982
    assert rules > 0


def test_specialist_specs_seat_balance_6_first_6_second():
    """R-06：12 局专精样例中，目标卡组作为先手与后手严格各占 6 局（并用真实 swb_core.new_game 核对先手方）。"""
    reg = DeckRegistry.default()
    aces = reg.ace_decks()
    target = aces["sword_midrange"]
    opponents = [m for m in reg.meta_archetypes() if m.class_id != target.class_id][:4]
    assert len(opponents) >= 2

    specs = _build_specialist_specs(target, opponents, num_games=12, seed=42, seat_balance=True)
    assert len(specs) == 12

    target_first_count = 0
    target_second_count = 0
    for d0, c0, d1, c1, g_seed, first in specs:
        assert first in (0, 1)
        if c0 == target.class_id and d0 == list(target.cards):
            target_seat = 0
        elif c1 == target.class_id and d1 == list(target.cards):
            target_seat = 1
        else:
            pytest.fail("目标卡组未出现在对局 spec 中")

        # 同时核对 Rust 引擎开局先手座位（跳过换牌后或检查首回合 active_player）
        g = swb_core.new_game(d0, c0, d1, c1, g_seed, first)
        info = swb_core.summary(g)
        assert int(info["active"]) == int(first)
        if target_seat == first:
            target_first_count += 1
        else:
            target_second_count += 1

    assert target_first_count == 6
    assert target_second_count == 6


def test_ppo_bootstrap_opponent_perspective_sign_flip():
    """T-07 / R-07：单步零奖励、旧值 0、gamma=0.99、对手视角值 +0.4 时，学习方回报严格为 -0.396。"""
    raw_decider_val = np.array([0.4, 0.4], dtype=np.float32)
    # 环境 0 末态轮到对手 (dp=1 != learner_seat=0) -> 取反为 -0.4；环境 1 轮到学习方 (dp=1 == learner_seat=1) -> +0.4
    current_dp = np.array([1, 1], dtype=np.uint8)
    learner_seats = np.array([0, 1], dtype=np.uint8)

    boot = _compute_bootstrap_values(raw_decider_val, current_dp, learner_seats)
    assert np.isclose(boot[0], -0.4, atol=1e-6)
    assert np.isclose(boot[1], 0.4, atol=1e-6)

    adv_opp_turn, ret_opp_turn = _compute_gae(
        rewards=np.array([0.0], dtype=np.float32),
        values=np.array([0.0], dtype=np.float32),
        dones=np.array([False], dtype=np.bool_),
        gamma=0.99,
        gae_lambda=0.95,
        bootstrap_value=float(boot[0]),
    )
    assert np.isclose(adv_opp_turn[0], -0.396, atol=1e-6)
    assert np.isclose(ret_opp_turn[0], -0.396, atol=1e-6)


def test_ppo_cross_update_terminal_reward_and_reconfigure_only_on_done():
    """T-08 / R-08 / T-28：跨更新由对手动作终局时，真实终局奖励准确归属一次、不丢弃、不重复，且 env_opp_obs 跨轮完整保留。"""
    tracker = _RolloutTrajectoryTracker(
        n_envs=2,
        learner_seats=np.array([0, 1], dtype=np.uint8),
        gamma=0.99,
    )
    dummy_obs = np.zeros(OBS_V3_BYTES, dtype=np.uint8)
    dummy_ora = np.zeros(ORACLE_OBS_BYTES, dtype=np.uint8)
    dummy_mask = np.ones(ACTION_DIM, dtype=np.bool_)

    # === Update 1 ===
    # Step 0: env 0 由学习方(seat 0)行动，步进后未终局，轮到对手(dp=1)；env 1 由对手(seat 0)行动，未终局
    tracker.start_update()
    tracker.record_learner_step(0, dummy_obs + 1, dummy_ora, dummy_mask, act=3, logp=-0.5, val=0.1)
    tracker.record_opponent_step(1, dummy_obs + 10)
    clean_dones_0, err_0 = tracker.process_step_outcome(
        prev_dp=np.array([0, 0], dtype=np.uint8),
        rew_buf=np.array([0.0, 0.0], dtype=np.float32),
        done_buf=np.array([0, 0], dtype=np.uint8),
        current_dp=np.array([1, 0], dtype=np.uint8),
        step_errors=[0, 0],
    )
    assert clean_dones_0 == [] and err_0 == []

    # Step 1 (Update 1 末步): env 0 对手进行了中间一步但仍未结束回合(dp=1, done=0)
    tracker.record_opponent_step(0, dummy_obs + 20)
    tracker.record_opponent_step(1, dummy_obs + 11)
    clean_dones_1, _ = tracker.process_step_outcome(
        prev_dp=np.array([1, 0], dtype=np.uint8),
        rew_buf=np.array([0.0, 0.0], dtype=np.float32),
        done_buf=np.array([0, 0], dtype=np.uint8),
        current_dp=np.array([1, 0], dtype=np.uint8),
        step_errors=[0, 0],
    )
    # 未终局槽位 clean_dones 为空 -> 外层绝不会重配任何未完对局！
    assert clean_dones_1 == []

    # Update 1 结算（非末轮 flush_pending=False）：env 0 的学习方末步仍在等待对手回合结果，暂不进入本轮优化器
    tracker.finalize_rollout(
        current_dp=np.array([1, 0], dtype=np.uint8),
        eval_decider_values=lambda idx: np.zeros(len(idx), dtype=np.float32),
        flush_pending=False,
    )
    assert len(tracker.env_obs[0]) == 0
    assert tracker.pending_learner[0] is not None
    assert len(tracker.env_opp_obs[0]) == 1  # Update 1 的对手观测被跨轮保留

    # === Update 2 ===
    # Step 0: env 0 由对手(prev_dp=1)打出斩杀 (raw_rew=+1.0 -> seat 1 赢, seat 0 学习方输 -> r_learner = -0.5)！
    tracker.start_update()
    tracker.record_opponent_step(0, dummy_obs + 21)
    clean_dones_u2, _ = tracker.process_step_outcome(
        prev_dp=np.array([1, 0], dtype=np.uint8),
        rew_buf=np.array([1.0, 0.0], dtype=np.float32),
        done_buf=np.array([1, 0], dtype=np.uint8),
        current_dp=np.array([0, 0], dtype=np.uint8),  # auto-reset 后新局 dp 变回 0
        step_errors=[0, 0],
    )
    # 仅 env 0 终局，返回 [(0, -1.0)] 触发终局单槽位重配；env 1 仍未完局不被重配！
    assert clean_dones_u2 == [(0, -1.0)]

    # 验证学习方暂存的那一步此刻在 Update 2 中精确结算 1 次，拿到真实终局奖励 -0.5 且 done=True！
    assert tracker.pending_learner[0] is None
    assert len(tracker.env_obs[0]) == 1
    assert tracker.env_act[0] == [3]
    assert tracker.env_rew[0] == [pytest.approx(-0.5)]
    assert tracker.env_done[0] == [True]

    # 验证跨 Update 1 + Update 2 的两步对手观测完整衔接，按总长度 2 计算零和折扣回报 (+0.99*0.5, +0.5)
    assert len(tracker.opp_done_obs) == 2
    assert tracker.opp_done_ret == [pytest.approx(0.99 * 0.5), pytest.approx(0.5)]


def test_engine_error_samples_excluded_in_distill_and_ppo():
    """R-09：蒸馏按 game 剔除错误/截断对局全部行并记录统计；PPO 剔除报错在途轨迹使 0 条错误样本进入优化器。"""
    # 1. 蒸馏错误/截断局整局剔除
    rng = np.random.default_rng(7)
    raw_batch = {
        "n": 9,
        "obs_v3": rng.integers(0, 10, size=(9, OBS_V3_BYTES), dtype=np.uint8),
        "oracle": rng.integers(0, 10, size=(9, ORACLE_OBS_BYTES), dtype=np.uint8),
        "mask": np.ones((9, ACTION_DIM), dtype=np.uint8),
        "q": np.zeros((9, ACTION_DIM), dtype=np.float32),
        "action": np.zeros(9, dtype=np.uint8),
        "outcome": np.array([1, 1, 1, 0, 0, 0, -1, -1, -1], dtype=np.int8),
        "value": np.zeros(9, dtype=np.float32),
        "turn": np.ones(9, dtype=np.uint8),
        "seat": np.zeros(9, dtype=np.uint8),
        "game": np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.uint32),
        "teacher": np.zeros(9, dtype=np.uint8),
        "results": [
            (0, False, 10, None),               # game 0: 正常完赛（保留 3 行）
            (-1, False, 4, "step 5: Illegal"),  # game 1: 引擎报错（剔除 3 行）
            (-1, True, 80, None),               # game 2: 异常截断（剔除 3 行）
        ],
    }
    filtered, stats = _filter_valid_games_batch(raw_batch)
    assert filtered["n"] == 3
    assert np.array_equal(filtered["game"], np.array([0, 0, 0], dtype=np.uint32))
    assert stats["dropped_games"] == 2
    assert stats["dropped_error_games"] == 1
    assert stats["dropped_truncated_games"] == 1
    assert stats["dropped_rows"] == 6
    assert stats["kept_rows"] == 3

    # 2. PPO 报错对局 0 条进入优化器（且不连累同槽位之前已正常完结的旧局）
    tracker = _RolloutTrajectoryTracker(n_envs=1, learner_seats=np.array([0], dtype=np.uint8), gamma=0.99)
    obs = np.zeros(OBS_V3_BYTES, dtype=np.uint8)
    ora = np.zeros(ORACLE_OBS_BYTES, dtype=np.uint8)
    mask = np.ones(ACTION_DIM, dtype=np.bool_)

    # 第 1 局正常打完（1 步斩杀，保留）
    tracker.record_learner_step(0, obs + 1, ora, mask, act=1, logp=-0.2, val=0.2)
    tracker.process_step_outcome(
        prev_dp=np.array([0], dtype=np.uint8),
        rew_buf=np.array([1.0], dtype=np.float32),
        done_buf=np.array([1], dtype=np.uint8),
        current_dp=np.array([0], dtype=np.uint8),
        step_errors=[0],
    )
    assert len(tracker.env_obs[0]) == 1

    # 第 2 局走了 2 步学习方动作 + 1 步对手动作后发生引擎错误 (step_errors=[2])
    tracker.record_learner_step(0, obs + 99, ora, mask, act=2, logp=-0.3, val=0.0)
    tracker.process_step_outcome(
        prev_dp=np.array([0], dtype=np.uint8),
        rew_buf=np.array([0.0], dtype=np.float32),
        done_buf=np.array([0], dtype=np.uint8),
        current_dp=np.array([0], dtype=np.uint8),
        step_errors=[0],
    )
    tracker.record_learner_step(0, obs + 100, ora, mask, act=4, logp=-0.3, val=0.0)
    tracker.record_opponent_step(0, obs + 101)
    clean_dones, err_envs = tracker.process_step_outcome(
        prev_dp=np.array([1], dtype=np.uint8),
        rew_buf=np.array([0.0], dtype=np.float32),
        done_buf=np.array([1], dtype=np.uint8),
        current_dp=np.array([0], dtype=np.uint8),
        step_errors=b"\x02",  # PyO3 Vec<u8> 在 Python 端返回 bytes
    )
    assert clean_dones == []
    assert err_envs == [0]
    assert tracker.error_episodes == 1
    assert tracker.error_dropped_steps == 2
    # 第 2 局的 2 条错误样本全部被清除（0 条残留），仅剩第 1 局正常完赛的那 1 条
    assert len(tracker.env_obs[0]) == 1
    assert int(tracker.env_obs[0][0][0]) == 1
    assert tracker.pending_learner[0] is None
    assert tracker.env_opp_obs[0] == []


def test_distill_val_split_grouped_by_game_no_leakage():
    """R-10：验证集按 game_id 分组切分，同一局的任何行绝不跨训练/验证集；单局极小样例平滑兜底。"""
    game_ids = np.repeat(np.arange(20, dtype=np.int64), 15)  # 20 局 × 每局 15 行 = 300 行
    train_idx, val_idx, val_games = _split_train_val_by_game(len(game_ids), game_ids, val_ratio=0.10, seed=42)

    train_games_set = set(game_ids[train_idx].tolist())
    val_games_set = set(game_ids[val_idx].tolist())
    assert len(val_games_set) == 2
    assert val_games == sorted(val_games_set)
    assert train_games_set.isdisjoint(val_games_set), "同一 game_id 不得同时出现在训练集与验证集"
    assert len(train_idx) + len(val_idx) == len(game_ids)

    # 单局极小样例兜底兼容
    single_game = np.zeros(10, dtype=np.int64)
    tr_1, va_1, vg_1 = _split_train_val_by_game(10, single_game, val_ratio=0.2, seed=42)
    assert vg_1 == []
    assert len(tr_1) == 8 and len(va_1) == 2


def test_replay_branch_disables_oracle_loss_zero_dark_zone_sensitivity(tmp_path):
    """R-12：复盘样本标记 is_replay=True / oracle_loss_mask=0，修改同一公开帧暗区 oracle 输入时损失变化量严格为 0。"""
    rng = np.random.default_rng(1234)
    n = 8
    obs = rng.integers(0, 30, size=(n, OBS_V3_BYTES), dtype=np.uint8)
    ora_a = np.zeros((n, ORACLE_OBS_BYTES), dtype=np.uint8)
    ora_b = np.full((n, ORACLE_OBS_BYTES), 251, dtype=np.uint8)  # 完全篡改全部暗手/暗牌库/牌顶字节
    mask = np.zeros((n, ACTION_DIM), dtype=np.bool_)
    mask[:, :4] = True
    action = np.ones(n, dtype=np.int16)
    outcome = np.ones(n, dtype=np.float32)
    actor_class = np.full(n, 3, dtype=np.uint8)
    actor_rating = np.full(n, 1800, dtype=np.int16)

    npz_p = tmp_path / "replays.npz"
    np.savez(
        npz_p,
        obs_v3=obs,
        oracle=ora_a,
        mask=mask,
        action=action,
        outcome=outcome,
        actor_class=actor_class,
        actor_rating=actor_rating,
    )
    loaded = _load_arena_replay_dataset(npz_p, min_rating=1550, filter_class=3)
    assert loaded is not None
    assert np.all(loaded["is_replay"])
    assert np.all(loaded["oracle_loss_mask"] == 0.0)

    torch.manual_seed(2026)
    net = EntityActionNet(vocab_size=1024, d_model=48, n_layers=1, nhead=4)
    net.eval()
    cfg = DistillConfig(value_weight=1.0, oracle_weight=2.5)

    obs_t = torch.from_numpy(obs)
    mask_t = torch.from_numpy(mask)
    act_t = torch.from_numpy(action.astype(np.int64))
    val_t = torch.from_numpy(outcome * 0.5)

    loss_a = _compute_arena_replay_loss(net, obs_t, torch.from_numpy(ora_a), mask_t, act_t, val_t, cfg)
    loss_b = _compute_arena_replay_loss(net, obs_t, torch.from_numpy(ora_b), mask_t, act_t, val_t, cfg)
    assert float((loss_a - loss_b).abs().item()) == 0.0

    # 且反向传播后特权 Oracle 头参数梯度严格为 None / 0
    net.zero_grad(set_to_none=True)
    loss_b.backward()
    for p in net.oracle_head.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0


def test_mulligan_keep_cost_configurable_and_fingerprinted(tmp_path, monkeypatch):
    """AUDIT C4：DistillConfig.mulligan_keep_cost 默认值为 3，正确传入 Teacher 并写入 checkpoint extra 指纹。"""
    assert DistillConfig().mulligan_keep_cost == 3

    captured_mulligan: list[int] = []
    orig_teacher = swb_core.Teacher

    def _spy_teacher(*args, **kwargs):
        captured_mulligan.append(int(kwargs.get("mulligan_keep_cost", 999)))
        return orig_teacher(*args, **kwargs)

    monkeypatch.setattr(swb_core, "Teacher", _spy_teacher)

    spar_pt = tmp_path / "spar_ready.pt"
    EntityActionNet(vocab_size=1024, d_model=48, n_layers=1, nhead=4).save_checkpoint(spar_pt)

    stage_a_pt, _ = run_stage_a_distillation(
        "sword_midrange",
        DistillConfig(
            games=2,
            sparring_games=0,
            sparring_ckpt=spar_pt,
            epochs=1,
            batch_size=8,
            out_dir=tmp_path / "mull_out",
            threads=1,
            worlds=1,
            beam=4,
            reply=False,
            d_model=48,
            n_layers=1,
            nhead=4,
            amp=False,
            device="cpu",
            mulligan_keep_cost=2,
        ),
    )
    assert captured_mulligan == [2]
    payload = safe_torch_load(stage_a_pt)
    assert payload["extra"]["mulligan_keep_cost"] == 2
    assert payload["extra"]["seat_balance"] is True


def test_specialist_specs_even_extras_and_first_pass_opponents_seat_balanced():
    """[B-04] 传入 2 个副卡组（偶数个）生成 12 局，主卡组、每个副卡组与首轮对手均严格先后手平衡。"""
    reg = DeckRegistry.default()
    aces = reg.ace_decks()
    target = aces["sword_midrange"]
    all_metas = reg.meta_archetypes()
    # 挑选 2 个不同主卡组的副卡组 + 4 个互不相同的对手卡组
    extras = [m for m in all_metas if m.cards != target.cards][:2]
    assert len(extras) == 2
    extra_cards_set = {tuple(e.cards) for e in extras}
    opponents = [m for m in all_metas if m.cards != target.cards and tuple(m.cards) not in extra_cards_set][:4]
    assert len(opponents) == 4

    # 12 局（6 对）：primary_weight=0.35 让主卡组与 2 个副卡组均有配对出场，验证零极化且严格先后手平衡
    specs = _build_specialist_specs(
        target,
        opponents,
        num_games=12,
        seed=42,
        extra_targets=extras,
        primary_weight=0.35,
        seat_balance=True,
    )
    assert len(specs) == 12

    target_by_cards = {
        tuple(target.cards): "primary",
        tuple(extras[0].cards): "extra_0",
        tuple(extras[1].cards): "extra_1",
    }
    opp_by_cards = {tuple(o.cards): idx for idx, o in enumerate(opponents)}

    deck_counts = {name: [0, 0] for name in ("primary", "extra_0", "extra_1")}  # [first, second]
    opp_counts = {idx: [0, 0] for idx in range(len(opponents))}  # [target_first, target_second]

    for d0, _c0, d1, _c1, _g_seed, first in specs:
        assert first == 0
        t0 = tuple(d0)
        t1 = tuple(d1)
        if t0 in target_by_cards:
            deck_counts[target_by_cards[t0]][0] += 1
            opp_counts[opp_by_cards[t1]][0] += 1
        elif t1 in target_by_cards:
            deck_counts[target_by_cards[t1]][1] += 1
            opp_counts[opp_by_cards[t0]][1] += 1
        else:
            pytest.fail("对局中未识别到目标或副卡组")

    # 主卡组和 2 个副卡组均必须出场且先后手严格相等（绝不 100%/0% 极化）
    for name, (cnt_first, cnt_second) in deck_counts.items():
        assert cnt_first == cnt_second, f"{name} 先后手失衡: first={cnt_first}, second={cnt_second}"
        assert cnt_first > 0, f"{name} 未在 12 局中出场"

    # 前 4 对首轮遍历 4 个对手，每个对手均兼顾目标先手与后手
    for opp_idx, (t_first, t_second) in opp_counts.items():
        assert t_first == t_second and t_first >= 1, f"对手 {opp_idx} 先后手失衡: {t_first} vs {t_second}"


def test_ppo_bootstrap_uses_public_value_head_on_opponent_turn_slots(tmp_path, monkeypatch):
    """[B-07] PPO bootstrap 在学习方回合槽位取 oracle_value，在对手回合槽位取受 opp_v_loss 监督的公开 value 头。"""
    oracle_v = torch.tensor([0.35, -0.40, 0.20, -0.15], dtype=torch.float32)
    public_v = torch.tensor([-0.10, 0.25, -0.30, 0.45], dtype=torch.float32)
    current_dp = np.array([0, 1, 1, 0], dtype=np.uint8)
    learner_seats = np.array([0, 0, 1, 1], dtype=np.uint8)
    # 槽位 0(dp==seat==0) -> oracle +0.35；槽位 1(dp=1!=0) -> public +0.25
    # 槽位 2(dp==seat==1) -> oracle +0.20；槽位 3(dp=0!=1) -> public +0.45
    selected = _select_bootstrap_head_values(oracle_v, public_v, current_dp, learner_seats)
    assert np.allclose(selected, np.array([0.35, 0.25, 0.20, 0.45], dtype=np.float32), atol=1e-6)

    # 随后经 _compute_bootstrap_values 对对手回合槽位取反折回学习方视角
    boot = _compute_bootstrap_values(selected, current_dp, learner_seats)
    assert np.allclose(boot, np.array([0.35, -0.25, 0.20, -0.45], dtype=np.float32), atol=1e-6)

    # 端到端验证 run_stage_b_ppo_league 末轮 flush_pending=True 实际调用 _select_bootstrap_head_values
    from svwb_ai.rl import ppo_league as ppo_mod

    select_calls: list[tuple[np.ndarray, np.ndarray]] = []
    orig_select = ppo_mod._select_bootstrap_head_values

    def _spy_select(o_v, p_v, dp, seats):
        select_calls.append((np.array(dp, copy=True), np.array(seats, copy=True)))
        return orig_select(o_v, p_v, dp, seats)

    monkeypatch.setattr(ppo_mod, "_select_bootstrap_head_values", _spy_select)

    net = EntityActionNet(vocab_size=1024, d_model=48, n_layers=1, nhead=4)
    init_pt = tmp_path / "b07_init.pt"
    spar_pt = tmp_path / "b07_spar.pt"
    net.save_checkpoint(init_pt)
    net.save_checkpoint(spar_pt)

    out_pt = run_stage_b_ppo_league(
        "sword_midrange",
        init_ckpt=init_pt,
        sparring_ckpt=spar_pt,
        cfg=PPOConfig(
            num_envs=4,
            rollout_steps=6,
            total_updates=1,
            minibatch_size=8,
            ppo_epochs=1,
            threads=2,
            device="cpu",
            amp=False,
            out_dir=tmp_path / "b07_out",
            save_onnx=False,
        ),
    )
    assert out_pt.is_file()
    assert len(select_calls) >= 1, "末轮 flush_pending=True 必须经过 _select_bootstrap_head_values"

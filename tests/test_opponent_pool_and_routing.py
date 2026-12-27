"""Task 2 TDD 测试：赛制隔离对手池、双陪练网隔离打包、Colab CLI 透传与新 S11 王牌路由。"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest

from svwb_ai import train_deck
from svwb_ai.brain.router import BrainRouter
from svwb_ai.colab_pipeline import remote_worker
from svwb_ai.colab_pipeline.orchestrator import build_colab_job_config, extract_colab_output_bundle
from svwb_ai.decks.registry import (
    DeckRegistry,
    DeckSpec,
    _UNLIMITED_T0_SPELLBOOST_IDS,
)
from svwb_ai.rl.distill import DistillConfig
from svwb_ai.rl.gates import GateConfig, GateReport
from svwb_ai.rl.model import EntityActionNet
from svwb_ai.rl.ppo_league import PPOConfig


def test_filter_opponents_all_rotation_unlimited_and_invalid() -> None:
    reg = DeckRegistry.default()

    # 1. "all" 与 meta_archetypes() 100% 一致
    all_opps = reg.filter_opponents("all")
    assert [d.id for d in all_opps] == [d.id for d in reg.meta_archetypes()]

    # 2. 非法 pool 抛出 ValueError
    with pytest.raises(ValueError):
        reg.filter_opponents("invalid_pool")

    # 3. "rotation_s11": 严格白名单，0 混入无限 T0 增幅或退环境卡组
    rot_opps = reg.filter_opponents("rotation_s11")
    assert len(rot_opps) > 0
    rot_ids = [d.id for d in rot_opps]
    assert len(rot_ids) == len(set(rot_ids))  # 去重
    assert "u_rune_sylva_spell_s11" in rot_ids
    assert any(did.startswith("arena_s11_") for did in rot_ids)
    assert "u_rune_atao_spellboost_s11" not in rot_ids
    assert "u_rune_pure_spellboost_s11" not in rot_ids
    assert "u_rune_water_dragon_sb_s11" not in rot_ids
    assert all(
        did.startswith(("arena_s11_", "r_")) or did == "u_rune_sylva_spell_s11"
        for did in rot_ids
    )

    # 4. "unlimited": 严格排除所有 arena_s11_* / r_* / u_rune_sylva_spell_s11
    unl_opps = reg.filter_opponents("unlimited")
    assert len(unl_opps) >= 25
    assert len(unl_opps) % 25 == 0
    unl_ids = [d.id for d in unl_opps]
    assert not any(
        did.startswith(("arena_s11_", "r_")) or did == "u_rune_sylva_spell_s11"
        for did in unl_ids
    )

    # CRN 分层核验：前 25 格及每个 25 格块中均恰含 8 个 T0 增幅（32%）且覆盖其余 6 职业
    t0_set = set(_UNLIMITED_T0_SPELLBOOST_IDS)
    first_25 = unl_opps[:25]
    t0_in_25 = [d for d in first_25 if d.id in t0_set]
    assert len(t0_in_25) == 8
    non_t0_classes = {d.class_id for d in first_25 if d.id not in t0_set}
    assert {1, 2, 4, 5, 6, 7}.issubset(non_t0_classes)

    # 任意后续 25 格切片（含循环取模）同样保持精确 8/25 分层比例
    for offset in range(0, len(unl_opps), 25):
        chunk = unl_opps[offset : offset + 25]
        assert sum(1 for d in chunk if d.id in t0_set) == 8


def test_filter_opponents_rotation_includes_r_prefix_and_raises_when_empty() -> None:
    base = DeckRegistry.default()
    sample_cards = base.ace_decks()["dragon_ramp"].cards
    aces = dict(base.ace_decks())
    aces["r_portal_orchis_s11"] = DeckSpec(
        id="r_portal_orchis_s11",
        name="超越者 · S11 人偶",
        class_id=7,
        cards=sample_cards,
    )
    reg_with_r = DeckRegistry(aces=aces, metas=base.meta_archetypes())
    rot_ids = [d.id for d in reg_with_r.filter_opponents("rotation_s11")]
    unl_ids = [d.id for d in reg_with_r.filter_opponents("unlimited")]
    assert "r_portal_orchis_s11" in rot_ids
    assert "r_portal_orchis_s11" not in unl_ids

    empty_rot_reg = DeckRegistry(
        aces={"dragon_ramp": base.ace_decks()["dragon_ramp"]},
        metas=[m for m in base.meta_archetypes() if not m.id.startswith("arena_s11_")],
    )
    with pytest.raises(RuntimeError):
        empty_rot_reg.filter_opponents("rotation_s11")


def test_rl_configs_default_opponent_pool_backward_compatible() -> None:
    d_cfg = DistillConfig()
    p_cfg = PPOConfig()
    g_cfg = GateConfig()
    assert d_cfg.opponent_pool == "all"
    assert p_cfg.opponent_pool == "all"
    assert g_cfg.opponent_pool == "all"
    assert g_cfg.max_inference_ms == 600.0

    assert DistillConfig(opponent_pool="rotation_s11").opponent_pool == "rotation_s11"
    assert PPOConfig(opponent_pool="unlimited").opponent_pool == "unlimited"
    assert GateConfig(opponent_pool="rotation_s11").opponent_pool == "rotation_s11"


def test_colab_job_config_and_cli_wire_opponent_pool_and_sparring_ckpt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. 默认值保持向后兼容
    cfg_default = build_colab_job_config(["u_rune_sylva_spell_s11"], preset="fast")
    assert cfg_default["opponent_pool"] == "all"
    assert cfg_default["sparring_ckpt"] is None
    assert "--opponent-pool" not in cfg_default["remote_command"]
    assert "--sparring-ckpt" not in cfg_default["remote_command"]

    # 2. 显式传入 rotation_s11 与隔离陪练网路径
    cfg_rot = build_colab_job_config(
        ["u_rune_sylva_spell_s11"],
        preset="full",
        opponent_pool="rotation_s11",
        sparring_ckpt="models/sparring_net_rotation_s11/model.pt",
    )
    assert cfg_rot["opponent_pool"] == "rotation_s11"
    assert cfg_rot["sparring_ckpt"] == "models/sparring_net_rotation_s11/model.pt"
    assert "--opponent-pool rotation_s11" in cfg_rot["remote_command"]
    assert "--sparring-ckpt models/sparring_net_rotation_s11/model.pt" in cfg_rot["remote_command"]

    with pytest.raises(ValueError):
        build_colab_job_config(["u_rune_sylva_spell_s11"], opponent_pool="bad_pool")

    # 3. train_deck CLI 端到端透传
    out_cfg = tmp_path / "job_rot.json"
    rc_td = train_deck.main(
        [
            "--deck",
            "u_rune_sylva_spell_s11",
            "--preset",
            "fast",
            "--opponent-pool",
            "rotation_s11",
            "--sparring-ckpt",
            "models/sparring_net_rotation_s11/model.pt",
            "--out-config",
            str(out_cfg),
        ]
    )
    assert rc_td == 0
    saved = json.loads(out_cfg.read_text(encoding="utf-8"))
    assert saved["opponent_pool"] == "rotation_s11"
    assert saved["sparring_ckpt"] == "models/sparring_net_rotation_s11/model.pt"
    assert "--opponent-pool rotation_s11" in saved["remote_command"]
    assert "--sparring-ckpt models/sparring_net_rotation_s11/model.pt" in saved["remote_command"]

    # 4. remote_worker CLI 解析并透传到 run_remote_training
    captured: dict[str, object] = {}

    def _fake_run(**kwargs):
        captured.update(kwargs)
        return {
            "u_rune_sylva_spell_s11": GateReport(
                deck_id="u_rune_sylva_spell_s11",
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

    monkeypatch.setattr(remote_worker, "run_remote_training", _fake_run)
    rc_rw = remote_worker.main(
        [
            "--decks",
            "u_rune_sylva_spell_s11",
            "--skip-build",
            "--opponent-pool",
            "unlimited",
            "--sparring-ckpt",
            "models/sparring_net_rotation_s11/model.pt",
        ]
    )
    assert rc_rw == 0
    assert captured["opponent_pool"] == "unlimited"
    assert captured["sparring_ckpt"] == "models/sparring_net_rotation_s11/model.pt"


def test_package_outputs_isolates_custom_sparring_ckpt(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    models_dir = root / "models"

    # 同时存在默认 sparring_net 与指定 S11 隔离陪练网
    default_spar = models_dir / "sparring_net" / "model.pt"
    default_spar.parent.mkdir(parents=True)
    default_spar.write_bytes(b"OLD_UNLIMITED_SPARRING")

    rot_spar = models_dir / "sparring_net_rotation_s11" / "model.pt"
    rot_spar.parent.mkdir(parents=True)
    rot_spar.write_bytes(b"NEW_ROTATION_S11_SPARRING")

    deck_dir = models_dir / "r_portal_orchis_s11"
    deck_dir.mkdir(parents=True)
    (deck_dir / "model.pt").write_bytes(b"pt")
    (deck_dir / "model.onnx").write_bytes(b"onnx")
    (deck_dir / "eval_report.json").write_text(json.dumps({"passed": True}), encoding="utf-8")

    out_tar = tmp_path / "svwb_out.tar.gz"
    remote_worker._package_outputs(
        models_dir,
        ["r_portal_orchis_s11"],
        out_tar,
        sparring_pt=rot_spar,
        repo_root=root,
    )

    with tarfile.open(out_tar, "r:gz") as tf:
        names = set(tf.getnames())

    assert "models/sparring_net_rotation_s11/model.pt" in names
    assert "models/sparring_net/model.pt" not in names
    assert "models/r_portal_orchis_s11/model.pt" in names
    assert "models/r_portal_orchis_s11/model.onnx" in names
    assert "models/r_portal_orchis_s11/eval_report.json" in names

    # 验证解压至已有 models/sparring_net/model.pt 的目录时绝不覆盖原无限陪练网
    dest = tmp_path / "extract_dest"
    existing_unl = dest / "models" / "sparring_net" / "model.pt"
    existing_unl.parent.mkdir(parents=True)
    existing_unl.write_bytes(b"KEEP_EXISTING_UNLIMITED")

    extract_colab_output_bundle(out_tar, dest)
    assert existing_unl.read_bytes() == b"KEEP_EXISTING_UNLIMITED"
    assert (dest / "models" / "sparring_net_rotation_s11" / "model.pt").read_bytes() == b"NEW_ROTATION_S11_SPARRING"


def test_brain_router_supports_new_s11_ace_decks_and_gate_fallback(tmp_path: Path) -> None:
    base = DeckRegistry.default()
    metas_by_id = {m.id: m for m in base.meta_archetypes()}
    aces = dict(base.ace_decks())

    # 模拟 Task 3 即将注册的新 S11 王牌卡组（涵盖指定 r_*_s11 与无限快攻 u_*_aggro_s11）
    new_specs = {
        "r_portal_orchis_s11": DeckSpec(
            id="r_portal_orchis_s11",
            name="超越者 · S11 人偶",
            class_id=7,
            cards=list(metas_by_id["portal_pure_puppet"].cards),
        ),
        "u_forest_aggro_s11": DeckSpec(
            id="u_forest_aggro_s11",
            name="精灵 · S11 无限快攻妖",
            class_id=1,
            cards=list(metas_by_id["forest_fairy_tempo"].cards),
        ),
        "u_nightmare_aggro_s11": DeckSpec(
            id="u_nightmare_aggro_s11",
            name="梦魇 · S11 无限快攻鬼",
            class_id=5,
            cards=list(metas_by_id["abyss_aggro_bat"].cards),
        ),
    }
    aces.update(new_specs)
    reg = DeckRegistry(aces=aces, metas=base.meta_archetypes())

    models_dir = tmp_path / "models"
    dummy_net = EntityActionNet(vocab_size=1024, d_model=64, n_layers=1, nhead=4)

    # 1. 未训练时 -> 全部平滑降级为 pure_search（Pure Teacher）
    router_empty = BrainRouter(registry=reg, models_dir=models_dir, threads=1)
    for did, spec in new_specs.items():
        routed, srv = router_empty._resolve_model(spec.class_id, spec.cards)
        assert routed in ("pure_search", "heuristic_teacher_fallback"), f"{did} unexpectedly routed to {routed}"
        assert routed == "pure_search"
        assert srv is None

    # 2. passed=False 时 -> 绝不挂载 NetServer，实际执行者必须标注为 pure_search 且记录门禁失败原因
    fail_dir = models_dir / "u_nightmare_aggro_s11"
    fail_dir.mkdir(parents=True)
    dummy_net.save_checkpoint(fail_dir / "model.pt")
    (fail_dir / "eval_report.json").write_text(
        json.dumps({"deck_id": "u_nightmare_aggro_s11", "passed": False}),
        encoding="utf-8",
    )

    # 3. passed=True 时 -> 精准命中并成功挂载 NetServer
    for pass_id in ("r_portal_orchis_s11", "u_forest_aggro_s11"):
        p_dir = models_dir / pass_id
        p_dir.mkdir(parents=True)
        dummy_net.save_checkpoint(p_dir / "model.pt")
        (p_dir / "eval_report.json").write_text(
            json.dumps({"deck_id": pass_id, "passed": True}),
            encoding="utf-8",
        )

    router_loaded = BrainRouter(registry=reg, models_dir=models_dir, threads=1)

    route_fail_res, srv_fail = router_loaded._resolve_route(
        new_specs["u_nightmare_aggro_s11"].class_id,
        new_specs["u_nightmare_aggro_s11"].cards,
    )
    assert srv_fail is None
    assert route_fail_res.routed_model == "pure_search"
    assert route_fail_res.candidate_model == "u_nightmare_aggro_s11"
    assert "gate_failed:u_nightmare_aggro_s11" in route_fail_res.fallback_reason

    routed_fail, srv_fail2 = router_loaded._resolve_model(
        new_specs["u_nightmare_aggro_s11"].class_id,
        new_specs["u_nightmare_aggro_s11"].cards,
    )
    assert routed_fail == "pure_search"
    assert srv_fail2 is None

    for pass_id in ("r_portal_orchis_s11", "u_forest_aggro_s11"):
        spec = new_specs[pass_id]
        routed_ok, srv_ok = router_loaded._resolve_model(spec.class_id, spec.cards)
        assert routed_ok == pass_id
        assert srv_ok is not None

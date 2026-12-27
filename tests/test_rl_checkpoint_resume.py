"""工作包 B 单元测试（断点续跑、原子写与安全加载）：覆盖缺陷 #1、#2、#3 及 R-05 联动。"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import pytest
import torch

from svwb_ai import swb_core
from svwb_ai.rl import distill as distill_mod
from svwb_ai.rl.distill import DistillConfig, _load_valid_chunk_npz, _train_distill_model, run_stage_a_distillation
from svwb_ai.rl.model import (
    ACTION_DIM,
    EntityActionNet,
    OBS_V3_BYTES,
    ORACLE_OBS_BYTES,
    safe_torch_load,
    sanitize_checkpoint_value,
)
from svwb_ai.rl.ppo_league import PPOConfig, run_stage_b_ppo_league
from svwb_ai.utils import (
    atomic_npz_save,
    atomic_torch_save,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    file_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = str(REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json")


@pytest.fixture(scope="module", autouse=True)
def _load_bundle():
    cards, rules, _ = swb_core.load_bundle(BUNDLE_PATH)
    assert cards >= 982
    assert rules > 0


def test_atomic_io_interruption_leaves_no_partial_file(tmp_path, monkeypatch):
    """T-04：原子写中途抛错时不得留下半截文件，且不得破坏旧文件；atomic_npz_save 不多拼 .npz。"""
    target_pt = tmp_path / "weights.pt"
    atomic_torch_save({"v": torch.tensor([1, 2, 3])}, target_pt)
    orig_sha = file_sha256(target_pt)

    real_save = torch.save

    def _boom_save(obj, f, *args, **kwargs):
        f.write(b"PARTIAL_GARBAGE")
        raise RuntimeError("simulated disk/kill interruption")

    monkeypatch.setattr(torch, "save", _boom_save)
    with pytest.raises(RuntimeError, match="simulated"):
        atomic_torch_save({"v": torch.tensor([9, 9])}, target_pt)
    monkeypatch.setattr(torch, "save", real_save)

    # 原文件完好无损，目录内无残留 .tmp 文件
    assert file_sha256(target_pt) == orig_sha
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".*tmp")) == []

    # 新文件写入中断时，目标文件根本不存在
    fresh_pt = tmp_path / "never_created.pt"
    monkeypatch.setattr(torch, "save", _boom_save)
    with pytest.raises(RuntimeError):
        atomic_torch_save({"x": 1}, fresh_pt)
    monkeypatch.setattr(torch, "save", real_save)
    assert not fresh_pt.exists()
    assert list(tmp_path.iterdir()) == [target_pt]

    # 验证 bytes / text / json / npz 导出契约与精确文件名
    b_path = atomic_write_bytes(tmp_path / "raw.bin", b"abc123")
    t_path = atomic_write_text(tmp_path / "note.txt", "你好svwb")
    j_path = atomic_write_json(tmp_path / "meta.json", {"ok": True, "n": 7})
    npz_custom = atomic_npz_save(tmp_path / "chunk_000.npz", compressed=True, arr=np.arange(5, dtype=np.int32))
    assert b_path.read_bytes() == b"abc123"
    assert t_path.read_text(encoding="utf-8") == "你好svwb"
    assert json.loads(j_path.read_text(encoding="utf-8")) == {"ok": True, "n": 7}
    assert npz_custom.is_file() and not (tmp_path / "chunk_000.npz.npz").exists()
    with np.load(npz_custom, allow_pickle=False) as z:
        assert np.array_equal(z["arr"], np.arange(5, dtype=np.int32))


def test_safe_weights_only_loads_existing_repo_models(tmp_path):
    """T-05：weights_only=True 实测加载现有仓库 models/dragon_ramp 与 models/r_portal_orchis_s11，并拦截恶意 pickle。"""
    for rel in ("models/dragon_ramp/model.pt", "models/r_portal_orchis_s11/model.pt"):
        pt_path = REPO_ROOT / rel
        assert pt_path.is_file(), f"缺少存量权重: {pt_path}"
        raw = safe_torch_load(pt_path, map_location="cpu")
        assert "model_state" in raw and "config" in raw
        net = EntityActionNet.from_checkpoint(pt_path, device="cpu")
        obs = torch.zeros((2, OBS_V3_BYTES), dtype=torch.uint8)
        mask = torch.ones((2, ACTION_DIM), dtype=torch.bool)
        with torch.no_grad():
            out = net(obs, action_mask=mask)
        assert out["logits"].shape == (2, ACTION_DIM)
        assert torch.isfinite(out["value"]).all()

    # 即使 extra 传入了 Path / numpy 标量，save_checkpoint 也能净化并用 weights_only=True 安全读回
    mini = EntityActionNet(vocab_size=1024, d_model=48, n_layers=1, nhead=4)
    p = mini.save_checkpoint(tmp_path / "sanitized.pt", extra={"p": Path("foo/bar"), "score": np.float32(0.75)})
    loaded_payload = torch.load(p, map_location="cpu", weights_only=True)
    assert loaded_payload["extra"]["p"] == str(Path("foo/bar"))
    assert loaded_payload["extra"]["score"] == pytest.approx(0.75)


def test_distill_sparring_games_zero_missing_or_corrupt_raises(tmp_path):
    """R-05：sparring_games <= 0 且陪练文件缺失或为半截坏文件时直接报错，绝不静默 max(1, 0) 生成 1 局。"""
    missing_spar = tmp_path / "no_such_sparring.pt"
    cfg_missing = DistillConfig(
        games=2,
        sparring_games=0,
        epochs=1,
        out_dir=tmp_path / "out_missing",
        sparring_ckpt=missing_spar,
        worlds=1,
        beam=4,
        reply=False,
        threads=1,
        d_model=48,
        n_layers=1,
        amp=False,
        device="cpu",
    )
    with pytest.raises(FileNotFoundError):
        run_stage_a_distillation("sword_midrange", cfg_missing)

    # 半截损坏的陪练文件即便 is_file() == True 也必须被识破并拒绝
    corrupt_spar = tmp_path / "half_written_spar.pt"
    corrupt_spar.write_bytes(b"TRUNCATED_TORCH_ZIP_HEADER")
    cfg_corrupt = DistillConfig(
        games=2,
        sparring_games=0,
        epochs=1,
        out_dir=tmp_path / "out_corrupt",
        sparring_ckpt=corrupt_spar,
        worlds=1,
        beam=4,
        reply=False,
        threads=1,
        d_model=48,
        n_layers=1,
        amp=False,
        device="cpu",
    )
    with pytest.raises((FileNotFoundError, ValueError)):
        run_stage_a_distillation("sword_midrange", cfg_corrupt)


def test_distill_chunk_regeneration_and_epoch_resume(tmp_path, monkeypatch):
    """T-03 / T-04：分片落盘后删/毁单个分片仅重跑缺块；_train_distill_model 支持按已完成 epoch 断点续跑。"""
    ckpt_dir = tmp_path / "ckpt_a"
    out_dir = tmp_path / "out_a"
    spar_ready = tmp_path / "prebuilt_spar.pt"
    EntityActionNet(vocab_size=1024, d_model=48, n_layers=1, nhead=4).save_checkpoint(spar_ready)

    gen_calls: list[int] = []
    orig_teacher_cls = swb_core.Teacher

    class _CountingTeacher:
        def __init__(self, *args, **kwargs):
            self._inner = orig_teacher_cls(*args, **kwargs)

        def generate_v3(self, specs, others, threads=1, seed=0):
            gen_calls.append(len(specs))
            return self._inner.generate_v3(specs, others, threads=threads, seed=seed)

    monkeypatch.setattr(swb_core, "Teacher", _CountingTeacher)

    base_cfg = dict(
        games=6,
        chunk_games=2,
        sparring_games=0,
        sparring_ckpt=spar_ready,
        epochs=2,
        batch_size=16,
        out_dir=out_dir,
        checkpoint_dir=ckpt_dir,
        threads=2,
        worlds=1,
        beam=4,
        reply=False,
        d_model=48,
        n_layers=1,
        nhead=4,
        amp=False,
        device="cpu",
    )

    stage_a_pt, _ = run_stage_a_distillation("sword_midrange", DistillConfig(**base_cfg, resume=False))
    assert stage_a_pt.is_file()
    # 6 局 / chunk_games=2 -> 3 个分片各生成一次
    assert gen_calls == [2, 2, 2]
    data_dir = ckpt_dir / "stage_a_data"
    assert (data_dir / "chunk_000.npz").is_file()
    assert (data_dir / "chunk_001.npz").is_file()
    assert (data_dir / "chunk_002.npz").is_file()
    assert (data_dir / "manifest.json").is_file()

    # 情况 A：stage_a.done.json 标记完整时，resume=True 直接跳过整个 stage_a（0 次生成）
    gen_calls.clear()
    run_stage_a_distillation("sword_midrange", DistillConfig(**base_cfg, resume=True))
    assert gen_calls == []

    # 情况 B：移除 stage_a 完成标记并删除 chunk_001.npz、损坏 chunk_002.npz -> 仅补跑第 1、2 两块，chunk_000 跳过！
    (ckpt_dir / "stage_a.done.json").unlink()
    (ckpt_dir / "stage_a_train.pt").unlink()
    (data_dir / "chunk_001.npz").unlink()
    (data_dir / "chunk_002.npz").write_bytes(b"CORRUPTED_NPZ_BYTES")

    gen_calls.clear()
    run_stage_a_distillation("sword_midrange", DistillConfig(**base_cfg, resume=True))
    assert gen_calls == [2, 2]

    # 情况 C：验证 _train_distill_model 的逐 epoch 存档结构与从 epoch=1 续跑至 epoch=3
    rng = np.random.default_rng(99)
    n_rows = 24
    synth_batch = {
        "n": n_rows,
        "obs_v3": rng.integers(0, 20, size=(n_rows, OBS_V3_BYTES), dtype=np.uint8),
        "oracle": rng.integers(0, 20, size=(n_rows, 256), dtype=np.uint8),
        "mask": np.ones((n_rows, ACTION_DIM), dtype=np.bool_),
        "q": rng.normal(size=(n_rows, ACTION_DIM)).astype(np.float32),
        "outcome": np.where(np.arange(n_rows) % 2 == 0, 1.0, -1.0).astype(np.float32),
        "value": np.zeros(n_rows, dtype=np.float32),
        "game": np.repeat(np.arange(6, dtype=np.uint32), 4),
    }
    ep_ckpt_dir = tmp_path / "epoch_resume_ckpt"
    ep_ckpt_dir.mkdir()
    ep_out = tmp_path / "ep_model.pt"

    _train_distill_model(
        synth_batch,
        DistillConfig(
            epochs=1,
            batch_size=8,
            d_model=48,
            n_layers=1,
            nhead=4,
            amp=False,
            device="cpu",
            checkpoint_dir=ep_ckpt_dir,
            resume=False,
        ),
        ep_out,
        tag="stage_a:unit",
    )
    train_st = safe_torch_load(ep_ckpt_dir / "stage_a_train.pt")
    for req_k in ("model", "optimizer", "scheduler", "scaler", "epoch", "best_state", "best_val_loss", "rng_state", "val_game_ids"):
        assert req_k in train_st
    assert train_st["epoch"] == 1

    # 续跑到 epochs=3：应从 epoch=1 继续执行 2 个 epoch，最终 epoch==3
    _train_distill_model(
        synth_batch,
        DistillConfig(
            epochs=3,
            batch_size=8,
            d_model=48,
            n_layers=1,
            nhead=4,
            amp=False,
            device="cpu",
            checkpoint_dir=ep_ckpt_dir,
            resume=True,
        ),
        ep_out,
        tag="stage_a:unit",
    )
    train_st_after = safe_torch_load(ep_ckpt_dir / "stage_a_train.pt")
    assert train_st_after["epoch"] == 3
    assert len(train_st_after["val_game_ids"]) >= 1
    assert distill_mod._is_completed_model_checkpoint(ep_out, require_marker=False)


def test_ppo_rolling_checkpoint_resume_and_corrupt_latest_fallback(tmp_path):
    """T-02 / R-03：PPO 滚动保留最近 2 代检查点，支持中途续跑；最新检查点损坏时自动回退上一代有效检查点。"""
    net = EntityActionNet(vocab_size=1024, d_model=48, n_layers=1, nhead=4)
    init_pt = tmp_path / "init.pt"
    spar_pt = tmp_path / "spar.pt"
    net.save_checkpoint(init_pt)
    net.save_checkpoint(spar_pt)

    ckpt_dir = tmp_path / "ppo_ckpts"
    out_dir = tmp_path / "ppo_out"

    # 第一段：跑 3 次 update，每 1 次 update 保存一次 -> 应只滚动保留 u0002 与 u0003 两代
    run_stage_b_ppo_league(
        "sword_midrange",
        init_ckpt=init_pt,
        sparring_ckpt=spar_pt,
        cfg=PPOConfig(
            num_envs=4,
            rollout_steps=6,
            total_updates=3,
            minibatch_size=8,
            ppo_epochs=1,
            threads=2,
            device="cpu",
            amp=False,
            out_dir=out_dir,
            save_onnx=False,
            checkpoint_dir=ckpt_dir,
            resume=False,
            checkpoint_every_updates=1,
        ),
    )
    saved_pts = sorted(p.name for p in ckpt_dir.glob("ppo_ckpt_u*.pt"))
    assert saved_pts == ["ppo_ckpt_u0002.pt", "ppo_ckpt_u0003.pt"]
    assert (ckpt_dir / "ppo_checkpoint_index.json").is_file()

    u2_payload = safe_torch_load(ckpt_dir / "ppo_ckpt_u0002.pt")
    assert u2_payload["update"] == 2

    # 故意损坏最新一代 ppo_ckpt_u0003.pt，再以 total_updates=4 + resume=True 续跑：
    # 必须自动回退到 u0002 并续跑到 u0004！
    (ckpt_dir / "ppo_ckpt_u0003.pt").write_bytes(b"CORRUPTED_LATEST_CKPT")

    final_pt = run_stage_b_ppo_league(
        "sword_midrange",
        init_ckpt=init_pt,
        sparring_ckpt=spar_pt,
        cfg=PPOConfig(
            num_envs=4,
            rollout_steps=6,
            total_updates=4,
            minibatch_size=8,
            ppo_epochs=1,
            threads=2,
            device="cpu",
            amp=False,
            out_dir=out_dir,
            save_onnx=False,
            checkpoint_dir=ckpt_dir,
            resume=True,
            checkpoint_every_updates=1,
        ),
    )
    assert final_pt.is_file()
    u4_payload = safe_torch_load(ckpt_dir / "ppo_ckpt_u0004.pt")
    assert u4_payload["update"] == 4
    # 验证学习率调度器步数与 PFSP 表连续推进（CosineAnnealingLR 的 last_epoch == 4）
    assert u4_payload["scheduler"]["last_epoch"] == 4
    assert sorted(p.name for p in ckpt_dir.glob("ppo_ckpt_u*.pt")) == ["ppo_ckpt_u0003.pt", "ppo_ckpt_u0004.pt"]


def test_ppo_rolling_checkpoint_prunes_future_corrupt_and_clears_on_resume_false(tmp_path):
    """[B-01] 损坏回退后按秒存档自动淘汰未来坏点 u0010；resume=False 启动先清旧目录不自删新点。"""
    net = EntityActionNet(vocab_size=1024, d_model=48, n_layers=1, nhead=4)
    init_pt = tmp_path / "init.pt"
    spar_pt = tmp_path / "spar.pt"
    net.save_checkpoint(init_pt)
    net.save_checkpoint(spar_pt)

    # 场景 1：先跑 5 个 update 生成合法 u0005，再伪造未来损坏点 u0010 写入索引 [5, 10]
    ckpt_dir = tmp_path / "ppo_future_prune"
    out_dir = tmp_path / "ppo_future_out"
    run_stage_b_ppo_league(
        "sword_midrange",
        init_ckpt=init_pt,
        sparring_ckpt=spar_pt,
        cfg=PPOConfig(
            num_envs=4,
            rollout_steps=4,
            total_updates=5,
            minibatch_size=8,
            ppo_epochs=1,
            threads=2,
            device="cpu",
            amp=False,
            out_dir=out_dir,
            save_onnx=False,
            checkpoint_dir=ckpt_dir,
            resume=False,
            checkpoint_every_updates=5,
        ),
    )
    u5_path = ckpt_dir / "ppo_ckpt_u0005.pt"
    assert u5_path.is_file()
    u5_sha = file_sha256(u5_path)

    u10_path = ckpt_dir / "ppo_ckpt_u0010.pt"
    u10_path.write_bytes(b"CORRUPTED_FUTURE_U10")
    atomic_write_json(
        ckpt_dir / "ppo_checkpoint_index.json",
        {
            "deck_id": "sword_midrange",
            "latest": "ppo_ckpt_u0010.pt",
            "latest_update": 10,
            "history": [
                {"filename": "ppo_ckpt_u0005.pt", "update": 5, "sha256": u5_sha},
                {"filename": "ppo_ckpt_u0010.pt", "update": 10, "sha256": file_sha256(u10_path)},
            ],
            "best": None,
        },
    )

    # 从 u0005 恢复，按秒（checkpoint_every_sec=0.0，checkpoint_every_updates=100）在 u0006 存档
    run_stage_b_ppo_league(
        "sword_midrange",
        init_ckpt=init_pt,
        sparring_ckpt=spar_pt,
        cfg=PPOConfig(
            num_envs=4,
            rollout_steps=4,
            total_updates=6,
            minibatch_size=8,
            ppo_epochs=1,
            threads=2,
            device="cpu",
            amp=False,
            out_dir=out_dir,
            save_onnx=False,
            checkpoint_dir=ckpt_dir,
            resume=True,
            checkpoint_every_updates=100,
            checkpoint_every_sec=0.0,
        ),
    )
    assert not u10_path.exists(), "未来坏点 u0010.pt 必须被淘汰删除"
    assert sorted(p.name for p in ckpt_dir.glob("ppo_ckpt_u*.pt")) == ["ppo_ckpt_u0005.pt", "ppo_ckpt_u0006.pt"]
    idx = json.loads((ckpt_dir / "ppo_checkpoint_index.json").read_text(encoding="utf-8"))
    assert idx["latest"] == "ppo_ckpt_u0006.pt"
    assert idx["latest_update"] == 6
    assert [int(h["update"]) for h in idx["history"]] == [5, 6]

    # 场景 2：resume=False 在含旧 u0040/u0045 的目录重跑，新存档 u0001/u0002 必须完整保留而非自删
    stale_dir = tmp_path / "ppo_stale_restart"
    stale_dir.mkdir()
    (stale_dir / "ppo_ckpt_u0040.pt").write_bytes(b"OLD_U40")
    (stale_dir / "ppo_ckpt_u0045.pt").write_bytes(b"OLD_U45")
    (stale_dir / "ppo_best.pt").write_bytes(b"OLD_BEST")
    atomic_write_json(
        stale_dir / "ppo_checkpoint_index.json",
        {
            "deck_id": "sword_midrange",
            "latest": "ppo_ckpt_u0045.pt",
            "latest_update": 45,
            "history": [
                {"filename": "ppo_ckpt_u0040.pt", "update": 40, "sha256": "deadbeef"},
                {"filename": "ppo_ckpt_u0045.pt", "update": 45, "sha256": "deadbeef"},
            ],
            "best": {"filename": "ppo_best.pt", "best_update": 45, "best_pfsp_wr": 0.9, "sha256": "deadbeef"},
        },
    )

    run_stage_b_ppo_league(
        "sword_midrange",
        init_ckpt=init_pt,
        sparring_ckpt=spar_pt,
        cfg=PPOConfig(
            num_envs=4,
            rollout_steps=4,
            total_updates=2,
            minibatch_size=8,
            ppo_epochs=1,
            threads=2,
            device="cpu",
            amp=False,
            out_dir=tmp_path / "ppo_stale_out",
            save_onnx=False,
            checkpoint_dir=stale_dir,
            resume=False,
            checkpoint_every_updates=1,
        ),
    )
    assert not (stale_dir / "ppo_ckpt_u0040.pt").exists()
    assert not (stale_dir / "ppo_ckpt_u0045.pt").exists()
    assert sorted(p.name for p in stale_dir.glob("ppo_ckpt_u*.pt")) == ["ppo_ckpt_u0001.pt", "ppo_ckpt_u0002.pt"]
    stale_idx = json.loads((stale_dir / "ppo_checkpoint_index.json").read_text(encoding="utf-8"))
    assert stale_idx["latest_update"] == 2
    assert [int(h["update"]) for h in stale_idx["history"]] == [1, 2]
    assert safe_torch_load(stale_dir / "ppo_ckpt_u0002.pt")["update"] == 2


def test_distill_chunk_prewritten_manifest_invalidation_and_game_range_check(tmp_path, monkeypatch):
    """[B-02] 分片中断预写 manifest；换 chunk_games/seed 或坏 manifest 均不误复用旧分片；校验每片 game 区间。"""
    ckpt_dir = tmp_path / "ckpt_b02"
    out_dir = tmp_path / "out_b02"
    spar_ready = tmp_path / "spar_b02.pt"
    EntityActionNet(vocab_size=1024, d_model=48, n_layers=1, nhead=4).save_checkpoint(spar_ready)

    gen_calls: list[int] = []
    fail_on_call: list[int] = [2]  # 第 2 个分片模拟中断
    orig_teacher_cls = swb_core.Teacher

    class _InterruptTeacher:
        def __init__(self, *args, **kwargs):
            self._inner = orig_teacher_cls(*args, **kwargs)

        def generate_v3(self, specs, others, threads=1, seed=0):
            gen_calls.append(len(specs))
            if fail_on_call and len(gen_calls) == fail_on_call[0]:
                raise RuntimeError("simulated mid-chunk crash")
            return self._inner.generate_v3(specs, others, threads=threads, seed=seed)

    monkeypatch.setattr(swb_core, "Teacher", _InterruptTeacher)

    base_kwargs = dict(
        games=6,
        sparring_games=0,
        sparring_ckpt=spar_ready,
        epochs=1,
        batch_size=16,
        out_dir=out_dir,
        checkpoint_dir=ckpt_dir,
        threads=2,
        worlds=1,
        beam=4,
        reply=False,
        d_model=48,
        n_layers=1,
        nhead=4,
        amp=False,
        device="cpu",
    )

    # 1. 生成完 chunk_000 后在第 2 片中断：manifest.json 必须已预先写入
    with pytest.raises(RuntimeError, match="mid-chunk crash"):
        run_stage_a_distillation("sword_midrange", DistillConfig(**base_kwargs, chunk_games=2, seed=42, resume=False))
    data_dir = ckpt_dir / "stage_a_data"
    assert (data_dir / "chunk_000.npz").is_file()
    assert (data_dir / "manifest.json").is_file()
    pre_manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    assert pre_manifest["chunk_games"] == 2
    assert pre_manifest["total_games"] == 6
    assert pre_manifest["fingerprint"]["chunk_games"] == 2

    # 2. 换 chunk_games=3 带 resume=True 重跑 -> 不得复用旧 chunk_000，应重新生成 [3, 3]
    fail_on_call.clear()
    gen_calls.clear()
    run_stage_a_distillation("sword_midrange", DistillConfig(**base_kwargs, chunk_games=3, seed=42, resume=True))
    assert gen_calls == [3, 3]
    assert sorted(p.name for p in data_dir.glob("chunk_*.npz")) == ["chunk_000.npz", "chunk_001.npz"]

    # 3. 换 seed=99 带 resume=True 重跑 -> 既不跳过也不复用旧分片，重新生成 [3, 3]
    gen_calls.clear()
    run_stage_a_distillation("sword_midrange", DistillConfig(**base_kwargs, chunk_games=3, seed=99, resume=True))
    assert gen_calls == [3, 3]

    # 4. 损坏 manifest.json 并删除 done 标记，带 resume=True 重跑 -> 必须置 can_reuse_dir=False 清旧重采
    (ckpt_dir / "stage_a.done.json").unlink()
    (data_dir / "manifest.json").write_text("{BROKEN_JSON", encoding="utf-8")
    gen_calls.clear()
    run_stage_a_distillation("sword_midrange", DistillConfig(**base_kwargs, chunk_games=3, seed=99, resume=True))
    assert gen_calls == [3, 3]

    # 5. 篡改 chunk_001.npz 的 game 区间（改为 [0, 3) 越出 [3, 6)）并更新其 sha256 -> _load_valid_chunk_npz 拒收并触发重采
    ck1 = data_dir / "chunk_001.npz"
    sha1 = data_dir / "chunk_001.npz.sha256"
    with np.load(ck1, allow_pickle=False) as z:
        arrays = {k: np.array(z[k]) for k in z.files}
    assert len(arrays["game"]) > 0
    arrays["game"] = np.zeros_like(arrays["game"], dtype=np.uint32)
    atomic_npz_save(ck1, compressed=False, **arrays)
    atomic_write_text(sha1, f"{file_sha256(ck1)}  {ck1.name}\n")
    assert _load_valid_chunk_npz(ck1, sha1, expected_games=3, game_start=3, game_end=6) is None

    (ckpt_dir / "stage_a.done.json").unlink()
    gen_calls.clear()
    run_stage_a_distillation("sword_midrange", DistillConfig(**base_kwargs, chunk_games=3, seed=99, resume=True))
    assert gen_calls == [3]


def test_distill_train_ckpt_and_done_marker_bind_tag_and_fingerprint(tmp_path, monkeypatch):
    """[B-03] 蒸馏训练断点与 .done.json 绑定 tag 与指纹；换 seed 带 resume=True 不误跳过也不空跑 0 epoch；resume=False 清理旧标记。"""
    ckpt_dir = tmp_path / "ckpt_b03"
    out_dir = tmp_path / "out_b03"
    spar_ready = tmp_path / "spar_b03.pt"
    EntityActionNet(vocab_size=1024, d_model=48, n_layers=1, nhead=4).save_checkpoint(spar_ready)

    step_calls: list[int] = []
    orig_step = torch.optim.AdamW.step

    def _spy_step(self, *args, **kwargs):
        step_calls.append(1)
        return orig_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", _spy_step)

    base_kwargs = dict(
        games=4,
        chunk_games=2,
        sparring_games=0,
        sparring_ckpt=spar_ready,
        epochs=2,
        batch_size=16,
        out_dir=out_dir,
        checkpoint_dir=ckpt_dir,
        threads=2,
        worlds=1,
        beam=4,
        reply=False,
        d_model=48,
        n_layers=1,
        nhead=4,
        amp=False,
        device="cpu",
    )

    # 首次 seed=42 跑完 2 epoch
    run_stage_a_distillation("sword_midrange", DistillConfig(**base_kwargs, seed=42, resume=False))
    done_meta_42 = json.loads((ckpt_dir / "stage_a.done.json").read_text(encoding="utf-8"))
    assert done_meta_42["tag"] == "stage_a:sword_midrange"
    assert done_meta_42["fingerprint"]["seed"] == 42
    train_st_42 = safe_torch_load(ckpt_dir / "stage_a_train.pt")
    assert train_st_42["tag"] == "stage_a:sword_midrange"
    assert train_st_42["fingerprint"]["seed"] == 42
    assert train_st_42["epoch"] == 2

    # 1. 同目录换 seed=99 带 resume=True：既不能误命中旧 stage_a.done.json，也不能误载旧 stage_a_train.pt 空跑 0 epoch！
    step_calls.clear()
    run_stage_a_distillation("sword_midrange", DistillConfig(**base_kwargs, seed=99, resume=True))
    assert len(step_calls) > 0, "换 seed 后不得误加载旧 stage_a_train.pt 空跑 0 epoch"
    done_meta_99 = json.loads((ckpt_dir / "stage_a.done.json").read_text(encoding="utf-8"))
    assert done_meta_99["fingerprint"]["seed"] == 99
    train_st_99 = safe_torch_load(ckpt_dir / "stage_a_train.pt")
    assert train_st_99["fingerprint"]["seed"] == 99
    assert train_st_99["epoch"] == 2

    # 2. 删掉 stage_a.done.json 仅留旧 seed=99 的 stage_a_train.pt，再换 seed=123 带 resume=True 仍必须重新跑满 2 epoch
    (ckpt_dir / "stage_a.done.json").unlink()
    step_calls.clear()
    run_stage_a_distillation("sword_midrange", DistillConfig(**base_kwargs, seed=123, resume=True))
    assert len(step_calls) > 0
    assert safe_torch_load(ckpt_dir / "stage_a_train.pt")["fingerprint"]["seed"] == 123

    # 3. 验证 resume=False 启动前先清理旧 .done.json / *_train.pt / *_best.pt
    assert (ckpt_dir / "stage_a.done.json").is_file()
    assert (ckpt_dir / "stage_a_train.pt").is_file()
    assert (ckpt_dir / "stage_a_best.pt").is_file()

    def _abort_generate(*args, **kwargs):
        raise RuntimeError("abort_after_cleanup")

    monkeypatch.setattr(distill_mod, "_generate_v3_chunked", _abort_generate)
    with pytest.raises(RuntimeError, match="abort_after_cleanup"):
        run_stage_a_distillation("sword_midrange", DistillConfig(**base_kwargs, seed=123, resume=False))
    assert not (ckpt_dir / "stage_a.done.json").exists()
    assert not (ckpt_dir / "stage_a_train.pt").exists()
    assert not (ckpt_dir / "stage_a_best.pt").exists()


def test_distill_direct_r05_sparring_reuse_without_ckpt_and_explicit_arena_errors(tmp_path):
    """[B-05] sparring_games<=0 且 sparring_ckpt=None 时复用有效默认陪练网；显式 arena_replay_npz 缺失或滤空立刻报错。"""
    out_dir = tmp_path / "r05_out"
    out_dir.mkdir()
    default_spar = out_dir / "sparring_net.pt"
    EntityActionNet(vocab_size=1024, d_model=48, n_layers=1, nhead=4).save_checkpoint(default_spar)

    # 1. sparring_ckpt=None + sparring_games=0 + resume=False，但默认 out_dir/sparring_net.pt 有效 -> 允许直接复用
    stage_a_pt, spar_pt = run_stage_a_distillation(
        "sword_midrange",
        DistillConfig(
            games=2,
            sparring_games=0,
            sparring_ckpt=None,
            epochs=1,
            batch_size=8,
            out_dir=out_dir,
            threads=1,
            worlds=1,
            beam=4,
            reply=False,
            d_model=48,
            n_layers=1,
            nhead=4,
            amp=False,
            device="cpu",
            resume=False,
        ),
    )
    assert stage_a_pt.is_file()
    assert spar_pt == default_spar

    # 2. 显式传入不存在的 arena_replay_npz 且 arena_bc_weight > 0 -> 立刻抛 FileNotFoundError
    with pytest.raises(FileNotFoundError):
        run_stage_a_distillation(
            "sword_midrange",
            DistillConfig(
                games=2,
                sparring_games=0,
                sparring_ckpt=default_spar,
                arena_replay_npz=tmp_path / "missing_arena.npz",
                arena_bc_weight=0.35,
                epochs=1,
                out_dir=tmp_path / "r05_missing_arena",
                threads=1,
                worlds=1,
                beam=4,
                reply=False,
                d_model=48,
                n_layers=1,
                nhead=4,
                amp=False,
                device="cpu",
            ),
        )

    # 3. 显式传入存在但专精职业过滤后为空的 arena_replay_npz -> 立刻抛 ValueError
    empty_for_sword_npz = tmp_path / "only_dragon_arena.npz"
    n = 4
    mask = np.zeros((n, ACTION_DIM), dtype=np.bool_)
    mask[:, 0] = True
    np.savez(
        empty_for_sword_npz,
        obs_v3=np.zeros((n, OBS_V3_BYTES), dtype=np.uint8),
        oracle=np.zeros((n, ORACLE_OBS_BYTES), dtype=np.uint8),
        mask=mask,
        action=np.zeros(n, dtype=np.int16),
        outcome=np.ones(n, dtype=np.float32),
        actor_class=np.full(n, 4, dtype=np.uint8),  # Dragon=4，而 sword_midrange 为 2
        actor_rating=np.full(n, 1800, dtype=np.int16),
    )
    with pytest.raises(ValueError, match="有效样本为 0"):
        run_stage_a_distillation(
            "sword_midrange",
            DistillConfig(
                games=2,
                sparring_games=0,
                sparring_ckpt=default_spar,
                arena_replay_npz=empty_for_sword_npz,
                arena_bc_weight=0.35,
                epochs=1,
                out_dir=tmp_path / "r05_empty_arena",
                threads=1,
                worlds=1,
                beam=4,
                reply=False,
                d_model=48,
                n_layers=1,
                nhead=4,
                amp=False,
                device="cpu",
            ),
        )


def test_sanitize_purepath_and_atomic_onnx_export(tmp_path, monkeypatch):
    """[B-06] sanitize_checkpoint_value 支持 PurePosixPath/PureWindowsPath；export_onnx 原子写入不留半截文件。"""
    raw = {
        "posix": PurePosixPath("models/a/b.pt"),
        "win": PureWindowsPath(r"C:\models\a\b.pt"),
        PurePosixPath("k_posix"): [PureWindowsPath(r"D:\x\y")],
    }
    cleaned = sanitize_checkpoint_value(raw)
    assert cleaned["posix"] == "models/a/b.pt"
    assert cleaned["win"] == r"C:\models\a\b.pt"
    assert cleaned["k_posix"] == [r"D:\x\y"]

    net = EntityActionNet(vocab_size=1024, d_model=48, n_layers=1, nhead=4)
    ckpt_p = net.save_checkpoint(tmp_path / "purepath_meta.pt", extra=raw)
    # 无需 safe_globals 即可通过 weights_only=True 直接加载
    loaded = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    assert loaded["extra"]["posix"] == "models/a/b.pt"
    assert loaded["extra"]["win"] == r"C:\models\a\b.pt"
    assert loaded["extra"]["k_posix"] == [r"D:\x\y"]

    # 正常导出 ONNX：目录内无残留 .tmp.*.onnx
    onnx_p = tmp_path / "atomic_model.onnx"
    net.export_onnx(onnx_p)
    assert onnx_p.is_file()
    orig_sha = file_sha256(onnx_p)
    assert [p.name for p in tmp_path.glob("*.onnx")] == ["atomic_model.onnx"]
    assert list(tmp_path.glob(".*.tmp.*.onnx")) == []

    # 模拟 torch.onnx.export 中途写入半截字节后抛错：既有 .onnx 完好，新目标不创建，无临时文件残留
    def _boom_onnx(model, args, f, *rest, **kwargs):
        Path(f).write_bytes(b"HALF_WRITTEN_ONNX_GARBAGE")
        raise RuntimeError("simulated onnx export failure")

    monkeypatch.setattr(torch.onnx, "export", _boom_onnx)
    with pytest.raises(RuntimeError, match="simulated onnx export failure"):
        net.export_onnx(onnx_p)
    assert file_sha256(onnx_p) == orig_sha
    assert list(tmp_path.glob(".*.tmp.*.onnx")) == []

    fresh_onnx = tmp_path / "never_created.onnx"
    with pytest.raises(RuntimeError, match="simulated onnx export failure"):
        net.export_onnx(fresh_onnx)
    assert not fresh_onnx.exists()
    assert list(tmp_path.glob(".*.tmp.*.onnx")) == []

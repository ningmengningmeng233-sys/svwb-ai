"""工作包 A TDD 测试：--decks 必填、空机冷启动、预检失败、阶段容错与 --resume、验包原子上线与 colab_guard 守护。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from typing import Any

import numpy as np
import pytest
import torch

from svwb_ai.colab_pipeline import bootstrap, orchestrator, remote_worker
from svwb_ai.rl.gates import GateReport

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.colab_guard import (  # noqa: E402
    ColabGuard,
    LocalDirColabBackend,
    McpStdioColabBackend,
)


def _make_gate_report(deck_id: str, *, passed: bool, delta: float = 0.12) -> GateReport:
    return GateReport(
        deck_id=deck_id,
        passed=passed,
        legality_errors=0,
        legality_games=10,
        lethal_pass_rate=1.0,
        lethal_solved=10,
        lethal_total=10,
        tactical_top1=0.0,
        tactical_q_regret=0.0,
        tactical_total=0,
        candidate_winrate=0.5 + delta,
        baseline_winrate=0.5,
        winrate_delta=delta,
        crn_games=40,
        latency_ms_p95=5.0,
        details={
            "tactical_status": "insufficient_evidence",
            "verdict": "pass" if passed else "reject",
            "games_per_arm": 40,
            "num_seeds": 20,
            "ci95_low": 0.04 if passed else -0.10,
            "ci95_high": 0.20 if passed else 0.0,
            "ci_method": "paired_t_ci95",
        },
    )


def _write_minimal_replay_npz(
    path: Path,
    *,
    actor_classes: list[int],
    actor_ratings: list[int],
) -> Path:
    n = len(actor_classes)
    mask = np.zeros((n, 112), dtype=np.uint8)
    if n > 0:
        mask[:, 0] = 1
    np.savez(
        path,
        obs_v3=np.zeros((n, 1024), dtype=np.uint8),
        oracle=np.zeros((n, 256), dtype=np.uint8),
        mask=mask,
        action=np.zeros(n, dtype=np.int64),
        outcome=np.ones(n, dtype=np.float32),
        actor_class=np.asarray(actor_classes, dtype=np.uint8),
        actor_rating=np.asarray(actor_ratings, dtype=np.int16),
    )
    return path


# ---- 1. R-01: --decks 必填 + 单一任务清单 + 独立 run_id ----


def test_missing_decks_fails_before_training_and_job_config_generates_unique_runs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # CLI 缺 --decks 直接返回 1（绝不回落默认旧三套）
    rc = remote_worker.main(["--skip-build"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "--decks" in err or "deck_ids" in err

    with pytest.raises(ValueError, match="deck_ids"):
        remote_worker.run_remote_training(decks=[], skip_build=True)

    with pytest.raises(ValueError, match="deck_ids"):
        orchestrator.build_colab_job_config([])

    # 单一任务清单生成完整参数，两个不同任务生成各自独立的 run_id 和输出路径
    job1 = orchestrator.build_colab_job_config(
        deck_ids=["dragon_ramp"],
        extra_train_decks=["sword_midrange"],
        preset="fast",
        opponent_pool="all",
        seed=101,
    )
    job2 = orchestrator.build_colab_job_config(
        deck_ids=["rune_experiment"],
        preset="fast",
        opponent_pool="all",
        seed=202,
    )
    assert job1["run_id"] != job2["run_id"]
    assert job1["output_archive"] != job2["output_archive"]
    assert job1["run_outbox_path"] != job2["run_outbox_path"]
    assert "--decks" in job1["worker_args"]
    assert "dragon_ramp" in job1["worker_args"]
    assert "--extra-train-decks" in job1["worker_args"]
    assert "--decks dragon_ramp" in job1["worker_command"]
    assert "--decks dragon_ramp" in job1["bootstrap_command"]

    # 通过 --job-config 直接加载任务参数
    cfg_path = tmp_path / "job1.json"
    cfg_path.write_text(json.dumps(job1, ensure_ascii=False), encoding="utf-8")
    parsed = remote_worker._resolve_cli_and_job_config(
        remote_worker.build_arg_parser().parse_args(["--job-config", str(cfg_path), "--skip-build"])
    )
    assert parsed["decks"] == ["dragon_ramp"]
    assert parsed["extra_train_decks"] == ["sword_midrange"]
    assert parsed["run_id"] == job1["run_id"]
    assert parsed["seed"] == 101


# ---- 2. R-02: 空目录解包源码无 .pyd/.so 即可导入并跑通 bootstrap 冷启动 ----


def test_clean_bundle_import_without_extension_and_bootstrap_subprocess(tmp_path: Path) -> None:
    bundle_tar = tmp_path / "bundle.tar.gz"
    orchestrator.build_colab_bundle(
        bundle_tar,
        deck_specs=["dragon_ramp"],
        repo_root=REPO_ROOT,
    )
    clean_root = tmp_path / "clean_machine"
    clean_root.mkdir()
    with tarfile.open(bundle_tar, "r:gz") as tf:
        tf.extractall(clean_root, filter="data")

    # 确认解包目录里没有任何 .pyd / .so
    ext_files = list(clean_root.rglob("*.pyd")) + list(clean_root.rglob("*.so"))
    assert ext_files == []

    # 新 Python 子进程仅挂载 clean_root，验证可无错导入 bootstrap / orchestrator / remote_worker
    env = dict(os.environ)
    env["PYTHONPATH"] = str(clean_root)
    probe_code = (
        "import svwb_ai.colab_pipeline as cp; "
        "import svwb_ai.colab_pipeline.bootstrap as bs; "
        "import svwb_ai.colab_pipeline.orchestrator as orch; "
        "import svwb_ai.colab_pipeline.remote_worker as rw; "
        "assert hasattr(bs, 'install_or_build_swb_core'); "
        "assert hasattr(orch, 'build_colab_job_config'); "
        "assert hasattr(rw, 'preflight_check'); "
        "print('CLEAN_IMPORT_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(clean_root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "CLEAN_IMPORT_OK" in proc.stdout

    # 测试 bootstrap --prebuilt-so 在空目录放置扩展并在独立子进程调 remote_worker（--help 退出 0）
    fake_prebuilt = tmp_path / "fake_swb_core.bin"
    fake_prebuilt.write_bytes(b"FAKE_COMPILED_EXTENSION")
    bs_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "svwb_ai.colab_pipeline.bootstrap",
            "--repo-root",
            str(clean_root),
            "--prebuilt-so",
            str(fake_prebuilt),
            "--",
            "--help",
        ],
        cwd=str(clean_root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert bs_proc.returncode == 0, f"stdout={bs_proc.stdout}\nstderr={bs_proc.stderr}"
    installed_ext = clean_root / "svwb_ai" / bootstrap.expected_extension_filename()
    assert installed_ext.is_file()
    assert installed_ext.read_bytes() == b"FAKE_COMPILED_EXTENSION"


# ---- 3. R-05: 预检失败（缺复盘、过滤后 0 样本、sparring_games=0 缺陪练、非法卡组） ----


def test_preflight_failures_before_training(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 3.1 非法 deck_id
    with pytest.raises(ValueError, match="目标卡组不存在"):
        remote_worker.preflight_check(decks=["nonexistent_deck_xyz"], repo_root=REPO_ROOT)
    assert "nonexistent_deck_xyz" in capsys.readouterr().out

    # 3.2 显式复盘文件缺失
    missing_npz = tmp_path / "missing_replays.npz"
    with pytest.raises(FileNotFoundError, match="复盘文件不存在"):
        remote_worker.preflight_check(
            decks=["dragon_ramp"],
            repo_root=REPO_ROOT,
            arena_replay_npz=missing_npz,
        )
    assert "preflight:FAIL" in capsys.readouterr().out

    # 3.3 复盘过滤后 0 样本（龙族 class_id=4，但数据集里只有评分过低或不同职业样本）
    zero_npz = _write_minimal_replay_npz(
        tmp_path / "filtered_zero.npz",
        actor_classes=[4, 3],
        actor_ratings=[1200, 1800],  # class=4 评分不够 1550；class=3 职业不匹配
    )
    with pytest.raises(ValueError, match="有效样本不足"):
        remote_worker.preflight_check(
            decks=["dragon_ramp"],
            repo_root=REPO_ROOT,
            arena_replay_npz=zero_npz,
            arena_min_rating=1550,
            min_replay_samples=1,
        )
    assert "preflight:FAIL" in capsys.readouterr().out

    # 3.4 --sparring-games 0 但陪练权重缺失
    missing_sparring = tmp_path / "no_sparring.pt"
    with pytest.raises(FileNotFoundError, match="陪练文件不存在"):
        remote_worker.preflight_check(
            decks=["dragon_ramp"],
            repo_root=REPO_ROOT,
            sparring_games=0,
            sparring_ckpt=missing_sparring,
        )
    assert "preflight:FAIL" in capsys.readouterr().out

    # 3.5 --sparring-games 0 且陪练文件损坏（无法 weights_only=True 加载）
    corrupt_pt = tmp_path / "corrupt_sparring.pt"
    corrupt_pt.write_bytes(b"NOT_A_VALID_TORCH_CHECKPOINT")
    with pytest.raises(ValueError, match="安全加载"):
        remote_worker.preflight_check(
            decks=["dragon_ramp"],
            repo_root=REPO_ROOT,
            sparring_games=0,
            sparring_ckpt=corrupt_pt,
        )

    # 3.6 --sparring-games 0 且陪练存在但 SHA-256 不匹配
    valid_pt = tmp_path / "sparring.pt"
    torch.save({"config": {"d_model": 16}, "model_state": {}}, valid_pt)
    with pytest.raises(ValueError, match="SHA-256 不匹配"):
        remote_worker.preflight_check(
            decks=["dragon_ramp"],
            repo_root=REPO_ROOT,
            sparring_games=0,
            sparring_ckpt=valid_pt,
            sparring_sha256="0" * 64,
        )

    # 3.7 全部合法时预检通过并打印完整摘要
    good_npz = _write_minimal_replay_npz(
        tmp_path / "good.npz",
        actor_classes=[4, 4],
        actor_ratings=[1700, 1650],
    )
    good_sha = orchestrator.compute_file_sha256(valid_pt)
    summary = remote_worker.preflight_check(
        decks=["dragon_ramp"],
        extra_train_decks=["sword_midrange"],
        repo_root=REPO_ROOT,
        arena_replay_npz=good_npz,
        arena_min_rating=1550,
        sparring_games=0,
        sparring_ckpt=valid_pt,
        sparring_sha256=good_sha,
    )
    out = capsys.readouterr().out
    assert "preflight:OK" in out
    assert summary["arena_stats"]["per_deck_valid"]["dragon_ramp"] == 2
    assert summary["sparring_sha256"] == good_sha


# ---- 4. T-01/T-05/R-03/R-04: 阶段容错、outbox 原子落盘、--resume 与 0/1/2 退出码 ----


def test_remote_worker_stage_isolation_resume_and_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_repo = tmp_path / "repo"
    (fake_repo / "models").mkdir(parents=True)
    outbox_dir = tmp_path / "outbox"
    out_tar = tmp_path / "out.tar.gz"
    run_id = "resume_test_run"

    calls: dict[str, list[str]] = {"stage_a": [], "stage_b": [], "stage_c": []}
    captured_ppo_cfgs: list[Any] = []
    fail_second_stage_b = {"active": True}
    gate_pass_map = {"dragon_ramp": True, "sword_midrange": True}

    def _fake_stage_a(deck_id: str, cfg: Any) -> tuple[Path, Path]:
        calls["stage_a"].append(deck_id)
        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sa = out_dir / "stage_a.pt"
        sp = Path(cfg.sparring_ckpt) if cfg.sparring_ckpt else (out_dir / "sparring_net.pt")
        sp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"stage": "a", "deck": deck_id}, sa)
        if not sp.is_file():
            torch.save({"stage": "sparring"}, sp)
        return sa, sp

    def _fake_stage_b(deck_id: str, init_ckpt: Path | str, sparring_ckpt: Path | str, cfg: Any) -> Path:
        calls["stage_b"].append(deck_id)
        captured_ppo_cfgs.append((deck_id, cfg))
        if deck_id == "sword_midrange" and fail_second_stage_b["active"]:
            raise RuntimeError("模拟 Colab GPU OOM 中断 Stage B")
        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sb = out_dir / "stage_b.pt"
        torch.save({"stage": "b", "deck": deck_id}, sb)
        sb.with_suffix(".onnx").write_bytes(b"FAKE_ONNX_" + deck_id.encode("utf-8"))
        return sb

    def _fake_gates(deck_id: str, candidate_ckpt: Path | str, baseline_ckpt: Path | str | None, cfg: Any) -> GateReport:
        if baseline_ckpt is None:
            calls["stage_c"].append(deck_id)
            return _make_gate_report(deck_id, passed=gate_pass_map[deck_id], delta=0.15 if gate_pass_map[deck_id] else -0.05)
        return _make_gate_report(deck_id, passed=True, delta=0.05)

    monkeypatch.setattr(remote_worker, "run_stage_a_distillation", _fake_stage_a)
    monkeypatch.setattr(remote_worker, "run_stage_b_ppo_league", _fake_stage_b)
    monkeypatch.setattr(remote_worker, "evaluate_five_gates", _fake_gates)
    monkeypatch.setattr(
        remote_worker,
        "_export_onnx_from_pt",
        lambda pt, onnx: (onnx.write_bytes(b"EXPORTED_ONNX"), onnx)[1],
    )

    # 第一次运行：第 2 套在 Stage B 失败 -> 退出码必须是 1，但第 1 套 outbox 产物完整落盘
    rc1 = remote_worker.main(
        [
            "--decks",
            "dragon_ramp,sword_midrange",
            "--preset",
            "fast",
            "--run-id",
            run_id,
            "--repo-root",
            str(fake_repo),
            "--outbox-dir",
            str(outbox_dir),
            "--out-tar",
            str(out_tar),
            "--skip-build",
        ]
    )
    assert rc1 == 1
    assert calls["stage_a"] == ["dragon_ramp", "sword_midrange"]
    assert calls["stage_b"] == ["dragon_ramp", "sword_midrange"]
    assert calls["stage_c"] == ["dragon_ramp"]

    # 第 1 套 4 个阶段全部校验通过，第 2 套 stage_a 已落盘且记录了 error.json
    for st in ("stage_a", "stage_b", "stage_c", "final"):
        orchestrator.verify_outbox_stage(
            outbox_dir / run_id / "dragon_ramp" / st,
            expected_run_id=run_id,
            expected_deck_id="dragon_ramp",
            expected_stage=st,
        )
    orchestrator.verify_outbox_stage(
        outbox_dir / run_id / "sword_midrange" / "stage_a",
        expected_run_id=run_id,
        expected_deck_id="sword_midrange",
        expected_stage="stage_a",
    )
    assert (outbox_dir / run_id / "sword_midrange" / "error.json").is_file()

    # 第二次运行开启 --resume 且解除故障：第 1 套 0 次重跑，第 2 套跳过 Stage A 直接续跑 Stage B！
    calls["stage_a"].clear()
    calls["stage_b"].clear()
    calls["stage_c"].clear()
    captured_ppo_cfgs.clear()
    fail_second_stage_b["active"] = False

    rc2 = remote_worker.main(
        [
            "--decks",
            "dragon_ramp,sword_midrange",
            "--preset",
            "fast",
            "--run-id",
            run_id,
            "--repo-root",
            str(fake_repo),
            "--outbox-dir",
            str(outbox_dir),
            "--out-tar",
            str(out_tar),
            "--skip-build",
            "--resume",
        ]
    )
    assert rc2 == 0
    assert calls["stage_a"] == []  # 两套都跳过 Stage A
    assert calls["stage_b"] == ["sword_midrange"]  # 第 1 套 0 次重跑，仅第 2 套续跑 Stage B
    assert calls["stage_c"] == ["sword_midrange"]
    assert len(captured_ppo_cfgs) == 1
    assert captured_ppo_cfgs[0][1].resume is True
    assert captured_ppo_cfgs[0][1].checkpoint_dir is not None

    # 心跳标记完成且退出码为 0
    hb = json.loads((outbox_dir / run_id / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb["done"] is True
    assert hb["exit_code"] == 0

    # 第三次测试门禁未过 -> 退出码严格为 2，且报告和 final 阶段照常交付到 outbox
    gate_pass_map["sword_midrange"] = False
    run_id_fail_gate = "gate_failed_run"
    rc3 = remote_worker.main(
        [
            "--decks",
            "sword_midrange",
            "--preset",
            "fast",
            "--run-id",
            run_id_fail_gate,
            "--repo-root",
            str(fake_repo),
            "--outbox-dir",
            str(outbox_dir),
            "--out-tar",
            str(tmp_path / "out_fail_gate.tar.gz"),
            "--skip-build",
        ]
    )
    assert rc3 == 2
    verified_final = orchestrator.verify_outbox_stage(
        outbox_dir / run_id_fail_gate / "sword_midrange" / "final",
        expected_run_id=run_id_fail_gate,
        expected_deck_id="sword_midrange",
        expected_stage="final",
    )
    assert verified_final["completed"]["status"] == "gate_failed"
    hb3 = json.loads((outbox_dir / run_id_fail_gate / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb3["done"] is True
    assert hb3["exit_code"] == 2


# ---- 5. T-05/R-04/R-18: 回传验包、篡改拒收、错 deck_id 拒收、分仓隔离与原子上线切换 ----


def test_pack_verification_tamper_detection_buckets_and_atomic_promotion(tmp_path: Path) -> None:
    staging_root = tmp_path / "staging"
    live_models = tmp_path / "live_models"

    # 先放入一个现有线上模型（验证任何失败/拒绝都不破坏它）
    old_live = live_models / "dragon_ramp"
    old_live.mkdir(parents=True)
    (old_live / "model.onnx").write_bytes(b"OLD_LIVE_ONNX_V1")
    torch.save({"version": 1}, old_live / "model.pt")

    def _build_pack(pack_dir: Path, deck_id: str, *, passed: bool, report_deck_id: str | None = None) -> Path:
        pack_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"version": 2, "deck_id": deck_id}, pack_dir / "model.pt")
        (pack_dir / "model.onnx").write_bytes(b"NEW_ONNX_V2")
        rep = _make_gate_report(report_deck_id or deck_id, passed=passed)
        from dataclasses import asdict

        (pack_dir / "eval_report.json").write_text(json.dumps(asdict(rep)), encoding="utf-8")
        manifest = orchestrator.build_directory_manifest(
            pack_dir,
            run_id="run_pack",
            deck_id=deck_id,
            stage="final",
        )
        (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return pack_dir

    # 5.1 篡改 1 字节 -> 被拒收并落入 incomplete/，旧上线模型不受影响
    tampered = _build_pack(tmp_path / "src_tampered", "dragon_ramp", passed=True)
    raw_onnx = bytearray((tampered / "model.onnx").read_bytes())
    raw_onnx[0] ^= 0xFF
    (tampered / "model.onnx").write_bytes(bytes(raw_onnx))

    with pytest.raises(ValueError, match="SHA-256"):
        orchestrator.stage_and_promote_model_pack(
            tampered,
            deck_id="dragon_ramp",
            staging_root=staging_root,
            live_models_dir=live_models,
            run_id="run_tampered",
            verify_pt_load=True,
        )
    assert (staging_root / "incomplete" / "run_tampered" / "dragon_ramp").is_dir()
    assert (old_live / "model.onnx").read_bytes() == b"OLD_LIVE_ONNX_V1"

    # 5.2 错 deck_id -> 被拒收并落入 incomplete/
    wrong_deck = _build_pack(
        tmp_path / "src_wrong_deck",
        "dragon_ramp",
        passed=True,
        report_deck_id="sword_midrange",
    )
    with pytest.raises(ValueError, match="不匹配"):
        orchestrator.stage_and_promote_model_pack(
            wrong_deck,
            deck_id="dragon_ramp",
            staging_root=staging_root,
            live_models_dir=live_models,
            run_id="run_wrong_deck",
            verify_pt_load=True,
        )
    assert (staging_root / "incomplete" / "run_wrong_deck" / "dragon_ramp").is_dir()
    assert (old_live / "model.onnx").read_bytes() == b"OLD_LIVE_ONNX_V1"

    # 5.3 passed=False 完整包 -> 归入 rejected/，不上线、不覆盖旧模型
    rej_pack = _build_pack(tmp_path / "src_rejected", "dragon_ramp", passed=False)
    rej_res = orchestrator.stage_and_promote_model_pack(
        rej_pack,
        deck_id="dragon_ramp",
        staging_root=staging_root,
        live_models_dir=live_models,
        run_id="run_rejected",
        verify_pt_load=True,
    )
    assert rej_res["status"] == "rejected"
    assert rej_res["promoted"] is False
    assert (staging_root / "rejected" / "run_rejected" / "dragon_ramp").is_dir()
    assert (old_live / "model.onnx").read_bytes() == b"OLD_LIVE_ONNX_V1"

    # 5.4 passed=True 完整包 -> 归入 passed/ 并原子切换上线 + 备份旧版 + 更新指针
    good_pack = _build_pack(tmp_path / "src_passed", "dragon_ramp", passed=True)
    ok_res = orchestrator.stage_and_promote_model_pack(
        good_pack,
        deck_id="dragon_ramp",
        staging_root=staging_root,
        live_models_dir=live_models,
        run_id="run_passed",
        verify_pt_load=True,
    )
    assert ok_res["status"] == "passed"
    assert ok_res["promoted"] is True
    assert (staging_root / "passed" / "run_passed" / "dragon_ramp").is_dir()
    assert (live_models / "dragon_ramp" / "model.onnx").read_bytes() == b"NEW_ONNX_V2"
    backup_dir = Path(ok_res["backup_dir"])
    assert (backup_dir / "model.onnx").read_bytes() == b"OLD_LIVE_ONNX_V1"
    pointer = json.loads((live_models / ".pointers" / "dragon_ramp.json").read_text(encoding="utf-8"))
    assert pointer["current_run_id"] == "run_passed"

    # 5.5 压缩包 extract_colab_output_bundle 篡改 1 字节拒收且不污染目标目录
    tar_path = tmp_path / "tampered_bundle.tar.gz"
    src_file = tmp_path / "payload.bin"
    src_file.write_bytes(b"ORIGINAL_PAYLOAD")
    manifest_bad = {
        "version": 1,
        "run_id": "r1",
        "files": [
            {
                "path": "models/dragon_ramp/model.onnx",
                "size": len(b"ORIGINAL_PAYLOAD"),
                "sha256": orchestrator.compute_file_sha256(src_file),
            }
        ],
    }
    src_file.write_bytes(b"TAMPERED_PAYLOAD")  # 长度相同但内容篡改
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(src_file, arcname="models/dragon_ramp/model.onnx")
        m_path = tmp_path / "m.json"
        m_path.write_text(json.dumps(manifest_bad), encoding="utf-8")
        tf.add(m_path, arcname="manifest.json")

    extract_dest = tmp_path / "extract_clean"
    with pytest.raises(ValueError, match="SHA-256"):
        orchestrator.extract_colab_output_bundle(tar_path, extract_dest, verify_manifest=True)
    assert not (extract_dest / "models" / "dragon_ramp" / "model.onnx").exists()


# ---- 6. 事故 5: tools/colab_guard.py 离线演练（断网续拉、坏包拒收、幂等、死进程告警、退出码 2、禁自动建实例） ----


def test_colab_guard_disconnect_resume_tamper_idempotent_alerts_and_safety(tmp_path: Path) -> None:
    remote_root = tmp_path / "remote_outbox"
    local_mirror = tmp_path / "local_guard"
    run_id = "guard_run_01"

    # 在模拟远端发布一个合法 stage_a
    sa_src = tmp_path / "stage_a.pt"
    sa_src.write_bytes(b"STAGE_A_WEIGHTS_BYTES")
    remote_worker._publish_outbox_stage(
        remote_root,
        run_id=run_id,
        deck_id="dragon_ramp",
        stage="stage_a",
        files_map={"stage_a.pt": sa_src},
    )
    remote_worker._write_heartbeat(
        remote_root,
        run_id,
        current_deck="dragon_ramp",
        current_stage="stage_b",
        completed_stages={"dragon_ramp": ["stage_a"]},
        failed_decks={},
        passed_decks=[],
        gate_failed_decks=[],
        done=False,
        exit_code=None,
    )

    # 6.1 模拟本机断网：第 1 次 sync_once 抛出 ConnectionError -> 记录告警不崩溃；恢复后第 2 次成功续拉
    net_down = {"down": True}
    alive_state = {"alive": True}

    def _transport_hook(op: str, _path: str) -> None:
        if net_down["down"]:
            raise ConnectionError("本地代理断连")

    backend = LocalDirColabBackend(
        source_root=remote_root,
        remote_prefix="/content/svwb_outbox",
        alive_checker=lambda _pid, _rid: alive_state["alive"],
        transport_hook=_transport_hook,
    )
    guard = ColabGuard(
        backend,
        run_id=run_id,
        remote_outbox="/content/svwb_outbox",
        local_dir=local_mirror,
    )
    assert guard.allow_auto_create is False
    assert backend.auto_create_runtime is False

    res_net_err = guard.sync_once()
    assert res_net_err.transport_error is not None
    assert any(a["event"] == "sync_transport_error" for a in res_net_err.alerts)

    # 恢复网络 -> 增量拉取 stage_a 成功
    net_down["down"] = False
    res_ok = guard.sync_once()
    assert res_ok.transport_error is None
    assert res_ok.downloaded_stages == ["dragon_ramp/stage_a"]
    assert (local_mirror / "mirror" / run_id / "dragon_ramp" / "stage_a" / "stage_a.pt").is_file()

    # 6.2 重复同步严格幂等：不产生任何新下载调用
    dl_count_before = len(backend.download_calls)
    res_idem = guard.sync_once()
    assert res_idem.downloaded_stages == []
    assert res_idem.skipped_stages == ["dragon_ramp/stage_a"]
    assert len(backend.download_calls) == dl_count_before

    # 6.3 坏包拒收：发布 stage_b 后篡改远端 1 字节 -> 拒收且不记入 synced_stages；修复后自动续拉成功
    sb_src = tmp_path / "stage_b.pt"
    sb_src.write_bytes(b"STAGE_B_WEIGHTS_BYTES")
    sb_dir = remote_worker._publish_outbox_stage(
        remote_root,
        run_id=run_id,
        deck_id="dragon_ramp",
        stage="stage_b",
        files_map={"stage_b.pt": sb_src},
    )
    corrupt_bytes = bytearray((sb_dir / "stage_b.pt").read_bytes())
    corrupt_bytes[0] ^= 0x01
    (sb_dir / "stage_b.pt").write_bytes(bytes(corrupt_bytes))

    res_bad = guard.sync_once()
    assert "dragon_ramp/stage_b" in res_bad.rejected_stages
    assert "dragon_ramp/stage_b" not in guard.state["synced_stages"]
    assert any(a["event"] == "corrupted_stage_rejected" for a in res_bad.alerts)

    # 修复远端文件后，下次 sync_once 自动重拉成功
    (sb_dir / "stage_b.pt").write_bytes(b"STAGE_B_WEIGHTS_BYTES")
    res_repaired = guard.sync_once()
    assert res_repaired.downloaded_stages == ["dragon_ramp/stage_b"]
    assert "dragon_ramp/stage_b" in guard.state["synced_stages"]

    # 6.4 远端进程死亡 + 心跳过期 -> 写告警日志
    alive_state["alive"] = False
    stale_guard = ColabGuard(
        backend,
        run_id=run_id,
        remote_outbox="/content/svwb_outbox",
        local_dir=local_mirror,
        heartbeat_timeout_sec=60.0,
        clock=lambda: time.time() + 1200.0,
    )
    res_dead = stale_guard.sync_once()
    assert any(a["event"] == "remote_process_dead" for a in res_dead.alerts)
    assert any(a["event"] == "heartbeat_stale" for a in res_dead.alerts)
    assert guard.alerts_path.is_file()

    # 6.5 远端退出码 2（门禁未过但正常交付）-> 不误判崩溃、不重跑，run_loop 立即正常退出
    alive_state["alive"] = False
    remote_worker._write_heartbeat(
        remote_root,
        run_id,
        current_deck=None,
        current_stage="done",
        completed_stages={"dragon_ramp": ["stage_a", "stage_b"]},
        failed_decks={},
        passed_decks=[],
        gate_failed_decks=["dragon_ramp"],
        done=True,
        exit_code=2,
    )
    history = guard.run_loop(interval_sec=0.0, max_iterations=5, stop_when_done=True)
    assert len(history) == 1
    assert history[0].remote_status == "completed_gate_failed"
    assert history[0].remote_exit_code == 2
    assert not any(a["event"] in ("remote_run_failed", "remote_process_dead") for a in history[0].alerts)

    # 6.6 McpStdioColabBackend 默认严禁自动建实例，且 run_colab_shell 强制 auto_create=False
    mcp_backend = McpStdioColabBackend(auto_create_runtime=False)
    with pytest.raises(PermissionError, match="默认禁止自动新建"):
        mcp_backend.call_tool("create_colab_runtime", {"accelerator": "L4"})

    captured_rpc: list[tuple[str, dict[str, Any]]] = []
    mcp_backend._ensure_started = lambda: None  # type: ignore[method-assign]
    mcp_backend._send_rpc = lambda method, params: (captured_rpc.append((method, params)), {"content": [{"type": "text", "text": "ok"}]})[1]  # type: ignore[method-assign]
    mcp_backend.call_tool("run_colab_shell", {"command": "echo hi", "auto_create": True})
    assert captured_rpc[-1][1]["arguments"]["auto_create"] is False


# ---- 7. 复审问题回归测试 [A-01] ~ [A-09] ----


def test_a01_packaged_tar_gz_promote_tamper_and_missing_deck_entries(tmp_path: Path) -> None:
    """[A-01] 真实 _package_outputs 产出的 .tar.gz 端到端验包、篡改拒收与缺条目拒收。"""
    from dataclasses import asdict

    models_dir = tmp_path / "models"
    deck_dir = models_dir / "dragon_ramp"
    deck_dir.mkdir(parents=True)
    torch.save({"version": 3, "deck_id": "dragon_ramp"}, deck_dir / "model.pt")
    (deck_dir / "model.onnx").write_bytes(b"ONNX_V3_REAL_PACK")
    rep = _make_gate_report("dragon_ramp", passed=True)
    (deck_dir / "eval_report.json").write_text(json.dumps(asdict(rep)), encoding="utf-8")

    # 1. 正常 _package_outputs 打包 -> 包含根 manifest.json 与单卡组 models/dragon_ramp/manifest.json，可原子上线
    good_tar = tmp_path / "good_out.tar.gz"
    remote_worker._package_outputs(models_dir, ["dragon_ramp"], good_tar, run_id="run_tar_ok")
    with tarfile.open(good_tar, "r:gz") as tf:
        names = set(tf.getnames())
    assert "manifest.json" in names
    assert "models/dragon_ramp/manifest.json" in names

    staging_root = tmp_path / "staging"
    live_models = tmp_path / "live_models"
    res = orchestrator.stage_and_promote_model_pack(
        good_tar,
        deck_id="dragon_ramp",
        staging_root=staging_root,
        live_models_dir=live_models,
        run_id="run_tar_ok",
        require_manifest=True,
        verify_pt_load=True,
    )
    assert res["status"] == "passed"
    assert res["promoted"] is True
    assert res["manifest_sha256"]
    assert (live_models / "dragon_ramp" / "model.onnx").read_bytes() == b"ONNX_V3_REAL_PACK"
    assert (live_models / "dragon_ramp" / "manifest.json").is_file()

    # 1b. 兼容仅含根 manifest.json（无单卡组 manifest.json）的历史包：验过根清单后自动生成单卡组 manifest.json
    root_only_tar = tmp_path / "root_only.tar.gz"
    extract_tmp = tmp_path / "repack_root_only"
    extract_tmp.mkdir()
    with tarfile.open(good_tar, "r:gz") as tf:
        tf.extractall(extract_tmp, filter="data")
    root_manifest = json.loads((extract_tmp / "manifest.json").read_text(encoding="utf-8"))
    root_manifest["files"] = [
        it for it in root_manifest["files"] if it["path"] != "models/dragon_ramp/manifest.json"
    ]
    (extract_tmp / "manifest.json").write_text(json.dumps(root_manifest), encoding="utf-8")
    with tarfile.open(root_only_tar, "w:gz") as tf:
        for rel in ("manifest.json", "models/dragon_ramp/model.pt", "models/dragon_ramp/model.onnx", "models/dragon_ramp/eval_report.json"):
            tf.add(extract_tmp / rel, arcname=rel)
    res_root_only = orchestrator.stage_and_promote_model_pack(
        root_only_tar,
        deck_id="dragon_ramp",
        staging_root=staging_root,
        live_models_dir=live_models,
        run_id="run_tar_root_only",
        require_manifest=True,
    )
    assert res_root_only["status"] == "passed"
    assert (live_models / "dragon_ramp" / "manifest.json").is_file()

    # 2. 篡改 .tar.gz 内权重 1 字节 -> 即使 require_manifest=False 也绝不允许绕过根清单校验，必须拒收入 incomplete/
    tampered_tar = tmp_path / "tampered_out.tar.gz"
    tamper_dir = tmp_path / "repack_tampered"
    tamper_dir.mkdir()
    with tarfile.open(good_tar, "r:gz") as tf:
        tf.extractall(tamper_dir, filter="data")
    onnx_bytes = bytearray((tamper_dir / "models/dragon_ramp/model.onnx").read_bytes())
    onnx_bytes[0] ^= 0xFF
    (tamper_dir / "models/dragon_ramp/model.onnx").write_bytes(bytes(onnx_bytes))
    with tarfile.open(tampered_tar, "w:gz") as tf:
        for p in sorted(tamper_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(tamper_dir).as_posix())

    with pytest.raises(ValueError, match="SHA-256"):
        orchestrator.stage_and_promote_model_pack(
            tampered_tar,
            deck_id="dragon_ramp",
            staging_root=staging_root,
            live_models_dir=live_models,
            run_id="run_tar_tampered",
            require_manifest=False,
        )
    assert (staging_root / "incomplete" / "run_tar_tampered" / "dragon_ramp").is_dir()

    # 3. 根清单缺失目标卡组必需条目 -> 即使文件本身在包内且根清单其他条目校验通过，也必须拒收入 incomplete/
    missing_entry_tar = tmp_path / "missing_entry.tar.gz"
    me_dir = tmp_path / "repack_missing_entry"
    me_dir.mkdir()
    with tarfile.open(good_tar, "r:gz") as tf:
        tf.extractall(me_dir, filter="data")
    (me_dir / "models/dragon_ramp/manifest.json").unlink()
    dummy_other = me_dir / "models" / "sparring_net" / "model.pt"
    dummy_other.parent.mkdir(parents=True, exist_ok=True)
    dummy_other.write_bytes(b"SPARRING_ONLY")
    partial_manifest = {
        "version": 1,
        "run_id": "run_missing_entry",
        "files": [
            {
                "path": "models/sparring_net/model.pt",
                "size": dummy_other.stat().st_size,
                "sha256": orchestrator.compute_file_sha256(dummy_other),
            }
        ],
    }
    (me_dir / "manifest.json").write_text(json.dumps(partial_manifest), encoding="utf-8")
    with tarfile.open(missing_entry_tar, "w:gz") as tf:
        for p in sorted(me_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(me_dir).as_posix())

    with pytest.raises(ValueError, match="缺少目标卡组必需条目"):
        orchestrator.stage_and_promote_model_pack(
            missing_entry_tar,
            deck_id="dragon_ramp",
            staging_root=staging_root,
            live_models_dir=live_models,
            run_id="run_tar_missing_entry",
            require_manifest=False,
        )
    assert (staging_root / "incomplete" / "run_tar_missing_entry" / "dragon_ramp").is_dir()


def test_a02_cli_argparse_errors_return_1_not_2() -> None:
    """[A-02] 非法参数与未知选项返回 1（绝不与门禁未过退出码 2 混淆），--help 保持返回 0。"""
    assert remote_worker.main(["--preset", "invalid"]) == 1
    assert remote_worker.main(["--definitely-unknown-flag"]) == 1
    assert remote_worker.main(["--help"]) == 0


def test_a03_mcp_stdio_rpc_timeout_unblocks_and_closes_hung_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[A-03] 假子进程卡死不输出且狂吐 stderr 时，_send_rpc 在短 timeout_sec 内准时超时并杀掉进程。"""
    hung_script = (
        "import sys, time\n"
        "for i in range(200):\n"
        "    sys.stderr.write(f'noise-{i}\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(30)\n"
    )
    cfg_path = tmp_path / "mcp_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "colab": {
                        "command": sys.executable,
                        "args": ["-c", hung_script],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    backend = McpStdioColabBackend(mcp_config_path=cfg_path, timeout_sec=0.3)
    spawned_procs: list[subprocess.Popen[Any]] = []
    orig_popen = subprocess.Popen

    def _spy_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        p = orig_popen(*args, **kwargs)
        spawned_procs.append(p)
        return p

    monkeypatch.setattr(subprocess, "Popen", _spy_popen)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="超时"):
        backend._ensure_started()
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0  # 远小于子进程 30s 阻塞时长（兼容高负载下 Windows 启动抖动）
    assert backend._proc is None
    assert backend._initialized is False
    assert len(spawned_procs) == 1
    assert spawned_procs[0].poll() is not None
    assert len(backend._stderr_tail) <= 50


def test_a04_path_traversal_and_shell_injection_blocked(tmp_path: Path) -> None:
    """[A-04] 拦截跨平台路径穿越目录名、bash 注入命令与非法 deck_id，绝不删越界目录。"""
    # 1. orchestrator 非法 deck_id 立即报错拒收
    dummy_pack = tmp_path / "pack"
    dummy_pack.mkdir()
    with pytest.raises(ValueError, match="非法 deck_id"):
        orchestrator.stage_and_promote_model_pack(
            dummy_pack,
            deck_id="../escape",
            staging_root=tmp_path / "staging",
            live_models_dir=tmp_path / "live",
            run_id="safe_run",
        )

    # 2. colab_guard 拦截远端返回的恶意目录名，绝不触碰越界目录
    sentinel_evil = tmp_path / "evil"
    sentinel_evil.mkdir()
    sentinel_file = sentinel_evil / "must_survive.txt"
    sentinel_file.write_text("KEEP_ME", encoding="utf-8")

    class _MaliciousRemoteBackend(LocalDirColabBackend):
        def list_dir(self, remote_dir: str) -> list[dict[str, Any]]:
            if remote_dir.endswith("/safe_run_a04"):
                return [
                    {"name": r"a\..\..\evil", "path": f"{remote_dir}/a\\..\\..\\evil", "is_dir": True},
                    {"name": "$(touch pwn)", "path": f"{remote_dir}/$(touch pwn)", "is_dir": True},
                    {"name": "dragon_ramp", "path": f"{remote_dir}/dragon_ramp", "is_dir": True},
                ]
            if remote_dir.endswith("/dragon_ramp"):
                return [
                    {"name": r"..\evil", "path": f"{remote_dir}/..\\evil", "is_dir": True},
                ]
            return []

        def read_text(self, remote_path: str) -> str | None:
            return None

    local_guard_dir = tmp_path / "guard_local"
    guard = ColabGuard(
        _MaliciousRemoteBackend(tmp_path / "empty_src"),
        run_id="safe_run_a04",
        remote_outbox="/content/svwb_outbox",
        local_dir=local_guard_dir,
    )
    res = guard.sync_once()
    assert r"a\..\..\evil" in res.rejected_stages
    assert "$(touch pwn)" in res.rejected_stages
    assert r"dragon_ramp/..\evil" in res.rejected_stages
    assert any(a["event"] == "unsafe_remote_entry_rejected" for a in res.alerts)
    assert sentinel_file.read_text(encoding="utf-8") == "KEEP_ME"

    # 3. McpStdioColabBackend.list_dir 使用 shlex.quote 防止双引号命令注入
    mcp_backend = McpStdioColabBackend(auto_create_runtime=False)
    captured_cmds: list[str] = []
    mcp_backend.call_tool = lambda name, args: (captured_cmds.append(str(args["command"])), "[]")[1]  # type: ignore[method-assign]
    mcp_backend.list_dir('/content/$(touch pwn)/"bad"')
    assert len(captured_cmds) == 1
    assert "'/content/$(touch pwn)/\"bad\"'" in captured_cmds[0]


def test_a06_publish_outbox_stage_missing_file_and_final_onnx_auto_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[A-06] _publish_outbox_stage 缺文件直接抛 FileNotFoundError 且不写 COMPLETED.json；final 自动补导出 ONNX。"""
    outbox = tmp_path / "outbox"
    existing_pt = tmp_path / "model.pt"
    existing_pt.write_bytes(b"PT_BYTES")
    missing_onnx = tmp_path / "does_not_exist.onnx"

    with pytest.raises(FileNotFoundError, match="必需文件缺失"):
        remote_worker._publish_outbox_stage(
            outbox,
            run_id="r_missing",
            deck_id="dragon_ramp",
            stage="final",
            files_map={"model.pt": existing_pt, "model.onnx": missing_onnx},
        )
    assert not (outbox / "r_missing" / "dragon_ramp" / "final" / "COMPLETED.json").exists()

    # Stage B 未产出 onnx 时，final 自动调 _export_onnx_from_pt 补导出
    fake_repo = tmp_path / "repo_a06"
    (fake_repo / "models").mkdir(parents=True)
    exported_calls: list[Path] = []

    def _fake_stage_a(deck_id: str, cfg: Any) -> tuple[Path, Path]:
        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sa = out_dir / "stage_a.pt"
        sp = Path(cfg.sparring_ckpt)
        sp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"a": 1}, sa)
        torch.save({"sp": 1}, sp)
        return sa, sp

    def _fake_stage_b_no_onnx(deck_id: str, init_ckpt: Path | str, sparring_ckpt: Path | str, cfg: Any) -> Path:
        out_dir = Path(cfg.out_dir)
        sb = out_dir / "stage_b.pt"
        torch.save({"b": 1}, sb)
        # 故意不写 stage_b.onnx
        return sb

    def _fake_export(pt_p: Path, onnx_p: Path) -> Path:
        exported_calls.append(onnx_p)
        onnx_p.write_bytes(b"AUTO_EXPORTED_ONNX")
        return onnx_p

    monkeypatch.setattr(remote_worker, "run_stage_a_distillation", _fake_stage_a)
    monkeypatch.setattr(remote_worker, "run_stage_b_ppo_league", _fake_stage_b_no_onnx)
    monkeypatch.setattr(
        remote_worker,
        "evaluate_five_gates",
        lambda deck_id, candidate_ckpt, baseline_ckpt, cfg: _make_gate_report(deck_id, passed=True, delta=0.15),
    )
    monkeypatch.setattr(remote_worker, "_export_onnx_from_pt", _fake_export)

    rc = remote_worker.main(
        [
            "--decks",
            "dragon_ramp",
            "--preset",
            "fast",
            "--run-id",
            "run_auto_onnx",
            "--repo-root",
            str(fake_repo),
            "--outbox-dir",
            str(outbox),
            "--out-tar",
            str(tmp_path / "auto_onnx.tar.gz"),
            "--skip-build",
        ]
    )
    assert rc == 0
    assert len(exported_calls) == 1
    assert (outbox / "run_auto_onnx" / "dragon_ramp" / "final" / "model.onnx").read_bytes() == b"AUTO_EXPORTED_ONNX"


def test_a07_custom_decks_sparring_sha_empty_arena_and_npz_shape(tmp_path: Path) -> None:
    """[A-07] 打通 custom_decks_file、非零 sparring_games 下的 sparring_sha256、空串 arena_replay_npz 与 npz 形状校验。"""
    from svwb_ai.decks import DeckRegistry

    # 1. custom_decks_file 贯穿 job_config -> remote_worker -> preflight_check
    base_cards = list(DeckRegistry.default().ace_decks()["dragon_ramp"].cards)
    custom_path = tmp_path / "my_custom_decks.json"
    custom_deck_id = "custom_dragon_a07_test"
    custom_path.write_text(
        json.dumps(
            {
                "version": 1,
                "decks": [
                    {
                        "id": custom_deck_id,
                        "name": "A07 Custom Dragon",
                        "class_id": 4,
                        "cards": base_cards,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    job_cfg = orchestrator.build_colab_job_config(
        [custom_deck_id],
        preset="fast",
        custom_decks_file=custom_path,
    )
    assert "--custom-decks-file" in job_cfg["worker_args"]
    assert str(custom_path) in job_cfg["worker_args"]
    cfg_file = tmp_path / "job_a07.json"
    cfg_file.write_text(json.dumps(job_cfg), encoding="utf-8")
    resolved = remote_worker._resolve_cli_and_job_config(
        remote_worker.build_arg_parser().parse_args(["--job-config", str(cfg_file), "--skip-build"])
    )
    assert resolved["custom_decks_file"] == str(custom_path)
    summary = remote_worker.preflight_check(
        decks=[custom_deck_id],
        repo_root=REPO_ROOT,
        custom_decks_file=custom_path,
    )
    assert summary["decks"] == [custom_deck_id]

    # 2. 非零 sparring_games=64 + sparring_sha256 但陪练文件缺失 -> 必须报错
    missing_sp = tmp_path / "missing_sparring_a07.pt"
    with pytest.raises(FileNotFoundError, match="陪练文件不存在"):
        remote_worker.preflight_check(
            decks=["dragon_ramp"],
            repo_root=REPO_ROOT,
            sparring_games=64,
            sparring_ckpt=missing_sp,
            sparring_sha256="a" * 64,
        )

    # 3. 显式空串 --arena-replay-npz "" 必须报错，绝不静默跳过
    with pytest.raises(ValueError, match="arena_replay_npz"):
        orchestrator.build_colab_job_config(["dragon_ramp"], arena_replay_npz="")
    with pytest.raises(ValueError, match="arena-replay-npz"):
        remote_worker.preflight_check(
            decks=["dragon_ramp"],
            repo_root=REPO_ROOT,
            arena_replay_npz="",
        )
    assert remote_worker.main(["--decks", "dragon_ramp", "--skip-build", "--arena-replay-npz", ""]) == 1

    # 4. npz obs_v3 / oracle 形状异常校验
    bad_obs_npz = tmp_path / "bad_obs.npz"
    np.savez(
        bad_obs_npz,
        obs_v3=np.zeros((2, 512), dtype=np.uint8),
        oracle=np.zeros((2, 256), dtype=np.uint8),
        mask=np.ones((2, 112), dtype=np.uint8),
        action=np.zeros(2, dtype=np.int64),
        outcome=np.ones(2, dtype=np.float32),
        actor_class=np.asarray([4, 4], dtype=np.uint8),
        actor_rating=np.asarray([1700, 1700], dtype=np.int16),
    )
    with pytest.raises(ValueError, match="obs_v3 形状异常"):
        remote_worker.preflight_check(
            decks=["dragon_ramp"],
            repo_root=REPO_ROOT,
            arena_replay_npz=bad_obs_npz,
        )

    bad_oracle_npz = tmp_path / "bad_oracle.npz"
    np.savez(
        bad_oracle_npz,
        obs_v3=np.zeros((2, 1024), dtype=np.uint8),
        oracle=np.zeros((2, 128), dtype=np.uint8),
        mask=np.ones((2, 112), dtype=np.uint8),
        action=np.zeros(2, dtype=np.int64),
        outcome=np.ones(2, dtype=np.float32),
        actor_class=np.asarray([4, 4], dtype=np.uint8),
        actor_rating=np.asarray([1700, 1700], dtype=np.int16),
    )
    with pytest.raises(ValueError, match="oracle 形状异常"):
        remote_worker.preflight_check(
            decks=["dragon_ramp"],
            repo_root=REPO_ROOT,
            arena_replay_npz=bad_oracle_npz,
        )


def test_a08_colab_guard_stops_on_completed_error_and_main_returns_1(tmp_path: Path) -> None:
    """[A-08] 远端 done=True, exit_code=1 时同步已产出阶段后立即终止，不死循环且 main() 返回 1。"""
    import tools.colab_guard as colab_guard_mod

    remote_root = tmp_path / "remote_err"
    local_dir = tmp_path / "local_err"
    run_id = "guard_err_run"

    sa_src = tmp_path / "sa.pt"
    sa_src.write_bytes(b"STAGE_A_BEFORE_CRASH")
    remote_worker._publish_outbox_stage(
        remote_root,
        run_id=run_id,
        deck_id="dragon_ramp",
        stage="stage_a",
        files_map={"stage_a.pt": sa_src},
    )
    remote_worker._write_heartbeat(
        remote_root,
        run_id,
        current_deck=None,
        current_stage="done",
        completed_stages={"dragon_ramp": ["stage_a"]},
        failed_decks={"sword_midrange": "RuntimeError: OOM"},
        passed_decks=[],
        gate_failed_decks=[],
        done=True,
        exit_code=1,
    )

    backend = LocalDirColabBackend(source_root=remote_root, remote_prefix="/content/svwb_outbox")
    guard = ColabGuard(backend, run_id=run_id, remote_outbox="/content/svwb_outbox", local_dir=local_dir)
    history = guard.run_loop(interval_sec=0.0, max_iterations=5, stop_when_done=True)
    assert len(history) == 1
    assert history[0].remote_status == "completed_error"
    assert history[0].remote_exit_code == 1
    assert history[0].downloaded_stages == ["dragon_ramp/stage_a"]
    assert (local_dir / "mirror" / run_id / "dragon_ramp" / "stage_a" / "stage_a.pt").is_file()

    # 验证 CLI main()（非 --once）立即退出并返回 1
    rc = colab_guard_mod.main(
        [
            "--run-id",
            run_id,
            "--remote-outbox",
            "/content/svwb_outbox",
            "--local-dir",
            str(tmp_path / "local_err_cli"),
            "--backend",
            "local",
            "--local-source",
            str(remote_root),
            "--interval-sec",
            "0",
        ]
    )
    assert rc == 1
    assert (tmp_path / "local_err_cli" / "mirror" / run_id / "dragon_ramp" / "stage_a" / "stage_a.pt").is_file()


def test_a09_bootstrap_invalidates_import_caches_and_extract_rejects_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[A-09] bootstrap 落盘扩展后调用 importlib.invalidate_caches()；extract_colab_output_bundle 拒收 symlink/hardlink。"""
    import importlib
    import io

    invalidated = {"count": 0}
    orig_invalidate = importlib.invalidate_caches

    def _spy_invalidate() -> None:
        invalidated["count"] += 1
        orig_invalidate()

    monkeypatch.setattr(importlib, "invalidate_caches", _spy_invalidate)
    fake_repo = tmp_path / "repo_bs"
    (fake_repo / "svwb_ai").mkdir(parents=True)
    prebuilt = tmp_path / "prebuilt_swb.bin"
    prebuilt.write_bytes(b"EXT_BYTES")
    bootstrap.install_or_build_swb_core(fake_repo, prebuilt_so=prebuilt)
    assert invalidated["count"] >= 1

    # 含 symlink 成员的 tar 包必须直接抛 ValueError 拒收
    sym_tar = tmp_path / "symlink_attack.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        good = tarfile.TarInfo(name="models/dragon_ramp/ok.txt")
        payload = b"ok"
        good.size = len(payload)
        tf.addfile(good, io.BytesIO(payload))

        link = tarfile.TarInfo(name="models/dragon_ramp/evil_link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tf.addfile(link)

    dest = tmp_path / "extract_sym_dest"
    with pytest.raises(ValueError, match="符号链接或硬链接"):
        orchestrator.extract_colab_output_bundle(sym_tar, dest)
    assert not (dest / "models" / "dragon_ramp" / "ok.txt").exists()

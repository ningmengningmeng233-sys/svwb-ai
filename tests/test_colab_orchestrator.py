"""Task 4 Colab 炼丹编排器、一键卡组注册 CLI 与模型包门禁校验器 TDD 测试。"""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from svwb_ai.decks.deckcode import encode_byd1_deckcode, encode_cn_deckcode
from svwb_ai.decks.registry import DeckRegistry


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_valid_dragon_deckcode(fmt: str = "byd1") -> str:
    reg = DeckRegistry.default()
    dragon = reg.ace_decks()["dragon_ramp"]
    if fmt == "byd1":
        return encode_byd1_deckcode(dragon.class_id, dragon.cards)
    if fmt == "cn":
        return encode_cn_deckcode(dragon.class_id, dragon.cards)
    raise ValueError(fmt)


def test_build_colab_bundle_contents_and_exclusions(tmp_path: Path) -> None:
    from svwb_ai.colab_pipeline.orchestrator import build_colab_bundle

    # 在临时工程副本中放入模拟敏感文件与缓存，验证打包器严格过滤
    fake_repo = tmp_path / "repo"
    (fake_repo / "svwb_ai" / "__pycache__").mkdir(parents=True)
    (fake_repo / "svwb_ai" / "__init__.py").write_text("# init\n", encoding="utf-8")
    (fake_repo / "svwb_ai" / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (fake_repo / "svwb_ai" / "swb_core.pyd").write_bytes(b"pyd")

    (fake_repo / "vendor" / "swb-core" / "src").mkdir(parents=True)
    (fake_repo / "vendor" / "swb-core" / "src" / "lib.rs").write_text("// rs\n", encoding="utf-8")
    (fake_repo / "vendor" / "swb-core" / "Cargo.toml").write_text("[package]\nname='swb-core'\n", encoding="utf-8")
    (fake_repo / "vendor" / "swb-core" / "target" / "release").mkdir(parents=True)
    (fake_repo / "vendor" / "swb-core" / "target" / "release" / "huge.rlib").write_bytes(b"0" * 1024)

    (fake_repo / "data" / "decks").mkdir(parents=True)
    (fake_repo / "data" / "decks" / "ace_decks.json").write_text("{}", encoding="utf-8")
    (fake_repo / "pyproject.toml").write_text("[project]\nname='svwb-ai'\n", encoding="utf-8")

    (fake_repo / ".git" / "objects").mkdir(parents=True)
    (fake_repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (fake_repo / "models" / "dragon_ramp").mkdir(parents=True)
    (fake_repo / "models" / "dragon_ramp" / "model.pt").write_bytes(b"weights")
    (fake_repo / ".env").write_text("SECRET_KEY=should_not_leak\n", encoding="utf-8")
    (fake_repo / "credentials.json").write_text("{}", encoding="utf-8")

    out_tar = tmp_path / "colab_bundle.tar.gz"
    result = build_colab_bundle(
        out_tar,
        deck_specs=["dragon_ramp", "rune_experiment"],
        repo_root=fake_repo,
    )

    assert result == out_tar
    assert out_tar.is_file()
    assert out_tar.stat().st_size < 12 * 1024 * 1024

    with tarfile.open(out_tar, "r:gz") as tf:
        names = tf.getnames()

    assert "svwb_ai/__init__.py" in names
    assert "vendor/swb-core/Cargo.toml" in names
    assert "vendor/swb-core/src/lib.rs" in names
    assert "data/decks/ace_decks.json" in names
    assert "pyproject.toml" in names

    assert not any(n == ".git" or n.startswith(".git/") for n in names)
    assert not any(n == "models" or n.startswith("models/") for n in names)
    assert not any("__pycache__" in n for n in names)
    assert not any(n.endswith(".pyd") or n.endswith(".pyc") for n in names)
    assert not any("vendor/swb-core/target" in n for n in names)
    assert not any(n.endswith(".env") or "credentials" in n for n in names)


def test_build_colab_bundle_real_repo_under_12mb(tmp_path: Path) -> None:
    from svwb_ai.colab_pipeline.orchestrator import build_colab_bundle

    out_tar = tmp_path / "real_bundle.tar.gz"
    build_colab_bundle(
        out_tar,
        deck_specs=["dragon_ramp", "rune_experiment", "sword_midrange"],
        repo_root=REPO_ROOT,
    )
    assert out_tar.is_file()
    size_bytes = out_tar.stat().st_size
    assert 10_000 < size_bytes < 12 * 1024 * 1024

    with tarfile.open(out_tar, "r:gz") as tf:
        names = set(tf.getnames())

    assert "pyproject.toml" in names
    assert "vendor/swb-core/Cargo.toml" in names
    assert any(n.startswith("svwb_ai/") for n in names)
    assert any(n.startswith("data/") for n in names)
    assert not any(n.startswith(".git/") or n == ".git" for n in names)
    assert not any(n.startswith("models/") or n == "models" for n in names)
    assert not any("vendor/swb-core/target" in n for n in names)
    assert not any(n.endswith(".pyd") for n in names)


@pytest.mark.parametrize("fmt", ["byd1", "cn"])
def test_train_deck_cli_registers_custom_deck_and_generates_config(
    tmp_path: Path,
    fmt: str,
) -> None:
    deckcode = _make_valid_dragon_deckcode(fmt)
    custom_decks_file = tmp_path / "custom_decks.json"
    out_config = tmp_path / "colab_job.json"
    custom_name = f"my_custom_{fmt}"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "svwb_ai.train_deck",
            "--deck",
            deckcode,
            "--name",
            custom_name,
            "--preset",
            "fast",
            "--custom-decks-file",
            str(custom_decks_file),
            "--out-config",
            str(out_config),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert custom_decks_file.is_file()
    assert out_config.is_file()

    reg_data = json.loads(custom_decks_file.read_text(encoding="utf-8"))
    decks = reg_data.get("decks", [])
    assert len(decks) == 1
    entry = decks[0]
    assert entry["name"] == custom_name
    assert entry["class_id"] == 4
    assert len(entry["cards"]) == 40

    job_cfg = json.loads(out_config.read_text(encoding="utf-8"))
    assert entry["id"] in job_cfg["deck_ids"]
    assert job_cfg["preset"] == "fast"
    assert "H100" in job_cfg["gpu_preference"]
    assert "remote_worker" in job_cfg["remote_command"]


def test_validate_downloaded_model_pack_accepts_complete_and_rejects_invalid(tmp_path: Path) -> None:
    from svwb_ai.colab_pipeline.orchestrator import validate_downloaded_model_pack
    from svwb_ai.rl.gates import GateReport

    valid_pack = tmp_path / "dragon_ramp"
    valid_pack.mkdir()
    (valid_pack / "model.pt").write_bytes(b"pt-bytes")
    (valid_pack / "model.onnx").write_bytes(b"onnx-bytes")
    valid_report = {
        "deck_id": "dragon_ramp",
        "passed": True,
        "legality_errors": 0,
        "legality_games": 1000,
        "lethal_pass_rate": 1.0,
        "lethal_solved": 100,
        "lethal_total": 100,
        "tactical_top1": 0.72,
        "tactical_q_regret": 0.03,
        "tactical_total": 120,
        "candidate_winrate": 0.64,
        "baseline_winrate": 0.50,
        "winrate_delta": 0.14,
        "crn_games": 400,
        "latency_ms_p95": 4.2,
        "details": {"raw_policy_lethal_rate": 0.95},
    }
    (valid_pack / "eval_report.json").write_text(json.dumps(valid_report), encoding="utf-8")

    report = validate_downloaded_model_pack(valid_pack)
    assert isinstance(report, GateReport)
    assert report.passed is True
    assert report.deck_id == "dragon_ramp"
    assert report.lethal_pass_rate == 1.0

    # 缺少 model.onnx 必须拒绝
    missing_onnx = tmp_path / "missing_onnx"
    missing_onnx.mkdir()
    (missing_onnx / "model.pt").write_bytes(b"pt-bytes")
    (missing_onnx / "eval_report.json").write_text(json.dumps(valid_report), encoding="utf-8")
    with pytest.raises((FileNotFoundError, ValueError)):
        validate_downloaded_model_pack(missing_onnx)

    # passed == False 必须拒绝
    failed_gate = tmp_path / "failed_gate"
    failed_gate.mkdir()
    (failed_gate / "model.pt").write_bytes(b"pt-bytes")
    (failed_gate / "model.onnx").write_bytes(b"onnx-bytes")
    bad_report = dict(valid_report, passed=False)
    (failed_gate / "eval_report.json").write_text(json.dumps(bad_report), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_downloaded_model_pack(failed_gate)


def test_build_colab_bundle_excludes_npz_pt_onnx_and_wires_arena_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from svwb_ai.colab_pipeline import remote_worker
    from svwb_ai.colab_pipeline.orchestrator import build_colab_bundle, build_colab_job_config
    from svwb_ai.rl.gates import GateReport
    from svwb_ai import train_deck

    # 1. 验证 build_colab_bundle 严格排除 data/ 下的 .npz / .pt / .onnx，防止撑爆 12 MB 上限
    fake_repo = tmp_path / "repo_npz"
    (fake_repo / "svwb_ai").mkdir(parents=True)
    (fake_repo / "svwb_ai" / "__init__.py").write_text("# init\n", encoding="utf-8")
    (fake_repo / "data" / "decks").mkdir(parents=True)
    (fake_repo / "data" / "decks" / "ace_decks.json").write_text("{}", encoding="utf-8")
    (fake_repo / "data" / "decks" / "arena_s11_replays.npz").write_bytes(b"NPZ" * 1024)
    (fake_repo / "data" / "decks" / "tmp_weights.pt").write_bytes(b"PT" * 512)
    (fake_repo / "data" / "decks" / "tmp_weights.onnx").write_bytes(b"ONNX" * 512)

    out_tar = tmp_path / "bundle_no_npz.tar.gz"
    build_colab_bundle(out_tar, deck_specs=["u_rune_sylva_spell_s11"], repo_root=fake_repo)
    with tarfile.open(out_tar, "r:gz") as tf:
        names = tf.getnames()
    assert "data/decks/ace_decks.json" in names
    assert not any(n.endswith((".npz", ".pt", ".onnx")) for n in names)

    # 2. 验证 build_colab_job_config 与 train_deck 端到端透传 arena / lr / select-best 参数
    job_default = build_colab_job_config(["u_rune_sylva_spell_s11"], preset="fast")
    assert job_default["arena_replay_npz"] is None
    assert job_default["cosine_lr"] is True
    assert job_default["select_best"] is True
    assert "--arena-replay-npz" not in job_default["remote_command"]
    assert "--no-cosine-lr" not in job_default["remote_command"]
    assert "--no-select-best" not in job_default["remote_command"]

    job_arena = build_colab_job_config(
        ["u_rune_sylva_spell_s11"],
        preset="full",
        use_discrete_hand_emb=True,
        arena_replay_npz="/content/arena_s11_replays.npz",
        arena_bc_weight=0.4,
        arena_min_rating=1600,
        cosine_lr=False,
        select_best=False,
    )
    cmd = job_arena["remote_command"]
    assert "--arena-replay-npz /content/arena_s11_replays.npz" in cmd
    assert "--arena-bc-weight 0.4" in cmd
    assert "--arena-min-rating 1600" in cmd
    assert "--no-cosine-lr" in cmd
    assert "--no-select-best" in cmd
    assert job_arena["arena_replay_npz"] == "/content/arena_s11_replays.npz"
    assert job_arena["cosine_lr"] is False
    assert job_arena["select_best"] is False

    out_cfg = tmp_path / "job_arena.json"
    rc_td = train_deck.main(
        [
            "--deck",
            "u_rune_sylva_spell_s11",
            "--preset",
            "fast",
            "--arena-replay-npz",
            "data/decks/arena_s11_replays.npz",
            "--arena-bc-weight",
            "0.25",
            "--arena-min-rating",
            "1650",
            "--no-cosine-lr",
            "--no-select-best",
            "--out-config",
            str(out_cfg),
        ]
    )
    assert rc_td == 0
    saved = json.loads(out_cfg.read_text(encoding="utf-8"))
    assert "--arena-replay-npz data/decks/arena_s11_replays.npz" in saved["remote_command"]
    assert "--arena-bc-weight 0.25" in saved["remote_command"]
    assert "--arena-min-rating 1650" in saved["remote_command"]
    assert "--no-cosine-lr" in saved["remote_command"]
    assert "--no-select-best" in saved["remote_command"]

    # 3. 验证 remote_worker CLI 解析并透传到 run_remote_training（显式传入才启用）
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
            "--arena-replay-npz",
            "data/decks/arena_s11_replays.npz",
            "--arena-bc-weight",
            "0.45",
            "--arena-min-rating",
            "1600",
            "--no-cosine-lr",
            "--no-select-best",
        ]
    )
    assert rc_rw == 0
    assert captured["arena_replay_npz"] == "data/decks/arena_s11_replays.npz"
    assert captured["arena_bc_weight"] == 0.45
    assert captured["arena_min_rating"] == 1600
    assert captured["cosine_lr"] is False
    assert captured["select_best"] is False

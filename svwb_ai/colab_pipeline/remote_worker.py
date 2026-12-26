"""Colab H100/A100 远端全火力炼丹工作器：编译 Rust 引擎、BF16/TF32 加速、Stage A/B/C 训练与打包。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from typing import Any

import torch

from svwb_ai.decks import DeckRegistry, DeckSpec
from svwb_ai.decks.registry import VALID_OPPONENT_POOLS
from svwb_ai.rl.distill import DistillConfig, run_stage_a_distillation
from svwb_ai.rl.gates import GateConfig, GateReport, evaluate_five_gates
from svwb_ai.rl.ppo_league import PPOConfig, run_stage_b_ppo_league

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]

PRESETS: dict[str, dict[str, int]] = {
    "full": {
        "distill_games": 512,
        "sparring_games": 512,
        "distill_epochs": 8,
        "ppo_updates": 80,
        "num_envs": 2048,
        "rollout_steps": 64,
        "crn_pairs": 200,
        "legality_games": 1000,
    },
    "fast": {
        "distill_games": 64,
        "sparring_games": 64,
        "distill_epochs": 3,
        "ppo_updates": 12,
        "num_envs": 256,
        "rollout_steps": 32,
        "crn_pairs": 40,
        "legality_games": 100,
    },
}


def configure_cuda_acceleration() -> dict[str, Any]:
    """启用 PyTorch TF32 与检查 BF16/AMP CUDA 加速能力。"""
    cuda_ok = torch.cuda.is_available()
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
    if cuda_ok:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    return {
        "cuda": cuda_ok,
        "bf16": bf16_ok,
        "device_name": device_name,
        "cpu_count": os.cpu_count() or 4,
    }


def _find_cargo_bin() -> str | None:
    found = shutil.which("cargo")
    if found:
        return found
    home_cargo = Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
    if home_cargo.is_file():
        cargo_dir = str(home_cargo.parent)
        if cargo_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = cargo_dir + os.pathsep + os.environ.get("PATH", "")
        return str(home_cargo)
    return None


def ensure_rust_and_build_swb_core(
    repo_root: Path,
    cargo_profile: str = "release",
) -> Path:
    """在 Colab Linux 上自动安装 Rust 工具链（如缺失）并编译拷贝 svwb_ai/swb_core.so。"""
    cargo_bin = _find_cargo_bin()
    if cargo_bin is None:
        if os.name == "nt":
            raise RuntimeError("Windows 环境未检测到 cargo，请先加载 Rust 工具链环境")
        install_cmd = (
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs "
            "| sh -s -- -y --default-toolchain stable"
        )
        subprocess.run(["bash", "-lc", install_cmd], check=True)
        cargo_bin = _find_cargo_bin()
        if cargo_bin is None:
            raise RuntimeError("rustup 安装完成但仍未找到 cargo 可执行文件")

    crate_dir = repo_root / "vendor" / "swb-core"
    cmd = [cargo_bin, "build", "--features", "python-numpy"]
    if cargo_profile == "release":
        cmd.append("--release")
    else:
        cmd.extend(["--profile", cargo_profile])

    subprocess.run(cmd, cwd=str(crate_dir), check=True)

    subdir = "debug" if cargo_profile == "dev" else cargo_profile
    target_dir = crate_dir / "target" / subdir
    if os.name == "nt":
        src_lib = target_dir / "swb_core.dll"
        dst_lib = repo_root / "svwb_ai" / "swb_core.pyd"
    elif sys.platform == "darwin":
        src_lib = target_dir / "libswb_core.dylib"
        dst_lib = repo_root / "svwb_ai" / "swb_core.so"
    else:
        src_lib = target_dir / "libswb_core.so"
        dst_lib = repo_root / "svwb_ai" / "swb_core.so"

    if not src_lib.is_file():
        raise FileNotFoundError(f"Rust 编译产物未找到：{src_lib}")

    dst_lib.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_lib, dst_lib)
    return dst_lib


def _register_custom_decks_into_registry(custom_decks_path: Path | None) -> None:
    """将 data/decks/custom_decks.json 中的自定义卡组注入默认注册表，复用已有 RL 管线。"""
    if custom_decks_path is None or not custom_decks_path.is_file():
        return
    raw = json.loads(custom_decks_path.read_text(encoding="utf-8"))
    registry = DeckRegistry.default()
    for row in raw.get("decks", []):
        spec = DeckSpec(
            id=str(row["id"]),
            name=str(row["name"]),
            class_id=int(row["class_id"]),
            cards=[int(x) for x in row["cards"]],
            archetype=str(row.get("archetype", "custom")),
            log_prior=float(row.get("log_prior", 0.0)),
            key_cards=[int(x) for x in row.get("key_cards", [])],
            description=str(row.get("description", "")),
        )
        registry._aces[spec.id] = spec  # noqa: SLF001


def _sparring_arcname(
    sparring_pt: Path,
    models_dir: Path,
    repo_root: Path | None = None,
) -> str:
    """计算陪练网权重在回传压缩包中的相对归档路径（保留 models/sparring_net* 隔离目录）。"""
    resolved_sparring = sparring_pt.resolve()
    bases: list[Path] = []
    if repo_root is not None:
        bases.append(Path(repo_root).resolve())
    bases.append(models_dir.resolve().parent)
    for base in bases:
        try:
            rel = resolved_sparring.relative_to(base).as_posix()
            if rel and not rel.startswith(".."):
                return rel
        except ValueError:
            continue
    try:
        rel_models = resolved_sparring.relative_to(models_dir.resolve()).as_posix()
        return f"models/{rel_models}"
    except ValueError:
        return f"models/{sparring_pt.parent.name}/{sparring_pt.name}"


def _package_outputs(
    models_dir: Path,
    deck_ids: list[str],
    out_tar: Path,
    sparring_pt: Path | None = None,
    repo_root: Path | None = None,
) -> Path:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    actual_sparring = (
        Path(sparring_pt) if sparring_pt is not None else (models_dir / "sparring_net" / "model.pt")
    )
    with tarfile.open(out_tar, "w:gz", compresslevel=6) as tf:
        if actual_sparring.is_file():
            arc = _sparring_arcname(actual_sparring, models_dir, repo_root=repo_root)
            tf.add(actual_sparring, arcname=arc, recursive=False)

        for deck_id in deck_ids:
            deck_dir = models_dir / deck_id
            for fname in ("model.pt", "model.onnx", "eval_report.json"):
                fpath = deck_dir / fname
                if fpath.is_file():
                    tf.add(fpath, arcname=f"models/{deck_id}/{fname}", recursive=False)
    return out_tar


def run_remote_training(
    decks: list[str],
    preset: str = "full",
    repo_root: Path | None = None,
    out_tar: Path = Path("/content/svwb_out.tar.gz"),
    cargo_profile: str = "release",
    distill_games: int | None = None,
    sparring_games: int | None = None,
    ppo_updates: int | None = None,
    num_envs: int | None = None,
    crn_pairs: int | None = None,
    threads: int | None = None,
    skip_build: bool = False,
    d_model: int = 256,
    n_layers: int = 4,
    nhead: int = 8,
    teacher_worlds: int = 4,
    teacher_beam: int = 12,
    crn_worlds: int = 4,
    crn_beam: int = 12,
    use_discrete_hand_emb: bool = False,
    extra_train_decks: list[str] | None = None,
    distill_epochs: int | None = None,
    arena_replay_npz: Path | str | None = None,
    arena_bc_weight: float = 0.35,
    arena_min_rating: int = 1550,
    cosine_lr: bool = True,
    select_best: bool = True,
    opponent_pool: str = "all",
    sparring_ckpt: Path | str | None = None,
) -> dict[str, GateReport]:
    """在 Colab GPU 上执行全套 Stage A -> Stage B -> Stage C 训练与产物打包。"""
    root = Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT
    if preset not in PRESETS:
        raise ValueError(f"不支持的预设：{preset}")
    pool_norm = str(opponent_pool).strip().lower()
    if pool_norm not in VALID_OPPONENT_POOLS:
        raise ValueError(
            f"不支持的对手池：{opponent_pool!r}（仅支持 {', '.join(VALID_OPPONENT_POOLS)}）"
        )
    p = PRESETS[preset]

    if not skip_build:
        ensure_rust_and_build_swb_core(root, cargo_profile=cargo_profile)

    hw = configure_cuda_acceleration()
    n_threads = int(threads or min(16, max(4, hw["cpu_count"])))
    _register_custom_decks_into_registry(root / "data" / "decks" / "custom_decks.json")

    models_dir = root / "models"
    if sparring_ckpt is not None and str(sparring_ckpt).strip():
        cand_sparring = Path(str(sparring_ckpt).strip())
        shared_sparring_pt = cand_sparring if cand_sparring.is_absolute() else (root / cand_sparring)
    else:
        shared_sparring_pt = models_dir / "sparring_net" / "model.pt"
    shared_sparring_pt.parent.mkdir(parents=True, exist_ok=True)
    sparring_spec_str = _sparring_arcname(shared_sparring_pt, models_dir, repo_root=root)

    d_games = int(distill_games if distill_games is not None else p["distill_games"])
    s_games = int(sparring_games if sparring_games is not None else p["sparring_games"])
    b_updates = int(ppo_updates if ppo_updates is not None else p["ppo_updates"])
    b_envs = int(num_envs if num_envs is not None else p["num_envs"])
    c_pairs = int(crn_pairs if crn_pairs is not None else p["crn_pairs"])

    resolved_arena_npz: Path | None = None
    if arena_replay_npz is not None and str(arena_replay_npz).strip():
        cand_npz = Path(str(arena_replay_npz).strip())
        if not cand_npz.is_absolute() and not cand_npz.is_file() and (root / cand_npz).is_file():
            cand_npz = root / cand_npz
        resolved_arena_npz = cand_npz

    reports: dict[str, GateReport] = {}
    for deck_id in decks:
        deck_dir = models_dir / deck_id
        deck_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[remote_worker] >>> Start {deck_id}: d_games={d_games}, s_games={s_games}, "
            f"ppo_updates={b_updates}, num_envs={b_envs}, net={d_model}x{n_layers}h{nhead}, "
            f"discrete_hand_emb={use_discrete_hand_emb}, pool={pool_norm}, "
            f"sparring_ckpt={sparring_spec_str}, extra_decks={list(extra_train_decks or [])}, "
            f"device={hw['device_name']}",
            flush=True,
        )

        distill_cfg = DistillConfig(
            games=d_games,
            sparring_games=s_games,
            epochs=int(distill_epochs if distill_epochs is not None else p["distill_epochs"]),
            out_dir=deck_dir,
            threads=n_threads,
            worlds=int(teacher_worlds),
            beam=int(teacher_beam),
            reply=True,
            d_model=int(d_model),
            n_layers=int(n_layers),
            nhead=int(nhead),
            use_discrete_hand_emb=bool(use_discrete_hand_emb),
            amp=True,
            sparring_ckpt=shared_sparring_pt,
            extra_train_decks=tuple(extra_train_decks or ()),
            arena_replay_npz=resolved_arena_npz,
            arena_bc_weight=float(arena_bc_weight),
            arena_min_rating=int(arena_min_rating),
            cosine_lr=bool(cosine_lr),
            select_best_val=bool(select_best),
            opponent_pool=pool_norm,
        )
        stage_a_pt, returned_sparring = run_stage_a_distillation(deck_id, distill_cfg)
        if not shared_sparring_pt.is_file() and returned_sparring.is_file():
            shutil.copy2(returned_sparring, shared_sparring_pt)
        print(f"[remote_worker] Stage A complete for {deck_id}: {stage_a_pt}", flush=True)

        ppo_cfg = PPOConfig(
            num_envs=b_envs,
            rollout_steps=p["rollout_steps"],
            total_updates=b_updates,
            threads=n_threads,
            amp=True,
            out_dir=deck_dir,
            save_onnx=True,
            extra_train_decks=tuple(extra_train_decks or ()),
            cosine_lr=bool(cosine_lr),
            select_best_ckpt=bool(select_best),
            opponent_pool=pool_norm,
        )
        best_pt = run_stage_b_ppo_league(
            deck_id=deck_id,
            init_ckpt=stage_a_pt,
            sparring_ckpt=shared_sparring_pt,
            cfg=ppo_cfg,
        )
        print(f"[remote_worker] Stage B PPO complete for {deck_id}: {best_pt}", flush=True)

        final_pt = deck_dir / "model.pt"
        final_onnx = deck_dir / "model.onnx"
        if best_pt.resolve() != final_pt.resolve():
            shutil.copy2(best_pt, final_pt)
        best_onnx = best_pt.with_suffix(".onnx")
        if best_onnx.is_file() and best_onnx.resolve() != final_onnx.resolve():
            shutil.copy2(best_onnx, final_onnx)

        # Stage C-1: 真·强对手门禁（Candidate Net+Teacher vs 纯启发式 Teacher，不粗暴截断根节点）
        gate_cfg = GateConfig(
            legality_games=p["legality_games"],
            crn_pairs=c_pairs,
            crn_vs_teacher=True,
            crn_teacher_worlds=int(crn_worlds),
            crn_teacher_beam=int(crn_beam),
            crn_teacher_reply=True,
            crn_net_alpha=0.35,
            crn_net_prior_k=0,
            threads=min(12, n_threads),
            opponent_pool=pool_norm,
        )
        report = evaluate_five_gates(
            deck_id=deck_id,
            candidate_ckpt=final_pt,
            baseline_ckpt=None,
            cfg=gate_cfg,
        )
        # Stage C-2: 补充记录 Stage B vs Stage A 真实进步幅度
        ab_cfg = GateConfig(
            legality_games=16,
            lethal_limit=1,
            tactical_limit=1,
            crn_pairs=min(50, max(8, c_pairs)),
            crn_vs_teacher=False,
            require_tactical_gate=False,
            require_winrate_gain=False,
            threads=min(12, n_threads),
            opponent_pool=pool_norm,
        )
        ab_report = evaluate_five_gates(
            deck_id=deck_id,
            candidate_ckpt=final_pt,
            baseline_ckpt=stage_a_pt,
            cfg=ab_cfg,
        )
        selected_stage = "stage_b"
        # 若 Stage B 未能过关或不如 Stage A，自动对 Stage A 跑同标准门禁并择优晋级，绝不丢弃更强的蒸馏版
        if (not report.passed) or ab_report.winrate_delta < 0.0:
            stage_a_report = evaluate_five_gates(
                deck_id=deck_id,
                candidate_ckpt=stage_a_pt,
                baseline_ckpt=None,
                cfg=gate_cfg,
            )
            print(
                f"[remote_worker] Compare Stage A vs Stage B for {deck_id}: "
                f"stage_a_delta={stage_a_report.winrate_delta:+.1%} (passed={stage_a_report.passed}) "
                f"vs stage_b_delta={report.winrate_delta:+.1%} (passed={report.passed})",
                flush=True,
            )
            if (stage_a_report.passed and not report.passed) or (
                stage_a_report.passed == report.passed
                and stage_a_report.winrate_delta > report.winrate_delta
            ):
                from svwb_ai.rl.model import EntityActionNet

                shutil.copy2(stage_a_pt, final_pt)
                EntityActionNet.from_checkpoint(final_pt, device="cpu").export_onnx(final_onnx)
                report = stage_a_report
                selected_stage = "stage_a"

        report.details["selected_stage"] = selected_stage
        report.details["stage_b_vs_stage_a_winrate"] = float(ab_report.candidate_winrate)
        report.details["stage_b_vs_stage_a_delta"] = float(ab_report.winrate_delta)
        report.details["crn_net_alpha"] = gate_cfg.crn_net_alpha
        report.details["crn_net_prior_k"] = gate_cfg.crn_net_prior_k
        report.details["training_spec"] = {
            "distill_games": d_games,
            "sparring_games": s_games,
            "distill_epochs": int(distill_cfg.epochs),
            "ppo_updates": b_updates,
            "num_envs": b_envs,
            "rollout_steps": p["rollout_steps"],
            "d_model": int(d_model),
            "n_layers": int(n_layers),
            "nhead": int(nhead),
            "use_discrete_hand_emb": bool(use_discrete_hand_emb),
            "extra_train_decks": list(extra_train_decks or []),
            "arena_replay_npz": str(resolved_arena_npz) if resolved_arena_npz is not None else None,
            "arena_bc_weight": float(arena_bc_weight),
            "arena_min_rating": int(arena_min_rating),
            "cosine_lr": bool(cosine_lr),
            "select_best": bool(select_best),
            "opponent_pool": pool_norm,
            "sparring_ckpt": sparring_spec_str,
            "gpu": hw["device_name"],
        }
        (deck_dir / "eval_report.json").write_text(
            json.dumps(asdict(report), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"[remote_worker] Gate {deck_id}: passed={report.passed} "
            f"vs_teacher_wr={report.candidate_winrate:.1%} (n={report.crn_games}) "
            f"stage_b_vs_a={ab_report.candidate_winrate:.1%} "
            f"lethal={report.lethal_solved}/{report.lethal_total} "
            f"tac_top1={report.tactical_top1:.1%}",
            flush=True,
        )
        reports[deck_id] = report

    _package_outputs(
        models_dir,
        decks,
        Path(out_tar),
        sparring_pt=shared_sparring_pt,
        repo_root=root,
    )
    return reports


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Colab H100/A100 全火力训练工作器")
    parser.add_argument(
        "--decks",
        default="dragon_ramp,rune_experiment,sword_midrange",
        help="逗号分隔的训练卡组 ID 列表",
    )
    parser.add_argument("--preset", choices=("full", "fast"), default="full")
    parser.add_argument("--cargo-profile", default="release")
    parser.add_argument("--distill-games", type=int, default=None)
    parser.add_argument("--sparring-games", type=int, default=None)
    parser.add_argument("--ppo-updates", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--crn-pairs", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--teacher-worlds", type=int, default=4)
    parser.add_argument("--teacher-beam", type=int, default=12)
    parser.add_argument("--crn-worlds", type=int, default=4)
    parser.add_argument("--crn-beam", type=int, default=12)
    parser.add_argument(
        "--discrete-hand-emb",
        action="store_true",
        help="启用 V5 离散手牌费用/增幅/可用性与当前可用 PP 嵌入",
    )
    parser.add_argument(
        "--extra-train-decks",
        default="",
        help="逗号分隔的联合训练同职业变体卡组 ID 列表",
    )
    parser.add_argument("--distill-epochs", type=int, default=None)
    parser.add_argument(
        "--arena-replay-npz",
        default=None,
        help="显式指定 SV AiRENA S11 顶级对局 .npz 数据集路径（未传时不自动加载）",
    )
    parser.add_argument("--arena-bc-weight", type=float, default=0.35)
    parser.add_argument("--arena-min-rating", type=int, default=1550)
    parser.add_argument("--no-cosine-lr", action="store_true", help="关闭 Stage A/B 余弦退火学习率")
    parser.add_argument("--no-select-best", action="store_true", help="关闭 Stage A/B 最佳检查点择优")
    parser.add_argument(
        "--opponent-pool",
        choices=VALID_OPPONENT_POOLS,
        default="all",
        help="赛制隔离对手池（all / rotation_s11 / unlimited）",
    )
    parser.add_argument(
        "--sparring-ckpt",
        default=None,
        help="显式指定陪练网检查点路径（例如 models/sparring_net_rotation_s11/model.pt）",
    )
    parser.add_argument("--repo-root", default=str(_DEFAULT_REPO_ROOT))
    parser.add_argument("--out-tar", default="/content/svwb_out.tar.gz")
    parser.add_argument("--skip-build", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    deck_ids = [d.strip() for d in args.decks.split(",") if d.strip()]
    extra_ids = [d.strip() for d in str(args.extra_train_decks or "").split(",") if d.strip()]
    reports = run_remote_training(
        decks=deck_ids,
        preset=args.preset,
        repo_root=Path(args.repo_root),
        out_tar=Path(args.out_tar),
        cargo_profile=args.cargo_profile,
        distill_games=args.distill_games,
        sparring_games=args.sparring_games,
        ppo_updates=args.ppo_updates,
        num_envs=args.num_envs,
        crn_pairs=args.crn_pairs,
        threads=args.threads,
        skip_build=args.skip_build,
        d_model=args.d_model,
        n_layers=args.n_layers,
        nhead=args.nhead,
        teacher_worlds=args.teacher_worlds,
        teacher_beam=args.teacher_beam,
        crn_worlds=args.crn_worlds,
        crn_beam=args.crn_beam,
        use_discrete_hand_emb=bool(args.discrete_hand_emb),
        extra_train_decks=extra_ids,
        distill_epochs=args.distill_epochs,
        arena_replay_npz=args.arena_replay_npz,
        arena_bc_weight=float(args.arena_bc_weight),
        arena_min_rating=int(args.arena_min_rating),
        cosine_lr=not bool(args.no_cosine_lr),
        select_best=not bool(args.no_select_best),
        opponent_pool=args.opponent_pool,
        sparring_ckpt=args.sparring_ckpt,
    )
    summary = {k: {"passed": v.passed, "winrate_delta": v.winrate_delta} for k, v in reports.items()}
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if all(v.passed for v in reports.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())

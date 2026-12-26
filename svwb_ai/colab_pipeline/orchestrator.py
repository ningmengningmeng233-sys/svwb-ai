"""Colab 源码打包、任务配置生成、回传解压与五道门禁模型包校验器。"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tarfile
from typing import Any

from svwb_ai.decks.registry import VALID_OPPONENT_POOLS
from svwb_ai.rl.gates import GateReport

_REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ACE_DECKS: tuple[str, ...] = (
    "dragon_ramp",
    "rune_experiment",
    "sword_midrange",
)
MAX_BUNDLE_BYTES = 12 * 1024 * 1024

_EXCLUDED_DIR_NAMES = frozenset(
    {
        ".git",
        "models",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        ".venv",
        "venv",
    }
)
_EXCLUDED_SUFFIXES = frozenset(
    {
        ".pyd",
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".dylib",
        ".pem",
        ".key",
        ".p12",
        ".npz",
        ".pt",
        ".onnx",
    }
)
_SENSITIVE_SUBSTRINGS = ("secret", "token", "credential", "password", "apikey")


def _is_excluded_path(rel_posix: str, is_dir: bool) -> bool:
    parts = [p for p in rel_posix.split("/") if p]
    if not parts:
        return False

    for part in parts[:-1] if not is_dir else parts:
        if part in _EXCLUDED_DIR_NAMES:
            return True

    if rel_posix == "vendor/swb-core/target" or rel_posix.startswith("vendor/swb-core/target/"):
        return True

    if is_dir:
        return False

    name_lower = parts[-1].lower()
    if name_lower == ".env" or name_lower.startswith(".env."):
        return True
    if any(name_lower.endswith(sfx) for sfx in _EXCLUDED_SUFFIXES):
        return True
    if any(tok in name_lower for tok in _SENSITIVE_SUBSTRINGS):
        return True
    return False


def _add_filtered_tree(tf: tarfile.TarFile, root_dir: Path, arc_prefix: str) -> None:
    if not root_dir.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root_dir):
        cur_dir = Path(dirpath)
        rel_dir = cur_dir.relative_to(root_dir)
        arc_dir = f"{arc_prefix}/{rel_dir.as_posix()}" if rel_dir.parts else arc_prefix

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            child_arc = f"{arc_dir}/{dname}"
            if not _is_excluded_path(child_arc, is_dir=True):
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            file_arc = f"{arc_dir}/{fname}"
            if _is_excluded_path(file_arc, is_dir=False):
                continue
            tf.add(cur_dir / fname, arcname=file_arc, recursive=False)


def build_colab_bundle(
    out_tar_gz: Path | str,
    deck_specs: list[str] | None = None,
    repo_root: Path | str | None = None,
) -> Path:
    """打包最小化 Colab 训练源码归档（< 12 MB），严格剔除 .git、models、target 与敏感凭据。"""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    out_path = Path(out_tar_gz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    decks = list(deck_specs) if deck_specs else list(DEFAULT_ACE_DECKS)

    with tarfile.open(out_path, "w:gz", compresslevel=9) as tf:
        _add_filtered_tree(tf, root / "svwb_ai", "svwb_ai")
        _add_filtered_tree(tf, root / "vendor" / "swb-core", "vendor/swb-core")
        _add_filtered_tree(tf, root / "data", "data")

        pyproject = root / "pyproject.toml"
        if pyproject.is_file():
            tf.add(pyproject, arcname="pyproject.toml", recursive=False)

        manifest_bytes = json.dumps(
            {"deck_specs": decks},
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")
        info = tarfile.TarInfo(name="colab_deck_specs.json")
        info.size = len(manifest_bytes)
        tf.addfile(info, io.BytesIO(manifest_bytes))

    size_bytes = out_path.stat().st_size
    if size_bytes >= MAX_BUNDLE_BYTES:
        raise ValueError(
            f"Colab 源码包体积超出 12 MB 上限：当前 {size_bytes / (1024 * 1024):.2f} MB ({out_path})"
        )
    return out_path


def build_colab_job_config(
    deck_ids: list[str],
    preset: str = "full",
    gpu_preference: list[str] | None = None,
    custom_decks_file: Path | str | None = None,
    bundle_path: Path | str | None = None,
    use_discrete_hand_emb: bool = False,
    arena_replay_npz: Path | str | None = None,
    arena_bc_weight: float | None = None,
    arena_min_rating: int | None = None,
    cosine_lr: bool = True,
    select_best: bool = True,
    opponent_pool: str = "all",
    sparring_ckpt: Path | str | None = None,
) -> dict[str, Any]:
    """生成可供 Colab 执行的一键训练任务配置字典。"""
    decks = [str(d).strip() for d in deck_ids if str(d).strip()]
    if not decks:
        raise ValueError("deck_ids 不能为空")
    preset_norm = str(preset).strip().lower()
    if preset_norm not in ("full", "fast"):
        raise ValueError(f"不支持的训练预设：{preset}（仅支持 full / fast）")
    pool_norm = str(opponent_pool).strip().lower()
    if pool_norm not in VALID_OPPONENT_POOLS:
        raise ValueError(
            f"不支持的对手池：{opponent_pool!r}（仅支持 {', '.join(VALID_OPPONENT_POOLS)}）"
        )

    gpus = list(gpu_preference) if gpu_preference else ["H100", "A100", "L4"]
    decks_arg = ",".join(decks)
    use_disc = bool(use_discrete_hand_emb)
    arena_npz_str = str(arena_replay_npz).strip() if arena_replay_npz is not None else ""
    sparring_str = str(sparring_ckpt).strip() if sparring_ckpt is not None else ""
    cmd_parts = [
        "python -m svwb_ai.colab_pipeline.remote_worker",
        f"--decks {decks_arg}",
        f"--preset {preset_norm}",
        "--cargo-profile release",
        "--out-tar /content/svwb_out.tar.gz",
    ]
    if use_disc:
        cmd_parts.append("--discrete-hand-emb")
    if pool_norm != "all":
        cmd_parts.append(f"--opponent-pool {pool_norm}")
    if sparring_str:
        cmd_parts.append(f"--sparring-ckpt {sparring_str}")
    if arena_npz_str:
        cmd_parts.append(f"--arena-replay-npz {arena_npz_str}")
    if arena_bc_weight is not None:
        cmd_parts.append(f"--arena-bc-weight {float(arena_bc_weight)}")
    if arena_min_rating is not None:
        cmd_parts.append(f"--arena-min-rating {int(arena_min_rating)}")
    if not cosine_lr:
        cmd_parts.append("--no-cosine-lr")
    if not select_best:
        cmd_parts.append("--no-select-best")
    remote_cmd = " ".join(cmd_parts)
    return {
        "version": 1,
        "deck_ids": decks,
        "preset": preset_norm,
        "gpu_preference": gpus,
        "bundle_path": str(bundle_path) if bundle_path is not None else "colab_bundle.tar.gz",
        "custom_decks_file": str(custom_decks_file) if custom_decks_file is not None else "data/decks/custom_decks.json",
        "output_archive": "/content/svwb_out.tar.gz",
        "use_discrete_hand_emb": use_disc,
        "opponent_pool": pool_norm,
        "sparring_ckpt": sparring_str or None,
        "arena_replay_npz": arena_npz_str or None,
        "arena_bc_weight": float(arena_bc_weight) if arena_bc_weight is not None else 0.35,
        "arena_min_rating": int(arena_min_rating) if arena_min_rating is not None else 1550,
        "cosine_lr": bool(cosine_lr),
        "select_best": bool(select_best),
        "remote_command": remote_cmd,
    }


def validate_downloaded_model_pack(pack_dir: Path | str) -> GateReport:
    """校验从 Colab 拉回的单卡组模型包（model.pt + model.onnx + eval_report.json 且 passed=True）。"""
    pack = Path(pack_dir)
    if not pack.is_dir():
        raise FileNotFoundError(f"模型包目录不存在：{pack}")

    pt_path = pack / "model.pt"
    onnx_path = pack / "model.onnx"
    report_path = pack / "eval_report.json"

    for req in (pt_path, onnx_path, report_path):
        if not req.is_file():
            raise FileNotFoundError(f"模型包缺少必需文件：{req}")
        if req.stat().st_size <= 0:
            raise ValueError(f"模型包文件为空：{req}")

    try:
        raw = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"eval_report.json 解析失败：{exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError("eval_report.json 顶层必须为 JSON 对象")

    if raw.get("passed") is not True:
        raise ValueError(
            f"模型包 {pack.name} 未通过五道质检门禁（passed={raw.get('passed')!r}），拒绝激活上线"
        )

    return GateReport(
        deck_id=str(raw["deck_id"]),
        passed=True,
        legality_errors=int(raw["legality_errors"]),
        legality_games=int(raw["legality_games"]),
        lethal_pass_rate=float(raw["lethal_pass_rate"]),
        lethal_solved=int(raw["lethal_solved"]),
        lethal_total=int(raw["lethal_total"]),
        tactical_top1=float(raw["tactical_top1"]),
        tactical_q_regret=float(raw["tactical_q_regret"]),
        tactical_total=int(raw["tactical_total"]),
        candidate_winrate=float(raw["candidate_winrate"]),
        baseline_winrate=float(raw["baseline_winrate"]),
        winrate_delta=float(raw["winrate_delta"]),
        crn_games=int(raw["crn_games"]),
        latency_ms_p95=float(raw["latency_ms_p95"]),
        details=dict(raw.get("details") or {}),
    )


def extract_colab_output_bundle(tar_gz_path: Path | str, dest_dir: Path | str) -> list[Path]:
    """安全解压 Colab 回传产物压缩包至目标目录，防止路径穿越并返回解压文件列表。"""
    archive = Path(tar_gz_path)
    if not archive.is_file():
        raise FileNotFoundError(f"Colab 回传压缩包不存在：{archive}")

    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []

    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            target = (dest / member.name).resolve()
            if dest not in target.parents and target != dest:
                raise ValueError(f"检测到非法路径穿越条目：{member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src_fp = tf.extractfile(member)
            if src_fp is None:
                continue
            with src_fp, open(target, "wb") as dst_fp:
                dst_fp.write(src_fp.read())
            extracted.append(target)

    return extracted

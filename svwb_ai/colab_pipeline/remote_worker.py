"""Colab H100/A100 远端全火力炼丹工作器：预检、阶段级容错、outbox 原子交付、断点续跑与清晰退出码。

注意：本模块顶层不导入 `swb_core`、`torch` 或依赖扩展的训练模块，保证空机冷启动可安全导入与预检。
退出码规范：
  0 = 全部卡组运行完成且全部通过门禁
  2 = 全部卡组正常完成并交付完整报告到 outbox，但至少有一套未过门禁（守护端不得据此重跑）
  1 = 参数错误 / 预检失败 / 至少有一套卡组发生未恢复运行异常
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
from typing import Any
import uuid

import numpy as np

from svwb_ai.colab_pipeline.bootstrap import install_or_build_swb_core
from svwb_ai.colab_pipeline.orchestrator import (
    _validate_safe_segment,
    build_directory_manifest,
    compute_file_sha256,
    safe_load_torch_weights,
    verify_outbox_stage,
)
from svwb_ai.decks import DeckRegistry, DeckSpec
from svwb_ai.decks.registry import VALID_OPPONENT_POOLS
from svwb_ai.rl.gates import ACTION_DIM, GateConfig, GateReport

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
_LAST_RUN_META: dict[str, Any] = {}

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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    try:
        from svwb_ai.utils.atomic_io import atomic_write_bytes

        return atomic_write_bytes(path, data)
    except ImportError:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        )
        tmp_path = Path(tmp.name)
        try:
            tmp.write(bytes(data))
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp_path, out_path)
        except BaseException:
            try:
                if not tmp.closed:
                    tmp.close()
            except Exception:
                pass
            tmp_path.unlink(missing_ok=True)
            raise
        return out_path


def _atomic_write_json(path: Path | str, obj: Any, *, indent: int = 2) -> Path:
    serialized = (json.dumps(obj, ensure_ascii=False, indent=indent) + "\n").encode("utf-8")
    return _atomic_write_bytes(path, serialized)


def _atomic_copy_file(src: Path | str, dst: Path | str) -> Path:
    src_p = Path(src).resolve()
    dst_p = Path(dst).resolve()
    if src_p == dst_p:
        return dst_p
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode="wb",
        dir=dst_p.parent,
        prefix=f".{dst_p.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(tmp.name)
    try:
        with src_p.open("rb") as rfh:
            shutil.copyfileobj(rfh, tmp)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.close()
        os.replace(tmp_path, dst_p)
    except BaseException:
        try:
            if not tmp.closed:
                tmp.close()
        except Exception:
            pass
        tmp_path.unlink(missing_ok=True)
        raise
    return dst_p


def configure_cuda_acceleration() -> dict[str, Any]:
    """启用 PyTorch TF32 与检查 BF16/AMP CUDA 加速能力（延迟导入 torch）。"""
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
        device_name = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
        if cuda_ok:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
    except ImportError:
        cuda_ok = False
        bf16_ok = False
        device_name = "cpu"
    return {
        "cuda": cuda_ok,
        "bf16": bf16_ok,
        "device_name": device_name,
        "cpu_count": os.cpu_count() or 4,
    }


def ensure_rust_and_build_swb_core(
    repo_root: Path,
    cargo_profile: str = "release",
    prebuilt_so: Path | str | None = None,
) -> Path:
    """委托零扩展依赖 bootstrap 执行 Rust 编译或预编译复用。"""
    return install_or_build_swb_core(
        repo_root,
        cargo_profile=cargo_profile,
        prebuilt_so=prebuilt_so,
        skip_build=False,
    )


def _resolve_custom_decks_path(root: Path, custom_decks_file: Path | str | None) -> Path:
    if custom_decks_file is not None and str(custom_decks_file).strip():
        cand = Path(str(custom_decks_file).strip())
        if cand.is_absolute():
            return cand
        if (root / cand).is_file():
            return root / cand
        if cand.is_file():
            return cand.resolve()
        return root / cand
    return root / "data" / "decks" / "custom_decks.json"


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


def _resolve_deck_in_registry(deck_id: str, registry: DeckRegistry) -> DeckSpec:
    aces = registry.ace_decks()
    if deck_id in aces:
        return aces[deck_id]
    for m in registry.meta_archetypes():
        if m.id == deck_id:
            return m
    raise KeyError(f"注册表中未找到卡组 ID：{deck_id!r}")


def _inspect_arena_replay_counts(
    npz_path: Path,
    *,
    min_rating: int,
    target_classes: Mapping[str, int],
) -> dict[str, Any]:
    """按与 distill._load_arena_replay_dataset 完全一致的过滤口径统计复盘有效样本数。"""
    with np.load(npz_path, allow_pickle=False) as data:
        required = ("obs_v3", "oracle", "mask", "action", "outcome", "actor_class", "actor_rating")
        missing = [k for k in required if k not in data]
        if missing:
            raise KeyError(f"Arena 复盘数据集缺少必需字段 {missing}: {npz_path}")
        obs_v3 = np.asarray(data["obs_v3"])
        oracle = np.asarray(data["oracle"])
        mask = np.asarray(data["mask"], dtype=np.bool_)
        action = np.asarray(data["action"], dtype=np.int64)
        outcome = np.asarray(data["outcome"], dtype=np.float32)
        actor_class = np.asarray(data["actor_class"], dtype=np.uint8)
        actor_rating = np.asarray(data["actor_rating"], dtype=np.int16)

    if action.ndim != 1:
        raise ValueError(f"Arena 复盘 action 形状异常：{action.shape}，期望一维数组")
    n = int(action.shape[0])
    if obs_v3.ndim != 2 or obs_v3.shape != (n, 1024):
        raise ValueError(f"Arena 复盘 obs_v3 形状异常：{obs_v3.shape}，期望 ({n}, 1024)")
    if oracle.ndim != 2 or oracle.shape != (n, 256):
        raise ValueError(f"Arena 复盘 oracle 形状异常：{oracle.shape}，期望 ({n}, 256)")
    if mask.ndim != 2 or mask.shape != (n, ACTION_DIM):
        raise ValueError(f"Arena 复盘 mask 形状异常：{mask.shape}，期望 ({n}, {ACTION_DIM})")
    if outcome.shape != (n,) or actor_class.shape != (n,) or actor_rating.shape != (n,):
        raise ValueError(
            f"Arena 复盘标签长度不一致：action={action.shape}, outcome={outcome.shape}, "
            f"actor_class={actor_class.shape}, actor_rating={actor_rating.shape}"
        )
    if n == 0:
        return {
            "raw_rows": 0,
            "total_valid": 0,
            "per_deck_valid": {did: 0 for did in target_classes},
        }

    valid = (action >= 0) & (action < ACTION_DIM) & np.isfinite(outcome)
    safe_act = np.clip(action, 0, ACTION_DIM - 1)
    valid &= mask[np.arange(n), safe_act]
    valid &= actor_rating >= int(min_rating)

    per_deck_valid = {
        did: int(np.count_nonzero(valid & (actor_class == int(cls_id))))
        for did, cls_id in target_classes.items()
    }
    return {
        "raw_rows": n,
        "total_valid": int(np.count_nonzero(valid)),
        "per_deck_valid": per_deck_valid,
    }


def preflight_check(
    *,
    decks: Sequence[str],
    extra_train_decks: Sequence[str] | None = None,
    opponent_pool: str = "all",
    repo_root: Path | str | None = None,
    custom_decks_file: Path | str | None = None,
    arena_replay_npz: Path | str | None = None,
    arena_min_rating: int = 1550,
    min_replay_samples: int = 1,
    sparring_games: int | None = None,
    sparring_ckpt: Path | str | None = None,
    sparring_sha256: str | None = None,
    run_id: str | None = None,
    outbox_dir: Path | str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """训练前严格预检（R-01 / R-05），打印完整解析摘要并在任何输入不满足时开训前直接报错。"""
    root = Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT
    resolved_custom_decks = _resolve_custom_decks_path(root, custom_decks_file)
    _register_custom_decks_into_registry(resolved_custom_decks)
    registry = DeckRegistry.default()

    deck_list = [str(d).strip() for d in decks if str(d).strip()]
    extra_list = [str(d).strip() for d in (extra_train_decks or ()) if str(d).strip()]
    pool_norm = str(opponent_pool).strip().lower()

    summary: dict[str, Any] = {
        "run_id": run_id or "",
        "decks": deck_list,
        "extra_train_decks": extra_list,
        "opponent_pool": pool_norm,
        "custom_decks_file": str(resolved_custom_decks),
        "arena_replay_npz": str(arena_replay_npz) if arena_replay_npz else None,
        "arena_min_rating": int(arena_min_rating),
        "min_replay_samples": int(min_replay_samples),
        "arena_stats": None,
        "arena_sha256": None,
        "sparring_games": sparring_games,
        "sparring_ckpt": str(sparring_ckpt) if sparring_ckpt else None,
        "sparring_mode": "reuse" if (sparring_games is not None and int(sparring_games) <= 0) else "train_or_reuse",
        "sparring_sha256": None,
        "outbox_dir": str(outbox_dir) if outbox_dir is not None else None,
        "resume": bool(resume),
    }

    def _print_summary(status: str, reason: str = "") -> None:
        tail = f" reason={reason}" if reason else ""
        print(
            f"[remote_worker][preflight:{status}] "
            f"run_id={summary['run_id']} decks={summary['decks']} "
            f"extra_train_decks={summary['extra_train_decks']} pool={summary['opponent_pool']} "
            f"arena_replay={summary['arena_replay_npz']} arena_stats={summary['arena_stats']} "
            f"sparring_ckpt={summary['sparring_ckpt']} sparring_games={summary['sparring_games']} "
            f"sparring_mode={summary['sparring_mode']} resume={summary['resume']}{tail}",
            flush=True,
        )

    if not deck_list:
        _print_summary("FAIL", "missing_decks")
        raise ValueError("必须显式指定 --decks 或 --job-config 中的 deck_ids，禁止使用默认旧卡组")

    if pool_norm not in VALID_OPPONENT_POOLS:
        _print_summary("FAIL", f"invalid_pool:{opponent_pool}")
        raise ValueError(
            f"不支持的对手池：{opponent_pool!r}（仅支持 {', '.join(VALID_OPPONENT_POOLS)}）"
        )

    # 1. 校验主卡组与联合训练卡组均存在于注册表
    target_classes: dict[str, int] = {}
    for did in deck_list:
        try:
            spec = _resolve_deck_in_registry(did, registry)
        except KeyError as exc:
            _print_summary("FAIL", f"unknown_deck:{did}")
            raise ValueError(f"目标卡组不存在于注册表：{did}") from exc
        target_classes[did] = int(spec.class_id)

    for eid in extra_list:
        try:
            _resolve_deck_in_registry(eid, registry)
        except KeyError as exc:
            _print_summary("FAIL", f"unknown_extra_deck:{eid}")
            raise ValueError(f"联合训练副卡组不存在于注册表：{eid}") from exc

    opponents = registry.filter_opponents(pool_norm)
    if not opponents:
        _print_summary("FAIL", f"empty_opponent_pool:{pool_norm}")
        raise ValueError(f"对手池 {pool_norm!r} 解析为空")
    summary["opponent_count"] = len(opponents)

    # 2. 校验显式指定的复盘文件（显式传空串必须报错，绝不静默跳过）
    if arena_replay_npz is not None:
        arena_npz_raw = str(arena_replay_npz).strip()
        if not arena_npz_raw:
            _print_summary("FAIL", "empty_arena_replay_npz")
            raise ValueError("显式传入了空的 --arena-replay-npz 参数，禁止静默跳过复盘")
        cand_npz = Path(arena_npz_raw)
        if not cand_npz.is_absolute() and not cand_npz.is_file() and (root / cand_npz).is_file():
            cand_npz = root / cand_npz
        summary["arena_replay_npz"] = str(cand_npz)
        if not cand_npz.is_file():
            _print_summary("FAIL", f"missing_arena_replay:{cand_npz}")
            raise FileNotFoundError(f"显式指定的复盘文件不存在，禁止静默跳过：{cand_npz}")

        stats = _inspect_arena_replay_counts(
            cand_npz,
            min_rating=int(arena_min_rating),
            target_classes=target_classes,
        )
        summary["arena_stats"] = stats
        summary["arena_sha256"] = compute_file_sha256(cand_npz)

        min_req = max(1, int(min_replay_samples))
        insufficient = {
            did: cnt for did, cnt in stats["per_deck_valid"].items() if int(cnt) < min_req
        }
        if int(stats["total_valid"]) < min_req or insufficient:
            _print_summary("FAIL", f"insufficient_replay_samples:{insufficient}")
            raise ValueError(
                f"复盘文件按 min_rating={arena_min_rating} 与目标卡组职业过滤后有效样本不足 "
                f"(要求 >= {min_req}, 实际 total={stats['total_valid']}, per_deck={stats['per_deck_valid']})：{cand_npz}"
            )

    # 3. 校验陪练网（sparring_games <= 0 或显式传 sparring_sha256 时必须存在、哈希匹配且可安全加载）
    resolved_sparring: Path | None = None
    if sparring_ckpt is not None and str(sparring_ckpt).strip():
        cand_sp = Path(str(sparring_ckpt).strip())
        resolved_sparring = cand_sp if cand_sp.is_absolute() else (root / cand_sp)
    else:
        resolved_sparring = root / "models" / "sparring_net" / "model.pt"
    summary["sparring_ckpt"] = str(resolved_sparring)

    expected_sp_sha = (
        str(sparring_sha256).strip().lower()
        if sparring_sha256 is not None and str(sparring_sha256).strip()
        else None
    )
    require_existing_sparring = (sparring_games is not None and int(sparring_games) <= 0) or (
        expected_sp_sha is not None
    )
    if require_existing_sparring:
        if not resolved_sparring.is_file():
            _print_summary("FAIL", f"missing_sparring_ckpt:{resolved_sparring}")
            raise FileNotFoundError(
                f"陪练文件不存在（sparring_games={sparring_games}, sparring_sha256={expected_sp_sha}）：{resolved_sparring}"
            )
        actual_sp_sha = compute_file_sha256(resolved_sparring).lower()
        summary["sparring_sha256"] = actual_sp_sha
        if expected_sp_sha and actual_sp_sha != expected_sp_sha:
            _print_summary("FAIL", "sparring_sha256_mismatch")
            raise ValueError(
                f"陪练权重 SHA-256 不匹配：期望 {expected_sp_sha}，实际 {actual_sp_sha} ({resolved_sparring})"
            )
        try:
            loaded = safe_load_torch_weights(resolved_sparring)
            if loaded is None:
                raise ValueError("加载结果为空")
        except Exception as exc:
            _print_summary("FAIL", f"corrupted_sparring_ckpt:{exc}")
            raise ValueError(
                f"陪练权重损坏或无法通过 weights_only=True 安全加载：{resolved_sparring} ({exc})"
            ) from exc
    elif resolved_sparring.is_file():
        actual_sp_sha = compute_file_sha256(resolved_sparring).lower()
        summary["sparring_sha256"] = actual_sp_sha

    _print_summary("OK")
    return summary


# ---- 延迟导入阶段执行入口（保持可 monkeypatch 且模块顶层零 swb_core 依赖） ----


def _make_distill_config(**kwargs: Any) -> Any:
    try:
        from svwb_ai.rl.distill import DistillConfig

        return DistillConfig(**kwargs)
    except ImportError:
        return argparse.Namespace(**kwargs)


def _make_ppo_config(**kwargs: Any) -> Any:
    try:
        from svwb_ai.rl.ppo_league import PPOConfig

        return PPOConfig(**kwargs)
    except ImportError:
        return argparse.Namespace(**kwargs)


def run_stage_a_distillation(deck_id: str, cfg: Any) -> tuple[Path, Path]:
    from svwb_ai.rl.distill import run_stage_a_distillation as _impl

    return _impl(deck_id, cfg)


def run_stage_b_ppo_league(
    deck_id: str,
    init_ckpt: Path | str,
    sparring_ckpt: Path | str,
    cfg: Any,
) -> Path:
    from svwb_ai.rl.ppo_league import run_stage_b_ppo_league as _impl

    return _impl(deck_id=deck_id, init_ckpt=init_ckpt, sparring_ckpt=sparring_ckpt, cfg=cfg)


def evaluate_five_gates(
    deck_id: str,
    candidate_ckpt: Path | str,
    baseline_ckpt: Path | str | None,
    cfg: GateConfig,
) -> GateReport:
    from svwb_ai.rl.gates import evaluate_five_gates as _impl

    return _impl(
        deck_id=deck_id,
        candidate_ckpt=candidate_ckpt,
        baseline_ckpt=baseline_ckpt,
        cfg=cfg,
    )


def _export_onnx_from_pt(pt_path: Path, onnx_path: Path) -> Path:
    from svwb_ai.rl.model import EntityActionNet, verify_onnx_parity

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = onnx_path.with_name(f".{onnx_path.name}.tmp.{os.getpid()}")
    try:
        net = EntityActionNet.from_checkpoint(pt_path, device="cpu")
        net.export_onnx(tmp_onnx)
        parity = verify_onnx_parity(net, tmp_onnx, max_abs_tol=1e-4)
        if not parity.get("passed", False):
            raise RuntimeError(f"ONNX 对拍校验失败 ({pt_path.name}): {parity}")
        os.replace(tmp_onnx, onnx_path)
    except BaseException:
        tmp_onnx.unlink(missing_ok=True)
        raise
    return onnx_path


# ---- Outbox 原子阶段发布与恢复 ----


def _stage_dir(outbox_root: Path, run_id: str, deck_id: str, stage: str) -> Path:
    return outbox_root / run_id / deck_id / stage


def _try_verify_completed_stage(
    outbox_root: Path,
    run_id: str,
    deck_id: str,
    stage: str,
) -> dict[str, Any] | None:
    sdir = _stage_dir(outbox_root, run_id, deck_id, stage)
    if not (sdir / "COMPLETED.json").is_file():
        return None
    try:
        return verify_outbox_stage(
            sdir,
            expected_run_id=run_id,
            expected_deck_id=deck_id,
            expected_stage=stage,
        )
    except Exception as exc:
        print(
            f"[remote_worker] outbox 阶段校验失败，将重新执行 ({run_id}/{deck_id}/{stage}): {exc}",
            flush=True,
        )
        return None


def _publish_outbox_stage(
    outbox_root: Path,
    *,
    run_id: str,
    deck_id: str,
    stage: str,
    files_map: Mapping[str, Path],
    json_blobs: Mapping[str, Any] | None = None,
    status: str = "completed",
) -> Path:
    """将本阶段产物原子写入 outbox/<run_id>/<deck_id>/<stage>/，再写 manifest.json 与 COMPLETED.json。"""
    _validate_safe_segment(run_id, "run_id")
    _validate_safe_segment(deck_id, "deck_id")
    _validate_safe_segment(stage, "stage")
    sdir = _stage_dir(outbox_root, run_id, deck_id, stage)
    sdir.mkdir(parents=True, exist_ok=True)

    # 先清理旧完成标记，防止写到一半被识别为已完成
    (sdir / "COMPLETED.json").unlink(missing_ok=True)

    written_rels: list[str] = []
    for rel_name, src_path in files_map.items():
        src_p = Path(src_path)
        if not src_p.is_file():
            raise FileNotFoundError(
                f"发布 outbox 阶段 ({run_id}/{deck_id}/{stage}) 时必需文件缺失：{rel_name} ({src_p})"
            )
        dst = sdir / rel_name
        _atomic_copy_file(src_p, dst)
        written_rels.append(rel_name.replace("\\", "/"))

    for rel_name, payload in (json_blobs or {}).items():
        dst = sdir / rel_name
        _atomic_write_json(dst, payload)
        written_rels.append(rel_name.replace("\\", "/"))

    manifest = build_directory_manifest(
        sdir,
        run_id=run_id,
        deck_id=deck_id,
        stage=stage,
        rel_files=sorted(set(written_rels)),
    )
    manifest_path = _atomic_write_json(sdir / "manifest.json", manifest)
    manifest_sha = compute_file_sha256(manifest_path)

    completed_payload = {
        "version": 1,
        "run_id": run_id,
        "deck_id": deck_id,
        "stage": stage,
        "status": status,
        "manifest_sha256": manifest_sha,
        "completed_at_utc": _utc_now_iso(),
    }
    _atomic_write_json(sdir / "COMPLETED.json", completed_payload)
    return sdir


def _write_heartbeat(
    outbox_root: Path,
    run_id: str,
    *,
    current_deck: str | None,
    current_stage: str | None,
    completed_stages: Mapping[str, list[str]],
    failed_decks: Mapping[str, str],
    passed_decks: Sequence[str],
    gate_failed_decks: Sequence[str],
    done: bool,
    exit_code: int | None,
) -> Path:
    hb_path = outbox_root / run_id / "heartbeat.json"
    payload = {
        "run_id": run_id,
        "pid": os.getpid(),
        "updated_at": _utc_now_iso(),
        "updated_at_epoch": float(time.time()),
        "current_deck": current_deck,
        "current_stage": current_stage,
        "completed_stages": {k: list(v) for k, v in completed_stages.items()},
        "failed_decks": dict(failed_decks),
        "passed_decks": list(passed_decks),
        "gate_failed_decks": list(gate_failed_decks),
        "done": bool(done),
        "exit_code": exit_code,
    }
    return _atomic_write_json(hb_path, payload)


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
    run_id: str = "",
) -> Path:
    """原子打包所有已产出卡组模型与报告，在归档根部与每个 models/<deck_id>/ 下均写入 SHA-256 manifest.json。"""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    actual_sparring = (
        Path(sparring_pt) if sparring_pt is not None else (models_dir / "sparring_net" / "model.pt")
    )
    entries: list[tuple[Path, str]] = []
    in_memory_entries: list[tuple[str, bytes]] = []
    manifest_files: list[dict[str, Any]] = []

    if actual_sparring.is_file():
        arc = _sparring_arcname(actual_sparring, models_dir, repo_root=repo_root)
        entries.append((actual_sparring, arc))
        manifest_files.append(
            {
                "path": arc,
                "size": int(actual_sparring.stat().st_size),
                "sha256": compute_file_sha256(actual_sparring),
            }
        )

    created_ts = _utc_now_iso()
    for deck_id in deck_ids:
        _validate_safe_segment(str(deck_id), "deck_id")
        deck_dir = models_dir / deck_id
        deck_manifest_files: list[dict[str, Any]] = []
        for fname in ("model.pt", "model.onnx", "eval_report.json"):
            fpath = deck_dir / fname
            if fpath.is_file():
                arc = f"models/{deck_id}/{fname}"
                fsize = int(fpath.stat().st_size)
                fsha = compute_file_sha256(fpath)
                entries.append((fpath, arc))
                manifest_files.append({"path": arc, "size": fsize, "sha256": fsha})
                deck_manifest_files.append({"path": fname, "size": fsize, "sha256": fsha})

        if deck_manifest_files:
            deck_manifest = {
                "version": 1,
                "run_id": run_id or "manual",
                "deck_id": str(deck_id),
                "stage": "final",
                "created_at_utc": created_ts,
                "files": deck_manifest_files,
            }
            deck_manifest_bytes = (
                json.dumps(deck_manifest, ensure_ascii=False, indent=2) + "\n"
            ).encode("utf-8")
            deck_manifest_arc = f"models/{deck_id}/manifest.json"
            in_memory_entries.append((deck_manifest_arc, deck_manifest_bytes))
            manifest_files.append(
                {
                    "path": deck_manifest_arc,
                    "size": len(deck_manifest_bytes),
                    "sha256": hashlib.sha256(deck_manifest_bytes).hexdigest(),
                }
            )

    manifest = {
        "version": 1,
        "run_id": run_id or "manual",
        "deck_ids": list(deck_ids),
        "stage": "bundle",
        "created_at_utc": created_ts,
        "files": manifest_files,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    tmp_tar = out_tar.with_name(f".{out_tar.name}.tmp.{os.getpid()}")
    try:
        with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tf:
            for fpath, arc in entries:
                tf.add(fpath, arcname=arc, recursive=False)
            for arc, blob in in_memory_entries:
                dinfo = tarfile.TarInfo(name=arc)
                dinfo.size = len(blob)
                tf.addfile(dinfo, io.BytesIO(blob))
            info = tarfile.TarInfo(name="manifest.json")
            info.size = len(manifest_bytes)
            tf.addfile(info, io.BytesIO(manifest_bytes))
        os.replace(tmp_tar, out_tar)
    except BaseException:
        tmp_tar.unlink(missing_ok=True)
        raise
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
    *,
    run_id: str | None = None,
    outbox_dir: Path | str | None = None,
    checkpoint_root: Path | str | None = None,
    resume: bool = False,
    seed: int = 2026,
    sparring_sha256: str | None = None,
    min_replay_samples: int = 1,
    crn_eval_mode: str = "standard",
    crn_min_seeds: int = 10,
    custom_decks_file: Path | str | None = None,
) -> dict[str, GateReport]:
    """在 Colab GPU 上执行预检、Stage A -> B -> C 分阶段原子交付、断点续跑与独立容错训练。"""
    global _LAST_RUN_META

    root = Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT
    deck_list = [str(d).strip() for d in decks if str(d).strip()]
    if not deck_list:
        raise ValueError("必须显式指定 --decks 或 --job-config 中的 deck_ids，禁止使用默认旧卡组")
    if preset not in PRESETS:
        raise ValueError(f"不支持的预设：{preset}")
    pool_norm = str(opponent_pool).strip().lower()
    if pool_norm not in VALID_OPPONENT_POOLS:
        raise ValueError(
            f"不支持的对手池：{opponent_pool!r}（仅支持 {', '.join(VALID_OPPONENT_POOLS)}）"
        )
    p = PRESETS[preset]

    resolved_run_id = (
        str(run_id).strip()
        if run_id and str(run_id).strip()
        else f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )
    resolved_outbox = (
        Path(outbox_dir).resolve()
        if outbox_dir is not None and str(outbox_dir).strip()
        else (root / "outbox").resolve()
    )
    resolved_ckpt_root = (
        Path(checkpoint_root).resolve()
        if checkpoint_root is not None and str(checkpoint_root).strip()
        else (resolved_outbox / resolved_run_id / "_checkpoints").resolve()
    )

    d_games = int(distill_games if distill_games is not None else p["distill_games"])
    s_games = int(sparring_games if sparring_games is not None else p["sparring_games"])
    b_updates = int(ppo_updates if ppo_updates is not None else p["ppo_updates"])
    b_envs = int(num_envs if num_envs is not None else p["num_envs"])
    c_pairs = int(crn_pairs if crn_pairs is not None else p["crn_pairs"])

    # 训练前严格预检（早失败，绝不白跑或静默换方案）
    preflight_summary = preflight_check(
        decks=deck_list,
        extra_train_decks=extra_train_decks,
        opponent_pool=pool_norm,
        repo_root=root,
        custom_decks_file=custom_decks_file,
        arena_replay_npz=arena_replay_npz,
        arena_min_rating=int(arena_min_rating),
        min_replay_samples=int(min_replay_samples),
        sparring_games=s_games,
        sparring_ckpt=sparring_ckpt,
        sparring_sha256=sparring_sha256,
        run_id=resolved_run_id,
        outbox_dir=resolved_outbox,
        resume=bool(resume),
    )

    if not skip_build:
        ensure_rust_and_build_swb_core(root, cargo_profile=cargo_profile)

    hw = configure_cuda_acceleration()
    n_threads = int(threads or min(16, max(4, hw["cpu_count"])))
    models_dir = root / "models"

    if sparring_ckpt is not None and str(sparring_ckpt).strip():
        cand_sparring = Path(str(sparring_ckpt).strip())
        shared_sparring_pt = cand_sparring if cand_sparring.is_absolute() else (root / cand_sparring)
    else:
        shared_sparring_pt = models_dir / "sparring_net" / "model.pt"
    shared_sparring_pt.parent.mkdir(parents=True, exist_ok=True)
    sparring_spec_str = _sparring_arcname(shared_sparring_pt, models_dir, repo_root=root)

    resolved_arena_npz: Path | None = None
    if preflight_summary.get("arena_replay_npz"):
        resolved_arena_npz = Path(str(preflight_summary["arena_replay_npz"]))

    (resolved_outbox / resolved_run_id).mkdir(parents=True, exist_ok=True)
    _atomic_write_json(resolved_outbox / resolved_run_id / "preflight.json", preflight_summary)

    reports: dict[str, GateReport] = {}
    completed_stages: dict[str, list[str]] = {d: [] for d in deck_list}
    failed_decks: dict[str, str] = {}
    passed_decks: list[str] = []
    gate_failed_decks: list[str] = []
    completed_decks_for_bundle: list[str] = []

    _write_heartbeat(
        resolved_outbox,
        resolved_run_id,
        current_deck=None,
        current_stage="preflight_done",
        completed_stages=completed_stages,
        failed_decks=failed_decks,
        passed_decks=passed_decks,
        gate_failed_decks=gate_failed_decks,
        done=False,
        exit_code=None,
    )

    for deck_id in deck_list:
        deck_dir = models_dir / deck_id
        deck_dir.mkdir(parents=True, exist_ok=True)
        try:
            # 0. 若 final 已完整完成且开启 --resume，整套卡组 0 次重跑直接恢复
            if resume:
                final_verified = _try_verify_completed_stage(resolved_outbox, resolved_run_id, deck_id, "final")
                if final_verified is not None:
                    fdir = _stage_dir(resolved_outbox, resolved_run_id, deck_id, "final")
                    for fname in ("model.pt", "model.onnx", "eval_report.json"):
                        src_f = fdir / fname
                        if src_f.is_file():
                            _atomic_copy_file(src_f, deck_dir / fname)
                    rep_raw = json.loads((fdir / "eval_report.json").read_text(encoding="utf-8"))
                    rep = GateReport.from_dict(rep_raw)
                    reports[deck_id] = rep
                    completed_decks_for_bundle.append(deck_id)
                    completed_stages[deck_id] = ["stage_a", "stage_b", "stage_c", "final"]
                    if rep.passed:
                        passed_decks.append(deck_id)
                    else:
                        gate_failed_decks.append(deck_id)
                    print(
                        f"[remote_worker] Resume hit final outbox for {deck_id}: skipped all stages (passed={rep.passed})",
                        flush=True,
                    )
                    _write_heartbeat(
                        resolved_outbox,
                        resolved_run_id,
                        current_deck=deck_id,
                        current_stage="resumed_final",
                        completed_stages=completed_stages,
                        failed_decks=failed_decks,
                        passed_decks=passed_decks,
                        gate_failed_decks=gate_failed_decks,
                        done=False,
                        exit_code=None,
                    )
                    continue

            print(
                f"[remote_worker] >>> Start {deck_id} (run_id={resolved_run_id}): "
                f"d_games={d_games}, s_games={s_games}, ppo_updates={b_updates}, num_envs={b_envs}, "
                f"net={d_model}x{n_layers}h{nhead}, discrete_hand_emb={use_discrete_hand_emb}, "
                f"pool={pool_norm}, sparring_ckpt={sparring_spec_str}, "
                f"extra_decks={list(extra_train_decks or [])}, resume={resume}, device={hw['device_name']}",
                flush=True,
            )

            # ---- Stage A ----
            _write_heartbeat(
                resolved_outbox,
                resolved_run_id,
                current_deck=deck_id,
                current_stage="stage_a",
                completed_stages=completed_stages,
                failed_decks=failed_decks,
                passed_decks=passed_decks,
                gate_failed_decks=gate_failed_decks,
                done=False,
                exit_code=None,
            )
            stage_a_dir = _stage_dir(resolved_outbox, resolved_run_id, deck_id, "stage_a")
            stage_a_resumed = (
                _try_verify_completed_stage(resolved_outbox, resolved_run_id, deck_id, "stage_a")
                if resume
                else None
            )
            stage_a_epochs = int(distill_epochs if distill_epochs is not None else p["distill_epochs"])
            if stage_a_resumed is not None and (stage_a_dir / "stage_a.pt").is_file():
                stage_a_pt = deck_dir / "stage_a.pt"
                _atomic_copy_file(stage_a_dir / "stage_a.pt", stage_a_pt)
                if not shared_sparring_pt.is_file() and (stage_a_dir / "sparring_net.pt").is_file():
                    _atomic_copy_file(stage_a_dir / "sparring_net.pt", shared_sparring_pt)
                print(f"[remote_worker] Resume skipped Stage A for {deck_id}", flush=True)
            else:
                stage_a_ckpt_dir = resolved_ckpt_root / deck_id / "stage_a"
                distill_cfg = _make_distill_config(
                    games=d_games,
                    sparring_games=s_games,
                    epochs=stage_a_epochs,
                    out_dir=deck_dir,
                    threads=n_threads,
                    seed=int(seed),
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
                    checkpoint_dir=stage_a_ckpt_dir,
                    resume=bool(resume),
                    seat_balance=True,
                    mulligan_keep_cost=3,
                )
                stage_a_pt, returned_sparring = run_stage_a_distillation(deck_id, distill_cfg)
                stage_a_pt = Path(stage_a_pt)
                returned_sparring = Path(returned_sparring)
                if not shared_sparring_pt.is_file() and returned_sparring.is_file():
                    _atomic_copy_file(returned_sparring, shared_sparring_pt)
                stage_a_files: dict[str, Path] = {"stage_a.pt": stage_a_pt}
                if shared_sparring_pt.is_file():
                    stage_a_files["sparring_net.pt"] = shared_sparring_pt
                _publish_outbox_stage(
                    resolved_outbox,
                    run_id=resolved_run_id,
                    deck_id=deck_id,
                    stage="stage_a",
                    files_map=stage_a_files,
                    json_blobs={
                        "stage_meta.json": {
                            "stage": "stage_a",
                            "deck_id": deck_id,
                            "distill_games": d_games,
                            "sparring_games": s_games,
                            "distill_epochs": stage_a_epochs,
                            "seed": int(seed),
                        }
                    },
                )
                print(f"[remote_worker] Stage A complete for {deck_id}: {stage_a_pt}", flush=True)
            completed_stages[deck_id].append("stage_a")

            # ---- Stage B ----
            _write_heartbeat(
                resolved_outbox,
                resolved_run_id,
                current_deck=deck_id,
                current_stage="stage_b",
                completed_stages=completed_stages,
                failed_decks=failed_decks,
                passed_decks=passed_decks,
                gate_failed_decks=gate_failed_decks,
                done=False,
                exit_code=None,
            )
            stage_b_dir = _stage_dir(resolved_outbox, resolved_run_id, deck_id, "stage_b")
            stage_b_resumed = (
                _try_verify_completed_stage(resolved_outbox, resolved_run_id, deck_id, "stage_b")
                if resume
                else None
            )
            if stage_b_resumed is not None and (stage_b_dir / "stage_b.pt").is_file():
                best_pt = deck_dir / "stage_b.pt"
                _atomic_copy_file(stage_b_dir / "stage_b.pt", best_pt)
                if (stage_b_dir / "stage_b.onnx").is_file():
                    _atomic_copy_file(stage_b_dir / "stage_b.onnx", best_pt.with_suffix(".onnx"))
                print(f"[remote_worker] Resume skipped Stage B for {deck_id}", flush=True)
            else:
                stage_b_ckpt_dir = resolved_ckpt_root / deck_id / "stage_b"
                ppo_cfg = _make_ppo_config(
                    num_envs=b_envs,
                    rollout_steps=p["rollout_steps"],
                    total_updates=b_updates,
                    threads=n_threads,
                    seed=int(seed),
                    amp=True,
                    out_dir=deck_dir,
                    save_onnx=True,
                    extra_train_decks=tuple(extra_train_decks or ()),
                    cosine_lr=bool(cosine_lr),
                    select_best_ckpt=bool(select_best),
                    opponent_pool=pool_norm,
                    checkpoint_dir=stage_b_ckpt_dir,
                    resume=bool(resume),
                    checkpoint_every_updates=5,
                    checkpoint_every_sec=300.0,
                )
                best_pt = Path(
                    run_stage_b_ppo_league(
                        deck_id=deck_id,
                        init_ckpt=stage_a_pt,
                        sparring_ckpt=shared_sparring_pt,
                        cfg=ppo_cfg,
                    )
                )
                stage_b_files: dict[str, Path] = {"stage_b.pt": best_pt}
                best_onnx_cand = best_pt.with_suffix(".onnx")
                if best_onnx_cand.is_file():
                    stage_b_files["stage_b.onnx"] = best_onnx_cand
                _publish_outbox_stage(
                    resolved_outbox,
                    run_id=resolved_run_id,
                    deck_id=deck_id,
                    stage="stage_b",
                    files_map=stage_b_files,
                    json_blobs={
                        "stage_meta.json": {
                            "stage": "stage_b",
                            "deck_id": deck_id,
                            "ppo_updates": b_updates,
                            "num_envs": b_envs,
                            "rollout_steps": p["rollout_steps"],
                            "seed": int(seed),
                        }
                    },
                )
                print(f"[remote_worker] Stage B PPO complete for {deck_id}: {best_pt}", flush=True)
            completed_stages[deck_id].append("stage_b")

            final_pt = deck_dir / "model.pt"
            final_onnx = deck_dir / "model.onnx"
            if best_pt.resolve() != final_pt.resolve():
                _atomic_copy_file(best_pt, final_pt)
            best_onnx = best_pt.with_suffix(".onnx")
            if best_onnx.is_file() and best_onnx.resolve() != final_onnx.resolve():
                _atomic_copy_file(best_onnx, final_onnx)

            # ---- Stage C ----
            _write_heartbeat(
                resolved_outbox,
                resolved_run_id,
                current_deck=deck_id,
                current_stage="stage_c",
                completed_stages=completed_stages,
                failed_decks=failed_decks,
                passed_decks=passed_decks,
                gate_failed_decks=gate_failed_decks,
                done=False,
                exit_code=None,
            )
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
                seed=int(seed),
                opponent_pool=pool_norm,
                crn_eval_mode=str(crn_eval_mode),
                crn_min_seeds=int(crn_min_seeds),
            )
            report = evaluate_five_gates(
                deck_id=deck_id,
                candidate_ckpt=final_pt,
                baseline_ckpt=None,
                cfg=gate_cfg,
            )

            ab_cfg = GateConfig(
                legality_games=16,
                lethal_limit=1,
                tactical_limit=1,
                crn_pairs=min(50, max(8, c_pairs)),
                crn_vs_teacher=False,
                require_tactical_gate=False,
                require_winrate_gain=False,
                threads=min(12, n_threads),
                seed=int(seed),
                opponent_pool=pool_norm,
            )
            ab_report = evaluate_five_gates(
                deck_id=deck_id,
                candidate_ckpt=final_pt,
                baseline_ckpt=stage_a_pt,
                cfg=ab_cfg,
            )
            selected_stage = "stage_b"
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
                    _atomic_copy_file(stage_a_pt, final_pt)
                    _export_onnx_from_pt(final_pt, final_onnx)
                    report = stage_a_report
                    selected_stage = "stage_a"

            report.details["run_id"] = resolved_run_id
            report.details["selected_stage"] = selected_stage
            report.details["stage_b_vs_stage_a_winrate"] = float(ab_report.candidate_winrate)
            report.details["stage_b_vs_stage_a_delta"] = float(ab_report.winrate_delta)
            report.details["crn_net_alpha"] = gate_cfg.crn_net_alpha
            report.details["crn_net_prior_k"] = gate_cfg.crn_net_prior_k
            report.details["training_spec"] = {
                "run_id": resolved_run_id,
                "seed": int(seed),
                "distill_games": d_games,
                "sparring_games": s_games,
                "distill_epochs": stage_a_epochs,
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
                "crn_eval_mode": str(crn_eval_mode),
                "gpu": hw["device_name"],
            }
            report_dict = asdict(report)
            eval_report_path = _atomic_write_json(deck_dir / "eval_report.json", report_dict)

            stage_status = "completed" if report.passed else "gate_failed"
            _publish_outbox_stage(
                resolved_outbox,
                run_id=resolved_run_id,
                deck_id=deck_id,
                stage="stage_c",
                files_map={"eval_report.json": eval_report_path},
                json_blobs={
                    "stage_meta.json": {
                        "stage": "stage_c",
                        "deck_id": deck_id,
                        "passed": bool(report.passed),
                        "selected_stage": selected_stage,
                    }
                },
                status=stage_status,
            )
            completed_stages[deck_id].append("stage_c")

            if not final_onnx.is_file():
                _export_onnx_from_pt(final_pt, final_onnx)
            if not final_onnx.is_file():
                raise FileNotFoundError(f"final 阶段补导出 ONNX 失败，文件缺失：{final_onnx}")

            final_files: dict[str, Path] = {
                "model.pt": final_pt,
                "model.onnx": final_onnx,
                "eval_report.json": eval_report_path,
            }
            _publish_outbox_stage(
                resolved_outbox,
                run_id=resolved_run_id,
                deck_id=deck_id,
                stage="final",
                files_map=final_files,
                status=stage_status,
            )
            completed_stages[deck_id].append("final")

            print(
                f"[remote_worker] Gate {deck_id}: passed={report.passed} "
                f"vs_teacher_wr={report.candidate_winrate:.1%} (n={report.crn_games}) "
                f"stage_b_vs_a={ab_report.candidate_winrate:.1%} "
                f"lethal={report.lethal_solved}/{report.lethal_total} "
                f"tac_top1={report.tactical_top1:.1%}",
                flush=True,
            )
            reports[deck_id] = report
            completed_decks_for_bundle.append(deck_id)
            if report.passed:
                passed_decks.append(deck_id)
            else:
                gate_failed_decks.append(deck_id)
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            failed_decks[deck_id] = err_text
            err_dir = resolved_outbox / resolved_run_id / deck_id
            err_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(
                err_dir / "error.json",
                {
                    "run_id": resolved_run_id,
                    "deck_id": deck_id,
                    "error": err_text,
                    "failed_at_utc": _utc_now_iso(),
                    "completed_stages": list(completed_stages.get(deck_id, [])),
                },
            )
            print(
                f"[remote_worker] ERROR deck={deck_id} (isolated, previous decks preserved): {err_text}",
                flush=True,
            )
            _write_heartbeat(
                resolved_outbox,
                resolved_run_id,
                current_deck=deck_id,
                current_stage="failed",
                completed_stages=completed_stages,
                failed_decks=failed_decks,
                passed_decks=passed_decks,
                gate_failed_decks=gate_failed_decks,
                done=False,
                exit_code=None,
            )

    if completed_decks_for_bundle:
        _package_outputs(
            models_dir,
            completed_decks_for_bundle,
            Path(out_tar),
            sparring_pt=shared_sparring_pt,
            repo_root=root,
            run_id=resolved_run_id,
        )

    if failed_decks or len(reports) < len(deck_list):
        final_exit_code = 1
    elif all(reports[d].passed for d in deck_list):
        final_exit_code = 0
    else:
        final_exit_code = 2

    _write_heartbeat(
        resolved_outbox,
        resolved_run_id,
        current_deck=None,
        current_stage="done",
        completed_stages=completed_stages,
        failed_decks=failed_decks,
        passed_decks=passed_decks,
        gate_failed_decks=gate_failed_decks,
        done=True,
        exit_code=final_exit_code,
    )
    _LAST_RUN_META = {
        "run_id": resolved_run_id,
        "outbox_dir": str(resolved_outbox),
        "failed_decks": dict(failed_decks),
        "passed_decks": list(passed_decks),
        "gate_failed_decks": list(gate_failed_decks),
        "exit_code": final_exit_code,
    }
    return reports


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Colab H100/A100 全火力训练工作器")
    parser.add_argument(
        "--decks",
        default=None,
        help="逗号分隔的训练卡组 ID 列表（必填，或通过 --job-config 提供 deck_ids）",
    )
    parser.add_argument(
        "--job-config",
        default=None,
        help="由 build_colab_job_config / train_deck 生成的任务清单 JSON 路径",
    )
    parser.add_argument("--run-id", default=None, help="本次运行的唯一 run_id")
    parser.add_argument("--outbox-dir", default=None, help="阶段级原子交付 outbox 根目录")
    parser.add_argument("--checkpoint-root", default=None, help="A/B 阶段断点续跑检查点目录")
    parser.add_argument("--resume", action="store_true", help="从 outbox 与阶段检查点断点续跑")
    parser.add_argument("--seed", type=int, default=None, help="随机种子（默认 2026）")
    parser.add_argument("--preset", choices=("full", "fast"), default=None)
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
        "--crn-eval-mode",
        choices=("standard", "deployment"),
        default=None,
        help="Gate 4 CRN 评估模式（standard / deployment）",
    )
    parser.add_argument("--crn-min-seeds", type=int, default=10)
    parser.add_argument(
        "--discrete-hand-emb",
        action="store_true",
        default=False,
        help="启用 V5 离散手牌费用/增幅/可用性与当前可用 PP 嵌入",
    )
    parser.add_argument(
        "--extra-train-decks",
        default=None,
        help="逗号分隔的联合训练同职业变体卡组 ID 列表",
    )
    parser.add_argument("--distill-epochs", type=int, default=None)
    parser.add_argument(
        "--arena-replay-npz",
        default=None,
        help="显式指定 SV AiRENA S11 顶级对局 .npz 数据集路径（未传时不自动加载）",
    )
    parser.add_argument("--arena-bc-weight", type=float, default=None)
    parser.add_argument("--arena-min-rating", type=int, default=None)
    parser.add_argument("--min-replay-samples", type=int, default=None)
    parser.add_argument("--no-cosine-lr", action="store_true", default=False, help="关闭 Stage A/B 余弦退火学习率")
    parser.add_argument("--no-select-best", action="store_true", default=False, help="关闭 Stage A/B 最佳检查点择优")
    parser.add_argument(
        "--opponent-pool",
        choices=VALID_OPPONENT_POOLS,
        default=None,
        help="赛制隔离对手池（all / rotation_s11 / unlimited）",
    )
    parser.add_argument(
        "--sparring-ckpt",
        default=None,
        help="显式指定陪练网检查点路径（例如 models/sparring_net_rotation_s11/model.pt）",
    )
    parser.add_argument("--sparring-sha256", default=None, help="期望的陪练权重 SHA-256 校验值")
    parser.add_argument("--custom-decks-file", default=None, help="自定义卡组注册表 JSON 路径")
    parser.add_argument("--repo-root", default=str(_DEFAULT_REPO_ROOT))
    parser.add_argument("--out-tar", default=None)
    parser.add_argument("--skip-build", action="store_true")
    return parser


def _resolve_cli_and_job_config(args: argparse.Namespace) -> dict[str, Any]:
    job: dict[str, Any] = {}
    if args.job_config:
        cfg_path = Path(args.job_config)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"指定的 --job-config 文件不存在：{cfg_path}")
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"--job-config 顶层必须为 JSON 对象：{cfg_path}")
        job = raw

    if args.decks is not None:
        deck_ids = [d.strip() for d in str(args.decks).split(",") if d.strip()]
    else:
        job_decks = job.get("deck_ids") or []
        deck_ids = [str(d).strip() for d in job_decks if str(d).strip()]

    if not deck_ids:
        raise ValueError("必须显式指定 --decks 或在 --job-config 中提供 deck_ids，禁止回落默认旧卡组")

    if args.extra_train_decks is not None:
        extra_ids = [d.strip() for d in str(args.extra_train_decks).split(",") if d.strip()]
    else:
        extra_ids = [str(d).strip() for d in (job.get("extra_train_decks") or []) if str(d).strip()]

    preset = args.preset if args.preset is not None else str(job.get("preset") or "full")
    opponent_pool = args.opponent_pool if args.opponent_pool is not None else str(job.get("opponent_pool") or "all")
    run_id = args.run_id if args.run_id is not None else job.get("run_id")
    outbox_dir = args.outbox_dir if args.outbox_dir is not None else job.get("outbox_dir")
    out_tar = args.out_tar if args.out_tar is not None else str(job.get("output_archive") or "/content/svwb_out.tar.gz")
    seed = int(args.seed if args.seed is not None else job.get("seed", 2026))
    use_disc = bool(args.discrete_hand_emb) or bool(job.get("use_discrete_hand_emb", False))
    arena_npz = args.arena_replay_npz if args.arena_replay_npz is not None else job.get("arena_replay_npz")
    arena_bc = float(args.arena_bc_weight if args.arena_bc_weight is not None else job.get("arena_bc_weight", 0.35))
    arena_min_r = int(args.arena_min_rating if args.arena_min_rating is not None else job.get("arena_min_rating", 1550))
    min_rep = int(args.min_replay_samples if args.min_replay_samples is not None else job.get("min_replay_samples", 1))
    sparring_ckpt = args.sparring_ckpt if args.sparring_ckpt is not None else job.get("sparring_ckpt")
    sparring_games = args.sparring_games if args.sparring_games is not None else job.get("sparring_games")
    sparring_sha = args.sparring_sha256 if args.sparring_sha256 is not None else job.get("sparring_sha256")
    cosine_lr = (not bool(args.no_cosine_lr)) if args.no_cosine_lr else bool(job.get("cosine_lr", True))
    select_best = (not bool(args.no_select_best)) if args.no_select_best else bool(job.get("select_best", True))
    resume = bool(args.resume) or bool(job.get("resume", False))
    crn_eval_mode = (
        args.crn_eval_mode
        if args.crn_eval_mode is not None
        else str(job.get("crn_eval_mode") or "standard")
    )
    custom_decks_file = (
        args.custom_decks_file
        if args.custom_decks_file is not None
        else job.get("custom_decks_file")
    )

    return {
        "decks": deck_ids,
        "preset": preset,
        "repo_root": Path(args.repo_root),
        "out_tar": Path(out_tar),
        "cargo_profile": args.cargo_profile,
        "distill_games": args.distill_games,
        "sparring_games": sparring_games,
        "ppo_updates": args.ppo_updates,
        "num_envs": args.num_envs,
        "crn_pairs": args.crn_pairs,
        "threads": args.threads,
        "skip_build": bool(args.skip_build),
        "d_model": int(args.d_model),
        "n_layers": int(args.n_layers),
        "nhead": int(args.nhead),
        "teacher_worlds": int(args.teacher_worlds),
        "teacher_beam": int(args.teacher_beam),
        "crn_worlds": int(args.crn_worlds),
        "crn_beam": int(args.crn_beam),
        "use_discrete_hand_emb": use_disc,
        "extra_train_decks": extra_ids,
        "distill_epochs": args.distill_epochs,
        "arena_replay_npz": arena_npz,
        "arena_bc_weight": arena_bc,
        "arena_min_rating": arena_min_r,
        "cosine_lr": cosine_lr,
        "select_best": select_best,
        "opponent_pool": opponent_pool,
        "sparring_ckpt": sparring_ckpt,
        "run_id": run_id,
        "outbox_dir": outbox_dir,
        "checkpoint_root": args.checkpoint_root,
        "resume": resume,
        "seed": seed,
        "sparring_sha256": sparring_sha,
        "min_replay_samples": min_rep,
        "crn_eval_mode": crn_eval_mode,
        "crn_min_seeds": int(args.crn_min_seeds),
        "custom_decks_file": custom_decks_file,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code in (None, 0) else 1

    try:
        kwargs = _resolve_cli_and_job_config(args)
        deck_ids: list[str] = kwargs["decks"]
        reports = run_remote_training(**kwargs)
    except Exception as exc:
        print(f"[remote_worker] FATAL: {type(exc).__name__}: {exc}", file=os.sys.stderr, flush=True)
        return 1

    summary = {k: {"passed": v.passed, "winrate_delta": v.winrate_delta} for k, v in reports.items()}
    print(json.dumps(summary, ensure_ascii=False), flush=True)

    if any(did not in reports for did in deck_ids):
        return 1
    return 0 if all(reports[did].passed for did in deck_ids) else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Colab 源码打包、单一任务清单生成、回传严格验包、分仓隔离与原子上线切换。

注意：本模块在顶层导入阶段不依赖 `swb_core` 或 `torch`，可在空机器冷启动阶段安全导入。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PosixPath, WindowsPath
import re
import shlex
import shutil
import tarfile
import tempfile
from typing import Any
import uuid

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
        "outbox",
        "logs",
        "_review_bundle",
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
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_safe_segment(name: str, label: str = "segment") -> str:
    """严格校验单层路径标识符（run_id / deck_id / stage），阻断路径穿越与 shell 注入字符。"""
    if not isinstance(name, str):
        raise ValueError(f"非法 {label}：必须为字符串 ({name!r})")
    if not name or name != name.strip():
        raise ValueError(f"非法 {label}：不能为空或包含首尾空白 ({name!r})")
    if name in (".", "..") or ".." in name:
        raise ValueError(f"非法 {label}：禁止包含相对路径片段 ({name!r})")
    if any(ch in name for ch in ("/", "\\", ":", "\x00")) or any(
        ord(ch) < 32 or ord(ch) == 127 for ch in name
    ):
        raise ValueError(f"非法 {label}：包含路径分隔符或控制字符 ({name!r})")
    if not _SAFE_SEGMENT_RE.fullmatch(name):
        raise ValueError(
            f"非法 {label}：仅允许字母、数字、下划线、连字符与点号且必须以字母数字开头 ({name!r})"
        )
    return name


def _ensure_strict_subpath(root: Path, target: Path, label: str = "path") -> Path:
    """确保 target.resolve() 严格位于 root.resolve() 之下（拒绝越界或与根目录重合）。"""
    root_res = root.resolve()
    target_res = target.resolve()
    if root_res not in target_res.parents:
        raise ValueError(f"{label} 路径越界：{target_res} 不在根目录 {root_res} 之下")
    return target_res


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_run_id(deck_ids: Sequence[str] | None = None) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    prefix = str(deck_ids[0]).strip() if deck_ids else "run"
    safe_prefix = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in prefix)[:24] or "run"
    return f"{safe_prefix}_{ts}_{suffix}"


def compute_file_sha256(path: Path | str) -> str:
    """流式计算文件的 SHA-256 十六进制摘要（零第三方依赖）。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json_stdlib(path: Path | str, obj: Any, *, indent: int = 2) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, ensure_ascii=False, indent=indent) + "\n").encode("utf-8")
    tmp_file = tempfile.NamedTemporaryFile(
        mode="wb",
        dir=out_path.parent,
        prefix=f".{out_path.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(tmp_file.name)
    try:
        tmp_file.write(payload)
        tmp_file.flush()
        os.fsync(tmp_file.fileno())
        tmp_file.close()
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            if not tmp_file.closed:
                tmp_file.close()
        except Exception:
            pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return out_path


def safe_load_torch_weights(pt_path: Path | str) -> Any:
    """使用 weights_only=True 安全加载 .pt 权重文件，绝不使用 weights_only=False。"""
    p = Path(pt_path)
    try:
        from svwb_ai.rl.model import safe_torch_load

        return safe_torch_load(p, map_location="cpu")
    except ImportError:
        import torch

        with torch.serialization.safe_globals([Path, PosixPath, WindowsPath]):
            return torch.load(p, map_location="cpu", weights_only=True)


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
    """打包最小化 Colab 训练源码归档（< 12 MB），严格剔除 .git、models、target、权重与敏感凭据。"""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    out_path = Path(out_tar_gz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    decks = list(deck_specs) if deck_specs else list(DEFAULT_ACE_DECKS)

    with tarfile.open(out_path, "w:gz", compresslevel=9) as tf:
        _add_filtered_tree(tf, root / "svwb_ai", "svwb_ai")
        _add_filtered_tree(tf, root / "vendor" / "swb-core", "vendor/swb-core")
        _add_filtered_tree(tf, root / "data", "data")
        _add_filtered_tree(tf, root / "tools", "tools")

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


def _format_cli_command(prefix_tokens: Sequence[str], args: Sequence[str]) -> str:
    def _q(tok: str) -> str:
        if tok == "" or any(ch.isspace() or ch in "'\"$&;|<>()" for ch in tok):
            return shlex.quote(tok)
        return tok

    return " ".join([*prefix_tokens, *(_q(str(a)) for a in args)])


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
    *,
    extra_train_decks: Sequence[str] | None = None,
    run_id: str | None = None,
    seed: int = 2026,
    outbox_dir: Path | str | None = None,
    output_archive: Path | str | None = None,
    sparring_games: int | None = None,
    sparring_sha256: str | None = None,
    min_replay_samples: int = 1,
    resume: bool = True,
    crn_eval_mode: str = "standard",
) -> dict[str, Any]:
    """从单一任务清单生成完整、可复现的 Colab 训练配置与命令（强制显式 deck_ids 与独立 run_id）。"""
    decks = [str(d).strip() for d in deck_ids if str(d).strip()]
    if not decks:
        raise ValueError("deck_ids 不能为空：必须显式指定要训练的目标卡组 ID")
    for d in decks:
        _validate_safe_segment(d, "deck_id")
    extras = [str(d).strip() for d in (extra_train_decks or ()) if str(d).strip()]
    for d in extras:
        _validate_safe_segment(d, "extra_train_deck")

    preset_norm = str(preset).strip().lower()
    if preset_norm not in ("full", "fast"):
        raise ValueError(f"不支持的训练预设：{preset}（仅支持 full / fast）")
    pool_norm = str(opponent_pool).strip().lower()
    if pool_norm not in VALID_OPPONENT_POOLS:
        raise ValueError(
            f"不支持的对手池：{opponent_pool!r}（仅支持 {', '.join(VALID_OPPONENT_POOLS)}）"
        )
    eval_mode_norm = str(crn_eval_mode or "standard").strip().lower()
    if eval_mode_norm not in ("standard", "deployment"):
        raise ValueError(f"不支持的 crn_eval_mode：{crn_eval_mode!r}（仅支持 standard / deployment）")

    resolved_run_id = _validate_safe_segment(
        str(run_id).strip() if run_id and str(run_id).strip() else _generate_run_id(decks),
        "run_id",
    )
    resolved_outbox = str(outbox_dir).strip() if outbox_dir is not None and str(outbox_dir).strip() else "/content/svwb_outbox"
    resolved_archive = (
        str(output_archive).strip()
        if output_archive is not None and str(output_archive).strip()
        else f"/content/svwb_out_{resolved_run_id}.tar.gz"
    )

    gpus = list(gpu_preference) if gpu_preference else ["H100", "A100", "L4"]
    decks_arg = ",".join(decks)
    use_disc = bool(use_discrete_hand_emb)
    if arena_replay_npz is not None and not str(arena_replay_npz).strip():
        raise ValueError("显式传入了空的 arena_replay_npz 参数，禁止静默跳过复盘")
    arena_npz_str = str(arena_replay_npz).strip() if arena_replay_npz is not None else ""
    sparring_str = str(sparring_ckpt).strip() if sparring_ckpt is not None else ""
    sparring_sha_str = str(sparring_sha256).strip().lower() if sparring_sha256 is not None else ""

    default_custom_rel = "data/decks/custom_decks.json"
    default_custom_abs = (_REPO_ROOT / "data" / "decks" / "custom_decks.json").resolve()
    custom_decks_str = default_custom_rel
    custom_decks_non_default = False
    if custom_decks_file is not None and str(custom_decks_file).strip():
        raw_custom = str(custom_decks_file).strip()
        cand_custom = Path(raw_custom)
        if raw_custom.replace("\\", "/") != default_custom_rel and cand_custom.resolve() != default_custom_abs:
            custom_decks_str = raw_custom
            custom_decks_non_default = True

    worker_args: list[str] = [
        "--decks",
        decks_arg,
        "--run-id",
        resolved_run_id,
        "--preset",
        preset_norm,
        "--cargo-profile",
        "release",
        "--out-tar",
        resolved_archive,
        "--outbox-dir",
        resolved_outbox,
        "--seed",
        str(int(seed)),
    ]
    if custom_decks_non_default:
        worker_args.extend(["--custom-decks-file", custom_decks_str])
    if extras:
        worker_args.extend(["--extra-train-decks", ",".join(extras)])
    if use_disc:
        worker_args.append("--discrete-hand-emb")
    if pool_norm != "all":
        worker_args.extend(["--opponent-pool", pool_norm])
    if sparring_str:
        worker_args.extend(["--sparring-ckpt", sparring_str])
    if sparring_games is not None:
        worker_args.extend(["--sparring-games", str(int(sparring_games))])
    if sparring_sha_str:
        worker_args.extend(["--sparring-sha256", sparring_sha_str])
    if arena_npz_str:
        worker_args.extend(["--arena-replay-npz", arena_npz_str])
    if arena_bc_weight is not None:
        worker_args.extend(["--arena-bc-weight", str(float(arena_bc_weight))])
    if arena_min_rating is not None:
        worker_args.extend(["--arena-min-rating", str(int(arena_min_rating))])
    if int(min_replay_samples) != 1:
        worker_args.extend(["--min-replay-samples", str(int(min_replay_samples))])
    if not cosine_lr:
        worker_args.append("--no-cosine-lr")
    if not select_best:
        worker_args.append("--no-select-best")
    if eval_mode_norm != "standard":
        worker_args.extend(["--crn-eval-mode", eval_mode_norm])
    if resume:
        worker_args.append("--resume")

    worker_command = _format_cli_command(
        ["python", "-m", "svwb_ai.colab_pipeline.remote_worker"],
        worker_args,
    )
    bootstrap_command = _format_cli_command(
        ["python", "-m", "svwb_ai.colab_pipeline.bootstrap", "--cargo-profile", "release", "--"],
        worker_args,
    )

    return {
        "version": 2,
        "run_id": resolved_run_id,
        "deck_ids": decks,
        "extra_train_decks": extras,
        "preset": preset_norm,
        "seed": int(seed),
        "gpu_preference": gpus,
        "bundle_path": str(bundle_path) if bundle_path is not None else "colab_bundle.tar.gz",
        "custom_decks_file": custom_decks_str,
        "output_archive": resolved_archive,
        "outbox_dir": resolved_outbox,
        "run_outbox_path": f"{resolved_outbox.rstrip('/')}/{resolved_run_id}",
        "use_discrete_hand_emb": use_disc,
        "opponent_pool": pool_norm,
        "sparring_ckpt": sparring_str or None,
        "sparring_games": int(sparring_games) if sparring_games is not None else None,
        "sparring_sha256": sparring_sha_str or None,
        "arena_replay_npz": arena_npz_str or None,
        "arena_bc_weight": float(arena_bc_weight) if arena_bc_weight is not None else 0.35,
        "arena_min_rating": int(arena_min_rating) if arena_min_rating is not None else 1550,
        "min_replay_samples": int(min_replay_samples),
        "cosine_lr": bool(cosine_lr),
        "select_best": bool(select_best),
        "resume": bool(resume),
        "crn_eval_mode": eval_mode_norm,
        "worker_args": worker_args,
        "worker_command": worker_command,
        "bootstrap_command": bootstrap_command,
        "remote_command": worker_command,
    }


def build_directory_manifest(
    root_dir: Path | str,
    *,
    run_id: str,
    deck_id: str,
    stage: str,
    rel_files: Sequence[str] | None = None,
) -> dict[str, Any]:
    """为指定目录生成包含文件名、字节大小与 SHA-256 的清单对象。"""
    base = Path(root_dir).resolve()
    if rel_files is None:
        collected: list[str] = []
        for dirpath, _dirnames, filenames in os.walk(base):
            cur = Path(dirpath)
            for fname in sorted(filenames):
                if fname in ("manifest.json", "COMPLETED.json"):
                    continue
                rel = (cur / fname).relative_to(base).as_posix()
                collected.append(rel)
        rel_list = sorted(collected)
    else:
        rel_list = sorted(str(p).replace("\\", "/") for p in rel_files)

    entries: list[dict[str, Any]] = []
    for rel in rel_list:
        fpath = (base / rel).resolve()
        if base not in fpath.parents and fpath != base:
            raise ValueError(f"清单包含越界路径：{rel}")
        if not fpath.is_file():
            raise FileNotFoundError(f"生成清单时文件不存在：{fpath}")
        entries.append(
            {
                "path": rel,
                "size": int(fpath.stat().st_size),
                "sha256": compute_file_sha256(fpath),
            }
        )

    return {
        "version": 1,
        "run_id": str(run_id),
        "deck_id": str(deck_id),
        "stage": str(stage),
        "created_at_utc": _utc_now_iso(),
        "files": entries,
    }


def verify_manifest_files(base_dir: Path | str, manifest: Mapping[str, Any]) -> list[Path]:
    """按 manifest.json 逐文件校验路径安全、存在性、字节大小与 SHA-256（篡改 1 字节即拒收）。"""
    base = Path(base_dir).resolve()
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("manifest.json 缺少有效的 files 列表")

    verified: list[Path] = []
    for item in files:
        if not isinstance(item, Mapping):
            raise ValueError("manifest.json files 条目格式非法")
        rel = str(item.get("path", "")).strip()
        if (
            not rel
            or "\x00" in rel
            or "\\" in rel
            or ":" in rel
            or rel.startswith("/")
            or ".." in Path(rel).parts
        ):
            raise ValueError(f"manifest.json 包含非法路径：{rel!r}")
        target = (base / rel).resolve()
        if base not in target.parents:
            raise ValueError(f"manifest.json 路径穿越拒绝：{rel!r}")
        if not target.is_file():
            raise FileNotFoundError(f"清单声明文件缺失：{target}")
        expected_size = int(item["size"])
        actual_size = int(target.stat().st_size)
        if actual_size != expected_size:
            raise ValueError(
                f"文件大小不匹配 ({rel}): 期望 {expected_size} 字节，实际 {actual_size} 字节"
            )
        expected_sha = str(item["sha256"]).strip().lower()
        actual_sha = compute_file_sha256(target).lower()
        if actual_sha != expected_sha:
            raise ValueError(
                f"文件 SHA-256 校验失败 ({rel}): 期望 {expected_sha}，实际 {actual_sha}"
            )
        verified.append(target)
    return verified


def verify_outbox_stage(
    stage_dir: Path | str,
    *,
    expected_run_id: str | None = None,
    expected_deck_id: str | None = None,
    expected_stage: str | None = None,
) -> dict[str, Any]:
    """校验 outbox/<run_id>/<deck_id>/<stage>/ 的完成标记、清单哈希与全部文件 SHA-256。"""
    sdir = Path(stage_dir).resolve()
    manifest_path = sdir / "manifest.json"
    completed_path = sdir / "COMPLETED.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"阶段缺少 manifest.json：{manifest_path}")
    if not completed_path.is_file():
        raise FileNotFoundError(f"阶段缺少 COMPLETED.json：{completed_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    completed = json.loads(completed_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(completed, dict):
        raise ValueError("manifest.json 或 COMPLETED.json 格式非法")

    actual_manifest_sha = compute_file_sha256(manifest_path).lower()
    expected_manifest_sha = str(completed.get("manifest_sha256", "")).strip().lower()
    if not expected_manifest_sha or actual_manifest_sha != expected_manifest_sha:
        raise ValueError(
            f"COMPLETED.json 中的 manifest_sha256 不匹配：期望 {expected_manifest_sha}，实际 {actual_manifest_sha}"
        )

    if expected_run_id is not None:
        _validate_safe_segment(str(expected_run_id), "run_id")
    if expected_deck_id is not None:
        _validate_safe_segment(str(expected_deck_id), "deck_id")
    if expected_stage is not None:
        _validate_safe_segment(str(expected_stage), "stage")

    if expected_run_id is not None and str(manifest.get("run_id")) != str(expected_run_id):
        raise ValueError(f"run_id 不匹配：期望 {expected_run_id}，实际 {manifest.get('run_id')}")
    if expected_deck_id is not None and str(manifest.get("deck_id")) != str(expected_deck_id):
        raise ValueError(f"deck_id 不匹配：期望 {expected_deck_id}，实际 {manifest.get('deck_id')}")
    if expected_stage is not None and str(manifest.get("stage")) != str(expected_stage):
        raise ValueError(f"stage 不匹配：期望 {expected_stage}，实际 {manifest.get('stage')}")

    verify_manifest_files(sdir, manifest)
    return {
        "manifest": manifest,
        "completed": completed,
        "manifest_sha256": actual_manifest_sha,
    }


def validate_downloaded_model_pack(
    pack_dir: Path | str,
    *,
    expected_deck_id: str | None = None,
    require_manifest: bool = False,
    verify_pt_load: bool = False,
) -> GateReport:
    """校验单卡组模型包（model.pt + model.onnx + eval_report.json + 可选 manifest 哈希且 passed=True）。"""
    pack = Path(pack_dir)
    if not pack.is_dir():
        raise FileNotFoundError(f"模型包目录不存在：{pack}")

    manifest_path = pack / "manifest.json"
    if manifest_path.is_file():
        manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        verify_manifest_files(pack, manifest_raw)
    elif require_manifest:
        raise FileNotFoundError(f"模型包缺少 manifest.json：{manifest_path}")

    pt_path = pack / "model.pt"
    onnx_path = pack / "model.onnx"
    report_path = pack / "eval_report.json"

    for req in (pt_path, onnx_path, report_path):
        if not req.is_file():
            raise FileNotFoundError(f"模型包缺少必需文件：{req}")
        if req.stat().st_size <= 0:
            raise ValueError(f"模型包文件为空：{req}")

    if verify_pt_load:
        try:
            loaded = safe_load_torch_weights(pt_path)
            if loaded is None:
                raise ValueError("weights_only 加载结果为空")
        except Exception as exc:
            raise ValueError(f"model.pt 安全加载校验失败（weights_only=True）：{exc}") from exc

    try:
        raw = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"eval_report.json 解析失败：{exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError("eval_report.json 顶层必须为 JSON 对象")

    report_deck_id = str(raw.get("deck_id", "")).strip()
    if not report_deck_id:
        raise ValueError("eval_report.json 缺少 deck_id")

    target_deck = str(expected_deck_id).strip() if expected_deck_id else pack.name
    if report_deck_id != target_deck:
        raise ValueError(
            f"eval_report.json 的 deck_id ({report_deck_id}) 与目标目录/卡组 ({target_deck}) 不匹配，拒绝接收"
        )

    if raw.get("passed") is not True:
        raise ValueError(
            f"模型包 {target_deck} 未通过五道质检门禁（passed={raw.get('passed')!r}），拒绝激活上线"
        )

    return GateReport.from_dict(raw)


def extract_colab_output_bundle(
    tar_gz_path: Path | str,
    dest_dir: Path | str,
    *,
    verify_manifest: bool = True,
    require_manifest: bool = False,
) -> list[Path]:
    """先解压至独立暂存区防路径穿越并逐文件校验 manifest SHA-256，校验通过后原子移入目标目录。"""
    archive = Path(tar_gz_path)
    if not archive.is_file():
        raise FileNotFoundError(f"Colab 回传压缩包不存在：{archive}")

    dest = Path(dest_dir).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage_tmp = Path(tempfile.mkdtemp(prefix=".svwb_extract_", dir=dest.parent)).resolve()
    rel_paths: list[Path] = []
    try:
        with tarfile.open(archive, "r:gz") as tf:
            members = tf.getmembers()
            for member in members:
                if member.issym() or member.islnk():
                    raise ValueError(f"拒绝包含符号链接或硬链接的归档条目：{member.name!r}")
                raw_name = str(member.name or "")
                if not raw_name or "\x00" in raw_name:
                    raise ValueError(f"检测到非法归档条目名：{raw_name!r}")
                norm_name = raw_name.replace("\\", "/")
                if norm_name.startswith("/") or (len(norm_name) >= 2 and norm_name[1] == ":"):
                    raise ValueError(f"检测到绝对路径或盘符归档条目：{member.name!r}")
                if ".." in Path(norm_name).parts:
                    raise ValueError(f"检测到非法路径穿越条目：{member.name!r}")
                target = (stage_tmp / norm_name).resolve()
                if stage_tmp not in target.parents and target != stage_tmp:
                    raise ValueError(f"检测到非法路径穿越条目：{member.name!r}")
                if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                    raise ValueError(f"拒绝包含特殊设备文件的归档条目：{member.name!r}")

            for member in members:
                if not member.isfile():
                    continue
                norm_name = str(member.name).replace("\\", "/")
                target = _ensure_strict_subpath(stage_tmp, stage_tmp / norm_name, "extract_member")
                target.parent.mkdir(parents=True, exist_ok=True)
                src_fp = tf.extractfile(member)
                if src_fp is None:
                    continue
                with src_fp, open(target, "wb") as dst_fp:
                    shutil.copyfileobj(src_fp, dst_fp)
                rel_paths.append(target.relative_to(stage_tmp))

        manifest_path = stage_tmp / "manifest.json"
        if verify_manifest and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            verify_manifest_files(stage_tmp, manifest)
        elif require_manifest:
            raise FileNotFoundError(f"回传压缩包缺少 manifest.json：{archive}")

        dest.mkdir(parents=True, exist_ok=True)
        extracted: list[Path] = []
        for rel in rel_paths:
            src_f = stage_tmp / rel
            dst_f = (dest / rel).resolve()
            if dest not in dst_f.parents and dst_f != dest:
                raise ValueError(f"目标路径越界：{rel}")
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst_f.with_name(f".{dst_f.name}.tmp.{os.getpid()}")
            shutil.copy2(src_f, tmp_dst)
            os.replace(tmp_dst, dst_f)
            extracted.append(dst_f)
        return extracted
    finally:
        shutil.rmtree(stage_tmp, ignore_errors=True)


def _archive_to_bucket(
    src_dir: Path,
    bucket_dir: Path,
    *,
    allowed_root: Path | None = None,
) -> Path:
    resolved_bucket = (
        _ensure_strict_subpath(allowed_root, bucket_dir, "bucket_dir")
        if allowed_root is not None
        else bucket_dir.resolve()
    )
    resolved_bucket.parent.mkdir(parents=True, exist_ok=True)
    if resolved_bucket.exists():
        shutil.rmtree(resolved_bucket)
    shutil.copytree(src_dir, resolved_bucket)
    return resolved_bucket


def _atomic_swap_live_dir(
    new_pack_dir: Path,
    live_models_dir: Path,
    deck_id: str,
    run_id: str,
    manifest_sha256: str | None,
) -> tuple[Path, Path | None]:
    """将完整校验通过的包原子切换到 live_models_dir/<deck_id>，并保留上版备份与指针。"""
    _validate_safe_segment(deck_id, "deck_id")
    _validate_safe_segment(run_id, "run_id")
    live_root = live_models_dir.resolve()
    live_root.mkdir(parents=True, exist_ok=True)
    live_target = _ensure_strict_subpath(live_root, live_root / deck_id, "live_target")
    staging_target = _ensure_strict_subpath(
        live_root,
        live_root / f".{deck_id}.promoting.{uuid.uuid4().hex[:8]}",
        "staging_target",
    )
    backup_dir: Path | None = None

    shutil.copytree(new_pack_dir, staging_target)
    try:
        if live_target.exists():
            backup_root = _ensure_strict_subpath(
                live_root, live_root / ".backups" / deck_id, "backup_root"
            )
            backup_root.mkdir(parents=True, exist_ok=True)
            backup_dir = _ensure_strict_subpath(
                live_root,
                backup_root / f"prev_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
                "backup_dir",
            )
            os.replace(live_target, backup_dir)
        try:
            os.replace(staging_target, live_target)
        except BaseException:
            if backup_dir is not None and backup_dir.exists() and not live_target.exists():
                os.replace(backup_dir, live_target)
            raise
    finally:
        if staging_target.exists():
            _ensure_strict_subpath(live_root, staging_target, "staging_target")
            shutil.rmtree(staging_target, ignore_errors=True)

    pointer_path = _ensure_strict_subpath(
        live_root, live_root / ".pointers" / f"{deck_id}.json", "pointer_path"
    )
    _atomic_write_json_stdlib(
        pointer_path,
        {
            "deck_id": deck_id,
            "current_run_id": run_id,
            "promoted_at_utc": _utc_now_iso(),
            "live_dir": str(live_target),
            "previous_backup": str(backup_dir) if backup_dir is not None else None,
            "manifest_sha256": manifest_sha256,
        },
    )
    return live_target, backup_dir


def stage_and_promote_model_pack(
    source_path: Path | str,
    *,
    deck_id: str,
    staging_root: Path | str,
    live_models_dir: Path | str,
    run_id: str | None = None,
    require_manifest: bool = True,
    verify_pt_load: bool = False,
) -> dict[str, Any]:
    """先暂存验包，按 passed / rejected / incomplete 分仓隔离；仅完整且 passed=True 的包原子切换上线。"""
    safe_deck_id = _validate_safe_segment(str(deck_id), "deck_id")
    src = Path(source_path).resolve()
    stage_base = Path(staging_root).resolve()
    stage_base.mkdir(parents=True, exist_ok=True)
    tag_run = _validate_safe_segment(
        str(run_id).strip() if run_id and str(run_id).strip() else _generate_run_id([safe_deck_id]),
        "run_id",
    )

    incoming_dir = _ensure_strict_subpath(
        stage_base,
        stage_base / "incoming" / f"{tag_run}_{safe_deck_id}_{uuid.uuid4().hex[:6]}",
        "incoming_dir",
    )
    incoming_dir.parent.mkdir(parents=True, exist_ok=True)

    try:
        root_manifest_verified = False
        is_archive = src.is_file()
        if is_archive:
            extract_colab_output_bundle(src, incoming_dir, verify_manifest=False, require_manifest=False)
            deck_subdir = _ensure_strict_subpath(
                incoming_dir, incoming_dir / "models" / safe_deck_id, "candidate_dir"
            )
            has_deck_subdir = deck_subdir.is_dir()
            candidate_dir = deck_subdir if has_deck_subdir else incoming_dir

            root_manifest_path = incoming_dir / "manifest.json"
            if root_manifest_path.is_file():
                try:
                    root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
                    if not isinstance(root_manifest, dict):
                        raise ValueError("根 manifest.json 顶层必须为 JSON 对象")
                    verify_manifest_files(incoming_dir, root_manifest)
                    listed_paths = {
                        str(item.get("path", "")).strip().replace("\\", "/")
                        for item in root_manifest.get("files", [])
                        if isinstance(item, Mapping)
                    }
                    if has_deck_subdir or any(p.startswith("models/") for p in listed_paths):
                        required_rel = {
                            f"models/{safe_deck_id}/model.pt",
                            f"models/{safe_deck_id}/model.onnx",
                            f"models/{safe_deck_id}/eval_report.json",
                        }
                    else:
                        required_rel = {"model.pt", "model.onnx", "eval_report.json"}
                    missing_in_manifest = sorted(required_rel - listed_paths)
                    if missing_in_manifest:
                        raise ValueError(
                            f"根 manifest.json 缺少目标卡组必需条目：{missing_in_manifest}"
                        )
                    root_manifest_verified = True
                except Exception as exc:
                    inc_dir = _archive_to_bucket(
                        candidate_dir,
                        stage_base / "incomplete" / tag_run / safe_deck_id,
                        allowed_root=stage_base,
                    )
                    raise ValueError(
                        f"回传压缩包根清单/哈希校验失败，已隔离至 {inc_dir}：{exc}"
                    ) from exc
        elif src.is_dir():
            shutil.copytree(src, incoming_dir)
            candidate_dir = incoming_dir
        else:
            raise FileNotFoundError(f"待验模型包不存在：{src}")

        manifest_sha: str | None = None
        manifest_path = candidate_dir / "manifest.json"
        if manifest_path.is_file():
            if not (is_archive and root_manifest_verified and candidate_dir == incoming_dir):
                try:
                    manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                    verify_manifest_files(candidate_dir, manifest_raw)
                except Exception as exc:
                    inc_dir = _archive_to_bucket(
                        candidate_dir,
                        stage_base / "incomplete" / tag_run / safe_deck_id,
                        allowed_root=stage_base,
                    )
                    raise ValueError(f"模型包清单/哈希校验失败，已隔离至 {inc_dir}：{exc}") from exc
            manifest_sha = compute_file_sha256(manifest_path)
        elif root_manifest_verified:
            per_deck_manifest = build_directory_manifest(
                candidate_dir,
                run_id=tag_run,
                deck_id=safe_deck_id,
                stage="final",
                rel_files=["eval_report.json", "model.onnx", "model.pt"],
            )
            _atomic_write_json_stdlib(manifest_path, per_deck_manifest)
            manifest_sha = compute_file_sha256(manifest_path)
        elif require_manifest:
            inc_dir = _archive_to_bucket(
                candidate_dir,
                stage_base / "incomplete" / tag_run / safe_deck_id,
                allowed_root=stage_base,
            )
            raise ValueError(f"模型包缺少 manifest.json，已隔离至 {inc_dir}")

        report_path = candidate_dir / "eval_report.json"
        pt_path = candidate_dir / "model.pt"
        onnx_path = candidate_dir / "model.onnx"
        for req in (pt_path, onnx_path, report_path):
            if not req.is_file() or req.stat().st_size <= 0:
                inc_dir = _archive_to_bucket(
                    candidate_dir,
                    stage_base / "incomplete" / tag_run / safe_deck_id,
                    allowed_root=stage_base,
                )
                raise ValueError(f"模型包缺少必需文件或文件为空 ({req.name})，已隔离至 {inc_dir}")

        if verify_pt_load:
            try:
                loaded = safe_load_torch_weights(pt_path)
                if loaded is None:
                    raise ValueError("weights_only 加载返回 None")
            except Exception as exc:
                inc_dir = _archive_to_bucket(
                    candidate_dir,
                    stage_base / "incomplete" / tag_run / safe_deck_id,
                    allowed_root=stage_base,
                )
                raise ValueError(f"model.pt 安全加载失败，已隔离至 {inc_dir}：{exc}") from exc

        try:
            raw_report = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(raw_report, dict):
                raise ValueError("eval_report.json 顶层必须为 JSON 对象")
        except Exception as exc:
            inc_dir = _archive_to_bucket(
                candidate_dir,
                stage_base / "incomplete" / tag_run / safe_deck_id,
                allowed_root=stage_base,
            )
            raise ValueError(f"eval_report.json 解析失败，已隔离至 {inc_dir}：{exc}") from exc

        rep_deck_id = str(raw_report.get("deck_id", "")).strip()
        if rep_deck_id != safe_deck_id:
            inc_dir = _archive_to_bucket(
                candidate_dir,
                stage_base / "incomplete" / tag_run / safe_deck_id,
                allowed_root=stage_base,
            )
            raise ValueError(
                f"eval_report.json 的 deck_id ({rep_deck_id}) 与目标 ({safe_deck_id}) 不匹配，已隔离至 {inc_dir}"
            )

        # 未过门禁但完整：归入 rejected/，绝不覆盖上线模型
        if raw_report.get("passed") is not True:
            rej_dir = _archive_to_bucket(
                candidate_dir,
                stage_base / "rejected" / tag_run / safe_deck_id,
                allowed_root=stage_base,
            )
            return {
                "status": "rejected",
                "deck_id": safe_deck_id,
                "run_id": tag_run,
                "passed": False,
                "promoted": False,
                "archive_dir": str(rej_dir),
                "live_dir": None,
                "backup_dir": None,
                "manifest_sha256": manifest_sha,
            }

        # 校验通过且 passed=True：先归档 passed/，再原子上线切换
        passed_dir = _archive_to_bucket(
            candidate_dir,
            stage_base / "passed" / tag_run / safe_deck_id,
            allowed_root=stage_base,
        )
        live_dir, backup_dir = _atomic_swap_live_dir(
            passed_dir,
            Path(live_models_dir),
            deck_id=safe_deck_id,
            run_id=tag_run,
            manifest_sha256=manifest_sha,
        )
        return {
            "status": "passed",
            "deck_id": safe_deck_id,
            "run_id": tag_run,
            "passed": True,
            "promoted": True,
            "archive_dir": str(passed_dir),
            "live_dir": str(live_dir),
            "backup_dir": str(backup_dir) if backup_dir is not None else None,
            "manifest_sha256": manifest_sha,
        }
    finally:
        if incoming_dir.exists():
            _ensure_strict_subpath(stage_base, incoming_dir, "incoming_dir")
            shutil.rmtree(incoming_dir, ignore_errors=True)

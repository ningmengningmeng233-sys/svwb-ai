"""空机器冷启动引导器（零扩展依赖）：先复用或编译 Rust swb_core，再以独立子进程启动 remote_worker。

严禁在本模块顶层导入 `swb_core`、`torch`、`numpy` 或任何依赖扩展的训练模块，
以确保仅解包最小源码包的空环境也能无错运行冷启动构建。
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def expected_extension_filename(
    platform_name: str | None = None,
    os_name: str | None = None,
) -> str:
    """返回当前平台对应的 Rust 扩展文件名（Windows 为 swb_core.pyd，其余为 swb_core.so）。"""
    cur_os = os_name if os_name is not None else os.name
    if cur_os == "nt":
        return "swb_core.pyd"
    return "swb_core.so"


def find_cargo_bin() -> str | None:
    """查找本机 cargo 可执行文件（自动补充 ~/.cargo/bin 到 PATH）。"""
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


def _copy_atomic(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def install_or_build_swb_core(
    repo_root: Path | str,
    *,
    cargo_profile: str = "release",
    prebuilt_so: Path | str | None = None,
    skip_build: bool = False,
    reuse_existing: bool = False,
) -> Path:
    """在不 import swb_core 的前提下，复用预编译产物或调用 Cargo 构建扩展并放入 svwb_ai/。"""
    root = Path(repo_root).resolve()
    dst_lib = root / "svwb_ai" / expected_extension_filename()

    if prebuilt_so is not None and str(prebuilt_so).strip():
        src_prebuilt = Path(str(prebuilt_so).strip())
        if not src_prebuilt.is_absolute() and not src_prebuilt.is_file():
            cand = root / src_prebuilt
            if cand.is_file():
                src_prebuilt = cand
        if not src_prebuilt.is_file():
            raise FileNotFoundError(f"指定的预编译扩展不存在：{src_prebuilt}")
        if src_prebuilt.resolve() != dst_lib.resolve():
            _copy_atomic(src_prebuilt, dst_lib)
        importlib.invalidate_caches()
        return dst_lib

    if skip_build:
        return dst_lib

    if reuse_existing and dst_lib.is_file() and dst_lib.stat().st_size > 0:
        return dst_lib

    cargo_bin = find_cargo_bin()
    if cargo_bin is None:
        if os.name == "nt":
            raise RuntimeError("Windows 环境未检测到 cargo，请先加载 Rust 工具链环境或提供 --prebuilt-so")
        install_cmd = (
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs "
            "| sh -s -- -y --default-toolchain stable"
        )
        subprocess.run(["bash", "-lc", install_cmd], check=True)
        cargo_bin = find_cargo_bin()
        if cargo_bin is None:
            raise RuntimeError("rustup 安装完成但仍未找到 cargo 可执行文件")

    crate_dir = root / "vendor" / "swb-core"
    if not (crate_dir / "Cargo.toml").is_file():
        raise FileNotFoundError(f"缺少 Rust 源码工程文件：{crate_dir / 'Cargo.toml'}")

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
    elif sys.platform == "darwin":
        src_lib = target_dir / "libswb_core.dylib"
    else:
        src_lib = target_dir / "libswb_core.so"

    if not src_lib.is_file():
        raise FileNotFoundError(f"Rust 编译产物未找到：{src_lib}")

    copied = _copy_atomic(src_lib, dst_lib)
    importlib.invalidate_caches()
    return copied


def launch_worker_subprocess(
    worker_args: Sequence[str],
    *,
    repo_root: Path | str,
    python_executable: str | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """通过独立新 Python 子进程启动 remote_worker，保证扩展已就绪后再加载运行态依赖。"""
    root = Path(repo_root).resolve()
    py_exe = python_executable or sys.executable
    args = [str(a) for a in worker_args]
    if "--skip-build" not in args:
        args.append("--skip-build")
    if "--repo-root" not in args and not any(a.startswith("--repo-root=") for a in args):
        args.extend(["--repo-root", str(root)])

    child_env = dict(os.environ if env is None else env)
    prev_py = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = f"{root}{os.pathsep}{prev_py}" if prev_py else str(root)

    proc = subprocess.run(
        [py_exe, "-m", "svwb_ai.colab_pipeline.remote_worker", *args],
        cwd=str(root),
        env=child_env,
        check=False,
    )
    return int(proc.returncode)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SVWB-AI 空机冷启动引导器（先装/编 swb_core，再在新进程中运行 remote_worker）",
    )
    parser.add_argument("--repo-root", default=str(_DEFAULT_REPO_ROOT), help="仓库根目录")
    parser.add_argument("--cargo-profile", default="release", help="Cargo 编译档位（release/dev/dev-search）")
    parser.add_argument("--prebuilt-so", default=None, help="已有预编译 swb_core.so/.pyd 路径，直接复用")
    parser.add_argument("--reuse-existing", action="store_true", help="若 svwb_ai/ 下已存在扩展则直接复用")
    parser.add_argument("--skip-build", action="store_true", help="跳过构建，直接在新子进程启动 worker")
    parser.add_argument("--build-only", action="store_true", help="仅安装/编译扩展，不启动 remote_worker")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args, remainder = parser.parse_known_args(argv)
    if remainder and remainder[0] == "--":
        remainder = remainder[1:]

    root = Path(args.repo_root).resolve()
    built_path = install_or_build_swb_core(
        root,
        cargo_profile=str(args.cargo_profile),
        prebuilt_so=args.prebuilt_so,
        skip_build=bool(args.skip_build),
        reuse_existing=bool(args.reuse_existing),
    )
    print(f"[bootstrap] swb_core ready: {built_path}", flush=True)
    if args.build_only:
        return 0
    return launch_worker_subprocess(remainder, repo_root=root)


if __name__ == "__main__":
    raise SystemExit(main())

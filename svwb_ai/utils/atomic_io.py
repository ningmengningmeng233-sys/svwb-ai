"""跨平台（Windows/Linux）原子写入与 SHA-256 校验工具。

所有写入均遵循：同目录临时文件写入 -> flush -> os.fsync -> 关闭句柄 -> os.replace。
若写入中途抛出任何异常（含模拟中断），自动清理临时文件，绝不留下半截目标文件或破坏既有文件。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable

import numpy as np
import torch


def _replace_with_retry(
    src: Path,
    dst: Path,
    *,
    max_retries: int = 5,
    base_delay_sec: float = 0.02,
) -> None:
    """Windows 防杀毒/索引锁冲突的 5 次指数退避 `os.replace` 封装。"""
    attempts = max(1, int(max_retries))
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(float(base_delay_sec) * (2.0 ** attempt))
        except OSError as exc:
            # Windows ERROR_SHARING_VIOLATION (32) / ERROR_ACCESS_DENIED (5)
            winerr = getattr(exc, "winerror", None)
            if winerr in (5, 32) and attempt + 1 < attempts:
                time.sleep(float(base_delay_sec) * (2.0 ** attempt))
                continue
            raise


def _atomic_write_via_temp(path: str | Path, writer: Callable[[Any], None]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = tempfile.NamedTemporaryFile(
        mode="wb",
        dir=out_path.parent,
        prefix=f".{out_path.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(tmp_file.name)
    try:
        writer(tmp_file)
        tmp_file.flush()
        os.fsync(tmp_file.fileno())
        tmp_file.close()
        _replace_with_retry(tmp_path, out_path)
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


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """原子写入二进制字节到目标路径。"""
    payload = bytes(data)

    def _write(fh: Any) -> None:
        fh.write(payload)

    return _atomic_write_via_temp(path, _write)


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    """原子写入文本到目标路径。"""
    raw = str(text).encode(encoding)
    return atomic_write_bytes(path, raw)


def atomic_write_json(path: str | Path, obj: Any, *, indent: int = 2) -> Path:
    """原子序列化 JSON（UTF-8）并写入目标路径。"""
    serialized = json.dumps(obj, ensure_ascii=False, indent=indent) + "\n"
    return atomic_write_text(path, serialized, encoding="utf-8")


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    """通过同目录临时文件 + flush/fsync + os.replace 原子保存 PyTorch 对象。"""

    def _write(fh: Any) -> None:
        torch.save(obj, fh)

    return _atomic_write_via_temp(path, _write)


def atomic_npz_save(path: str | Path, *, compressed: bool = False, **arrays: Any) -> Path:
    """通过已打开的二进制文件句柄原子写入 NPZ，防止 np.savez 自动拼接 .npz 后缀。"""
    saver = np.savez_compressed if compressed else np.savez

    def _write(fh: Any) -> None:
        saver(fh, **arrays)

    return _atomic_write_via_temp(path, _write)


def file_sha256(path: str | Path) -> str:
    """流式计算文件的 SHA-256 十六进制摘要。"""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

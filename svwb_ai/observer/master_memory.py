"""Cysharp MasterMemory 纯 Python + LZ4Block (ext=99) 只读解析与自动定位。

无需安装第三方 `msgpack` 即可完整解码国服/Steam 国际服 `Master/mastermemory.bytes`，
若环境中已安装 `msgpack` 则可走快路径；支持按文件 XOR (`e != 0`) 解密。
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import struct
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

try:
    import lz4.block as _lz4_block
except ImportError:  # pragma: no cover - 延迟至实际解码压缩表时再提示安装 lz4
    _lz4_block = None

try:
    import msgpack as _msgpack  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - Python312 默认环境无 msgpack
    _msgpack = None


def _require_lz4() -> Any:
    if _lz4_block is None:
        raise RuntimeError(
            "需要安装 lz4 包以解码 MasterMemory LZ4Block 压缩表: pip install lz4"
        )
    return _lz4_block

_LOGGER = logging.getLogger(__name__)

_EXT_LZ4_BLOCK = 99
_EXT_LZ4_BLOCK_ARRAY = 98

_STEAM_VDF_PATH_RE = re.compile(r'"path"\s+"([^"]+)"')
_MISSION_LABEL_RE = re.compile(r"^MissionNameText_(\d+)$")


# ---------------------------------------------------------------------------
# XOR asset helper
# ---------------------------------------------------------------------------


def xor_asset_bytes(data: bytes, e: int) -> bytes:
    """按 64 位整数种子 `e` 对资源字节做 8 字节小端循环异或（`e == 0` 原样返回）。"""
    key_int = int(e)
    if key_int == 0 or not data:
        return bytes(data)
    key_u64 = key_int & 0xFFFFFFFFFFFFFFFF
    key_bytes = struct.pack("<Q", key_u64)

    n = len(data)
    full = (n // 8) * 8
    out = bytearray(n)
    if full:
        arr = np.frombuffer(data, dtype="<u8", count=full // 8)
        xored = np.bitwise_xor(arr, np.uint64(key_u64))
        out[:full] = xored.tobytes()
    for i in range(full, n):
        out[i] = data[i] ^ key_bytes[i & 7]
    return bytes(out)


# ---------------------------------------------------------------------------
# Pure-Python MessagePack unpacker + LZ4Block (ext=99 / ext=98)
# ---------------------------------------------------------------------------


class MsgPackExt:
    """未识别 MessagePack Extension 类型的轻量容器。"""

    __slots__ = ("code", "data")

    def __init__(self, code: int, data: bytes) -> None:
        self.code = int(code)
        self.data = bytes(data)

    def __repr__(self) -> str:
        return f"MsgPackExt(code={self.code}, len={len(self.data)})"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, MsgPackExt)
            and self.code == other.code
            and self.data == other.data
        )


def _default_ext_hook(code: int, data: bytes) -> Any:
    if code == _EXT_LZ4_BLOCK:
        uncompressed_size, off = _py_unpack_one(data, 0, _default_ext_hook)
        if not isinstance(uncompressed_size, int) or uncompressed_size < 0:
            raise ValueError(f"无效 Lz4Block 解压长度: {uncompressed_size!r}")
        raw = _require_lz4().decompress(data[off:], uncompressed_size=uncompressed_size)
        val, _ = _py_unpack_one(raw, 0, _default_ext_hook)
        return val
    if code == _EXT_LZ4_BLOCK_ARRAY:
        lengths, off = _py_unpack_one(data, 0, _default_ext_hook)
        if not isinstance(lengths, list):
            raise ValueError(f"无效 Lz4BlockArray 长度表: {lengths!r}")
        parts: list[bytes] = []
        pos = off
        lz4_mod = _require_lz4()
        for ulen in lengths:
            chunk, pos = _py_unpack_one(data, pos, _default_ext_hook)
            if not isinstance(chunk, (bytes, bytearray)):
                raise ValueError("Lz4BlockArray 分片非字节串")
            parts.append(lz4_mod.decompress(bytes(chunk), uncompressed_size=int(ulen)))
        joined = b"".join(parts)
        val, _ = _py_unpack_one(joined, 0, _default_ext_hook)
        return val
    return MsgPackExt(code, data)


def _py_unpack_one(
    buf: bytes,
    pos: int = 0,
    ext_hook: Callable[[int, bytes], Any] = _default_ext_hook,
) -> tuple[Any, int]:
    """完整符合规范的纯 Python MessagePack 单值解码器，返回 `(value, next_offset)`。"""
    n_buf = len(buf)
    if pos >= n_buf:
        raise ValueError(f"MessagePack 数据截断于偏移 {pos}")

    b = buf[pos]
    pos += 1

    # positive fixint (0x00 .. 0x7f)
    if b <= 0x7F:
        return b, pos

    # negative fixint (0xe0 .. 0xff)
    if b >= 0xE0:
        return b - 256, pos

    # fixmap (0x80 .. 0x8f)
    if b <= 0x8F:
        count = b & 0x0F
        out_map: dict[Any, Any] = {}
        for _ in range(count):
            k, pos = _py_unpack_one(buf, pos, ext_hook)
            v, pos = _py_unpack_one(buf, pos, ext_hook)
            out_map[k] = v
        return out_map, pos

    # fixarray (0x90 .. 0x9f)
    if b <= 0x9F:
        count = b & 0x0F
        out_arr: list[Any] = [None] * count
        for i in range(count):
            out_arr[i], pos = _py_unpack_one(buf, pos, ext_hook)
        return out_arr, pos

    # fixstr (0xa0 .. 0xbf)
    if b <= 0xBF:
        ln = b & 0x1F
        end = pos + ln
        if end > n_buf:
            raise ValueError("MessagePack fixstr 越界")
        return buf[pos:end].decode("utf-8", errors="replace"), end

    if b == 0xC0:
        return None, pos
    if b == 0xC1:
        raise ValueError(f"MessagePack 保留字节 0xC1 出现在偏移 {pos - 1}")
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos

    # bin 8 / 16 / 32
    if b == 0xC4:
        ln = buf[pos]
        pos += 1
        end = pos + ln
        if end > n_buf:
            raise ValueError("MessagePack bin8 越界")
        return buf[pos:end], end
    if b == 0xC5:
        ln = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        end = pos + ln
        if end > n_buf:
            raise ValueError("MessagePack bin16 越界")
        return buf[pos:end], end
    if b == 0xC6:
        ln = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        end = pos + ln
        if end > n_buf:
            raise ValueError("MessagePack bin32 越界")
        return buf[pos:end], end

    # ext 8 / 16 / 32
    if b in (0xC7, 0xC8, 0xC9):
        if b == 0xC7:
            ln = buf[pos]
            pos += 1
        elif b == 0xC8:
            ln = struct.unpack_from(">H", buf, pos)[0]
            pos += 2
        else:
            ln = struct.unpack_from(">I", buf, pos)[0]
            pos += 4
        code = struct.unpack_from(">b", buf, pos)[0]
        pos += 1
        end = pos + ln
        if end > n_buf:
            raise ValueError("MessagePack ext 越界")
        return ext_hook(code, buf[pos:end]), end

    # float 32 / 64
    if b == 0xCA:
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return struct.unpack_from(">d", buf, pos)[0], pos + 8

    # uint 8 / 16 / 32 / 64
    if b == 0xCC:
        return buf[pos], pos + 1
    if b == 0xCD:
        return struct.unpack_from(">H", buf, pos)[0], pos + 2
    if b == 0xCE:
        return struct.unpack_from(">I", buf, pos)[0], pos + 4
    if b == 0xCF:
        return struct.unpack_from(">Q", buf, pos)[0], pos + 8

    # int 8 / 16 / 32 / 64
    if b == 0xD0:
        return struct.unpack_from(">b", buf, pos)[0], pos + 1
    if b == 0xD1:
        return struct.unpack_from(">h", buf, pos)[0], pos + 2
    if b == 0xD2:
        return struct.unpack_from(">i", buf, pos)[0], pos + 4
    if b == 0xD3:
        return struct.unpack_from(">q", buf, pos)[0], pos + 8

    # fixext 1 / 2 / 4 / 8 / 16
    if 0xD4 <= b <= 0xD8:
        ln = 1 << (b - 0xD4)
        code = struct.unpack_from(">b", buf, pos)[0]
        pos += 1
        end = pos + ln
        if end > n_buf:
            raise ValueError("MessagePack fixext 越界")
        return ext_hook(code, buf[pos:end]), end

    # str 8 / 16 / 32
    if b == 0xD9:
        ln = buf[pos]
        pos += 1
        end = pos + ln
        if end > n_buf:
            raise ValueError("MessagePack str8 越界")
        return buf[pos:end].decode("utf-8", errors="replace"), end
    if b == 0xDA:
        ln = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        end = pos + ln
        if end > n_buf:
            raise ValueError("MessagePack str16 越界")
        return buf[pos:end].decode("utf-8", errors="replace"), end
    if b == 0xDB:
        ln = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        end = pos + ln
        if end > n_buf:
            raise ValueError("MessagePack str32 越界")
        return buf[pos:end].decode("utf-8", errors="replace"), end

    # array 16 / 32
    if b == 0xDC:
        count = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out_arr16: list[Any] = [None] * count
        for i in range(count):
            out_arr16[i], pos = _py_unpack_one(buf, pos, ext_hook)
        return out_arr16, pos
    if b == 0xDD:
        count = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out_arr32: list[Any] = [None] * count
        for i in range(count):
            out_arr32[i], pos = _py_unpack_one(buf, pos, ext_hook)
        return out_arr32, pos

    # map 16 / 32
    if b == 0xDE:
        count = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        out_map16: dict[Any, Any] = {}
        for _ in range(count):
            k, pos = _py_unpack_one(buf, pos, ext_hook)
            v, pos = _py_unpack_one(buf, pos, ext_hook)
            out_map16[k] = v
        return out_map16, pos
    if b == 0xDF:
        count = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        out_map32: dict[Any, Any] = {}
        for _ in range(count):
            k, pos = _py_unpack_one(buf, pos, ext_hook)
            v, pos = _py_unpack_one(buf, pos, ext_hook)
            out_map32[k] = v
        return out_map32, pos

    raise ValueError(f"无法识别的 MessagePack 类型字节: 0x{b:02X}")


def unpack_msgpack_one(
    data: bytes,
    offset: int = 0,
    *,
    force_pure_python: bool = False,
) -> tuple[Any, int]:
    """从 `data[offset:]` 解码单个 MessagePack 对象并返回 `(value, next_offset)`。"""
    if _msgpack is not None and not force_pure_python:
        def _fast_ext(code: int, payload: bytes) -> Any:
            if code == _EXT_LZ4_BLOCK:
                u = _msgpack.Unpacker()
                u.feed(payload)
                ulen = u.unpack()
                raw = _require_lz4().decompress(
                    payload[u.tell() :], uncompressed_size=int(ulen)
                )
                return _msgpack.unpackb(
                    raw, raw=False, strict_map_key=False, ext_hook=_fast_ext
                )
            return _default_ext_hook(code, payload)

        up = _msgpack.Unpacker(raw=False, strict_map_key=False, ext_hook=_fast_ext)
        up.feed(data[offset:])
        val = up.unpack()
        return val, offset + up.tell()

    return _py_unpack_one(data, offset, _default_ext_hook)


def unpack_msgpack(data: bytes, *, force_pure_python: bool = False) -> Any:
    """解码完整 MessagePack 缓冲区（自动支持 LZ4Block ext=99）。"""
    val, _ = unpack_msgpack_one(data, 0, force_pure_python=force_pure_python)
    return val


def pack_msgpack(value: Any) -> bytes:
    """纯 Python MessagePack 编码器（支持测试构造合成 MasterMemory 与回环校验）。"""
    out = bytearray()
    _py_pack_into(value, out)
    return bytes(out)


def _py_pack_into(value: Any, out: bytearray) -> None:
    if value is None:
        out.append(0xC0)
    elif value is False:
        out.append(0xC2)
    elif value is True:
        out.append(0xC3)
    elif isinstance(value, int):
        if 0 <= value <= 0x7F:
            out.append(value)
        elif -32 <= value < 0:
            out.append(value & 0xFF)
        elif 0 <= value <= 0xFF:
            out.extend((0xCC, value))
        elif 0 <= value <= 0xFFFF:
            out.append(0xCD)
            out.extend(struct.pack(">H", value))
        elif 0 <= value <= 0xFFFFFFFF:
            out.append(0xCE)
            out.extend(struct.pack(">I", value))
        elif 0 <= value <= 0xFFFFFFFFFFFFFFFF:
            out.append(0xCF)
            out.extend(struct.pack(">Q", value))
        elif -128 <= value <= 127:
            out.append(0xD0)
            out.extend(struct.pack(">b", value))
        elif -32768 <= value <= 32767:
            out.append(0xD1)
            out.extend(struct.pack(">h", value))
        elif -2147483648 <= value <= 2147483647:
            out.append(0xD2)
            out.extend(struct.pack(">i", value))
        else:
            out.append(0xD3)
            out.extend(struct.pack(">q", value))
    elif isinstance(value, float):
        out.append(0xCB)
        out.extend(struct.pack(">d", value))
    elif isinstance(value, str):
        raw = value.encode("utf-8")
        ln = len(raw)
        if ln <= 31:
            out.append(0xA0 | ln)
        elif ln <= 0xFF:
            out.extend((0xD9, ln))
        elif ln <= 0xFFFF:
            out.append(0xDA)
            out.extend(struct.pack(">H", ln))
        else:
            out.append(0xDB)
            out.extend(struct.pack(">I", ln))
        out.extend(raw)
    elif isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        ln = len(raw)
        if ln <= 0xFF:
            out.extend((0xC4, ln))
        elif ln <= 0xFFFF:
            out.append(0xC5)
            out.extend(struct.pack(">H", ln))
        else:
            out.append(0xC6)
            out.extend(struct.pack(">I", ln))
        out.extend(raw)
    elif isinstance(value, (list, tuple)):
        ln = len(value)
        if ln <= 15:
            out.append(0x90 | ln)
        elif ln <= 0xFFFF:
            out.append(0xDC)
            out.extend(struct.pack(">H", ln))
        else:
            out.append(0xDD)
            out.extend(struct.pack(">I", ln))
        for item in value:
            _py_pack_into(item, out)
    elif isinstance(value, dict):
        ln = len(value)
        if ln <= 15:
            out.append(0x80 | ln)
        elif ln <= 0xFFFF:
            out.append(0xDE)
            out.extend(struct.pack(">H", ln))
        else:
            out.append(0xDF)
            out.extend(struct.pack(">I", ln))
        for k, v in value.items():
            _py_pack_into(k, out)
            _py_pack_into(v, out)
    else:
        raise TypeError(f"不支持 MessagePack 编码类型: {type(value).__name__}")


def make_lz4_block(raw: bytes) -> bytes:
    """将已打包 MessagePack 字节压缩为 MessagePack-CSharp Lz4Block (`ext 99`)。"""
    comp = _require_lz4().compress(raw, store_size=False)
    payload = b"\xd2" + struct.pack(">i", len(raw)) + comp
    ln = len(payload)
    if ln <= 0xFF:
        return b"\xc7" + bytes([ln, _EXT_LZ4_BLOCK]) + payload
    if ln <= 0xFFFF:
        return b"\xc8" + struct.pack(">H", ln) + bytes([_EXT_LZ4_BLOCK]) + payload
    return b"\xc9" + struct.pack(">I", ln) + bytes([_EXT_LZ4_BLOCK]) + payload


def build_master_memory_bytes(tables: dict[str, list[Any]], *, compress: bool = True) -> bytes:
    """构造标准 Cysharp MasterMemory 二进制容器（主要用于单测合成数据）。"""
    blobs: list[bytes] = []
    header: dict[str, list[int]] = {}
    pos = 0
    for name, rows in tables.items():
        packed = pack_msgpack(rows)
        blob = make_lz4_block(packed) if compress else packed
        header[name] = [pos, len(blob)]
        blobs.append(blob)
        pos += len(blob)
    return pack_msgpack(header) + b"".join(blobs)


# ---------------------------------------------------------------------------
# Short-table schema alignment (e.g. Steam LeaderSkinMaster)
# ---------------------------------------------------------------------------


def _lsm_is_short(rows: list[Any]) -> bool:
    return bool(rows) and all(
        isinstance(r, list) and len(r) == 10 and isinstance(r[1], str) for r in rows
    )


_SHORT_TABLES: dict[str, tuple[Callable[[list[Any]], bool], int]] = {
    "LeaderSkinMaster": (_lsm_is_short, 1),
}


# ---------------------------------------------------------------------------
# Auto-discovery helpers (CN plaintext meta + CN/Steam Persistent/dat)
# ---------------------------------------------------------------------------


def _steam_library_roots() -> list[Path]:
    roots: list[Path] = []
    steam_paths: list[Path] = []
    try:
        import winreg  # type: ignore[import-not-found]

        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            for subkey in (r"Software\Valve\Steam", r"SOFTWARE\WOW6432Node\Valve\Steam"):
                try:
                    with winreg.OpenKey(hive, subkey) as key:
                        for val_name in ("SteamPath", "InstallPath"):
                            try:
                                val, _ = winreg.QueryValueEx(key, val_name)
                                if val:
                                    p = Path(str(val))
                                    if p.exists() and p not in steam_paths:
                                        steam_paths.append(p)
                            except OSError:
                                continue
                except OSError:
                    continue
    except ImportError:
        pass

    for sp in steam_paths:
        roots.append(sp / "steamapps" / "common" / "ShadowverseWB")
        vdf = sp / "steamapps" / "libraryfolders.vdf"
        if vdf.is_file():
            try:
                text = vdf.read_text(encoding="utf-8", errors="ignore")
                for m in _STEAM_VDF_PATH_RE.finditer(text):
                    lib = Path(m.group(1).replace("\\\\", "\\"))
                    cand = lib / "steamapps" / "common" / "ShadowverseWB"
                    if cand not in roots:
                        roots.append(cand)
            except OSError:
                pass
    return roots


def _pc11_version_key(dir_name: str) -> tuple[int, int, int, str]:
    """解析 `pc11*` 国服目录语义版本键，确保 `pc11120 > pc111110 > pc11110 > pc111015`。"""
    low = dir_name.lower()
    if low.startswith("pc11"):
        rest = low[4:]
        if len(rest) >= 3 and rest.isdigit():
            return (1, int(rest[:2]), int(rest[2:]), low)
    return (0, 0, 0, low)


def _discover_cn_pc11_roots(base_dir: Path = Path(r"F:\\")) -> list[Path]:
    """扫描 `F:\\pc11*` 国服客户端目录，严格按版本号降序返回（`pc11110` 始终优先于旧 `pc111015`）。"""
    found: list[tuple[tuple[int, int, int, str], float, Path]] = []
    if base_dir.is_dir():
        try:
            for entry in os.scandir(base_dir):
                if not entry.is_dir() or not entry.name.lower().startswith("pc11"):
                    continue
                root = Path(entry.path)
                pdir = root / "MuMu模拟器x影之诗高清版_Data" / "Persistent"
                meta = pdir / "meta"
                try:
                    mtime = meta.stat().st_mtime if meta.is_file() else entry.stat().st_mtime
                except OSError:
                    mtime = 0.0
                found.append((_pc11_version_key(entry.name), mtime, root))
        except OSError:
            pass
    found.sort(key=lambda item: (item[0], item[1]), reverse=True)
    roots: list[Path] = []
    for _ver_key, _mtime, root in found:
        roots.append(root / "MuMu模拟器x影之诗高清版_Data" / "Persistent")
        roots.append(root)
    for fallback in (Path(r"F:\pc11110"), Path(r"F:\pc111015")):
        roots.append(fallback / "MuMu模拟器x影之诗高清版_Data" / "Persistent")
        roots.append(fallback)
    return roots


def _default_search_roots() -> list[Path]:
    roots: list[Path] = []
    env_override = os.environ.get("SVWB_MASTER_MEMORY", "").strip()
    if env_override:
        roots.append(Path(env_override))

    # 1. 国服高清版常见路径（优先最新 F:\pc11* / F:\pc11110 明文 meta）
    roots.extend(_discover_cn_pc11_roots())
    user_profile = os.environ.get("USERPROFILE", "")
    if user_profile:
        ll = Path(user_profile) / "AppData" / "LocalLow"
        roots.append(ll / "NetEase" / "MuMu模拟器x影之诗高清版")
        roots.append(ll / "Cygames" / "ShadowverseWB")

    # 2. Steam 国际服注册表 + 常见库路径
    roots.extend(_steam_library_roots())
    for drive in ("C:", "D:", "E:", "F:", "G:"):
        for rel in (
            r"Program Files (x86)\Steam\steamapps\common\ShadowverseWB",
            r"SteamLibrary\steamapps\common\ShadowverseWB",
            r"Steam\steamapps\common\ShadowverseWB",
        ):
            roots.append(Path(f"{drive}\\{rel}"))

    dedup: list[Path] = []
    seen: set[str] = set()
    for p in roots:
        key = os.path.normcase(str(p))
        if key not in seen:
            seen.add(key)
            dedup.append(p)
    return dedup


def _is_master_memory_file(path: Path) -> bool:
    """快速验证一个文件是否为明文 MasterMemory 容器（仅读前 8 KB）。"""
    try:
        with open(path, "rb") as fp:
            head = fp.read(64)
            if len(head) < 16 or head.startswith(b"UnityFS"):
                return False
            first = head[0]
            if not (first in (0xDE, 0xDF) or 0x80 <= first <= 0x8F):
                return False
            sample = head + fp.read(8192)
            return b"CardMaster" in sample and b"MissionMaster" in sample
    except OSError:
        return False


def _probe_plaintext_meta(persistent_dir: Path) -> tuple[Path, int] | None:
    """若存在国服明文 SQLite `meta`，按表 `a` 查找 `Master/mastermemory.bytes` 对应的 dat 文件。"""
    meta_path = persistent_dir / "meta"
    dat_dir = persistent_dir / "dat"
    if not meta_path.is_file() or not dat_dir.is_dir():
        return None
    try:
        head = meta_path.read_bytes()[:16]
        if not head.startswith(b"SQLite format 3\x00"):
            return None
        con = sqlite3.connect(f"file:{meta_path}?mode=ro", uri=True)
        try:
            row = con.execute(
                "SELECT h, e FROM a WHERE n = 'Master/mastermemory.bytes' LIMIT 1"
            ).fetchone()
        finally:
            con.close()
        if not row or not row[0]:
            return None
        h = str(row[0]).strip()
        xor_e = int(row[1] or 0)
        for cand in (dat_dir / h[:2] / h, dat_dir / h):
            if cand.is_file():
                return cand, xor_e
    except (OSError, sqlite3.Error, ValueError):
        return None
    return None


def _scan_dat_dir_for_master_memory(
    dat_dir: Path,
    *,
    min_size: int = 1_000_000,
    max_size: int = 8_000_000,
) -> Path | None:
    """用 `os.scandir` 高速遍历 `Persistent/dat`，无需解密 Steam `meta` 即可定位 MasterMemory。"""
    if not dat_dir.is_dir():
        return None

    cands: list[tuple[int, float, int, str]] = []
    try:
        for entry in os.scandir(dat_dir):
            if entry.is_file():
                try:
                    st = entry.stat()
                except OSError:
                    continue
                if min_size <= st.st_size <= max_size:
                    band = 0 if 1_500_000 <= st.st_size <= 4_500_000 else 1
                    cands.append((band, -st.st_mtime, abs(st.st_size - 2_150_000), entry.path))
            elif entry.is_dir():
                try:
                    for sub in os.scandir(entry.path):
                        if not sub.is_file():
                            continue
                        try:
                            st = sub.stat()
                        except OSError:
                            continue
                        if min_size <= st.st_size <= max_size:
                            band = 0 if 1_500_000 <= st.st_size <= 4_500_000 else 1
                            cands.append(
                                (band, -st.st_mtime, abs(st.st_size - 2_150_000), sub.path)
                            )
                except OSError:
                    continue
    except OSError:
        return None

    cands.sort()
    for _band, _neg_mtime, _dist, fp in cands:
        p = Path(fp)
        if _is_master_memory_file(p):
            return p
    return None


def _expand_persistent_dirs(root: Path) -> list[Path]:
    """给定游戏根目录或 Persistent 目录，展开所有可能的 Persistent 候选目录。"""
    out: list[Path] = []
    if not root.exists():
        return out
    if (root / "dat").is_dir() or (root / "meta").is_file():
        out.append(root)
    direct_persistent = root / "Persistent"
    if direct_persistent.is_dir() and direct_persistent not in out:
        out.append(direct_persistent)
    if root.is_dir():
        try:
            for entry in os.scandir(root):
                if entry.is_dir() and entry.name.endswith("_Data"):
                    p = Path(entry.path) / "Persistent"
                    if p.is_dir() and p not in out:
                        out.append(p)
        except OSError:
            pass
    return out


# ---------------------------------------------------------------------------
# MasterMemoryReader
# ---------------------------------------------------------------------------


class MasterMemoryReader:
    """只读 Cysharp MasterMemory 解析器，支持卡牌/任务/文本/通行证/宝箱表直解。"""

    def __init__(
        self,
        data: bytes,
        *,
        source_path: Path | None = None,
        xor_key: int = 0,
        force_pure_python: bool = False,
    ) -> None:
        raw = xor_asset_bytes(data, xor_key) if xor_key else bytes(data)
        self.data: bytes = raw
        self.source_path: Path | None = source_path
        self.xor_key: int = int(xor_key)
        self._force_pure_python: bool = bool(force_pure_python)

        header, base = unpack_msgpack_one(
            raw, 0, force_pure_python=self._force_pure_python
        )
        if not isinstance(header, dict) or not header:
            raise ValueError("MasterMemory 头部不是有效的表索引映射")
        parsed_header: dict[str, tuple[int, int]] = {}
        for k, v in header.items():
            if not isinstance(k, str) or not isinstance(v, (list, tuple)) or len(v) < 2:
                raise ValueError(f"MasterMemory 表索引项格式异常: {k!r} -> {v!r}")
            off, ln = int(v[0]), int(v[1])
            if off < 0 or ln < 0 or base + off + ln > len(raw):
                raise ValueError(f"MasterMemory 表 {k} 偏移越界: off={off}, len={ln}")
            parsed_header[k] = (off, ln)
        self.header: dict[str, tuple[int, int]] = parsed_header
        self.base: int = base
        self._table_cache: dict[str, list[Any]] = {}

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        xor_key: int = 0,
        force_pure_python: bool = False,
    ) -> MasterMemoryReader:
        return cls(data, xor_key=xor_key, force_pure_python=force_pure_python)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        xor_key: int = 0,
        force_pure_python: bool = False,
    ) -> MasterMemoryReader:
        p = Path(path)
        return cls(
            p.read_bytes(),
            source_path=p,
            xor_key=xor_key,
            force_pure_python=force_pure_python,
        )

    @classmethod
    def discover_with_xor(
        cls,
        extra_roots: Sequence[str | Path] | None = None,
    ) -> tuple[Path, int] | None:
        """自动定位本地 MasterMemory 文件并返回 `(path, xor_key)`。"""
        roots: list[Path] = []
        if extra_roots:
            roots.extend(Path(r) for r in extra_roots)
        roots.extend(_default_search_roots())

        # 第一遍：优先直接文件命中或明文 meta 精确命中（<1ms）
        persistent_dirs: list[Path] = []
        seen_pdirs: set[str] = set()
        for root in roots:
            if root.is_file():
                if _is_master_memory_file(root):
                    return root, 0
                continue
            for pdir in _expand_persistent_dirs(root):
                norm = os.path.normcase(str(pdir))
                if norm in seen_pdirs:
                    continue
                seen_pdirs.add(norm)
                persistent_dirs.append(pdir)
                hit = _probe_plaintext_meta(pdir)
                if hit is not None:
                    return hit

        # 第二遍：高速扫描各 Persistent/dat 下 1MB..8MB 明文 MasterMemory（兼容 Steam 加密 meta）
        for pdir in persistent_dirs:
            found = _scan_dat_dir_for_master_memory(pdir / "dat")
            if found is not None:
                return found, 0
        return None

    @classmethod
    def discover(
        cls,
        extra_roots: Sequence[str | Path] | None = None,
    ) -> Path | None:
        """自动定位国服/Steam 本地 `MasterMemory` 路径；未安装游戏时返回 `None`。"""
        hit = cls.discover_with_xor(extra_roots=extra_roots)
        return hit[0] if hit is not None else None

    def tables(self) -> list[str]:
        return list(self.header.keys())

    def has_table(self, name: str) -> bool:
        return name in self.header

    def raw_table(self, name: str) -> bytes:
        off, ln = self.header[name]
        return self.data[self.base + off : self.base + off + ln]

    def table(self, name: str) -> list[Any]:
        cached = self._table_cache.get(name)
        if cached is not None:
            return cached
        raw = self.raw_table(name)
        rows = unpack_msgpack(raw, force_pure_python=self._force_pure_python)
        if not isinstance(rows, list):
            rows = list(rows) if isinstance(rows, tuple) else [rows]
        spec = _SHORT_TABLES.get(name)
        if spec and spec[0](rows):
            at = spec[1]
            rows = [r[:at] + [i] + r[at:] for i, r in enumerate(rows)]
        self._table_cache[name] = rows
        return rows

    def card_base_map(self) -> dict[int, int]:
        """解析 `CardMaster` -> `{card_id: base_card_id}`。"""
        if not self.has_table("CardMaster"):
            return {}
        out: dict[int, int] = {}
        for row in self.table("CardMaster"):
            if isinstance(row, list) and len(row) >= 2:
                try:
                    out[int(row[0])] = int(row[1])
                except (TypeError, ValueError):
                    continue
        return out

    def card_hash_map(self) -> dict[int, str]:
        """解析 `CardMaster` -> `{card_id: hash_id}`（第 12 列，用于卡组代码）。"""
        if not self.has_table("CardMaster"):
            return {}
        out: dict[int, str] = {}
        for row in self.table("CardMaster"):
            if isinstance(row, list) and len(row) > 12 and row[12]:
                try:
                    out[int(row[0])] = str(row[12])
                except (TypeError, ValueError):
                    continue
        return out

    def text_labels(self) -> dict[str, str]:
        """解析 `MasterTextLabel` -> `{label_key: text}`。"""
        if not self.has_table("MasterTextLabel"):
            return {}
        out: dict[str, str] = {}
        for row in self.table("MasterTextLabel"):
            if isinstance(row, list) and len(row) >= 2 and isinstance(row[0], str):
                out[row[0]] = str(row[1]) if row[1] is not None else ""
        return out

    def mission_definitions(self) -> dict[int, dict[str, Any]]:
        """合并 `MissionMaster` 与 `MasterTextLabel` (`MissionNameText_NNNN`) 输出结构化任务字典。"""
        labels = self.text_labels()
        defs: dict[int, dict[str, Any]] = {}

        if self.has_table("MissionMaster"):
            for row in self.table("MissionMaster"):
                if not isinstance(row, list) or not row:
                    continue
                try:
                    mid = int(row[0])
                except (TypeError, ValueError):
                    continue
                label_key = f"MissionNameText_{mid:04d}"
                defs[mid] = {
                    "id": mid,
                    "mission_type": int(row[1]) if len(row) > 1 and row[1] is not None else 0,
                    "notification_type": int(row[2]) if len(row) > 2 and row[2] is not None else 0,
                    "group_id": int(row[3]) if len(row) > 3 and row[3] is not None else 0,
                    "battle_type": int(row[4]) if len(row) > 4 and row[4] is not None else 0,
                    "label_key": label_key,
                    "title": labels.get(label_key, ""),
                }

        # 补充仅出现在 MasterTextLabel 中的 MissionNameText_NNNN（如单人任务 / 影之诗乐园任务）
        for key, text in labels.items():
            m = _MISSION_LABEL_RE.match(key)
            if not m:
                continue
            mid = int(m.group(1))
            if mid not in defs:
                defs[mid] = {
                    "id": mid,
                    "mission_type": 0,
                    "notification_type": 0,
                    "group_id": 0,
                    "battle_type": 0,
                    "label_key": key,
                    "title": text,
                }
            elif not defs[mid].get("title"):
                defs[mid]["title"] = text
        return defs

    def battle_pass_missions(self) -> list[dict[str, Any]]:
        """解析 `BattlePassMissionMaster` 并尽力关联 `BPLimitedMissionName_*` 标题。"""
        if not self.has_table("BattlePassMissionMaster"):
            return []
        labels = self.text_labels()
        out: list[dict[str, Any]] = []
        for row in self.table("BattlePassMissionMaster"):
            if not isinstance(row, list) or not row:
                continue
            try:
                mid = int(row[0])
            except (TypeError, ValueError):
                continue
            label_key = f"BPLimitedMissionName_{mid:04d}"
            out.append(
                {
                    "id": mid,
                    "fields": list(row[1:]),
                    "label_key": label_key if label_key in labels else "",
                    "title": labels.get(label_key, ""),
                }
            )
        return out

    def box_grades(self) -> list[dict[str, Any]]:
        """解析 `BoxGrade` 表（宝箱等级配置）。"""
        if not self.has_table("BoxGrade"):
            return []
        out: list[dict[str, Any]] = []
        for row in self.table("BoxGrade"):
            if not isinstance(row, list) or not row:
                continue
            try:
                grade_id = int(row[0])
            except (TypeError, ValueError):
                continue
            out.append(
                {
                    "id": grade_id,
                    "group_id": int(row[1]) if len(row) > 1 and row[1] is not None else 0,
                    "grade": int(row[2]) if len(row) > 2 and row[2] is not None else 0,
                    "min_value": int(row[3]) if len(row) > 3 and row[3] is not None else 0,
                    "max_value": int(row[4]) if len(row) > 4 and row[4] is not None else 0,
                    "raw": list(row),
                }
            )
        return out

    def lobby_treasure_box_quests(self) -> list[dict[str, Any]]:
        """解析 `LobbyTreasureBoxQuestMaster` 并关联 `MasterTextLabel` 文本。"""
        if not self.has_table("LobbyTreasureBoxQuestMaster"):
            return []
        labels = self.text_labels()
        out: list[dict[str, Any]] = []
        for row in self.table("LobbyTreasureBoxQuestMaster"):
            if not isinstance(row, list) or len(row) < 3:
                continue
            try:
                qid = int(row[0])
            except (TypeError, ValueError):
                continue
            label_key = str(row[2]) if isinstance(row[2], str) else ""
            out.append(
                {
                    "id": qid,
                    "category": int(row[1]) if row[1] is not None else 0,
                    "label_key": label_key,
                    "title": labels.get(label_key, ""),
                    "raw": list(row),
                }
            )
        return out

"""零注入 IL2CPP v31 元数据（global-metadata.dat）离线静态只读提取器。"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA_PATH = _REPO_ROOT / "data" / "il2cpp_schema.json"
_CN_METADATA_REL = Path(
    r"MuMu模拟器x影之诗高清版_Data\il2cpp_data\Metadata\global-metadata.dat"
)
_FALLBACK_CN_METADATA_PATH = Path(r"F:\pc11110") / _CN_METADATA_REL


def _pc11_version_key(dir_name: str) -> tuple[int, int, int, str]:
    """解析 `pc11*` 国服目录语义版本键，确保 `pc11120 > pc111110 > pc11110 > pc111015`。"""
    low = dir_name.lower()
    if low.startswith("pc11"):
        rest = low[4:]
        if len(rest) >= 3 and rest.isdigit():
            return (1, int(rest[:2]), int(rest[2:]), low)
    return (0, 0, 0, low)


def discover_cn_metadata_path(base_dir: Path = Path(r"F:\\")) -> Path:
    """自动探测最新国服高清版 IL2CPP `global-metadata.dat`（优先版本号最新目录，如 `pc11110` 优先于 `pc111015`）。"""
    cands: list[tuple[tuple[int, int, int, str], float, Path]] = []
    if base_dir.is_dir():
        try:
            for entry in base_dir.iterdir():
                if not entry.is_dir() or not entry.name.lower().startswith("pc11"):
                    continue
                meta = entry / _CN_METADATA_REL
                if meta.is_file():
                    try:
                        mtime = meta.stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    cands.append((_pc11_version_key(entry.name), mtime, meta))
        except OSError:
            pass
    if cands:
        # 严格优先语义版本号（pc11120 > pc11110 > pc111015），mtime 仅作同版本号次级决胜
        cands.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return cands[0][2]
    for fallback_root in (Path(r"F:\pc11110"), Path(r"F:\pc111015")):
        cand = fallback_root / _CN_METADATA_REL
        if cand.is_file():
            return cand
    return _FALLBACK_CN_METADATA_PATH


DEFAULT_CN_METADATA_PATH = discover_cn_metadata_path()

IL2CPP_MAGIC = 0xFAB11BAF
_FIELD_STRUCT = struct.Struct("<iiI")
_TYPE_DEF_STRIDE_V31 = 88

# 各客户端核心战斗/状态类期望命名空间优先级（防止同名无关类误匹配）
_TARGET_NAMESPACES: dict[str, tuple[str, ...]] = {
    "BattleManagerBase": ("",),
    "BattlePlayer": ("",),
    "BattlePlayerView": ("Wizard.Battle.View",),
    "BattlePlayerViewBase": ("Wizard.Battle.View",),
    "BattleCardView": ("Wizard.Battle.View",),
    "ChoiceTouchProcessor": ("Wizard.Battle.Touch",),
    "BattleStatePlayerMpo": ("Wizard2.ServerShared.MessagePackObjects",),
    "BattleHandCardMpo": ("Wizard2.ServerShared.MessagePackObjects",),
    "BattleFieldCardMpo": ("Wizard2.ServerShared.MessagePackObjects",),
    "BattleView": ("Wizard2.View", ""),
    "BattlePlayerViewOppo": ("Wizard2.View", "Wizard.Battle.View", ""),
    "HandCardView": ("Wizard2.View", "Wizard.Battle.View", ""),
    "FieldUnitView": ("Wizard2.View", "Wizard.Battle.View", ""),
    "FieldAmuletView": ("Wizard2.View", "Wizard.Battle.View", ""),
}

# Steam 国际服已验证字段契约（当本地未附带国际服二进制元数据时作为双端契约基线）
_STEAM_INTL_CONTRACT_CLASSES: dict[str, list[str]] = {
    "BattleView": [
        "_allyPlayer",
        "_oppoPlayer",
        "IsReceivedResponseBattleEnd",
        "_isRetired",
        "_isFinishResultCutin",
        "<IsFinishedMulligan>k__BackingField",
        "_turn",
        "_isMyTurn",
        "_isFirst",
        "_isAwaitingChoice",
    ],
    "BattlePlayerView": [
        "_handCards",
        "_fieldCards",
        "_life",
        "_pp",
        "_maxPp",
        "_ep",
        "_sep",
        "_deckCount",
        "_cemeteryCount",
        "_classId",
    ],
    "BattlePlayerViewOppo": [
        "_handCards",
        "_fieldCards",
        "_returnDeckRegisteredCards",
        "_life",
        "_pp",
        "_maxPp",
        "_ep",
        "_sep",
        "_deckCount",
        "_cemeteryCount",
        "_classId",
    ],
    "HandCardView": [
        "<UniqueId>k__BackingField",
        "<CardId>k__BackingField",
        "<IsOpenOpponentHand>k__BackingField",
        "<Cost>k__BackingField",
    ],
    "FieldUnitView": [
        "<UniqueId>k__BackingField",
        "<CardId>k__BackingField",
        "<Atk>k__BackingField",
        "<Life>k__BackingField",
        "<MaxLife>k__BackingField",
    ],
    "FieldAmuletView": [
        "<UniqueId>k__BackingField",
        "<CardId>k__BackingField",
        "<Countdown>k__BackingField",
        "<Stack>k__BackingField",
        "<Evidence>k__BackingField",
    ],
}


def _read_cstr(buf: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(buf):
        return ""
    end = buf.find(b"\x00", offset)
    if end < 0:
        end = len(buf)
    return buf[offset:end].decode("utf-8", errors="replace")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def extract_il2cpp_schema(
    metadata_path: Path,
    target_classes: dict[str, tuple[str, ...]] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """静态解析 IL2CPP v31 global-metadata.dat 中的战斗与状态类字段定义。

    全程仅做离线文件读取，不触碰任何运行中进程。
    """
    path = Path(metadata_path)
    raw = path.read_bytes()
    if len(raw) < 0xA8:
        raise ValueError(f"元数据文件过小或已损坏: {path}")

    magic, version = struct.unpack_from("<Ii", raw, 0)
    if magic != IL2CPP_MAGIC:
        raise ValueError(f"无效 IL2CPP 元数据魔数: {hex(magic)} (期望 {hex(IL2CPP_MAGIC)})")
    if version < 29 or version > 31:
        raise ValueError(f"暂不支持的 IL2CPP 元数据版本: v{version}")

    str_off, str_size = struct.unpack_from("<II", raw, 0x18)
    fld_off, fld_size = struct.unpack_from("<II", raw, 0x60)
    td_off, td_size = struct.unpack_from("<II", raw, 0xA0)

    if str_off + str_size > len(raw) or fld_off + fld_size > len(raw) or td_off + td_size > len(raw):
        raise ValueError(f"IL2CPP 元数据段越界: {path}")

    if td_size % _TYPE_DEF_STRIDE_V31 != 0:
        raise ValueError(f"TypeDefinition 表长度无法按 {_TYPE_DEF_STRIDE_V31}B 对齐: {td_size}")

    strings = raw[str_off : str_off + str_size]
    targets = target_classes or _TARGET_NAMESPACES
    total_fields = fld_size // _FIELD_STRUCT.size
    total_types = td_size // _TYPE_DEF_STRIDE_V31

    extracted_classes: dict[str, list[str]] = {}
    namespaces: dict[str, str] = {}

    for idx in range(total_types):
        base = td_off + idx * _TYPE_DEF_STRIDE_V31
        name_idx, ns_idx = struct.unpack_from("<II", raw, base)
        cls_name = _read_cstr(strings, name_idx)
        if cls_name not in targets:
            continue
        cls_ns = _read_cstr(strings, ns_idx)
        allowed_ns = targets[cls_name]
        if allowed_ns and cls_ns not in allowed_ns:
            continue

        field_start = struct.unpack_from("<I", raw, base + 0x20)[0]
        field_count = struct.unpack_from("<H", raw, base + 0x44)[0]
        if field_start + field_count > total_fields:
            continue

        fields: list[str] = []
        for fi in range(field_start, field_start + field_count):
            f_name_idx, _, _ = _FIELD_STRUCT.unpack_from(raw, fld_off + fi * _FIELD_STRUCT.size)
            fields.append(_read_cstr(strings, f_name_idx))

        # 若同名类出现多次，优先选择命名空间更靠前者或字段更多者
        if cls_name not in extracted_classes or len(fields) > len(extracted_classes[cls_name]):
            extracted_classes[cls_name] = fields
            namespaces[cls_name] = cls_ns

    result: dict[str, Any] = {
        "schema_version": 1,
        "magic": hex(magic),
        "version": version,
        "source_metadata": str(path),
        "type_count": total_types,
        "field_count": total_fields,
        "namespaces": namespaces,
        "classes": extracted_classes,
    }
    if output_path is not None:
        _atomic_write_json(Path(output_path), result)
    return result


def build_dual_client_schema(
    cn_metadata_path: Path | None = DEFAULT_CN_METADATA_PATH,
    intl_metadata_path: Path | None = None,
    output_path: Path | None = DEFAULT_SCHEMA_PATH,
) -> dict[str, Any]:
    """构建国服（MuMu 高清版）+ Steam 国际服双端字段契约表并落盘。"""
    cn_extracted = False
    cn_classes: dict[str, list[str]] = {}
    cn_namespaces: dict[str, str] = {}
    cn_meta_version = 31

    if cn_metadata_path is not None and Path(cn_metadata_path).is_file():
        cn_raw = extract_il2cpp_schema(Path(cn_metadata_path))
        cn_extracted = True
        cn_classes = cn_raw["classes"]
        cn_namespaces = cn_raw["namespaces"]
        cn_meta_version = int(cn_raw["version"])

    intl_extracted = False
    intl_classes: dict[str, list[str]] = {
        k: list(v) for k, v in _STEAM_INTL_CONTRACT_CLASSES.items()
    }
    for mpo_name in ("BattleStatePlayerMpo", "BattleHandCardMpo", "BattleFieldCardMpo"):
        if mpo_name in cn_classes:
            intl_classes[mpo_name] = list(cn_classes[mpo_name])

    if intl_metadata_path is not None and Path(intl_metadata_path).is_file():
        intl_raw = extract_il2cpp_schema(Path(intl_metadata_path))
        intl_extracted = True
        intl_classes.update(intl_raw["classes"])

    schema: dict[str, Any] = {
        "schema_version": 1,
        "il2cpp_version": cn_meta_version,
        "il2cpp_runtime_layout": {
            "class_name_ptr_offset": 16,
            "class_parent_ptr_offset": 88,
            "class_fields_ptr_offset": 128,
            "field_info_size": 32,
            "field_info_struct": "<QQQii",
            "list_array_ptr_offset": 16,
            "list_count_offset": 24,
            "array_capacity_offset": 24,
            "array_items_offset": 32,
        },
        "classes": cn_classes,
        "profiles": {
            "cn_mumu": {
                "display_name": "国服网易PC高清版 (MuMu)",
                "process_names": ["MuMu模拟器x影之诗高清版.exe", "MuMu模拟器x影之诗高清版"],
                "extracted_from_binary": cn_extracted,
                "source_metadata": str(cn_metadata_path) if cn_metadata_path else None,
                "battle_root": "BattleManagerBase",
                "player_state": "BattleStatePlayerMpo",
                "hand_card": "BattleHandCardMpo",
                "field_card": "BattleFieldCardMpo",
                "player_view": "BattlePlayerView",
                "player_view_base": "BattlePlayerViewBase",
                "namespaces": cn_namespaces,
                "classes": cn_classes,
            },
            "steam_intl": {
                "display_name": "Steam 国际服 (ShadowverseWB)",
                "process_names": ["ShadowverseWB.exe", "ShadowverseWB"],
                "extracted_from_binary": intl_extracted,
                "source_metadata": str(intl_metadata_path) if intl_metadata_path else None,
                "battle_root": "BattleView",
                "opponent_view": "BattlePlayerViewOppo",
                "player_view": "BattlePlayerView",
                "hand_card_view": "HandCardView",
                "field_unit_view": "FieldUnitView",
                "field_amulet_view": "FieldAmuletView",
                "player_state": "BattleStatePlayerMpo",
                "public_hand_flag": "<IsOpenOpponentHand>k__BackingField",
                "classes": intl_classes,
            },
        },
    }

    if output_path is not None:
        _atomic_write_json(Path(output_path), schema)
    return schema

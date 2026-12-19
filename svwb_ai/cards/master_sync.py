"""异画 / 珍藏卡变体 ID 归一化与中文卡牌元数据同步。"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

_LOGGER = logging.getLogger(__name__)

# 严格基于包文件位置定位项目根目录，绝不依赖当前工作目录 (CWD)
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE_PATH = _REPO_ROOT / "vendor" / "swb-core" / "data" / "bundle.json"
DEFAULT_CARD_MAP_PATH = _REPO_ROOT / "data" / "card_id_map.json"

_DEFAULT_SV_META_PATH = (
    _REPO_ROOT.parent
    / "群友工具研究-20261205"
    / "_解压"
    / "影之诗助手"
    / "影之诗助手-v1.1.5.3"
    / "svwb-probe"
    / "gamedata"
    / "sv_card_meta.json"
)


def _compute_class_fallbacks(cards_by_id: dict[int, dict[str, Any]]) -> dict[int, int]:
    """为 0..7 每个职业挑选最低费可收集随从作为未知卡降级占位 ID。"""
    fallbacks: dict[int, int] = {}
    for cls_id in range(8):
        candidates = [
            c
            for c in cards_by_id.values()
            if c.get("class_id") == cls_id
            and c.get("is_collectible", False)
            and c.get("card_type") == "随从"
        ]
        if not candidates:
            candidates = [
                c
                for c in cards_by_id.values()
                if c.get("class_id") == cls_id and c.get("is_collectible", False)
            ]
        if candidates:
            candidates.sort(key=lambda c: (int(c.get("cost", 99)), int(c["card_id"])))
            fallbacks[cls_id] = int(candidates[0]["card_id"])
    # 若某职业意外无候选，回退到中立占位
    neutral_fb = fallbacks.get(0) or min(cards_by_id.keys())
    for cls_id in range(8):
        fallbacks.setdefault(cls_id, neutral_fb)
    return fallbacks


def _resolve_meta_variant(
    raw_id: int,
    meta_entry: dict[str, Any],
    cards_by_id: dict[int, dict[str, Any]],
    by_name_class: dict[tuple[str, int], int],
) -> int | None:
    """将 sv_card_meta.json 中的异画/进化/衍生变体 ID 映射到 bundle 基础 ID。"""
    if raw_id in cards_by_id:
        return raw_id

    prefix = raw_id // 1_000_000
    # 1. 70xxxxxx ~ 79xxxxxx: 异画 / 珍藏闪卡 / 衍生纹章变体
    if 70 <= prefix < 80:
        for cand in (raw_id - 60_000_000, ((raw_id - 60_000_000) // 10) * 10):
            if cand in cards_by_id:
                return cand

    # 2. 10/11/90 进化后或纹章/结晶/激奏子 ID（末位 1/2/3 -> 0）
    if raw_id // 10_000_000 in (1, 9):
        cand = (raw_id // 10) * 10
        if cand in cards_by_id:
            return cand

    # 3. 66/86/95 等复刻或剧情同构卡：按中文名 + 职业反查
    if prefix in (66, 86, 95):
        name = str(meta_entry.get("name") or "")
        cls_id = int(meta_entry.get("class", -1))
        if (name, cls_id) in by_name_class:
            return by_name_class[(name, cls_id)]

    return None


def sync_card_id_map(
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    sv_meta_path: Path | None = None,
    output_path: Path = DEFAULT_CARD_MAP_PATH,
) -> dict[str, Any]:
    """从 bundle.json 与 sv_card_meta.json 提取全量卡牌映射与中文名并落盘。"""
    if sv_meta_path is None:
        env_meta = os.environ.get("SVWB_CARD_META_PATH", "").strip()
        sv_meta_path = Path(env_meta) if env_meta else _DEFAULT_SV_META_PATH
    bundle_data = json.loads(bundle_path.read_text(encoding="utf-8"))
    raw_cards = bundle_data["cards"] if isinstance(bundle_data, dict) else bundle_data

    cards_by_id: dict[int, dict[str, Any]] = {}
    by_name_class: dict[tuple[str, int], int] = {}
    cn_names: dict[str, str] = {}
    cards_meta: dict[str, dict[str, Any]] = {}

    for c in raw_cards:
        cid = int(c["card_id"])
        cards_by_id[cid] = c
        name = str(c["name"])
        cn_names[str(cid)] = name
        key = (name, int(c["class_id"]))
        if key not in by_name_class or cid < by_name_class[key]:
            by_name_class[key] = cid
        cards_meta[str(cid)] = {
            "card_id": cid,
            "name": name,
            "cost": int(c["cost"]),
            "class_id": int(c["class_id"]),
            "class_name": str(c.get("class_name", "")),
            "card_type": str(c["card_type"]),
            "card_set_id": int(c["card_set_id"]),
            "is_collectible": bool(c.get("is_collectible", False)),
            "attack": c.get("attack"),
            "life": c.get("life"),
            "tribe_id": int(c.get("tribe_id", 0)),
            "tribe_name": str(c.get("tribe_name", "")),
            "keywords": list(c.get("keywords") or []),
            "support_level": str(c.get("support_level", "unsupported")),
        }

    variant_to_base: dict[str, int] = {}
    if sv_meta_path.is_file():
        sv_meta = json.loads(sv_meta_path.read_text(encoding="utf-8"))
        for k, v in sv_meta.items():
            raw_id = int(k)
            if raw_id in cards_by_id:
                if not cn_names.get(str(raw_id)) and v.get("name"):
                    cn_names[str(raw_id)] = str(v["name"])
                continue
            base_id = _resolve_meta_variant(raw_id, v, cards_by_id, by_name_class)
            if base_id is not None:
                variant_to_base[str(raw_id)] = base_id
    else:
        _LOGGER.warning(
            "未找到异画元数据文件 %s（可通过环境变量 SVWB_CARD_META_PATH 指定），仅导出基础卡牌映射",
            sv_meta_path,
        )

    fallbacks = _compute_class_fallbacks(cards_by_id)
    payload = {
        "version": 1,
        "bundle_count": len(cards_by_id),
        "variant_count": len(variant_to_base),
        "class_fallbacks": {str(k): v for k, v in sorted(fallbacks.items())},
        "cn_names": dict(sorted(cn_names.items(), key=lambda kv: int(kv[0]))),
        "variant_to_base": dict(sorted(variant_to_base.items(), key=lambda kv: int(kv[0]))),
        "cards": dict(sorted(cards_meta.items(), key=lambda kv: int(kv[0]))),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(output_path)
    return payload


class CardNormalizer:
    """真机异画/衍生卡牌 ID 归一化器与全量卡池查询接口。"""

    def __init__(self, map_data: dict[str, Any]) -> None:
        self._cards: dict[int, dict[str, Any]] = {
            int(k): v for k, v in (map_data.get("cards") or {}).items()
        }
        self._known_bundle_ids: set[int] = set(self._cards.keys())
        self._collectible_ids: set[int] = {
            cid for cid, info in self._cards.items() if info.get("is_collectible")
        }
        self._cn_names: dict[int, str] = {
            int(k): str(v) for k, v in (map_data.get("cn_names") or {}).items()
        }
        self._variant_to_base: dict[int, int] = {
            int(k): int(v) for k, v in (map_data.get("variant_to_base") or {}).items()
        }
        self._class_fallbacks: dict[int, int] = {
            int(k): int(v) for k, v in (map_data.get("class_fallbacks") or {}).items()
        }
        if not self._class_fallbacks and self._cards:
            self._class_fallbacks = _compute_class_fallbacks(self._cards)
        self._warned_unknown: set[int] = set()

    @classmethod
    def from_files(
        cls,
        card_map_path: Path = DEFAULT_CARD_MAP_PATH,
        bundle_path: Path = DEFAULT_BUNDLE_PATH,
    ) -> CardNormalizer:
        """从指定路径加载映射表；若映射表不存在则自动由 bundle 合成。"""
        if card_map_path.is_file():
            data = json.loads(card_map_path.read_text(encoding="utf-8"))
            return cls(data)
        data = sync_card_id_map(bundle_path=bundle_path, output_path=card_map_path)
        return cls(data)

    @classmethod
    @lru_cache(maxsize=1)
    def default(cls) -> CardNormalizer:
        """返回包内默认全量卡池归一化器（与当前工作目录无关）。"""
        return cls.from_files(DEFAULT_CARD_MAP_PATH, DEFAULT_BUNDLE_PATH)

    @property
    def known_bundle_ids(self) -> set[int]:
        """返回 swb-core bundle 中的全部 982 个标准卡牌 ID。"""
        return set(self._known_bundle_ids)

    @property
    def collectible_ids(self) -> set[int]:
        """返回可编入构筑卡组的全部收藏卡牌 ID。"""
        return set(self._collectible_ids)

    def card_info(self, base_id: int) -> dict[str, Any] | None:
        """查询标准卡牌元数据字典；不存在则返回 None。"""
        return self._cards.get(int(base_id))

    def card_name_cn(self, base_id: int) -> str:
        """返回卡牌中文名称；支持自动剥离异画变体前缀。"""
        cid = int(base_id)
        if cid in self._cn_names:
            return self._cn_names[cid]
        norm_id, exact = self.to_base_id(cid, fallback_class_id=0)
        if exact and norm_id in self._cn_names:
            return self._cn_names[norm_id]
        return f"未知卡牌({cid})"

    def to_base_id(self, raw_id: int, fallback_class_id: int = 0) -> tuple[int, bool]:
        """将任意卡牌 ID 归一化为 bundle 标准 ID。

        返回 `(normalized_base_id, is_exact)`：
        - 标准 ID 或已知异画/衍生变体返回 `(base_id, True)`；
        - 未知新版本卡牌不抛异常，告警后优雅降级为同职业最低费占位随从并返回 `(fallback_id, False)`。
        """
        cid = int(raw_id)
        if cid in self._known_bundle_ids:
            return cid, True

        mapped = self._variant_to_base.get(cid)
        if mapped is not None and mapped in self._known_bundle_ids:
            return mapped, True

        # 规则兜底：未来新弹 700xxxxx~799xxxxx 异画/闪卡前缀剥离
        if 70_000_000 <= cid < 80_000_000:
            for cand in (cid - 60_000_000, ((cid - 60_000_000) // 10) * 10):
                if cand in self._known_bundle_ids:
                    return cand, True

        # 规则兜底：标准卡进化/子牌尾号归零 (10xxxxxx1 / 11xxxxxx1 / 90xxxxxx1)
        if 10_000_000 <= cid < 20_000_000 or 90_000_000 <= cid < 92_000_000:
            cand = (cid // 10) * 10
            if cand in self._known_bundle_ids:
                return cand, True

        # 未知新卡优雅降级，防止引擎 unknown card id 崩溃
        fb_cls = int(fallback_class_id) if 0 <= int(fallback_class_id) <= 7 else 0
        fallback_id = self._class_fallbacks.get(fb_cls) or self._class_fallbacks[0]
        if cid not in self._warned_unknown:
            self._warned_unknown.add(cid)
            _LOGGER.warning(
                "检测到未知卡牌 ID %s（职业=%s），已优雅降级为占位卡 %s (%s)",
                cid,
                fb_cls,
                fallback_id,
                self._cn_names.get(fallback_id, ""),
            )
        return fallback_id, False

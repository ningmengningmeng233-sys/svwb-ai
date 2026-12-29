"""未知卡牌与未匹配纹章自动维修哨兵（落盘 JSONL + 中文待修清单 Markdown）。

参考并适配 SephieLab `unknown_card_reporter.py`：
- 当 Arena 桥接、真机内存读取或规则校验遇到 `bundle.json` 之外的新卡 ID / 未映射纹章时，
  以会话去重方式追加至 `<report_dir>/unknown_cards_report.jsonl`；
- 同步生成按频次排序的中文维修清单 `<report_dir>/unknown_cards_todo.md`；
- 提供结构化读取摘要接口 `load_unknown_cards_summary()`，供 SVWB Studio 实况卡片直接展示。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import Any, Mapping

from svwb_ai.utils.atomic_io import atomic_write_text

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_DIR = _REPO_ROOT / "logs" / "unknown_cards"
REPORT_JSONL_NAME = "unknown_cards_report.jsonl"
REPORT_MD_NAME = "unknown_cards_todo.md"

_REPORT_LOCK = Lock()
_SEEN_SESSION_KEYS: set[tuple[str, int, str, str]] = set()
_DEFAULT_REPORT_DIR_OVERRIDE: Path | None = None


@dataclass(frozen=True)
class UnknownCardEvent:
    """单条未知卡牌/纹章事件记录。"""

    timestamp: str
    card_id: int
    base_card_id: int
    card_name: str
    zone: str
    class_id: int
    fallback_id: int
    action_taken: str
    reason: str
    cost: int = 0
    card_type: str = ""
    raw_text: str = ""
    memory_diff_summary: str = ""


def set_default_unknown_report_dir(report_dir: Path | None) -> Path | None:
    """覆写默认报告目录（返回旧值，便于单测隔离）。"""
    global _DEFAULT_REPORT_DIR_OVERRIDE
    with _REPORT_LOCK:
        prev = _DEFAULT_REPORT_DIR_OVERRIDE
        _DEFAULT_REPORT_DIR_OVERRIDE = Path(report_dir) if report_dir is not None else None
        return prev


def reset_unknown_report_cache() -> None:
    """清空内存去重缓存（单测或新赛季重置用）。"""
    with _REPORT_LOCK:
        _SEEN_SESSION_KEYS.clear()


def resolve_report_paths(report_dir: Path | None = None) -> tuple[Path, Path]:
    base = Path(report_dir) if report_dir is not None else (_DEFAULT_REPORT_DIR_OVERRIDE or DEFAULT_REPORT_DIR)
    return base / REPORT_JSONL_NAME, base / REPORT_MD_NAME


def _load_jsonl_rows(jsonl_path: Path) -> list[dict[str, Any]]:
    if not jsonl_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return rows


def _aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, dict[str, Any]] = {}
    for row in rows:
        try:
            cid = int(row.get("base_card_id") or row.get("card_id") or 0)
        except (TypeError, ValueError):
            cid = 0
        bucket = grouped.setdefault(
            cid,
            {
                "card_id": cid,
                "raw_ids": set(),
                "card_name": "",
                "cost": 0,
                "card_type": "",
                "class_id": 0,
                "count": 0,
                "last_seen": "",
                "zones": set(),
                "actions": set(),
                "reasons": [],
                "raw_text": "",
                "memory_diffs": [],
            },
        )
        bucket["count"] += 1
        raw_cid = row.get("card_id")
        if raw_cid:
            try:
                bucket["raw_ids"].add(int(raw_cid))
            except (TypeError, ValueError):
                pass
        if row.get("card_name") and not bucket["card_name"]:
            bucket["card_name"] = str(row["card_name"])
        if row.get("cost") and not bucket["cost"]:
            try:
                bucket["cost"] = int(row["cost"])
            except (TypeError, ValueError):
                pass
        if row.get("card_type") and not bucket["card_type"]:
            bucket["card_type"] = str(row["card_type"])
        if row.get("class_id") and not bucket["class_id"]:
            try:
                bucket["class_id"] = int(row["class_id"])
            except (TypeError, ValueError):
                pass
        ts = str(row.get("timestamp") or "")
        if ts >= bucket["last_seen"]:
            bucket["last_seen"] = ts
        if row.get("zone"):
            bucket["zones"].add(str(row["zone"]))
        if row.get("action_taken"):
            bucket["actions"].add(str(row["action_taken"]))
        reason = str(row.get("reason") or "").strip()
        if reason and reason not in bucket["reasons"]:
            bucket["reasons"].append(reason)
        if row.get("raw_text") and not bucket["raw_text"]:
            bucket["raw_text"] = str(row["raw_text"])
        mdiff = str(row.get("memory_diff_summary") or "").strip()
        if mdiff and mdiff not in bucket["memory_diffs"]:
            bucket["memory_diffs"].append(mdiff)

    items: list[dict[str, Any]] = []
    for info in sorted(grouped.values(), key=lambda x: (-int(x["count"]), int(x["card_id"]))):
        items.append(
            {
                "card_id": int(info["card_id"]),
                "raw_ids": sorted(info["raw_ids"]),
                "card_name": str(info["card_name"]),
                "cost": int(info["cost"]),
                "card_type": str(info["card_type"]),
                "class_id": int(info["class_id"]),
                "count": int(info["count"]),
                "last_seen": str(info["last_seen"]),
                "zones": sorted(info["zones"]),
                "actions": sorted(info["actions"]),
                "reasons": list(info["reasons"][:5]),
                "raw_text": str(info["raw_text"]),
                "memory_diffs": list(info["memory_diffs"][:5]),
            }
        )
    return items


def _render_todo_markdown(rows: list[dict[str, Any]]) -> str:
    items = _aggregate_rows(rows)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# SVWB-AI 未知卡牌与未映射纹章待修清单",
        "",
        f"> 更新时间 (UTC)：{now_str} ｜ 累计触发 {len(rows)} 次，涉及 **{len(items)}** 张独立卡牌/纹章",
        "> 修复建议：核对上游 `SZBAI/swb-core` `data/bundle.json` 与 `svwb_ai/cards/master_sync.py` 异画/纹章映射，补齐后重跑 `pytest tests/test_cards_and_decks.py`。",
        "",
    ]
    if not items:
        lines.append("当前暂无未收录卡牌或纹章记录。")
        return "\n".join(lines) + "\n"

    for it in items:
        name = it["card_name"] or f"未知卡牌 #{it['card_id']}"
        zones = ", ".join(it["zones"]) or "-"
        actions = " / ".join(it["actions"]) or "fallback_placeholder"
        lines.append(f"## - [ ] `{it['card_id']}` {name}（{it['cost']}费）")
        lines.append(f"- **出现次数**：{it['count']} 次 ｜ **来源区域**：`{zones}` ｜ **降级处理**：{actions}")
        if it["reasons"]:
            lines.append(f"- **原因**：{'；'.join(it['reasons'][:3])}")
        if it["memory_diffs"]:
            lines.append(f"- **前后帧内存差分**：{'；'.join(it['memory_diffs'][:3])}")
        if it["raw_text"]:
            lines.append(f"- **原始文本**：{it['raw_text'].replace(chr(10), ' / ').strip()}")
        lines.append(f"- **最近出现**：{it['last_seen']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def record_unknown_card(
    *,
    card_id: int,
    zone: str,
    class_id: int = 0,
    fallback_id: int = 0,
    card_name: str = "",
    action_taken: str = "fallback_placeholder",
    reason: str = "",
    cost: int = 0,
    card_type: str = "",
    raw_text: str = "",
    memory_diff_summary: str = "",
    report_dir: Path | None = None,
) -> Path | None:
    """去重记录单次未知卡牌事件并刷新 `unknown_cards_todo.md`。"""
    cid = int(card_id or 0)
    if cid <= 0:
        return None
    bcid = (cid // 10) * 10 if 10_000_000 <= cid < 900_000_000 else cid
    jsonl_path, md_path = resolve_report_paths(report_dir)
    dedup_key = (str(jsonl_path.parent.resolve()), bcid, str(zone), str(action_taken))

    with _REPORT_LOCK:
        if dedup_key in _SEEN_SESSION_KEYS and md_path.is_file():
            return md_path
        _SEEN_SESSION_KEYS.add(dedup_key)

        ev = UnknownCardEvent(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            card_id=cid,
            base_card_id=bcid,
            card_name=str(card_name or ""),
            zone=str(zone or "unknown"),
            class_id=int(class_id or 0),
            fallback_id=int(fallback_id or 0),
            action_taken=str(action_taken or "fallback_placeholder"),
            reason=str(reason or f"bundle 缺少卡牌 {cid}，已降级占位 {fallback_id}"),
            cost=int(cost or 0),
            card_type=str(card_type or ""),
            raw_text=str(raw_text or ""),
            memory_diff_summary=str(memory_diff_summary or ""),
        )
        try:
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(ev), ensure_ascii=False) + "\n")
            rows = _load_jsonl_rows(jsonl_path)
            atomic_write_text(md_path, _render_todo_markdown(rows))
            return md_path
        except OSError:
            return None


def flush_unknown_sink(
    unknown_sink: Mapping[int, Mapping[str, Any]] | None,
    *,
    report_dir: Path | None = None,
) -> Path | None:
    """将 `state_bridge` 收集的 `unknown_sink` 批量写入未知卡维修哨兵。"""
    if not unknown_sink:
        return None
    last_path: Path | None = None
    for cid, entry in unknown_sink.items():
        if not isinstance(entry, Mapping):
            continue
        zones = entry.get("zones")
        zone = str(zones[0]) if isinstance(zones, list) and zones else str(entry.get("zone") or "bridge")
        raw_obj = entry.get("sample") if isinstance(entry.get("sample"), Mapping) else {}
        name = str(raw_obj.get("name") or raw_obj.get("cardName") or entry.get("name") or "")
        raw_cost = raw_obj.get("cost") if raw_obj.get("cost") is not None else entry.get("cost")
        cost_val = int(raw_cost) if raw_cost is not None and str(raw_cost).lstrip("-").isdigit() else 0
        p = record_unknown_card(
            card_id=int(cid),
            zone=zone,
            class_id=int(entry.get("class_id") or 0),
            fallback_id=int(entry.get("fallback_id") or 0),
            card_name=name,
            cost=cost_val,
            card_type=str(raw_obj.get("cardType") or raw_obj.get("card_type") or entry.get("card_type") or ""),
            raw_text=str(raw_obj.get("description") or raw_obj.get("abilityText") or ""),
            report_dir=report_dir,
        )
        if p is not None:
            last_path = p
    return last_path


def compute_snapshot_memory_diff(
    before_spec: Mapping[str, Any] | None,
    after_spec: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """计算两帧 `LiveSpec` 快照间的核心盘面数值变化，辅助诊断新卡效果。"""
    b_me = before_spec.get("me") if isinstance(before_spec, Mapping) and isinstance(before_spec.get("me"), Mapping) else {}
    b_opp = before_spec.get("opp") if isinstance(before_spec, Mapping) and isinstance(before_spec.get("opp"), Mapping) else {}
    a_me = after_spec.get("me") if isinstance(after_spec, Mapping) and isinstance(after_spec.get("me"), Mapping) else {}
    a_opp = after_spec.get("opp") if isinstance(after_spec, Mapping) and isinstance(after_spec.get("opp"), Mapping) else {}

    d_my_hp = int(a_me.get("hp", 0)) - int(b_me.get("hp", 0))
    d_opp_hp = int(a_opp.get("hp", 0)) - int(b_opp.get("hp", 0))
    d_my_pp = int(a_me.get("pp", 0)) - int(b_me.get("pp", 0))
    d_my_hand = len(a_me.get("hand") or ()) - len(b_me.get("hand") or ())
    d_my_board = len(a_me.get("board") or ()) - len(b_me.get("board") or ())
    d_opp_board = len(a_opp.get("board") or ()) - len(b_opp.get("board") or ())

    parts: list[str] = []
    if d_opp_hp:
        parts.append(f"敌方主战者 {d_opp_hp:+d}血")
    if d_my_hp:
        parts.append(f"我方主战者 {d_my_hp:+d}血")
    if d_my_pp:
        parts.append(f"PP {d_my_pp:+d}")
    if d_my_hand:
        parts.append(f"手牌 {d_my_hand:+d}")
    if d_my_board:
        parts.append(f"我方场面 {d_my_board:+d}")
    if d_opp_board:
        parts.append(f"敌方场面 {d_opp_board:+d}")

    return {
        "delta_my_hp": d_my_hp,
        "delta_opp_hp": d_opp_hp,
        "delta_my_pp": d_my_pp,
        "delta_my_hand": d_my_hand,
        "delta_my_board": d_my_board,
        "delta_opp_board": d_opp_board,
        "human_summary": " ｜ ".join(parts) if parts else "无显著盘面数值变化",
    }


def load_unknown_cards_summary(report_dir: Path | None = None, *, limit: int = 50) -> dict[str, Any]:
    """加载未知卡待修摘要供 SVWB Studio 展示。"""
    jsonl_path, md_path = resolve_report_paths(report_dir)
    rows = _load_jsonl_rows(jsonl_path)
    items = _aggregate_rows(rows)
    return {
        "total_events": len(rows),
        "unique_cards": len(items),
        "jsonl_path": str(jsonl_path),
        "markdown_path": str(md_path),
        "markdown_exists": md_path.is_file(),
        "items": items[: max(1, int(limit))],
    }


__all__ = [
    "DEFAULT_REPORT_DIR",
    "REPORT_JSONL_NAME",
    "REPORT_MD_NAME",
    "UnknownCardEvent",
    "compute_snapshot_memory_diff",
    "flush_unknown_sink",
    "load_unknown_cards_summary",
    "record_unknown_card",
    "reset_unknown_report_cache",
    "resolve_report_paths",
    "set_default_unknown_report_dir",
]

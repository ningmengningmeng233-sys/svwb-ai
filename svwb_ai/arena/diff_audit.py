"""逐卡差分审计台（Differential Audit Harness）：校验 swb-core 规则、live_build/live_view 往返与 Arena 帧一致性。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from svwb_ai.cards.master_sync import CardNormalizer, DEFAULT_BUNDLE_PATH
from svwb_ai.rl import ensure_bundle_loaded
from svwb_ai.utils.atomic_io import atomic_write_json

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT_REPORT_PATH = _REPO_ROOT / "logs" / "diff_audit_report.json"


@dataclass(frozen=True)
class CardAuditFinding:
    """单张卡牌的差分审计结果。"""

    card_id: int
    card_name: str
    card_set_id: int
    status: str  # "ok" | "live_roundtrip_drift" | "build_error" | "unsupported_rule"
    detail: str = ""


def _build_card_probe_spec(card_info: Mapping[str, Any], *, filler_cid: int = 10001110) -> dict[str, Any]:
    """为任意卡牌构造最小合法 `LiveSpec` 探针，用于验证 `live_build -> live_view -> obs_v3` 一致性。"""
    cid = int(card_info["card_id"])
    cls_id = int(card_info.get("class_id", 0))
    hero_cls = cls_id if 1 <= cls_id <= 7 else 2
    ctype = str(card_info.get("card_type", ""))
    board: list[dict[str, Any]] = []
    if ctype == "随从":
        atk = max(0, int(card_info.get("attack") or 1))
        hp = max(1, int(card_info.get("life") or 1))
        board.append({"kind": "unit", "card": cid, "atk": atk, "hp": hp})
    elif ctype == "护符":
        board.append({"kind": "amulet", "card": cid})

    return {
        "turn": 6,
        "first": 0,
        "me": {
            "class_id": hero_cls,
            "hp": 20,
            "pp": 10,
            "max_pp": 10,
            "evo": 2,
            "super_evo": 2,
            "turns_started": 3,
            "hand": [cid],
            "deck": [int(filler_cid)] * 10,
            "deck_list": [int(filler_cid)] * 40,
            "board": board,
        },
        "opp": {
            "class_id": 2,
            "hp": 20,
            "pp": 0,
            "max_pp": 5,
            "turns_started": 3,
            "hand_hidden": 4,
            "deck_count": 30,
        },
    }


def audit_bundle_cards(
    *,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    card_ids: Iterable[int] | None = None,
    set_ids: set[int] | None = None,
    normalizer: CardNormalizer | None = None,
) -> dict[str, Any]:
    """逐卡执行 `live_build -> observation_v3 -> live_view -> live_build` 往返差分审计。"""
    from svwb_ai import swb_core

    ensure_bundle_loaded()
    norm = normalizer or CardNormalizer.default()
    bundle_raw = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
    raw_cards = bundle_raw["cards"] if isinstance(bundle_raw, dict) else bundle_raw
    wanted_ids = {int(c) for c in card_ids} if card_ids is not None else None
    neutral_filler = next(
        (
            int(c["card_id"])
            for c in raw_cards
            if int(c.get("class_id", -1)) == 0 and str(c.get("card_type", "")) == "随从"
        ),
        10001110,
    )

    findings: list[CardAuditFinding] = []
    ok_count = 0
    drift_count = 0
    error_count = 0
    unsupported_count = 0

    for c in raw_cards:
        cid = int(c["card_id"])
        sid = int(c.get("card_set_id", 0))
        if wanted_ids is not None and cid not in wanted_ids:
            continue
        if set_ids is not None and sid not in set_ids:
            continue
        name = str(c.get("name") or norm.card_name_cn(cid))
        support_level = str(c.get("support_level", "full"))
        if support_level == "unsupported":
            unsupported_count += 1
            findings.append(
                CardAuditFinding(
                    card_id=cid,
                    card_name=name,
                    card_set_id=sid,
                    status="unsupported_rule",
                    detail="bundle 标记 support_level=unsupported",
                )
            )
            continue

        spec = _build_card_probe_spec(c, filler_cid=neutral_filler)
        try:
            g1 = swb_core.live_build(json.dumps(spec, ensure_ascii=False))
            obs1 = bytes(g1.observation_v3(0))
            legal1 = g1.legal_actions()
            view_str = swb_core.live_view(g1, 0)
            g2 = swb_core.live_build(view_str)
            obs2 = bytes(g2.observation_v3(0))
            legal2 = g2.legal_actions()
        except Exception as exc:
            error_count += 1
            findings.append(
                CardAuditFinding(
                    card_id=cid,
                    card_name=name,
                    card_set_id=sid,
                    status="build_error",
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        if obs1 != obs2 or legal1 != legal2:
            drift_count += 1
            findings.append(
                CardAuditFinding(
                    card_id=cid,
                    card_name=name,
                    card_set_id=sid,
                    status="live_roundtrip_drift",
                    detail=f"obs_equal={obs1 == obs2}, legal_len={len(legal1)} vs {len(legal2)}",
                )
            )
        else:
            ok_count += 1

    total = ok_count + drift_count + error_count + unsupported_count
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bundle_path": str(bundle_path),
        "total_audited": total,
        "ok": ok_count,
        "drift": drift_count,
        "errors": error_count,
        "unsupported": unsupported_count,
        "pass_rate": round(ok_count / max(1, total), 5),
        "findings": [asdict(f) for f in findings],
    }


def write_diff_audit_report(
    report: Mapping[str, Any],
    path: str | Path = DEFAULT_AUDIT_REPORT_PATH,
) -> Path:
    return atomic_write_json(Path(path), dict(report))


__all__ = [
    "CardAuditFinding",
    "DEFAULT_AUDIT_REPORT_PATH",
    "audit_bundle_cards",
    "write_diff_audit_report",
]

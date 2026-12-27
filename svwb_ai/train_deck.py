"""一键卡组码注册与 Colab H100/A100 训练任务配置生成 CLI。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from svwb_ai.colab_pipeline.orchestrator import build_colab_job_config
from svwb_ai.decks.deckcode import decode_any_deckcode
from svwb_ai.decks.registry import CLASS_NAMES_CN, VALID_OPPONENT_POOLS, DeckRegistry

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CUSTOM_DECKS_PATH = _REPO_ROOT / "data" / "decks" / "custom_decks.json"


def _slugify_deck_id(name: str | None, class_id: int, cards: list[int]) -> str:
    if name:
        slug = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip()).strip("_").lower()
        if slug:
            return slug
    digest = hashlib.sha1(f"{class_id}:{','.join(map(str, cards))}".encode("utf-8")).hexdigest()[:8]
    return f"custom_c{class_id}_{digest}"


def _load_custom_decks(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    decks = raw.get("decks", [])
    return list(decks) if isinstance(decks, list) else []


def register_and_build_job(
    deck_arg: str,
    custom_name: str | None = None,
    preset: str = "full",
    custom_decks_file: Path | str = DEFAULT_CUSTOM_DECKS_PATH,
    out_config_path: Path | str | None = None,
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
    sparring_games: int | None = None,
    sparring_sha256: str | None = None,
    min_replay_samples: int = 1,
    resume: bool = True,
    crn_eval_mode: str = "standard",
) -> tuple[str, dict[str, Any], Path]:
    """解析内置 ID 或任意卡组码，写入 custom_decks.json 并生成单一完整 Colab 任务配置 JSON。"""
    registry = DeckRegistry.default()
    cleaned = deck_arg.strip()
    if not cleaned:
        raise ValueError("--deck 不能为空")

    aces = registry.ace_decks()
    metas = {m.id: m for m in registry.meta_archetypes()}
    existing_custom_ids = {str(d.get("id", "")) for d in _load_custom_decks(Path(custom_decks_file))}
    if cleaned in aces or cleaned in metas or cleaned in existing_custom_ids:
        deck_id = cleaned
    else:
        class_id, cards = decode_any_deckcode(cleaned)
        errors = registry.validate_unlimited(class_id, cards)
        if errors:
            raise ValueError("卡组校验未通过：" + "；".join(errors))

        deck_id = _slugify_deck_id(custom_name, class_id, cards)
        display_name = custom_name.strip() if custom_name and custom_name.strip() else (
            f"{CLASS_NAMES_CN.get(class_id, '自定义')} · {deck_id}"
        )

        custom_path = Path(custom_decks_file)
        custom_path.parent.mkdir(parents=True, exist_ok=True)
        existing = [d for d in _load_custom_decks(custom_path) if d.get("id") != deck_id]
        existing.append(
            {
                "id": deck_id,
                "name": display_name,
                "class_id": int(class_id),
                "archetype": "custom",
                "log_prior": 0.0,
                "cards": [int(c) for c in cards],
                "description": f"由卡组码导入的自定义{CLASS_NAMES_CN.get(class_id, '')}卡组",
            }
        )
        custom_path.write_text(
            json.dumps({"version": 1, "decks": existing}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    job_cfg = build_colab_job_config(
        deck_ids=[deck_id],
        preset=preset,
        custom_decks_file=custom_decks_file,
        use_discrete_hand_emb=bool(use_discrete_hand_emb),
        arena_replay_npz=arena_replay_npz,
        arena_bc_weight=arena_bc_weight,
        arena_min_rating=arena_min_rating,
        cosine_lr=bool(cosine_lr),
        select_best=bool(select_best),
        opponent_pool=opponent_pool,
        sparring_ckpt=sparring_ckpt,
        extra_train_decks=extra_train_decks,
        run_id=run_id,
        seed=seed,
        outbox_dir=outbox_dir,
        sparring_games=sparring_games,
        sparring_sha256=sparring_sha256,
        min_replay_samples=min_replay_samples,
        resume=resume,
        crn_eval_mode=crn_eval_mode,
    )
    cfg_path = (
        Path(out_config_path)
        if out_config_path is not None
        else (_REPO_ROOT / "data" / "decks" / f"colab_job_{deck_id}.json")
    )
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(job_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return deck_id, job_cfg, cfg_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SVWB 一键卡组码注册与 Colab 训练配置生成器")
    parser.add_argument("--deck", required=True, help="内置卡组 ID 或任意格式卡组码（BYD1/国服/链接/JSON）")
    parser.add_argument("--name", default=None, help="自定义卡组名称")
    parser.add_argument("--preset", choices=("full", "fast"), default="full", help="训练算力预设")
    parser.add_argument(
        "--extra-train-decks",
        default="",
        help="逗号分隔的联合训练同职业变体卡组 ID 列表",
    )
    parser.add_argument("--run-id", default=None, help="显式指定 run_id（留空自动生成唯一 ID）")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    parser.add_argument("--outbox-dir", default=None, help="远端 outbox 持久化目录")
    parser.add_argument(
        "--custom-decks-file",
        default=str(DEFAULT_CUSTOM_DECKS_PATH),
        help="自定义卡组注册表 JSON 路径",
    )
    parser.add_argument("--out-config", default=None, help="输出的 Colab 任务配置 JSON 路径")
    parser.add_argument(
        "--discrete-hand-emb",
        action="store_true",
        help="启用 V5 离散手牌费用/增幅/可用性与当前可用 PP 嵌入",
    )
    parser.add_argument(
        "--arena-replay-npz",
        default=None,
        help="显式指定 SV AiRENA S11 顶级对局 .npz 数据集路径",
    )
    parser.add_argument("--arena-bc-weight", type=float, default=None)
    parser.add_argument("--arena-min-rating", type=int, default=None)
    parser.add_argument("--min-replay-samples", type=int, default=1)
    parser.add_argument("--no-cosine-lr", action="store_true", help="关闭余弦退火学习率")
    parser.add_argument("--no-select-best", action="store_true", help="关闭最佳检查点择优")
    parser.add_argument(
        "--opponent-pool",
        choices=VALID_OPPONENT_POOLS,
        default="all",
        help="赛制隔离对手池（all / rotation_s11 / unlimited）",
    )
    parser.add_argument(
        "--sparring-ckpt",
        default=None,
        help="显式指定陪练网检查点路径（例如 models/sparring_net_rotation_s11/model.pt）",
    )
    parser.add_argument("--sparring-games", type=int, default=None)
    parser.add_argument("--sparring-sha256", default=None)
    parser.add_argument("--no-resume", action="store_true", help="生成命令时不附加 --resume")
    parser.add_argument(
        "--crn-eval-mode",
        choices=("standard", "deployment"),
        default="standard",
        help="门禁 CRN 对打配置模式",
    )
    args = parser.parse_args(argv)

    extra_ids = [d.strip() for d in str(args.extra_train_decks or "").split(",") if d.strip()]
    deck_id, _job_cfg, cfg_path = register_and_build_job(
        deck_arg=args.deck,
        custom_name=args.name,
        preset=args.preset,
        custom_decks_file=Path(args.custom_decks_file),
        out_config_path=Path(args.out_config) if args.out_config else None,
        use_discrete_hand_emb=bool(args.discrete_hand_emb),
        arena_replay_npz=args.arena_replay_npz,
        arena_bc_weight=args.arena_bc_weight,
        arena_min_rating=args.arena_min_rating,
        cosine_lr=not bool(args.no_cosine_lr),
        select_best=not bool(args.no_select_best),
        opponent_pool=args.opponent_pool,
        sparring_ckpt=args.sparring_ckpt,
        extra_train_decks=extra_ids,
        run_id=args.run_id,
        seed=int(args.seed),
        outbox_dir=args.outbox_dir,
        sparring_games=args.sparring_games,
        sparring_sha256=args.sparring_sha256,
        min_replay_samples=int(args.min_replay_samples),
        resume=not bool(args.no_resume),
        crn_eval_mode=args.crn_eval_mode,
    )
    print(f"已就绪卡组 `{deck_id}`，Colab 训练任务配置已写入：{cfg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

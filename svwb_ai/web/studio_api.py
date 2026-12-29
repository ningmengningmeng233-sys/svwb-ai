"""SVWB Studio 7 大工作台装配器（组装 StudioDataStore 与 StudioJobManager，管理退出清理钩子）。"""

from __future__ import annotations

import atexit
from pathlib import Path
from typing import Any

from svwb_ai.brain.router import BrainRouter
from svwb_ai.cards.master_sync import CardNormalizer
from svwb_ai.decks.registry import DeckRegistry
from svwb_ai.web.studio_data import StudioDataStore
from svwb_ai.web.studio_jobs import (
    DEFAULT_API_BASE,
    StudioJobManager,
    mask_api_key,
    validate_airena_api_base,
)
from svwb_ai.web.studio_types import (
    AirenaStatePayload,
    EngineCardsPayload,
    EngineOverviewPayload,
    ModelsPayload,
    OverviewPayload,
    ReplayDetailPayload,
    ReplaysPayload,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

__all__ = [
    "DEFAULT_API_BASE",
    "StudioDataStore",
    "StudioJobManager",
    "StudioService",
    "mask_api_key",
    "validate_airena_api_base",
]


class StudioService:
    """SVWB Studio 依赖装配器：负责跨层总览聚合与服务退出时的子进程回收。"""

    def __init__(
        self,
        *,
        router: BrainRouter | None = None,
        registry: DeckRegistry | None = None,
        normalizer: CardNormalizer | None = None,
        repo_root: Path | None = None,
        allow_local_api_base: bool = False,
        allowed_local_ports: frozenset[int] | None = None,
        history_path: Path | None = None,
        persist_history: bool = True,
    ) -> None:
        resolved_root = Path(repo_root).resolve() if repo_root is not None else _REPO_ROOT
        self._router = router
        self.data = StudioDataStore(
            repo_root=resolved_root,
            registry=registry,
            normalizer=normalizer,
        )
        self.jobs = StudioJobManager(
            data_store=self.data,
            allow_local_api_base=allow_local_api_base,
            allowed_local_ports=allowed_local_ports,
            history_path=history_path,
            persist_history=persist_history,
        )
        self._shutdown_registered = True
        atexit.register(self.shutdown)

    def get_overview(self) -> OverviewPayload:
        """聚合磁盘进度数据与运行期安全锁演练次数，生成总览工作台视图。"""
        allow_net, allow_rated, drill_runs = self.jobs.get_lock_summary()
        return self.data.build_overview(
            allow_network=allow_net,
            allow_rated=allow_rated,
            drill_runs=drill_runs,
        )

    def shutdown(self, timeout_s: float = 3.0) -> None:
        """回收所有后台实战子进程并注销 atexit 钩子。"""
        if self._shutdown_registered:
            self._shutdown_registered = False
            try:
                atexit.unregister(self.shutdown)
            except Exception:
                pass
        self.jobs.shutdown(timeout_s=timeout_s)

    # 供脚本与测试直接调用的语义化别名（HTTP 路由层直接绑定 self.data / self.jobs）
    def get_models(self) -> ModelsPayload:
        return self.data.get_models()

    def get_airena_state(self) -> AirenaStatePayload:
        return self.jobs.get_airena_state()

    def update_airena_locks(self, payload: dict[str, Any]) -> AirenaStatePayload:
        return self.jobs.update_airena_locks(payload)

    def run_airena_preflight(
        self, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self.jobs.run_airena_preflight(payload)

    def run_airena_drill(
        self, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self.jobs.run_airena_drill(payload)

    def start_airena_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.jobs.start_airena_job(payload)

    def stop_airena_job(
        self, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return self.jobs.stop_airena_job(payload)

    def get_replays(
        self, *, deck_id: str = "", result: str = "", q: str = ""
    ) -> ReplaysPayload:
        return self.data.get_replays(deck_id=deck_id, result=result, q=q)

    def get_replay_detail(
        self, *, game_id: str, source_file: str = ""
    ) -> ReplayDetailPayload:
        return self.data.get_replay_detail(
            game_id=game_id, source_file=source_file
        )

    def get_engine_overview(self) -> EngineOverviewPayload:
        return self.data.get_engine_overview()

    def search_engine_cards(
        self,
        *,
        q: str = "",
        class_id: str = "",
        set_id: str = "",
        limit: str | int = 80,
    ) -> EngineCardsPayload:
        return self.data.search_engine_cards(
            q=q, class_id=class_id, set_id=set_id, limit=limit
        )

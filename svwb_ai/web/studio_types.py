"""SVWB Studio 7 大工作台前后端单一契约类型定义（TypedDict + 规范字段集）。"""

from __future__ import annotations

from typing import Literal, TypedDict


class ProjectInfo(TypedDict):
    name: str
    version: str
    engine_cards: int
    vocab_capacity: int
    git_branch: str
    git_head: str
    data_isolated_from_git: bool
    data_dir: str


class StageItem(TypedDict):
    code: str
    title: str
    status: Literal["done", "active", "pending"]
    status_label: str
    detail: str


class HeroInfo(TypedDict):
    badge: str
    headline: str
    summary: str
    footnote: str


class OverviewKpis(TypedDict):
    passed_models: int
    total_model_dirs: int
    ace_decks: int
    meta_decks: int
    engine_cards: int
    vocab_capacity: int
    live_total_games: int
    live_wins: int
    live_winrate: float
    pure_search_winrate: float
    unknown_card_types: int
    jp_card_names: int


class ChecklistItem(TypedDict):
    id: str
    title: str
    metric: str
    status: Literal["done", "blocked", "partial", "pending", "waiting"]
    status_label: str
    detail: str


class OverviewPayload(TypedDict):
    ok: bool
    project: ProjectInfo
    stage_bar: list[StageItem]
    hero: HeroInfo
    kpis: OverviewKpis
    checklist: list[ChecklistItem]


class ModelEntry(TypedDict):
    model_id: str
    category: Literal["passed", "protected", "sparring", "rejected"]
    status_label: str
    passed: bool
    has_onnx: bool
    has_pt: bool
    onnx_mb: float
    pt_mb: float
    deck_name: str
    selected_stage: str
    candidate_winrate: float | None
    baseline_winrate: float | None
    winrate_delta: float | None
    crn_games: int
    ci95_low: float | None
    ci95_high: float | None
    verdict: str
    lethal_solved: int
    lethal_total: int
    raw_lethal_rate: float | None
    legality_errors: int
    legality_games: int
    tactical_top1: float | None
    tactical_total: int
    latency_ms_p95: float | None
    opponent_pool: str
    eval_mode: str
    run_id: str
    report_path: str


class ModelsSummary(TypedDict):
    passed: int
    protected: int
    sparring: int
    rejected_archived: int


class ModelsPayload(TypedDict):
    ok: bool
    summary: ModelsSummary
    models: list[ModelEntry]


class AirenaLocks(TypedDict):
    allow_network: bool
    allow_rated: bool


class AirenaPreflightResult(TypedDict):
    checked_at_utc: str
    reachable: bool
    status_code: int | None
    elapsed_ms: float
    probed_url: str
    rules_version: str
    error: str


JobStatus = Literal["running", "stopping", "stopped", "completed", "failed"]


class _JobSnapshotBase(TypedDict):
    job_id: str
    mode: str
    strategy: str
    agent_index: int
    games: int
    threads: int
    room_key_set: bool
    started_at_utc: str
    out_jsonl: str
    tail_logs: list[str]


class RunningJobSnapshot(_JobSnapshotBase):
    status: Literal["running"]
    finished_at_utc: None
    exit_code: None


class StoppingJobSnapshot(_JobSnapshotBase):
    status: Literal["stopping"]
    finished_at_utc: None
    exit_code: None


class FinishedJobSnapshot(_JobSnapshotBase):
    status: Literal["stopped", "completed", "failed"]
    finished_at_utc: str
    exit_code: int


JobSnapshot = RunningJobSnapshot | StoppingJobSnapshot | FinishedJobSnapshot


class DrillCheck(TypedDict):
    name: str
    injected: bool
    passed: bool
    detail: str


class DrillRecord(TypedDict):
    id: str
    timestamp_utc: str
    mode: str
    strategy: str
    seed: int | None
    passed: bool
    elapsed_ms: float
    checks: list[DrillCheck]
    summary: str


class StrategyOption(TypedDict):
    id: str
    label: str
    routed_mode: str


class AirenaStatePayload(TypedDict):
    ok: bool
    locks: AirenaLocks
    api_base: str
    api_key_set: bool
    api_key_masked: str
    data_dir: str
    data_isolated: bool
    preflight: AirenaPreflightResult | None
    active_job: JobSnapshot | None
    strategies: list[StrategyOption]
    history: list[DrillRecord]


class ReplayDeckSummary(TypedDict):
    deck_id: str
    agent_index: int | None
    routed_model: str
    games: int
    wins: int
    losses: int
    win_rate: float
    avg_decision_ms: float
    source_file: str


class ReplayItem(TypedDict):
    game_num: int
    game_id: str
    deck_id: str
    agent_index: int | None
    result: str
    your_seat: int | None
    turns: int
    actions: int
    routed_model: str
    avg_decision_ms: float
    unknown_cards: int
    mull_fallbacks: int
    conflicts_409: int
    submit_400: int
    timestamp_utc: str
    source_file: str
    has_zh_replay: bool
    arena_url: str


class ReplaysPayload(TypedDict):
    ok: bool
    total: int
    wins: int
    losses: int
    win_rate: float
    deck_summaries: list[ReplayDeckSummary]
    games: list[ReplayItem]


class ReplayStep(TypedDict):
    seq: int
    actor: str
    text: str


class ReplayDetailPayload(TypedDict):
    ok: bool
    game_id: str
    header: str
    meta_line: str
    arena_url: str
    steps: list[ReplayStep]
    board_frames: list[dict[str, Any]]
    raw_markdown: str
    found_zh: bool


class ClassDistItem(TypedDict):
    class_id: int
    class_name: str
    count: int


class SetDistItem(TypedDict):
    card_set_id: int
    count: int


class UnknownSummary(TypedDict):
    unique_types: int
    total_occurrences: int


class UnknownCardItem(TypedDict):
    card_id: int
    jp_name: str
    cn_name: str
    class_id: int
    class_name: str
    zone: str
    count: int
    fallback_id: int
    fallback_name: str


class BundleCardItem(TypedDict):
    card_id: int
    name: str
    jp_name: str
    class_id: int
    class_name: str
    cost: int
    card_type: str
    attack: int | None
    life: int | None
    card_set_id: int
    keywords: list[str]


class EngineOverviewPayload(TypedDict):
    ok: bool
    vocab_capacity: int
    engine_cards: int
    remaining_slots: int
    usage_ratio: float
    rules_sha256: str
    bundle_format: str
    jp_card_names_count: int
    class_distribution: list[ClassDistItem]
    set_distribution: list[SetDistItem]
    set_10011_cards: list[BundleCardItem]
    unknown_summary: UnknownSummary
    unknown_cards: list[UnknownCardItem]


class EngineCardsPayload(TypedDict):
    ok: bool
    total_matched: int
    cards: list[BundleCardItem]


# 前后端严格单一契约字段集合（供契约回归测试逐项校验）
OVERVIEW_KPI_KEYS: frozenset[str] = frozenset(OverviewKpis.__annotations__.keys())
MODEL_ENTRY_KEYS: frozenset[str] = frozenset(ModelEntry.__annotations__.keys())
AIRENA_STATE_KEYS: frozenset[str] = frozenset(AirenaStatePayload.__annotations__.keys())
AIRENA_PREFLIGHT_KEYS: frozenset[str] = frozenset(AirenaPreflightResult.__annotations__.keys())
JOB_SNAPSHOT_KEYS: frozenset[str] = frozenset(
    set(_JobSnapshotBase.__annotations__.keys())
    | {"status", "finished_at_utc", "exit_code"}
)
DRILL_RECORD_KEYS: frozenset[str] = frozenset(DrillRecord.__annotations__.keys())
REPLAY_ITEM_KEYS: frozenset[str] = frozenset(ReplayItem.__annotations__.keys())
REPLAY_DECK_SUMMARY_KEYS: frozenset[str] = frozenset(ReplayDeckSummary.__annotations__.keys())
ENGINE_CARD_KEYS: frozenset[str] = frozenset(BundleCardItem.__annotations__.keys())
UNKNOWN_CARD_KEYS: frozenset[str] = frozenset(UnknownCardItem.__annotations__.keys())

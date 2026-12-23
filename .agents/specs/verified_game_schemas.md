# 实测游戏二进制契约 & 模块接口总表（2026-12-23 实测核验）

> 所有字段名均直接提取自本机 `F:\pc111015` 真实 `Domain.dll` / `ServerShared.dll` / `View.bytes` 与 Steam `Persistent/dat` 真实 `MasterMemory`（2,103,973 B，210 张表）。

## 1. 运行期 IL2CPP 类布局（Unity 2022.3.62f2 x64，双端一致）
- `Il2CppClass` 偏移：`K_NAME=0x10`, `K_NS=0x18`, `K_ELEM=0x40`, `K_PARENT=0x58`, `K_SELF=0x78`, `K_FIELDS=0x80`, `K_HEAD=0x88`
- 验真铁律：`ptr(k + K_SELF) == k and ptr(k + K_ELEM) == k`
- `FieldInfo`：32B (`<QQQi`, name_ptr, type_ptr, parent_klass, offset)
- 数组/List：`ARR_LEN=0x18`, `ARR_DATA=0x20`, `LIST_ITEMS=0x10`, `LIST_SIZE=0x18`, `ReadOnlyCollection._list=0x10`, `System.String`: len=`+0x10` (`<i`), utf16le=`+0x14`
- 进程名：`ShadowverseWB.exe`（Steam 国际服）、`MuMu模拟器x影之诗高清版.exe`（国服高清版）

## 2. 已实测运行期核心类与精确字段名
- **`Wizard2.View.BattleViewServerData`**: `_players` (`BattleStatePlayerMpo[]`, `[0]`=我方, `[1]`=对手), `_canPlayCards`, `_canEvolveCards`, `_canSuperEvolveCards`, `_canFusionCards`, `_hasFusionHandCards`
- **`Wizard2.ServerShared.MessagePackObjects.BattleStatePlayerMpo`**:
  `<HandCards>k__BackingField`, `<FieldCards>k__BackingField`, `<DeckCount>k__BackingField`, `<Life>k__BackingField`, `<MaxLife>k__BackingField`, `<PP>k__BackingField`, `<MaxPP>k__BackingField`, `<Turn>k__BackingField`, `<EP>k__BackingField`, `<MaxEP>k__BackingField`, `<SEP>k__BackingField`, `<MaxSEP>k__BackingField`, `<ExtraPP>k__BackingField`, `<CemeteryCount>k__BackingField`, `<IsEndMulligan>k__BackingField`, `<PlayedCardIds>k__BackingField`, `<DestroyedCardIds>k__BackingField`, `<IsFirstSide>k__BackingField`, `<Result>k__BackingField`, `<Rally>k__BackingField`
- **`Wizard2.ServerShared.MessagePackObjects.BattleHandCardMpo`**:
  `<UniqueId>k__BackingField`, `<CardId>k__BackingField`, `<Cost>k__BackingField`, `<Atk>k__BackingField`, `<Life>k__BackingField`, `<CardType>k__BackingField`, `<BaseCardId>k__BackingField`, `<SpellBoostCount>k__BackingField`, `<HasSpellBoost>k__BackingField`, `<FusionList>k__BackingField`
- **`Wizard2.ServerShared.MessagePackObjects.BattleFieldCardMpo`**:
  `<UniqueId>k__BackingField`, `<CardId>k__BackingField`, `<Cost>k__BackingField`, `<Atk>k__BackingField`, `<Life>k__BackingField`, `<MaxLife>k__BackingField`, `<CardType>k__BackingField`, `<Countdown>k__BackingField`, `<Stack>k__BackingField`, `<EvolveState>k__BackingField`, `<HasGuard>k__BackingField`, `<HasDrain>k__BackingField`, `<HasCantAttack>k__BackingField`, `<HasCantBeAttacked>k__BackingField`, `<HasCantSelect>k__BackingField`, `<IsEarthSigil>k__BackingField`
- **`Wizard2.Domain.DeckInfoData.DeckInfoList`**: `DeckFormat`, `DeckInfoDataList`, `IsNewDeckCreatable`
- **`Wizard2.Domain.DeckInfoData.DeckInfo`**: `DeckId`, `DeckName`, `ClassId`, `DeckFormatId`, `CardList`, `ErrorState`, `WarningState` (赛制 `127` 为电脑卡组须过滤，`90/93` 为官方预设)
- **`Wizard2.Domain.DeckInfoData.DeckCardInfo`**: `CardId`, `NumberOfSheets`
- **`Wizard2.Domain.MissionSection`**: `SectionType` (枚举 `MissionSectionType`: `Daily` 等), `Missions` (`MissionData[]` / `List<MissionData>`), `RefreshTime`, `DungeonId`
- **`Wizard2.Domain.MissionData`**: `MissionId`, `AchieveCondition`, `MissionStatus`, `RequireCount`, `ProgressCount`, `MissionRewards`, `LimitedMissionFinishTime`, `IsRecommend`, `IsLimited`
- **`Wizard2.Domain.MissionRewardData`**: `RewardType`, `RewardDetailId`, `RewardNumber`
- **`Wizard2.Domain.ClientMissionData`**: `mission_id`, `achieve_condition`
- **`Wizard2.View.DailyMissionElementView`**: `_missionId`, `_missionNameText`, `_progressText`, `_rewardText`, `_changeButton`, `_jumpButton`
- **`Wizard2.View.VictoryRewardCampaign`** (排位宝箱/获胜奖励): `_victoryCampaignObject`, `_victoryCampaignBoxNumberText`, `_victoryCampaignDailyBoxText`, `_victoryCampaignGoldBoxText`, `_rewardCount`

## 3. MasterMemory（实测本地 210 表，MessagePack + LZ4Block ext=99，无外部 msgpack 依赖！）
- Python312 环境已装 `numpy`, `lz4`, `pytest`, `onnxruntime`，**未装 `msgpack`** -> 必须自带纯 Python MessagePack 解码器（优先用 `msgpack` 若已装，否则纯 Python 零依赖解码 + `lz4.block.decompress`）。
- 自动定位策略：优先查国服明文 `Persistent/meta` 表 `a` (`Master/mastermemory.bytes`) -> 扫描国服/Steam `Persistent/dat` 下 `1MB..8MB` 明文 `MasterMemory` 头（无需 Steam 加密 `meta` 口令即可秒找！）。
- 核心表：
  - `CardMaster` (6169 行): `[card_id, base_card_id, ..., hash_id(列12)]`
  - `MissionMaster` (11 行): `[id, mission_type, notification_type, group_id, battle_type]`
  - `MasterTextLabel` (32953 行): `[label_key, text_cn]`，含 `MissionNameText_0001..0028`（如 `使用20次随从` / `在对战中胜利2次` / `创建【影之诗乐园】的虚拟形象`）及 `BPLimitedMissionName_*` (`获得1/5/10个获胜奖励`)
  - `BattlePassMissionMaster` (234 行)、`LobbyTreasureBoxQuestMaster` (49 行)、`BoxGrade` (28 行)

## 4. 三路切片接口契约（严格对齐，零文件冲突）

### A. `svwb_ai/observer/` (`author-reflect` 独占)
- `svwb_ai/observer/master_memory.py`:
  - `MasterMemoryReader`: `.discover(extra_roots=None) -> Path | None`, `.from_file(path)`, `.from_bytes(data)`, `.tables() -> list[str]`, `.table(name) -> list[Any]`, `.card_base_map() -> dict[int, int]`, `.card_hash_map() -> dict[int, str]`, `.text_labels() -> dict[str, str]`, `.mission_definitions() -> dict[int, dict[str, Any]]`
  - `xor_asset_bytes(data: bytes, e: int) -> bytes`
- `svwb_ai/observer/mem_reflection.py`:
  - `LayoutError(RuntimeError)`, `ReflectionError(RuntimeError)`
  - `RawDeckInfo(deck_id, name, class_id, deck_format_id, cards, order, is_own, deck_code)`
  - `RawMissionItem(mission_id, section_type, achieve_condition, status, progress, require, reward_type, reward_detail_id, reward_number, is_limited, title, can_reroll)`
  - `RawVictoryChestState(campaign_active, reward_count, box_number_text, daily_box_text, gold_box_text)`
  - `DynamicIl2CppReader(backend, stop_fn=None)`: `find_classes`, `find_objects`, `read_battle_players`, `read_battle_state`, `read_decks`, `read_missions`, `read_victory_chest`
  - `DeckTrackerCache(store_path=None)`: `update(decks)`, `identify_active_deck(hands, seen, uids) -> tuple[RawDeckInfo | None, list[RawDeckInfo]]`, `list_decks() -> list[RawDeckInfo]`
  - `deck_start(order, uids) -> int | None`, `pick_deck(decks, hands, seen, uids)`
- `svwb_ai/observer/il2cpp_readonly.py`: 升级 `DualClientReader` 接入 `DynamicIl2CppReader`，新增 `read_lobby_decks()`, `read_daily_missions(master=None)`, `read_victory_chest()`，**100% 保留原有全部公开类/方法签名与现有测试兼容**。

### B. `svwb_ai/missions/` & `svwb_ai/actuator/coords.py` (`author-missions` 独占)
- `svwb_ai/missions/models.py`:
  - `AutomationMode` (`STOP_WHEN_MISSIONS_DONE`, `CONTINUE_CHEST_FARM`)
  - `MissionItemStatus` (`ACTIVE`, `CLAIMABLE`, `CLEARED`, `NEEDS_MANUAL`, `SKIPPED`)
  - `MissionCategory` (`BATTLE_WIN`, `BATTLE_CLASS_WIN`, `BATTLE_PLAY_CARDS`, `BATTLE_EVOLVE`, `BATTLE_DRAW`, `SOLO_PRACTICE`, `NON_BATTLE_PARK`, `NON_BATTLE_OTHER`, `UNKNOWN`)
  - `MissionEvalItem`, `MissionPlan`, `DeckCandidate`, `ChestFarmConfig`, `ChestFarmState`, `ChestFarmHook` (Protocol), `DefaultChestFarmHook`, `AutopilotConfig`, `AutopilotGuardState`, `AutopilotDecision`, `AutopilotSummary`
- `svwb_ai/missions/scheduler.py`:
  - `MissionScheduler(config=None, chest_hook=None)`:
    - `classify_mission(item: dict[str, Any]) -> MissionEvalItem`
    - `build_plan(raw_missions, owned_decks, ace_models, *, reroll_available=True) -> MissionPlan`
    - `next_decision(plan, chest_state=None) -> AutopilotDecision`
    - `record_match_result(won: bool, *, chest_opened: bool = False) -> AutopilotGuardState`
    - `record_read_failure(reason: str) -> AutopilotGuardState`
    - `record_unknown_popup(reason: str) -> AutopilotGuardState`
    - `reset_guard() -> None`
    - `summary(plan, chest_state=None) -> AutopilotSummary`
- `svwb_ai/missions/lobby_driver.py`:
  - `ZeroOcrLobbyDriver(coords, mouse, *, emergency_stop=None, state_reader=None)` — 所有点击前后做内存状态核验，遇未变化/未知弹窗/F12 立即中止。
- `svwb_ai/actuator/coords.py`: 保留全部既有战斗坐标，新增大厅/任务/换任务/领奖/排位无限/卡组选择/宝箱确认坐标 + 可选 `load_coord_overrides(path)`。

### C. `svwb_ai/brain/remote_client.py` & `svwb_ai/web/` & `svwb_ai/overlay/view_model.py` & `svwb_ai/run_advisor.py` (`author-surface` 独占)
- `svwb_ai/brain/remote_client.py`:
  - `BrainBackend` Protocol + `RemoteBrainClient(base_url, timeout_sec=5.0, fallback_router=None)` (`decide(...)`, `health()`) + `serialize_decision` / `deserialize_decision`
- `svwb_ai/web/server.py` + `static/{index.html,app.js,style.css}`:
  - 新增 `/api/brain/health`, `/api/brain/decide`, `/api/missions/status`, `/api/missions/plan`, `/api/missions/config`, `/api/decks/live`
  - Web UI 新增「每日任务 & 刷宝箱托管」标签页（含空态/加载态/异常态/正常态、模式切换 `清完即停` vs `清完续打刷宝箱`、连败熔断与远程大脑 URL 配置）
- `svwb_ai/overlay/view_model.py`: 在 `OverlayRenderState` 追加带默认值的 `mission_summary`, `chest_farm_text`, `deck_sync_hint`, `guard_alert` 字段（保持 100% 向后兼容）。
- `svwb_ai/run_advisor.py`: 新增 `--missions-auto`, `--chest-farm`, `--chest-limit`, `--max-games`, `--max-consecutive-losses`, `--remote-brain-url`, `--master-memory` 参数。

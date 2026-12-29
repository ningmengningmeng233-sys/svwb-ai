# SVWB-AI 深度审查地图（AUDIT_MAP）

> 生成时间：2026-12-29（Waves 1–4 全方位升级更新） | 范围：`svwb-ai` 仓库根目录
>
> 本文档所有路径、行数、结论与缺陷坐标均通过实际读取源码与本地脚本核实，直接服务接下来的「全面大升级与大修复」。

---

## 0. 仓库健康快照

- **Git 工作区**：整理前即无残留临时/空目录/调试日志；无 `.tmp`/`.bak`/`.log` 垃圾文件；`vendor/swb-core/target` 本地未生成（如另行设置 `CARGO_TARGET_DIR` 请留意缓存位置）。
- **卡池与权重**：`vendor/swb-core/data/bundle.json` 已升级至 **`swb-core 2.2.0` 共 1,064 张卡 / 1,382 条规则**（含 **78 张 Set-10011**，词表扩容至 **2,048 槽位**）；`models/` 详情见 [models/INDEX.md](models/INDEX.md)。
- **归档清理**：已将 6 份零引用的历史淘汰/中间评测报告 `git mv` 至 `models/_archive_reports/<deck_id>/`。
- **`.agents/`**：仅含 `.agents/specs/` 下 3 份阶段契约（`20261223-zero-ocr-reflection-missions.md`、`20261225-s11-pure-spellboost-arena-v5.md`、`verified_game_schemas.md`），无过时 `.agents/wiki/INDEX.md`，原样保留。
- **静态环境实测**：
  - `onnxruntime 1.25.1` 仅含 `['AzureExecutionProvider', 'CPUExecutionProvider']`（**无 CUDA EP！**）
  - `PyTorch 2.5.1+cu121` **`CUDA: True`（`NVIDIA GeForce RTX 2060`）**

---

## 1. 完整模块地图（按架构层）

### 1.1 `svwb_ai/` 顶层与包级依赖

```text
run_advisor.py  -> actuator, brain, decks, missions, observer, overlay, rl, web
web/            -> actuator, brain, cards, decks, missions, observer, overlay, rl
arena/          -> brain, cards, decks
missions/       -> actuator
actuator/       -> brain, observer
overlay/        -> brain, observer
brain/          -> cards, decks, rl
colab_pipeline/ -> decks, rl
train_deck.py   -> colab_pipeline, decks
rl/             -> decks
decks/          -> cards
observer/       -> cards
cards/          -> (无内部依赖)
```

| 文件路径 | 行数 | 职责 | 关键依赖 / 上下游 |
| :--- | ---: | :--- | :--- |
| `svwb_ai/__init__.py` | 20 | 包入口与版本元数据 | 导出 `swb_core` |
| `svwb_ai/swb_core.pyd` | — | 编译后的 Rust PyO3 扩展（4.06 MB） | 被 `brain/rl/arena/web/run_advisor` 调用 |
| `svwb_ai/run_advisor.py` | 814 | 一键启动 8765 控制台、真机零注入感知、悬浮窗、托管总控 CLI | 串联除 `arena`/`colab_pipeline` 外全部模块 |
| `svwb_ai/train_deck.py` | 171 | 卡组码注册到 `custom_decks.json` 与 Colab 任务 JSON 生成 | `colab_pipeline.orchestrator`, `decks` |
| `svwb_ai/cards/master_sync.py` | 275 | `CardNormalizer`：异画 ID 归一化、中文卡名与默认兜底卡 | 读 `bundle.json`、`data/card_id_map.json` |
| `svwb_ai/decks/deckcode.py` | 314 | 国服 / BYD1 / 链接 / JSON 卡组码往返编解码 | `cards` |
| `svwb_ai/decks/registry.py` | 299 | `DeckRegistry`：16 王牌、64 主流构筑、赛制隔离 `filter_opponents` | `cards`, `data/decks/*.json` |
| `svwb_ai/brain/profiler.py` | 212 | `OpponentProfiler`：基于 `PyArchPosterior` 的对手后验与下回合威胁预警 | `decks`, `cards`, `rl`, `swb_core` |
| `svwb_ai/brain/router.py` | 943 | `BrainRouter`：模型余弦匹配、ONNX 适配、双回合搜索与 0..111 动作中文翻译 | `profiler`, `decks`, `cards`, `rl`, `swb_core` |
| `svwb_ai/brain/remote_client.py` | 232 | HTTP 远程大脑客户端与决策序列化协议 | 被 `web/server.py`, `run_advisor.py` 调用 |
| `svwb_ai/arena/client.py` | 348 | `SvAiArenaClient`：基于标准库 `urllib.request` 的 OpenAPI 客户端 | 被 `live_bot`, `sync_arena`, `replay_dataset` 调用 |
| `svwb_ai/arena/live_bot.py` | 369 | `ArenaLiveBot`：匹配轮询、409/400 重试与实盘出招循环 | `client`, `state_bridge`, `brain.router`, `decks` |
| `svwb_ai/arena/state_bridge.py` | 2083 | OpenAPI ↔ `swb_core.live_build` 双向桥、三层未知卡防御、动作还原与 `map_to_submit` | `swb_core`, `cards`, `arena.sync_arena` |
| `svwb_ai/arena/sync_arena.py` | 1052 | 锁定 S11 拉取排行榜与观战摘要，合并入 `meta_archetypes.json` | `client`, `decks` |
| `svwb_ai/arena/replay_dataset.py` | 1137 | 批量采集 S11 全明牌复盘，输出 `arena_s11_replays.npz` | `client`（含 `_GzipArenaClient`）, `state_bridge` |
| `svwb_ai/rl/model.py` | 496 | `EntityActionNet`（含 V5 离散手牌嵌入）、ONNX 导出、`LocalInferenceEngine` | `torch`, `swb_core` |
| `svwb_ai/rl/distill.py` | 498 | Stage A 搜索蒸馏（支持混入 `arena_s11_replays.npz` 与多变体联合训练） | `rl.model`, `decks`, `swb_core` |
| `svwb_ai/rl/ppo_league.py` | 621 | Stage B PPO + Hard-PFSP 联赛与零和双视角估值监督 | `rl.model`, `decks`, `swb_core` |
| `svwb_ai/rl/gates.py` | 483 | 五道黄金门禁评估器（合法性/斩杀/战术/CRN vs 纯搜/P95 延迟） | `rl.model`, `decks`, `data/benchmarks/*.json` |
| `svwb_ai/colab_pipeline/orchestrator.py` | 292 | Colab 最小源码打包（<12MB，剔除 `.npz`/`.pt`/`.onnx`/密钥）与回传校验 | `decks`, `rl.gates` |
| `svwb_ai/colab_pipeline/remote_worker.py` | 553 | Colab 端 Rust 编译、Stage A→B→C、择优晋级与最终 tar.gz 打包 | `rl.*`, `decks` |
| `svwb_ai/observer/il2cpp_readonly.py` | 1815 | 纯外部 `ReadProcessMemory` 双端只读感知器与 Schema 检查 | `cards`, `data/il2cpp_schema.json` |
| `svwb_ai/observer/mem_reflection.py` | 1687 | 动态 `Il2CppClass` 反射（卡组/任务/宝箱/`BattleViewServerData`） | `il2cpp_readonly` |
| `svwb_ai/observer/master_memory.py` | 1013 | 纯 Python MessagePack + LZ4Block `MasterMemory` 主数据直解 | 独立解码 |
| `svwb_ai/observer/ledger.py` | 501 | 对局全程事件记账状态机，生成 `live_spec_dict` | `il2cpp_readonly`, `cards` |
| `svwb_ai/observer/schema_extractor.py` | 318 | 静态 `global-metadata.dat` v31 字段提取 | 产出 `data/il2cpp_schema.json` |
| `svwb_ai/overlay/view_model.py` | 367 | 悬浮窗无头视图模型与四态渲染数据 | `brain`, `observer` |
| `svwb_ai/overlay/advisor_window.py` | 395 | Windows 原生 `tkinter` + Win32 置顶穿透悬浮窗与 `Alt+S/T` 热键 | `view_model` |
| `svwb_ai/actuator/coords.py` | 501 | 16:9 去黑边坐标映射与外置校准文件加载 | 无 |
| `svwb_ai/actuator/human_mouse.py` | 503 | 拟人鼠标轨迹驱动与 `MockMouseBackend` | 无 |
| `svwb_ai/actuator/executor.py` | 528 | 闭环校验自动执行器（中途锁/2.5s 失步取消/F12 急停/熔断） | `coords`, `human_mouse`, `brain.router`, `observer.ledger` |
| `svwb_ai/missions/models.py` | 436 | 每日任务、宝箱状态与托管决策数据结构 | 无 |
| `svwb_ai/missions/scheduler.py` | 918 | 任务价值+胜率换牌调度、默认无限天梯与刷宝箱双模式 | `missions.models` |
| `svwb_ai/missions/lobby_driver.py` | 632 | 零 OCR 大厅点击驱动器（前后状态校验） | `actuator.coords`, `missions.models` |
| `svwb_ai/web/server.py` | 1276 | `127.0.0.1:8765` Web 控制台服务端 + `/api/brain/decide`（带 Bearer/`X-Brain-Token`） | 聚合全部业务子系统 |
| `svwb_ai/web/static/{index.html,app.js,studio.js,style.css}` | — | SVWB Studio 2.0 七页工作台 + 可视化桌面棋盘回放播放器 + 多端运维卡片 | 调用 `web/server.py` |
| `svwb_ai/brain/{ward_combat,residual_value,key_probability}.py` | — | 守护墙斩杀 DP + 残差价值 TD MLP + 40 张牌精确抽牌/换牌概率 DP & 直伤解析 | Wave 1 & Wave 3 |
| `svwb_ai/rl/{mulligan_learner,diff_audit,onnx_parity}.py` | — | 统计学习换牌权重、差分审计、5000 次 Bootstrap/双基线/ONNX 数值等价校验 | Wave 1 |
| `svwb_ai/observer/{vm_guest,screen_detector,opponent_hand,replay_timeline,client_updater}.py` | — | MuMu 12 PML4 页表只读、画面状态检测、零暗牌记牌、BattleRootMpo 时间轴、多端发现/日志轮转/脱敏包 | Wave 2–4 |
| `svwb_ai/actuator/{bg_input,visual_calibrator,win32_guard}.py` | — | 默认关闭安全后台输入（黑屏回退+看门狗）、可视化坐标校准器、Win32 Job/Mutex/WindowFollower | Wave 2 |
| `svwb_ai/overlay/multi_windows.py` | — | 三块线程安全置顶穿透悬浮窗（`pump_gui` + `Alt+1/2/3` 热键 + 1080p 贴边） | Wave 3 |
| `svwb_ai/decks/svlabo_sync.py` | — | CR>=1850 高段位 Meta 同步并合入 `OpponentProfiler` | Wave 3 |
| `svwb_ai/arena/{unknown_reporter,swbai_protocol}.py` | — | 未知卡 `unknown_cards_todo.md` 自动汇总 + `SZBAI/swbai-protocol` Stdio/WS 适配器与时间银行 | Wave 1 & Wave 4 |
| `svwb_ai/utils/telemetry_uploader.py` & `cloudflare/telemetry_worker/` | — | 默认关闭、零 PII、严防 SSRF 的按日 gzip 众包遥测队列与 Cloudflare Worker + R2 接收模板 | Wave 4 |

### 1.2 `vendor/swb-core/src/` Rust 核心层

| 模块路径 | 行数 | 职责 |
| :--- | ---: | :--- |
| `lib.rs`, `py.rs`, `batch.rs`, `env.rs`, `obs.rs` | 25/470/372/419/435 | PyO3 导出、`BatchEnv` 并行步进、`action-112-v2`、`obs_v3`（1024B，卡号 `index+1` u16 LE） |
| `bundle.rs`, `state.rs`, `types.rs`, `kw.rs`, `refs.rs`, `val.rs`, `targeting.rs`, `mt.rs`, `strenum.rs`, `fingerprint.rs` | 418/1665/1030/154/207/220/315/284/37/885 | 卡牌/规则 bundle 加载、完整局面状态、9 运行时关键词、目标枚举、确定性状态指纹 |
| `eval.rs` | 744 | 核心局面启发式评估 |
| `engine/{mod,core,play,combat,death,triggers,turns,zones,events,effects}.rs` | 311/1123/653/542/485/899/1221/509/231/1236 | 对局规则主循环（`turns.rs:657` 近期补齐 `highest_base_cost_only` 检索） |
| `engine/exec.rs`, `exec2..exec10.rs` | 469 + 200~635×9 | 各类原子操作执行器（`exec.rs:66` 接入 `draw_filtered` 高费筛选；`exec3.rs` 近期补 12 行 Set-10011） |
| `search/{live,plan,teacher,serve,eval,determinize,hash,datagen,py,arena,scenario,rng,mod}.rs` | 761/522/579/326/277/225/114/293/801/155/191/52/22 | `live_build`/`live_view`（`live.rs:64` 含 `granted_ignores_ward`）、Beam/Reply 搜索、`NetServer` 批量队列、`mulligan_keep_cost=3` |
| `wasm_bridge.rs`, `web_bridge.rs` | 232/674 | 上游自带 WASM/Web 桥接（见 §3 疑似冗余清单） |

### 1.3 `data/` 与 `tests/`

| 数据文件 | 体积 / 规模 | 说明 |
| :--- | :--- | :--- |
| `vendor/swb-core/data/bundle.json` | 5.04 MB / **997 卡** | 含 15 张 Set-10011 (`111xxxxx`)，`0..989` 零改动，`990..996` 新增高频 7 卡 |
| `data/card_id_map.json` | 582 KB / 997 卡 | 由 `bundle.json` 衍生的异画归一化与中文卡名映射 |
| `data/il2cpp_schema.json` | 37 KB | 国服/国际服 v31 元数据提取结果 |
| `data/decks/ace_decks.json` | 21 KB / **16 套王牌** | 含 Top-2 新王牌 `r_witch_chimera2005_s11`、`r_portal_af1950_s11` |
| `data/decks/meta_archetypes.json` | 81 KB / **64 套构筑** | `rotation_s11` 31 套、`unlimited` 75 套（含合并） |
| `data/decks/arena_s11_snapshot.json` | 274 KB | 2026-12-27 同步，`498` Agent、`23` 套全支持卡组、`74` 条复盘候选 |
| `data/decks/arena_s11_replays.npz` | 1.55 MB / **24,764 样本** | **2026-12-26 采集（990 卡时代）**，300 局全明牌，不含 7 张新增 Set-10011 卡 |
| `data/benchmarks/lethal_100.json` | 264 KB / 100 题 | 通用确定性斩杀题（无 `deck_id` 区分） |
| `data/benchmarks/tactical_120.json` | 1.04 MB / 120 题 | **仅含** `dragon_ramp`(40)、`rune_experiment`(40)、`sword_midrange`(40) |

- **测试套件（`tests/` 共 19 文件）**：`test_actuator_closed_loop.py`(402)、`test_arena_bridge_and_replays.py`(1248)、`test_arena_integration.py`(596)、`test_brain_and_web.py`(342)、`test_c1_hardening.py`(216)、`test_cards_and_decks.py`(202)、`test_colab_orchestrator.py`(345)、`test_mem_reflection_and_master.py`(1037)、`test_missions_and_chest_farm.py`(731)、`test_observer_and_ledger.py`(764)、`test_opponent_pool_and_routing.py`(318)、`test_overlay_viewmodel.py`(248)、`test_remote_brain_and_missions_api.py`(1065)、`test_rl_and_gates.py`(194)、`test_set10011_pure_spellboost.py`(455)、`test_set10011_top10_cards.py`(571)、`test_set10011_top3_cards.py`(526)、`test_swb_core_contracts.py`(203)、`test_v5_discrete_spellboost_net.py`(668)。

---

## 2. 已核实的待审查 / 找 Bug 热点清单（A–E）

### A. 战力与路由层（为何实盘停在 1336~1532 Elo）

1. **【P0 · 已实锤】`#5 r_witch_chimera2005_s11` 显示 `model=r_witch_chimera_s11` 且实际未挂神经网络**
   - 位置：`svwb_ai/brain/router.py:422-498`、`:504-510`。
   - 事实核查：`r_witch_chimera2005_s11` 无本地权重目录；`router.py:445-447` 清空 `best_id` 后，`:449-466` 扫描全部有权重目录的候选，因与 `r_witch_chimera_s11` 余弦高达 **`0.9655`**（≥ `0.75`），选中了 `r_witch_chimera_s11`；随后 `:509-510` 发现 `_model_gate_failed("r_witch_chimera_s11") == True` 直接返回 `("r_witch_chimera_s11", None)`——**纯搜索跑腿却日志打印为 `r_witch_chimera_s11`**！
   - 附加隐患：主循环 `:456-466` 未过滤 `_model_gate_failed`，一个失败模型若余弦 ≥ `0.75` 会直接“截胡” `best_id`，阻断 `:469-496` 的兄弟通过模型兜底逻辑！
2. **【P0 · 性能瓶颈】RTX 2060 CUDA 未被 ONNX 适配器用上，被迫CPU 剪枝 `leaf_top=4/2`**
   - 位置：`svwb_ai/brain/router.py:82-101`、`:664-672`。
   - 事实核查：本地 `onnxruntime 1.25.1` 仅安装了 `CPUExecutionProvider`（与 `AzureExecutionProvider`），**没有 `CUDAExecutionProvider`**；而本地 `PyTorch 2.5.1+cu121` 可直接驱动 **RTX 2060**。因此实盘走 CPU 4 线程推理，迫使 `router.py:666-672` 在 `use_full=True` 时把叶子覆盖压在 `leaf_top=4, reply_leaf_top=2`（注意 `:623` 注释写着“零截断”，与 `:665` 实际代码自相矛盾）。
3. **【P1 · 隐藏状态 Bug】`Teacher` 实例跨职业复用时 `set_belief` 缓存失效**
   - 位置：`svwb_ai/brain/router.py:618`、`:683-691`。
   - 机制：`_teacher_cache` 的 key **不含** `opp_class`，而 `_configured_beliefs` 记录了 `(key, opp_class)`。若同一 `BrainRouter` 先打职业 A、再打职业 B、再打职业 A，第 3 场会因 `(key, A)` 已在集合里而跳过 `teacher.set_belief`，**实际沿用职业 B 的对手信念**！
4. **【P1 · 参数僵化与小瑕疵】**
   - `router.py:641`：`mulligan_keep_cost=3` 对所有套牌一刀切（不区分快攻、增幅与跳费）。
   - `router.py:598` vs `:669`：`_model_net_blend` 把 `prior_k==0` 改写为 `12`，但 `use_full=True` 时 `:669` 直接硬传 `prior_k=0`，逻辑不一致。
   - `router.py:282-289`：`action_to_chinese` 中特殊模式标签提取存在空 `pass` 死分支。
   - `router.py:136` / `rl/model.py:479`：`bind_net_server` 调 `predict_batch` 时传入 `action_mask=None`（全 1 掩码），依赖 Rust 侧自己遮罩，需核实是否影响 Transformer 注意力数值/logits 尺度。
   - **纯搜索本身基线瓶颈**：`router.py:571-573` 限制在 `worlds=8~10, beam=14~20`，且 `router.py:859` 用 `_peek_routed_model` 做 `_plan_cache` key。

### B. SV AiRENA 桥接与网络层

1. **【P0 · 代理稳定性与幂等风险】`POST /action` 等非幂等接口仍走 6 次重试 + 无长连接池**
   - 位置：`svwb_ai/arena/client.py:124-171`。
   - 机制：底层使用 `urllib.request.urlopen`，每次请求都会重新建连做 TLS 握手（经过本地代理时易触发 SSL EOF）；更关键的是 `request_json` 对 **所有 HTTP 方法**（包括 `POST /action`、`POST /join-game`、`POST /resign`）在 `502/503/504`、`URLError`、`TimeoutError`、`OSError` 下无差别重试 **6 次**（退避总计 `18.3s` + 单次 40s 超时）。若代理在服务端已落盘后断流，会造成重复提交或卡死超时。
2. **【P1 · 未知卡遥测漏口】**
   - 位置：`svwb_ai/arena/live_bot.py:66`：`ArenaLiveBot` 初始化 `ArenaStateBridge` 时 **未传 `unknown_log_path`**，实盘遇到的未知卡 JSONL 默认不落盘（除非调用方手动注入 bridge）。
   - 位置：`svwb_ai/arena/state_bridge.py:941,943,950,951,954,966,976,977,1080`：`own_deck_cards`、`me_spent`、`me_destroyed`、`opp_pub_hand` 等 `_extract_card_ids_from_refs` 调用 **未传 `unknown_sink`**，仅对手 `publicSpent`/`board`/`destroyedFollowers`（`:980`）和双方场上/我方手牌被记录，存在漏报盲区。
3. **【P1 · 盲猜 `invalid_choices` 与异常断局】**
   - 位置：`svwb_ai/arena/live_bot.py:232-264`：遇 `400 invalid_choices` 时盲试 `[0]`、`[0, 0]`；且 `:184-265` 对网络重试耗尽后的瞬态故障无重连恢复机制。
4. **【P1 · `live_build` 固有近似偏差】**
   - 位置：`vendor/swb-core/src/search/live.rs:10-12`（源码明确记录）：临时 Buff 会被固化为永久基础面板，未观测的隐藏计数器不继承；另需重点审查 `state_bridge.py:425-516`（词条/攻击次数/屏障）与 `:518-572`（`_map_crests` 日中卡名/纹章反查）。
5. **【P2 · Set-10011 缺卡核查】**
   - `bundle.json` 已收录 15 张 `111xxxxx` 卡，`data/card_id_map.json` 仅由 `bundle.json` 生成（因此两者差集为 0，不能反映游戏实装全量 Set-10011！）。**后续审查需直接对比游戏 `MasterMemory` / SV AiRENA 榜单全卡表**，并给 `ArenaLiveBot` 补上默认 `unknown_log_path` 以收集真实高频缺卡清单。

### C. 强化学习、五道门禁与 Colab 持久化层

1. **【P0 · 门禁设计严重失真】Gate 3 (`tactical_120.json`) 拿旧卡组题目考所有 S11 新模型**
   - 位置：`svwb_ai/rl/gates.py:216-255`（尤其 `:223-225`）。
   - 事实核查：`data/benchmarks/tactical_120.json` **仅含** `dragon_ramp`(40)、`rune_experiment`(40)、`sword_midrange`(40) 三套旧卡组题目。所有 S11 模型匹配 `deck_id` 为空后，静默回退去考这 120 道**异卡组旧题**，且标准答案是较弱的启发式 `Teacher` 贪心解！直接导致实盘 CRN 净胜满深度 `4x12` 纯搜的 `r_elf_dd_s11`（`+10.0%`）和 `r_witch_chimera_s11`（`+6.0%`）双双被误杀拦截！
2. **【P0 · 数据与陪练网滞后】`sparring_net_rotation_s11` 与 `arena_s11_replays.npz` 缺失最新 7 张 Set-10011 卡**
   - `data/decks/arena_s11_replays.npz`：`synced_at_utc = 2026-12-26T05:14:02Z`，实际样本 **`24,764`** 条（注：`progress.md:71` 误记为 `25,137`），采集于 990 卡时代。
   - `models/sparring_net_rotation_s11/model.pt`：训练于 `2026-12-26 16:16`（990 卡时代）。**两者均不含 2026-12-27 新增的 7 张 Set-10011 高频卡（`990..996`）**。后续训练 `r_portal_af1950_s11` 与 `r_witch_chimera2005_s11` 前强烈建议重采最新复盘并增量更新陪练网。
3. **【P1 · Colab 断连丢包风险】仅在全部任务结束时打包，无中途持久化备份**
   - 位置：`svwb_ai/colab_pipeline/remote_worker.py:441-447`（单次终局 `_package_outputs`）。
   - 机制：Stage A 完毕、Stage B 每 N 个 update、Stage C 每套模型完毕后都没有写 Google Drive / 增量归档包 / SHA-256 清单；一旦代理断连或 Colab 回收实例，临时盘产物直接蒸发。
4. **【P2 · 蒸馏/PPO 可审细节】**
   - `svwb_ai/rl/distill.py:440` 固定 `mulligan_keep_cost=-1`（与 `router.py:641` 的 `3` 不一致）。
   - `svwb_ai/rl/ppo_league.py:471-475` 对手估值监督与 `anchor_net` 50/50 融合，且 `:506-515` 按滚动 `pfsp_wr`（而非真实 CRN vs Teacher）挑选最佳检查点，可能导致 `stage_b` 过拟合弱陪练网。
   - `svwb_ai/rl/gates.py:398` 默认 `LocalInferenceEngine.load` 在有 CUDA 的本地会跑 GPU，但在 `remote_worker.py` 下也需核对评估 `crn_pairs=40~50` 时的统计方差（±7% 噪声区间极大）。
   - 回归警告记录：`tests/test_rl_and_gates.py::test_smoke_distill_and_five_gates` 触发 PyTorch `UserWarning: lr_scheduler.step() before optimizer.step()`，且 `torch.onnx.export` 触发 3 条 `TracerWarning`；另已修复 `tests/test_set10011_top10_cards.py:151` 因 `bbb3824` 入库后 `len(head_cards) == 990` 过严断言导致的失败（对齐 `top3` 改为 `>= 990`）。

### D. Rust 引擎与规则层

1. **【P1 · 卡槽余量预警】`997 / 1024`，仅剩 27 个槽位**
   - 位置：`svwb_ai/rl/model.py:30-35,55`、`svwb_ai/rl/distill.py:45`。
   - 风险：一旦未来新卡包超过 1024 张，`obs.rs:88` 写入 `index+1` 后，Python 侧 `_decode_u16_le` 会静默 `clamp(..., max=1023)`，**导致第 1024+ 张新卡全部混同到 1023 号槽位**！扩容词表前需同步设计迁移兼容方案（避免废掉既有 9 套模型权重）。
2. **【P1 · 近期 Set-10011 规则边界】**
   - `vendor/swb-core/src/engine/exec.rs:66` 与 `turns.rs:657-684`（`highest_base_cost_only` 检索，近期为 `11164120` 等新卡追加）。
   - `vendor/swb-core/src/engine/exec3.rs`（`e3dc2c8` 追加 12 行，服务 3 张新虹卡 `11174110`/`11114120`/`11154120`）。
   - `vendor/swb-core/src/search/live.rs:64`（`granted_ignores_ward`，服务 `11132310` 海上漫步）。
   - 需结合 15 张 `111xxxxx` 新卡完整文本做一次逐卡规则对拍（尤其 `11172310` 人偶增产、`11172110` 冰块人偶师、`11171110` 庆典小狗狗、`11172120` 奉献·贾丝珀、`11111110` 盛装精灵、`11164120` 白雪之翼·埃忒耳、`11173110` 欢愉接续者·拉姿莉）。
3. **【P2 · 引擎搜索与评估关键点】**
   - `vendor/swb-core/src/eval.rs`（744 行）：实盘与 Pure Teacher 强度的核心天花板，建议审查新环境随从/护符/增幅/土印/人偶估值权重。
   - `vendor/swb-core/src/search/plan.rs`（522 行）& `teacher.rs`（579 行）& `serve.rs`（326 行）：`NetServer::run`（`serve.rs:173-176`）在 Python 回调异常时打印错误并 **静默返回全 0**！需重点加告警或失败计次。

### E. 客户端感知 / 悬浮窗 / 自动托管层健康度与耦合

- **整体评价**：零 `TODO/FIXME/HACK` 残留；`observer/`、`actuator/`、`missions/`、`web/` 内无裸 `except Exception: pass`（仅 `overlay/advisor_window.py:393` 在销毁 tk root 时兜底忽略异常，属正常清理行为）。
- **已发现的耦合与可移植性风险**：
  1. `svwb_ai/cards/master_sync.py:19-28`：`_DEFAULT_SV_META_PATH` 硬编码跨目录外部路径 `../群友工具研究-20261205/...`。
  2. `svwb_ai/web/server.py`（1276 行）与 `svwb_ai/run_advisor.py`（814 行）为高扇出中心，同时依赖 `actuator/brain/decks/missions/observer/overlay/rl` 几乎全部模块，后续升级建议谨防继续堆大。
  3. `svwb_ai/observer/il2cpp_readonly.py`（1815 行）与 `mem_reflection.py`（1687 行）体量偏大，国服/国际服版本热更新后需验证字段漂移（`LayoutError`）覆盖度。
  4. `svwb_ai/arena/` 与客户端零注入管线（`observer/overlay/actuator/missions`）解耦良好，互不 import。

---

## 3. 疑似冗余清单（暂留不动，供审查拍板）

> 以下条目未 100% 确认可删，本次按安全原则全部保留：

- `vendor/swb-core/src/wasm_bridge.rs` (232 行) 与 `vendor/swb-core/src/web_bridge.rs` (674 行)：上游模拟器自带的 WASM/Web 桥接，当前 Python `svwb_ai` 管线未直接使用（但保留可避免与上游同步/Cargo 编译特性冲突）。
- `vendor/swb-core/tools/{batch_bench.py, gen_mt_vectors.py, selftest.py}` 与 `examples/bench.rs`：上游基准/向量生成脚本，不干扰 `pytest`。
- `models/u_rune_sword_spellboost/`（Meta 级历史 `passed=false` 权重）及其他 5 个 `passed=false` Ace 模型目录：合计 `178.36 MB` 磁盘空间（不入 git），待确认是否继续保留做断点续训。
- `svwb_ai/brain/router.py:282-289`：空的 `try...except: pass` 标签提取占位段，可在下轮大修直接补完或删除。
- `svwb_ai/cards/master_sync.py:19-28`：外部工具目录硬编码路径（`_DEFAULT_SV_META_PATH`）。

---

## 4. 建议的下一轮大修优先级（TOP 5）

1. **修复 `BrainRouter` 路由截胡 + `opp_class` 信念缓存 Bug + 接入本地 RTX 2060 PyTorch CUDA**（解除 CPU `leaf_top=4/2` 限速，实盘算力立竿见影翻倍）。
2. **改造 `Gate 3` 门禁与评估样本量**（禁止拿旧 V1 三套题考 S11 新卡组；为 `r_elf_dd_s11`、`r_witch_chimera_s11` 解绑误杀，同时把 `mulligan_keep_cost` 按套牌/阶段校准）。
3. **加固 `SvAiArenaClient` 非幂等重试与长连接池 + 开启默认 `unknown_log_path`**（杜绝代理断流下 `POST /action` 重复提交或卡死，并收齐线上真实 Set-10011 缺卡清单）。
4. **重采含 7 张新卡的 S11 全明牌复盘并更新 `sparring_net_rotation_s11`，同时为 `remote_worker.py` 增加阶段增量备份**（防 Colab 断连丢包后再训 Top-2 榜首王牌 `r_witch_chimera2005_s11` 与 `r_portal_af1950_s11`）。
5. **规划 `vocab_size > 1024` 扩容方案 + 逐卡审查 15 张 Set-10011 新卡规则与 `eval.rs` 估值权重**（避免下个新卡包静默溢出截断）。

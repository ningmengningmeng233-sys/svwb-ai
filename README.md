# svwb-ai

影之诗：超凡世界（SVWB）双端高智力 AI 参谋、SV AiRENA 实盘对战与全自动代打工程仓库。

- **深度审查索引**：[AUDIT_MAP.md](AUDIT_MAP.md)（完整模块地图 + 已核实 Bug/性能热点清单）
- **模型资产总表**：[models/INDEX.md](models/INDEX.md)（9 套通过模型、5+1 套纯搜保护模型、2 套待训榜首王牌、2 套陪练网、6 份归档报告）

## 核心能力

- **Rust 规则与搜索内核（`vendor/swb-core` → `svwb_ai/swb_core.pyd`）**：已覆盖 **997 张卡牌**（含 15 张 Set-10011 `111xxxxx` 卡，距 `vocab_size=1024` 尚余 27 槽位）、`obs_v3`（1024B）、`oracle`（256B）、`action-112-v2` 与多线程 `BatchEnv` / `Teacher` / `NetServer`。
- **16 套王牌与赛制隔离对手池（`data/decks/`）**：`ace_decks.json` 注册 16 套王牌，`meta_archetypes.json` 收录 64 套构筑（`rotation_s11` 31 套 / `unlimited` 75 套）。
- **SV AiRENA S11 实盘桥接（`svwb_ai/arena/`）**：支持 OpenAPI 实时对战、排行榜与复盘同步、`24,764` 条全明牌高分复盘库（`arena_s11_replays.npz`）及三层未知卡防御。
- **V5 强化学习与 Colab 流水线（`svwb_ai/rl/`, `svwb_ai/colab_pipeline/`）**：`EntityActionNet`（支持离散手牌费用/增幅/可用性嵌入）、蒸馏 + PPO/Hard-PFSP 联赛、五道黄金门禁与 Colab 一键打包远端训练。
- **双端零注入感知 / 悬浮窗 / 自动托管（`svwb_ai/{observer,overlay,actuator,missions,web}/`）**：纯外部 `ReadProcessMemory` 动态 IL2CPP 反射 + 本地 `MasterMemory` 解码（支持国服高清版与 Steam 国际服）、Windows 原生置顶穿透悬浮窗、闭环拟人执行器、每日任务与刷宝箱调度器、本地 `127.0.0.1:8765` Web 控制台与远程大脑 HTTP API。

## 目录结构

```text
svwb-ai/
├─ AUDIT_MAP.md                 # 全仓模块地图与已核实缺陷/性能审查热点
├─ README.md                    # 项目总览与常用命令
├─ pyproject.toml               # Python 3.12 包配置与 pytest 设置
├─ svwb_ai/
│  ├─ arena/                    # SV AiRENA OpenAPI 客户端、实盘 Bot、状态双向桥与复盘采集
│  ├─ brain/                    # BrainRouter 路由、贝叶斯对手画像与远程大脑客户端
│  ├─ cards/                    # 异画 ID 归一化与中文卡名映射
│  ├─ colab_pipeline/           # Colab 源码打包校验与远端训练工作器
│  ├─ decks/                    # 双端卡组码编解码与牌组注册表
│  ├─ observer/                 # 双端零注入 IL2CPP 反射、MasterMemory 解析与记账状态机
│  ├─ overlay/                  # Windows 原生置顶穿透影子参谋悬浮窗
│  ├─ actuator/                 # 16:9 坐标映射、拟人鼠标与闭环安全执行器
│  ├─ missions/                 # 每日任务调度器、刷宝箱钩子与零 OCR 大厅驱动
│  ├─ rl/                       # EntityActionNet、蒸馏、PPO/PFSP 联赛与五道门禁
│  ├─ web/                      # 本地 8765 控制台服务与静态前端
│  ├─ run_advisor.py            # 真机参谋 / Web 台 / 托管总入口 CLI
│  └─ train_deck.py             # 卡组码注册与 Colab 任务配置生成 CLI
├─ vendor/swb-core/             # Rust 底层模拟器与搜索引擎（data/bundle.json = 997 卡）
├─ data/                        # 卡牌映射、IL2CPP Schema、基准题库与 S11 牌组/复盘数据
├─ models/                      # 17 个模型目录（INDEX.md + _archive_reports/；二进制权重 gitignore）
├─ tests/                       # 19 个 pytest 测试文件
└─ .agents/specs/               # 历史阶段验收契约文档
```

## 常用命令（Windows PowerShell）

### 1. 编译 Rust 底层引擎
```powershell
. 'F:\AI\tools\rust\env.ps1'
$env:PYO3_PYTHON = 'C:\Users\Janson\AppData\Local\Programs\Python\Python312\python.exe'
cargo build --manifest-path vendor/swb-core/Cargo.toml --profile dev-search --features python-numpy
$tdir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { 'vendor/swb-core/target' }
Copy-Item (Join-Path $tdir 'dev-search\swb_core.dll') svwb_ai/swb_core.pyd -Force
```

### 2. 全量测试
```powershell
python -m pytest -q
# 可选：Rust 引擎测试
. 'F:\AI\tools\rust\env.ps1'
cargo test --manifest-path vendor/swb-core/Cargo.toml --profile dev-search
```

### 3. SV AiRENA 演练 / 实盘
```powershell
python -m svwb_ai.arena.live_bot --deck-id r_portal_orchis_s11 --dry-run
python -m svwb_ai.arena.sync_arena --help
```

### 4. 启动本地参谋控制台与悬浮窗
```powershell
python -m svwb_ai.run_advisor --help
python -m svwb_ai.train_deck --help
```

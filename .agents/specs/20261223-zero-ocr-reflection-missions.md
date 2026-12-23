# 需求验收契约：零 OCR 动态反射读盘 + 自动读卡组 + 每日任务/宝箱全自动托管

## 1. 核心目标（纯外部零注入 · 双端通用）
- 彻底替代 OCR 方案：通过纯外部 `ReadProcessMemory` 动态 `Il2CppClass` 反射 + 读取本地 `MasterMemory` 主数据表，打通 **国服高清版 (`MuMu模拟器x影之诗高清版.exe`)** 与 **Steam 国际服 (`ShadowverseWB.exe`)** 的零 OCR 实战读盘、大厅全卡组自动缓存与每日任务全结构化感知。
- 严格隔离在 `04-游戏/svwb-ai` 内部，不修改任何游戏文件、不注入 DLL、不触碰其它 MOD 项目。

## 2. 功能与交互契约
1. **动态 IL2CPP 反射升级（`svwb_ai/observer/`）**
   - 吸收 `memtracker.py` 核心算法：`K_ELEM (0x40) == k && K_SELF (0x78) == k` 验真、`System.String` 托管堆分类加速、NumPy 向量化扫描、4 MB→64 KB 空洞切分、`BattleViewServerData._players[0/1]` 精准锁定与旧局过滤。
   - 完整兼容现有 `DualClientReader` 接口与既有测试（zero breaking change）。
2. **自动大厅卡组识别（`DeckInfoList` → `DeckInfo`）**
   - 大厅自动读取账号卡组（过滤赛制 `127` 电脑卡组，区分自组与预设），持久化至本地缓存。
   - 对局中优先用卡牌 UID 排列顺序 (`deck_start` / `pick_deck`) 精准识别当前出战卡组；中途启动未缓存时降级为「已见单卡 + 模型自动路由」继续打，并在面板提示下局进大厅补齐。
3. **零 OCR 每日任务引擎 + 宝箱续打预留（`svwb_ai/missions/`）**
   - **MasterMemory 主数据直解**：兼容 MessagePack + LZ4Block (`ext 99`) 与按文件 XOR (`e != 0`)，自动定位国服明文 `meta` 及国际服缓存，解码 `CardMaster` / 任务表 / 文本字典（找不到主数据时优雅降级为内置字典并明确标注状态）。
   - **任务内存读取**：同套动态反射引擎读取运行期每日任务列表（`mission_id / current / target / can_reroll / claimable / clear`），零 OCR 输出结构化任务状态。
   - **价值+胜率联合调度器**：
     - 免费换任务优先级：非对战 / 耗时 / 低奖励 / 无专精神经网络职业任务优先；
     - 换完仍为非主力职业：自动挑账号中对应职业卡组走纯 Rust 搜索引擎打完；非对战任务或账号缺该职业卡组时明确标记 `NEEDS_MANUAL` 并跳过，绝不死循环。
   - **对局队列与停机/续打双模式**：
     - 默认全程排 **无限天梯**（限定其他赛制的任务按条件切流或标记）；
     - 模式 A（默认）：所有可自动清任务完成并领奖后 **清完即停** 并输出汇总；
     - 模式 B（可切换开关 + 宝箱钩子接口 `ChestFarmPolicy`）：任务清完后自动切至最高胜率主力卡组续打无限天梯刷宝箱/BP，达到 `max_games`、宝箱上限或 F12 急停时停机。
   - **强安全护栏**：F12 毫秒级急停、未知弹窗/断线重连/连续读内存失败/连续输 6 局立即熔断暂停托管并告警；所有大厅点击基于校准后的 16:9 归一化坐标 + 内存状态前后校验，绝不盲点。
4. **控制入口与远程大脑预留**
   - 现有本地 Web 控制台 (`svwb_ai/web/`)、悬浮窗 ViewModel (`svwb_ai/overlay/`) 与 CLI (`svwb_ai/run_advisor.py`) 统一新增「每日任务总控 + 一键托管 + 刷宝箱开关」入口。
   - 抽象标准 HTTP 推理客户端/服务端协议（`svwb_ai/brain/remote_client.py` + `web/server.py` `/api/brain/decide`），本地零配置直连，未来迁至 Linux 服务器只需传入 `--remote-brain-url`。

## 3. 异常四态与验收门禁
- **空态 / 加载态 / 异常态 / 正常态**：未开游戏、未进大厅、未缓存卡组、游戏更新字段改名 (`LayoutError`)、主数据缺失、全部任务已完成或全为 `NEEDS_MANUAL` 均有明确结构化状态码与中文提示，绝不静默卡死。
- **验收标准**：完整通过既有全部单测 + 新增动态反射/DeckInfo/MasterMemory/每日任务调度/宝箱续打/远程大脑 HTTP 全套单测，并在真实本地 `mastermemory.bytes` 上完成端到端解码实测。

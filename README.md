# svwb-ai

影之诗：超凡世界（SVWB）双端高智力 AI 参谋与代打系统独立工程仓库。

## 底层引擎构建（Windows PowerShell）

```powershell
. 'F:\AI\tools\rust\env.ps1'
$env:PYO3_PYTHON = 'C:\Users\Janson\AppData\Local\Programs\Python\Python312\python.exe'
cargo build --manifest-path vendor/swb-core/Cargo.toml --profile dev-search --features python-numpy
$tdir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { 'vendor/swb-core/target' }
Copy-Item (Join-Path $tdir 'dev-search\swb_core.dll') svwb_ai/swb_core.pyd -Force
```

## 运行测试

```powershell
. 'F:\AI\tools\rust\env.ps1'
cargo test --manifest-path vendor/swb-core/Cargo.toml --profile dev-search
python -m pytest tests/test_swb_core_contracts.py -v
```

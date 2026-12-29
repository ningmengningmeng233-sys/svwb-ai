# SVWB-AI 可选匿名众包遥测模板（Cloudflare Worker + R2）

本目录为**默认关闭、零 PII（个人身份信息）**的开源可选众包接收端模板，用于在用户主动同意并自行部署时聚合匿名对局统计与未知卡 ID。

## 隐私与安全承诺
1. 客户端 `svwb_ai/utils/telemetry_uploader.py` **默认关闭（`enabled=False`）**，且受 Studio 联网锁门控；
2. 本地入队前自动剥离邮箱、API Key、Token、房间口令、本地路径用户名与代理地址；
3. Worker 端不落盘任何客户端 IP / User-Agent / Cookie，单包严格限制 `<= 512 KB`。

## 自托管部署步骤
```bash
npx wrangler r2 bucket create svwb-ai-anonymous-telemetry
npx wrangler deploy
```

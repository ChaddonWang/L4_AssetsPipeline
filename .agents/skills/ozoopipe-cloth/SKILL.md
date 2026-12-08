---
name: ozoopipe-cloth
description: 用 ozoopipe 处理单件服装。用户给出本地路径或 omniverse:// Nucleus 路径，要求处理衣服、生成柔体或导出 USD 时使用。默认交付带有分层、材质、物理和预览的完整 USDA 资产。
---

# 用 Codex 处理服装

在解压的 ozoopipe 目录中执行任务。只通过启动脚本调用内置模板，禁止修改 App 源码、模板、已有项目图、节点定义或连线。每次运行在独立的本地任务目录保存参数快照、中间 USDC 和日志。

1. 取用户给出的源路径和发布目录。未指定发布目录时，使用 App 下的 `outputs/deliveries` 的绝对路径。Nucleus 地址保持 `omniverse://`，使用 App 已配置的 OmniClient 会话。已有交付只有在用户明确允许覆盖时才发布到同一位置。
2. 从 App 根目录运行 `./run.sh cloth --source '<源路径>' --output '<发布目录>' --check`。Windows 用 `./run.bat cloth`，参数相同。预检会读取原料并检查模板及 API 配置。含 `3d_raw` 时用 `cloth`。优先同名 `_raw.usdc`，仅有同名 FBX/OBJ 一对时用 FBX。多个独立模型用 `--relative-file '<文件名>'`。普通原模型先走 `NormalizeResource` 再走 `cloth`。用户明确提供已有 Sim/High 的分组 FBX 或交付 USD 时加 `--template surface`。
3. 预检成功后用同一命令去掉 `--check`，等待运行结束。使用本机已保存的 API 配置，或由用户在本机环境配置 API Key。处理原料需要 Houdini 22，最终预览需要 Isaac Sim 6.2。安装在自定义目录时使用 `HOUDINI_HYTHON`、`ISAACSIM_PYTHON` 和 `OMNI_CLIENT_PATH`。遇到依赖或质量检查失败时，报告具体阶段和任务目录，保留运行记录。
4. 只有返回 `status: verified` 才报告交付通过。回传 `entry` 中实际发布并回读的 `simready_usd/<资产名>.usda` 及运行目录。连同 USDA 所在的完整包交付，保留 Payloads、材质、物理、等级文档及预览。回读范围为静态 USD 验收，动力学状态以实际仿真证据为准。

示例请求

> 帮我处理服装 `omniverse://nucleus.example/cloth/shirt/`，输出到 `/tmp/cloth-delivery`。

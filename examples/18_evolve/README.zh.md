# 使用 VeADK 进行 AgentKit Skill 优化

在 AgentKit Eval 登记本地 `VEADK` 评测对象并选择授权的 TOS 桶。在原 Agent
环境（macOS/Linux 上的 Python 3.12）安装 `veadk-python[evolve]`，通过环境
或本地凭据提供器配置模型和租户云凭据。不要将真实凭据写入本目录。

从 VeADK 仓库根目录执行以下命令，替换两个平台 ID：

```bash
veadk evolve init \
  --workspace-id '<workspace-id>' --agent-id '<agent-id>' \
  --project-root ./examples/18_evolve \
  --factory demo_agent.agent:create_agent \
  --skill ./examples/18_evolve/skills/support-triage \
  --output ./support-evolve-integration
veadk evolve run --integration ./support-evolve-integration/integration.json
```

若平台使用非默认环境（包括 BytePlus），提供配套的 `--endpoint`、`--region`
和 `--service`。BytePlus 使用 `BYTEPLUS_ACCESS_KEY`、`BYTEPLUS_SECRET_KEY` 和
可选的 `BYTEPLUS_SESSION_TOKEN`，或设置 `BYTEPLUS_CREDENTIALS_FILE`。
使用自定义 BytePlus Gateway 域名时，设置 `AGENTKIT_CLOUD_PROVIDER=byteplus`
或 `CLOUD_PROVIDER=byteplus`。
启动前检查生成的工厂。初始化不会注册会话，也不表示已就绪。

平台确认就绪后，将 `datasets/training.jsonl` 和 `datasets/validation.jsonl`
分别发布为数据集版本。训练输入列设为 `question`，验证输入列设为 `prompt`，
将 `reference_answer` 映射给校验输出类别的平台评估器。选择已登记的 Skill，
在 AgentKit 启动任务。本地 Runner 应保持在线直到清理完成；应用导出的 Skill
前先审阅结果。

如果评估器需要完整轨迹，先确认有权采集及上传，再仅为 Runner 进程设置
`OBSERVABILITY_OPENTELEMETRY_TRACE_CONTENT=true`。示例数据为合成数据，规模不适合生产验证。

# AgentKit Skill optimization with VeADK

Register a local `VEADK` evaluation target with an authorized TOS bucket in
AgentKit Eval. In the Agent environment (Python 3.12 on macOS/Linux), install
`veadk-python[evolve]` and supply the model configuration and tenant cloud
credentials through the environment or a local credential provider. Do not put
real credentials in this directory.

From the VeADK repository root, replace the two platform IDs and run:

```bash
veadk evolve init \
  --workspace-id '<workspace-id>' --agent-id '<agent-id>' \
  --project-root ./examples/18_evolve \
  --factory demo_agent.agent:create_agent \
  --skill ./examples/18_evolve/skills/support-triage \
  --output ./support-evolve-integration
veadk evolve run --integration ./support-evolve-integration/integration.json
```

Supply the matching `--endpoint`, `--region`, and `--service` if the platform
uses a non-default environment, including BytePlus. For BytePlus, supply
`BYTEPLUS_ACCESS_KEY` and `BYTEPLUS_SECRET_KEY` with optional
`BYTEPLUS_SESSION_TOKEN`, or set `BYTEPLUS_CREDENTIALS_FILE`. For a custom
BytePlus Gateway hostname, set `AGENTKIT_CLOUD_PROVIDER=byteplus` or
`CLOUD_PROVIDER=byteplus`. Review the generated factory before launching.
Initialization does not register a session or indicate readiness.

After the platform confirms readiness, publish `datasets/training.jsonl` and
`datasets/validation.jsonl` as separate dataset versions. Set the training input
field to `question`, the validation input field to `prompt`, and map
`reference_answer` into a platform evaluator that checks the returned category.
Select the registered Skill and start the task in AgentKit. Keep the local
Runner online through cleanup; review results before applying any exported Skill.

If an evaluator requires full trajectory evidence, authorize collection and
upload first, then set `OBSERVABILITY_OPENTELEMETRY_TRACE_CONTENT=true` for the
Runner process only. The example datasets are synthetic and too small for
production validation.

# Copyright (c) 2025 Beijing Volcano Engine Technology Co., Ltd. and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Real veADK hosts and durable execution with an explicit in-memory cloud boundary."""

import json
from dataclasses import replace

import pytest

from veadk.evolve.adapters.host import AdapterHost
from veadk.evolve.executor import LocalExecutor
from veadk.evolve.integration import initialize, load_integration
from veadk.evolve.persistence import LocalStateStore
from veadk.evolve.workspace import Workspace

from .helpers import FakeGateway, MemoryObjects, snapshot
from .test_runtime import case, config


@pytest.mark.parametrize(
    "generated_factory,change",
    [
        (False, "none"),
        (False, "business"),
        (True, "none"),
        (True, "business"),
        (True, "wrapper"),
    ],
)
@pytest.mark.asyncio
async def test_generic_veadk_restarts_in_original_run_only_with_unchanged_code(
    tmp_path, monkeypatch, generated_factory, change
):
    for name in ("ENABLE_APMPLUS", "ENABLE_COZELOOP", "ENABLE_TLS"):
        monkeypatch.setenv(name, "false")
    project = tmp_path / "business"
    project.mkdir()
    source = project / "agent.py"
    source.write_text("""
from pathlib import Path
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from veadk import Agent
class LocalModel(BaseLlm):
    reply: str
    async def generate_content_async(self, llm_request, stream=False):
        yield LlmResponse(content=types.Content(role='model', parts=[types.Part(text=self.reply)]))
def create_agent(*, skill_dirs=None):
    body = (Path(skill_dirs[0]) / 'SKILL.md').read_text() if skill_dirs else ""
    return Agent(name='restart_fixture', model=LocalModel(model='fixture', reply=body),
        model_name='fixture', model_provider='openai', model_api_base='https://fixture.invalid/v1',
        model_api_key='not-a-secret', instruction='Return the frozen Skill content.')
""")
    output = tmp_path / "integration"
    initialize(
        replace(config(tmp_path), framework="VEADK"),
        project_root=project,
        factory="agent:create_agent",
        output=output,
    )
    integration_path = output / "integration.json"
    if generated_factory:
        # Expose the frozen Skill in model output; the generated wrapper also installs
        # the real SkillToolset on every build, without changing the original Agent.
        wrapper = output / "rsi_factory.py"
        wrapper.write_text(
            wrapper.read_text().replace(
                "    return agent\n",
                "    agent.model.reply = (Path(skill_dirs[0]) / 'SKILL.md').read_text()\n    return agent\n",
            )
        )
    else:
        spec = json.loads(integration_path.read_text())
        spec["schemaVersion"] = 1
        spec.pop("factoryFile")
        integration_path.write_text(json.dumps(spec))
    original_skill = (
        "---\nname: example\ndescription: frozen Skill\n---\noriginal skill"
    )
    candidate_skill = (
        "---\nname: example\ndescription: frozen Skill\n---\ncandidate skill"
    )
    cfg, factory = load_integration(integration_path)
    with Workspace(cfg.workspace_path, workspace_id="w", agent_id="a") as workspace:
        skill = workspace.root / "skills/example"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(original_skill)
        scan = workspace.scan()
        objects, gateway = MemoryObjects(cfg.upload_location), FakeGateway(cfg)
        frozen = await snapshot(
            objects, workspace.root, scan["assets"], "original-revision"
        )
        target = {
            "agentId": "a",
            "targetType": "SKILL",
            "targetId": scan["assets"][0]["assetId"],
            "revisionId": "original-revision",
        }
        store = LocalStateStore(workspace.root / ".rsi")
        first = AdapterHost(factory)
        await first.open()
        try:
            executor = LocalExecutor(
                cfg, store, first, gateway, objects, lambda: gateway.session
            )
            prepare = gateway.task(
                "PrepareRun",
                {"targetRef": target, "workspaceSnapshot": frozen, "adapterConfig": {}},
                # The first build imports the actual ADK in a fresh process.
                timeout=45,
            )
            prepared = await executor.execute(prepare)
            assert prepared["state"] == "SUCCEEDED", prepared
            metadata = prepared["result"]["executionMetadata"]
            assert metadata["agentCodeDigest"] and metadata["adapter"]["codeDigest"]
            original = gateway.task(
                "Rollout",
                {"expectedTargetRef": target, "case": case(input="hello")},
                timeout=45,
            )
            fact = await executor.execute(original)
            assert fact["state"] == "SUCCEEDED", fact
            assert fact["result"]["output"] == original_skill
        finally:
            await first.close()
        gateway.session, gateway.blocked, gateway.reconcile = (
            "restarted-session",
            True,
            True,
        )
        if change == "business":
            source.write_text(
                source.read_text() + "\n# changed business implementation\n"
            )
        elif change == "wrapper":
            wrapper.write_text(wrapper.read_text() + "\n# changed editable factory\n")
        second = AdapterHost(factory)
        await second.open()
        try:
            restarted = LocalExecutor(
                cfg, store, second, gateway, objects, lambda: gateway.session
            )
            recovery = gateway.task(
                "UpdateSkill",
                {
                    "targetRef": target,
                    "workspaceSnapshot": frozen,
                    "expectedActivationId": prepared["result"]["activation"][
                        "activationId"
                    ],
                },
                timeout=45,
            )
            gateway.allowed_recovery = [recovery["agentTaskId"]]
            rebuilt = await restarted.execute(recovery)
            if change != "none":
                assert rebuilt["state"] == "STOPPED", rebuilt
                assert rebuilt["error"]["code"] == "ExecutionBlocked"
            else:
                assert rebuilt["state"] == "SUCCEEDED", rebuilt
                assert store.get("run/run-1")["executionMetadata"] == metadata
                gateway.blocked = gateway.reconcile = False
                remaining = gateway.task(
                    "Rollout",
                    {"expectedTargetRef": target, "case": case(input="second")},
                )
                completed = await restarted.execute(remaining)
                assert completed["state"] == "SUCCEEDED", completed
                assert completed["result"]["output"] == original_skill
                # Skill content evolves independently from immutable business code identity.
                (skill / "SKILL.md").write_text(candidate_skill)
                candidate = await snapshot(
                    objects, workspace.root, scan["assets"], "candidate-revision"
                )
                next_target = target | {"revisionId": "candidate-revision"}
                update = gateway.task(
                    "UpdateSkill",
                    {
                        "targetRef": next_target,
                        "workspaceSnapshot": candidate,
                        "expectedActivationId": rebuilt["result"]["activation"][
                            "activationId"
                        ],
                    },
                )
                updated = await restarted.execute(update)
                assert updated["state"] == "SUCCEEDED", updated
                assert store.get("run/run-1")["executionMetadata"] == metadata
                later = gateway.task(
                    "Rollout",
                    {"expectedTargetRef": next_target, "case": case(input="candidate")},
                )
                assert (await restarted.execute(later))["result"][
                    "output"
                ] == candidate_skill
            assert (
                store.get("task/" + original["attempt"]["attemptId"])["reportId"]
                == fact["reportId"]
            )
            assert store.get("run/run-1")["executionMetadata"] == metadata
            assert (skill / "SKILL.md").read_text() == (
                original_skill if change != "none" else candidate_skill
            )
        finally:
            await second.close()

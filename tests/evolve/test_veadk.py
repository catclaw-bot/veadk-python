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

"""Real pinned framework integration with an in-process fixture LLM; no model/network calls."""

import shutil
import time
from pathlib import Path

import pytest

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.skills import load_skill_from_dir
from google.adk.tools.skill_toolset import SkillToolset
from google.genai import types

from veadk.evolve import (
    AdapterExecutionMetadata,
    BuildContext,
    CaseContext,
    CaseInput,
    CaseRef,
    EvolveTargetRef,
)
from veadk.evolve._io import digest
from veadk.evolve.adapters.veadk import VeadkAdapter
from veadk.evolve.trajectory import validate_atif
from veadk.evolve.workspace import Workspace


class FixtureModel(BaseLlm):
    parallel_load: bool = False

    async def generate_content_async(self, llm_request, stream=False):
        responses = [
            part.function_response
            for content in llm_request.contents
            for part in content.parts or []
            if part.function_response is not None
        ]
        if self.parallel_load and not responses:
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id=call_id,
                                name="load_skill",
                                args={"skill_name": "ticket-style"},
                            )
                        )
                        for call_id in ["call_load_1", "call_load_2"]
                    ],
                )
            )
            return
        if not responses:
            part = types.Part(
                function_call=types.FunctionCall(
                    id="call_list", name="list_skills", args={}
                )
            )
        elif responses[-1].name == "list_skills":
            assert "ticket-style" in str(responses[-1].response)
            part = types.Part(
                function_call=types.FunctionCall(
                    id="call_load",
                    name="load_skill",
                    args={"skill_name": "ticket-style"},
                )
            )
        else:
            assert responses[-1].name == "load_skill"
            assert "回复前缀：您好，" in str(responses[-1].response)
            part = types.Part(text="local fixture response")
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


def agent_factory(ctx):
    from veadk import Agent

    skills = [
        load_skill_from_dir(str(ctx.workspace / asset.relative_path))
        for asset in ctx.assets
    ]
    return Agent(
        name="sdk_fixture_agent",
        model=FixtureModel(
            model="sdk-fixture", parallel_load=ctx.adapter_config.get("parallel", False)
        ),
        model_name="sdk-fixture",
        model_provider="openai",
        model_api_base="https://fixture.invalid/v1",
        model_api_key="fixture-key-not-a-credential",
        instruction="Use available Skills.",
        tools=[SkillToolset(skills=skills)],
    )


def metadata_factory(ctx, agent):
    from importlib.metadata import version

    code = digest(Path(__file__).read_bytes())
    return AdapterExecutionMetadata.from_dict(
        {
            "adapter": {"name": "veadk-fixture", "version": "1", "codeDigest": code},
            "framework": {"name": "veadk", "version": version("veadk-python")},
            "agentCodeDigest": code,
            "dependencies": [
                {"name": name, "version": version(name)}
                for name in ("google-adk", "opentelemetry-sdk")
            ],
            "isolation": {
                "caseSession": "fresh",
                "mutableMemory": "local",
                "externalState": "fixture LLM",
            },
            "limitations": [],
        }
    )


@pytest.mark.parametrize(
    "parallel,opt_in", [(False, True), (True, True), (False, False)]
)
@pytest.mark.asyncio
async def test_real_veadk_skill_context_session_cleanup_and_dump_conversion(
    tmp_path, monkeypatch, parallel, opt_in
):
    import httpx
    import requests

    def no_network(*args, **kwargs):
        raise AssertionError("Offline framework test attempted a network request")

    monkeypatch.setattr(requests.sessions.Session, "send", no_network)
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
    for name in ["ENABLE_APMPLUS", "ENABLE_COZELOOP", "ENABLE_TLS"]:
        monkeypatch.setenv(name, "false")
    monkeypatch.setenv("OBSERVABILITY_OPENTELEMETRY_TRACE_CONTENT", str(opt_in).lower())
    root = tmp_path / "runtime"
    with Workspace(root, workspace_id="w", agent_id="a") as workspace:
        shutil.copytree(
            Path(__file__).parent / "fixtures/agent-workspace/skills",
            root / "skills",
            dirs_exist_ok=True,
        )
        assets = workspace.initialize()
        context = BuildContext(
            workspace=root,
            assets=assets,
            target_asset=assets[0],
            adapter_config={"parallel": parallel},
            run_id="r",
            binding_id="b",
            binding_epoch=1,
            target_ref=EvolveTargetRef("a", "SKILL", assets[0].asset_id, "rev"),
            activation_id="act",
            build_generation=1,
            deadline=time.monotonic() + 30,
        )
        adapter = VeadkAdapter(
            agent_factory=agent_factory,
            input_mapper=lambda case: case.data["question"],
            metadata_factory=metadata_factory,
        )
        built = await adapter.build(context)
        case_ref = CaseRef("case", {"datasetId": "d", "versionId": "v"}, "item")
        case_dir = tmp_path / "case"
        case_dir.mkdir()
        fields = {key: getattr(context, key) for key in context.__dataclass_fields__}
        ctx = CaseContext(
            **fields,
            execution_id="attempt-parallel" if parallel else "attempt",
            agent_task_id="task",
            attempt_id="attempt-parallel" if parallel else "attempt",
            phase_record_id=None,
            case_ref=case_ref,
            case_dir=case_dir,
            require_trajectory=True,
        )
        try:
            result = await adapter.run(
                built.agent, CaseInput(case_ref, {"question": "测试 Skill 接入"}), ctx
            )
            assert result.output == "local fixture response"
            sessions = await built.agent.runner.session_service.list_sessions(
                app_name="evolve_agent", user_id="evolve_user"
            )
            assert sessions.sessions == []
            if not opt_in:
                assert not (case_dir / "trace.json").exists()
                assert await adapter.collect_trajectory(ctx, result) is None
                return
            assert (case_dir / "trace.json").exists()
            evidence = await adapter.collect_trajectory(ctx, result)
            assert validate_atif(evidence.path).valid
            import json

            steps = json.loads(evidence.path.read_text())["steps"]
            assert [step["source"] for step in steps] == [
                "user",
                "agent",
                "agent",
                "agent",
            ]
            assert [
                step["tool_calls"][0]["tool_call_id"]
                for step in steps
                if "tool_calls" in step
            ] == (
                ["call_load_1", "call_load_2"]
                if parallel
                else ["call_list", "call_load"]
            )
            if parallel:
                assert any(
                    span["attributes"].get("gen_ai.tool.name") == "(merged tools)"
                    for span in json.loads((case_dir / "trace.json").read_text())
                )
            assert all(
                step["observation"]["results"][0]["source_call_id"]
                == step["tool_calls"][0]["tool_call_id"]
                for step in steps
                if "tool_calls" in step
            )
        finally:
            await adapter.close(built.agent)

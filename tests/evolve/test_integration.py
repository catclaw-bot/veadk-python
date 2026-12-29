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

"""User-visible initialization and real cross-project subprocess integration."""

import copy
import json
import runpy
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import httpx
import pytest

from click.testing import CliRunner

from veadk.cli.cli_evolve import evolve
from veadk.evolve.errors import ConfigurationError, ProtocolError

from .test_protocol_alignment import FIXTURE, envelope
from .test_runtime import config


def project_at(tmp_path, *, src=False):
    project = tmp_path / "original agent with spaces"
    package = project / "src" / "support_demo" if src else project / "support_demo"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "agent.py").write_text(
        "from types import SimpleNamespace\n\ndef create_agent():\n    return SimpleNamespace(tools=None)\n"
    )
    skill = package / "skills" / "support-triage"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: support-triage\ndescription: support triage\n---\noriginal"
    )
    return project, skill


def init_args(tmp_path, *, src=False):
    project, skill = project_at(tmp_path, src=src)
    cfg_file = tmp_path / "given-config.json"
    cfg = config(tmp_path)
    cfg_file.write_text(
        json.dumps(
            {
                "workspaceId": cfg.workspace_id,
                "agentId": cfg.agent_id,
                "framework": "VEADK",
                "uploadLocation": cfg.upload_location.to_dict(),
            }
        )
    )
    output = tmp_path / "generated integration"
    args = [
        "init",
        "--config",
        str(cfg_file),
        "--project-root",
        str(project),
        "--factory",
        "support_demo.agent:create_agent",
        "--skill",
        str(skill),
        "--output",
        str(output),
    ]
    return args, output, project, skill


def invoke(monkeypatch, args):
    result = CliRunner().invoke(evolve, args, standalone_mode=False)
    if result.exception:
        if isinstance(result.exception.__cause__, ConfigurationError):
            raise result.exception.__cause__
        raise AssertionError(result.output) from result.exception
    return result.exit_code


def test_init_generates_isolated_files_without_importing_or_changing_agent(
    tmp_path, monkeypatch
):
    args, output, project, skill = init_args(tmp_path)
    # Initialization must not execute arbitrary business imports or model calls.
    (project / "support_demo/agent.py").write_text(
        "raise RuntimeError('must not import during init')\n"
    )
    before = {
        p.relative_to(project): p.read_bytes()
        for p in project.rglob("*")
        if p.is_file()
    }
    monkeypatch.setenv("VOLCENGINE_SECRET_KEY", "do-not-copy-tenant-secret")
    monkeypatch.setenv("MODEL_AGENT_API_KEY", "do-not-copy-model-secret")
    assert invoke(monkeypatch, args) == 0
    assert {
        "integration.json",
        "runner-config.json",
        "run.py",
        "rsi_factory.py",
        "start.sh",
        "env.example.sh",
        "README.md",
    } <= {p.name for p in output.iterdir()}
    assert (output / "agent-workspace/skills/support-triage/SKILL.md").read_bytes() == (
        skill / "SKILL.md"
    ).read_bytes()
    cfg = json.loads((output / "runner-config.json").read_text())
    assert cfg["workspacePath"] == "./agent-workspace"
    assert cfg["framework"] == "VEADK"
    spec = json.loads((output / "integration.json").read_text())
    assert spec["schemaVersion"] == 2
    assert spec["factory"] == "support_demo.agent:create_agent"
    assert spec["factoryFile"] == "rsi_factory.py"
    assert before == {
        p.relative_to(project): p.read_bytes()
        for p in project.rglob("*")
        if p.is_file()
    }
    assert not (output / "agent-workspace/.rsi").exists()
    for file in output.rglob("*"):
        if file.is_file():
            assert b"do-not-copy-tenant-secret" not in file.read_bytes()
            assert b"do-not-copy-model-secret" not in file.read_bytes()
    (output / "runner-config.json").write_text("user change")
    with pytest.raises(ConfigurationError):
        invoke(monkeypatch, args)
    assert (output / "runner-config.json").read_text() == "user change"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("tools", ["existing", "none"])
@pytest.mark.parametrize("skill_names", [(), ("candidate-one", "candidate-two")])
@pytest.mark.asyncio
async def test_generated_factory_calls_original_without_skill_args_and_replaces_only_skill_tools(
    tmp_path, monkeypatch, asynchronous, tools, skill_names
):
    from google.adk.skills import load_skill_from_dir
    from google.adk.tools.skill_toolset import SkillToolset

    args, output, _, original_skill = init_args(tmp_path)
    assert invoke(monkeypatch, args) == 0
    original_toolset = SkillToolset(skills=[load_skill_from_dir(original_skill)])
    ordinary_tool = object()
    agent = SimpleNamespace(
        tools=[ordinary_tool, original_toolset] if tools == "existing" else None
    )
    calls = []

    def original_factory():
        calls.append("called")
        return agent

    async def async_original_factory():
        return original_factory()

    module = ModuleType("support_demo.agent")
    module.create_agent = async_original_factory if asynchronous else original_factory
    monkeypatch.setitem(sys.modules, "support_demo.agent", module)
    frozen_skills = []
    for name in skill_names:
        skill = tmp_path / "frozen" / name
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: frozen\n---\n{name}"
        )
        frozen_skills.append(str(skill))
    wrapper = runpy.run_path(str(output / "rsi_factory.py"))["create_agent"]
    assert await wrapper(skill_dirs=frozen_skills) is agent
    assert calls == ["called"]
    assert agent.tools[:-1] == ([ordinary_tool] if tools == "existing" else [])
    toolset = agent.tools[-1]
    assert isinstance(toolset, SkillToolset)
    assert toolset is not original_toolset
    assert {skill.name: skill.instructions for skill in toolset.skills} == {
        name: name for name in skill_names
    }


@pytest.mark.parametrize("src", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_generated_launcher_works_from_unrelated_cwd_and_spawns_with_snapshot_skills(
    tmp_path, monkeypatch, src, legacy
):
    args, output, project, _ = init_args(tmp_path, src=src)
    assert invoke(monkeypatch, args) == 0
    # A business module of the same name must never shadow the integration wrapper.
    (project / "rsi_factory.py").write_text(
        "raise AssertionError('wrong rsi_factory loaded')\n"
    )
    if legacy:
        package = project / "src/support_demo" if src else project / "support_demo"
        (package / "agent.py").write_text(
            "def create_agent(*, skill_dirs):\n    return [str(path) for path in skill_dirs]\n"
        )
        spec = json.loads((output / "integration.json").read_text())
        spec["schemaVersion"] = 1
        del spec["factoryFile"]
        (output / "integration.json").write_text(json.dumps(spec))
        (output / "rsi_factory.py").unlink()
    else:
        wrapper = output / "rsi_factory.py"
        wrapper.write_text(
            wrapper.read_text()
            + """
generated_factory = create_agent
async def create_agent(*, skill_dirs):
    agent = await generated_factory(skill_dirs=skill_dirs)
    agent.wrapper_reviewed = True
    return agent
"""
        )
    # Use real spawn with installed framework; no network or model invocation.
    probe = output / "probe.py"
    probe.write_text("""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from veadk.evolve.integration import load_integration
from veadk.evolve.adapters.host import AdapterHost

async def check():
    config, factory = load_integration(Path(__file__).with_name('integration.json'))
    assert config.workspace_path == Path(__file__).parent / 'agent-workspace'
    host = AdapterHost(factory)
    try:
        capabilities = await host.open()
        assert capabilities.supports_skill_update
    finally:
        await host.close(grace=3)
    adapter = factory()
    snapshot = Path(__file__).parent / 'frozen'
    skill = snapshot / 'skills/new'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('---\\nname: new\\ndescription: candidate\\n---\\nfrozen content')
    ctx = SimpleNamespace(workspace=snapshot, assets=[SimpleNamespace(type='SKILL', relative_path='skills/new')])
    agent = await adapter.agent_factory(ctx)
    if json.loads(Path(__file__).with_name('integration.json').read_text())['schemaVersion'] == 1:
        assert agent == [str(skill)]
    else:
        assert agent.wrapper_reviewed
        assert len(agent.tools) == 1
        assert [(s.name, s.instructions) for s in agent.tools[0].skills] == [('new', 'frozen content')]

if __name__ == '__main__':
    asyncio.run(check())
""")
    result = subprocess.run(
        [sys.executable, str(probe)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("invalid", ["version", "missing-field", "outside-file"])
def test_load_integration_rejects_invalid_factory_spec_without_importing_business_code(
    tmp_path, monkeypatch, invalid
):
    from veadk.evolve.integration import load_integration

    args, output, project, _ = init_args(tmp_path)
    (project / "support_demo/agent.py").write_text(
        "raise AssertionError('must not import')\n"
    )
    assert invoke(monkeypatch, args) == 0
    spec_file = output / "integration.json"
    spec = json.loads(spec_file.read_text())
    if invalid == "version":
        spec["schemaVersion"] = 3
    elif invalid == "missing-field":
        del spec["factoryFile"]
    else:
        spec["factoryFile"] = "../agent.py"
    spec_file.write_text(json.dumps(spec))
    with pytest.raises(ConfigurationError):
        load_integration(spec_file)


@pytest.mark.parametrize("invalid", ["inside", "symlink", "private"])
def test_init_rejects_unsafe_paths_before_writing(tmp_path, monkeypatch, invalid):
    args, output, project, skill = init_args(tmp_path)
    if invalid == "inside":
        args[-1] = str(project / "integration")
    elif invalid == "symlink":
        (skill / "linked.txt").symlink_to(project / "support_demo/agent.py")
    else:
        (skill / ".env").write_text("MODEL_AGENT_API_KEY=private")
    with pytest.raises(ConfigurationError):
        invoke(monkeypatch, args)
    assert not output.exists()
    assert not (project / "integration").exists()


@pytest.mark.parametrize("invalid", [None, "identity", "framework"])
@pytest.mark.asyncio
async def test_online_init_uses_signed_get_local_without_dummy_upload_location(
    tmp_path, invalid
):
    from veadk.evolve.config import GatewayConfig
    from veadk.evolve.gateway import EvolveClient
    from veadk.evolve.integration import fetch_runner_config

    seen = []

    def respond(request):
        seen.append(request)
        value = copy.deepcopy(FIXTURE["agent"])
        value["Agent"]["Framework"] = "VEADK" if invalid == "framework" else "Veadk"
        if invalid == "identity":
            value["Agent"]["AgentId"] = "another-agent"
        return httpx.Response(200, json=envelope(value))

    cfg = GatewayConfig(workspace_id="w")
    http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client = EvolveClient(
        cfg, http_client=http, credentials_provider=lambda: ("ak", "sk", "token")
    )
    try:
        if invalid:
            with pytest.raises(ProtocolError):
                await fetch_runner_config(cfg, "a", client=client)
        else:
            result = await fetch_runner_config(cfg, "a", client=client)
            assert result.framework == "VEADK"
            assert (
                result.upload_location.bucket
                == FIXTURE["agent"]["Agent"]["UploadLocation"]["Bucket"]
            )
        assert len(seen) == 1
        assert dict(seen[0].url.params) == {
            "Action": "GetLocalEvalAgent",
            "Version": "2026-10-30",
        }
        assert json.loads(seen[0].content) == {"WorkspaceId": "w", "AgentId": "a"}
        assert "Authorization" in seen[0].headers
    finally:
        await http.aclose()


def test_integration_is_portable_and_never_includes_secrets_or_runtime(
    tmp_path, monkeypatch
):
    from veadk.evolve.integration import load_integration

    args, output, project, _ = init_args(tmp_path)
    (project / ".env").write_text("secret-tenant-and-model")
    (project / ".rsi").mkdir()
    (project / ".rsi/token").write_text("runtime-session-secret")
    monkeypatch.setenv("VOLCENGINE_SECRET_KEY", "secret-tenant-and-model")
    assert invoke(monkeypatch, args) == 0
    files = [p for p in output.rglob("*") if p.is_file()]
    names = {p.relative_to(output).as_posix() for p in files}
    assert "env.sh" not in names
    assert not any(
        ".rsi" in name or ".env" in name or ".venv" in name for name in names
    )
    assert all(b"secret-tenant-and-model" not in p.read_bytes() for p in files)
    relocated = tmp_path / "relocated integration"
    shutil.move(output, relocated)
    cfg, _ = load_integration(relocated / "integration.json")
    assert cfg.workspace_path == relocated / "agent-workspace"
    result = subprocess.run(
        ["sh", "-n", str(relocated / "start.sh")], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("invalid", ["duplicate-skill", "bad-factory"])
def test_invalid_package_never_publishes_partial_output(tmp_path, monkeypatch, invalid):
    args, output, _, skill = init_args(tmp_path)
    if invalid == "duplicate-skill":
        args += ["--skill", str(skill)]
    else:
        args[args.index("--factory") + 1] = "package:outer.inner"
    with pytest.raises(ConfigurationError):
        invoke(monkeypatch, args)
    assert not output.exists()


def test_custom_adapter_and_relocated_project_import_in_real_spawn(
    tmp_path, monkeypatch
):
    import shutil

    args, output, project, _ = init_args(tmp_path, src=True)
    given = tmp_path / "given-config.json"
    value = json.loads(given.read_text())
    value["framework"] = "CUSTOM"
    given.write_text(json.dumps(value))
    (project / "src/support_demo/agent.py").write_text("""
from veadk.evolve import BaseAgentAdapter
from veadk.evolve.models import AdapterCapabilities
class Adapter(BaseAgentAdapter):
    def capabilities(self):
        return AdapterCapabilities(True, True, True, False, 1)
def create_agent():
    return Adapter()
""")
    assert invoke(monkeypatch, args) == 0
    generated = (output / "rsi_factory.py").read_text()
    assert "def create_adapter():" in generated
    assert "google.adk" not in generated
    new_project = tmp_path / "relocated original"
    shutil.move(project, new_project)
    monkeypatch.setenv("EVOLVE_PROJECT_ROOT", str(new_project))
    probe = tmp_path / "probe_custom.py"
    probe.write_text("""
import asyncio, sys
from veadk.evolve.integration import load_integration
from veadk.evolve.adapters.host import AdapterHost
async def check():
    _, factory = load_integration(sys.argv[1])
    host = AdapterHost(factory)
    try:
        assert (await host.open()).supports_skill_update
    finally:
        await host.close(grace=3)
if __name__ == '__main__':
    asyncio.run(check())
""")
    result = subprocess.run(
        [sys.executable, str(probe), str(output / "integration.json")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
async def test_cli_run_integration_uses_generated_config_and_preserves_old_adapter_entry(
    tmp_path, monkeypatch
):
    # Initialization itself is synchronous/offline; only the Runner boundary is replaced here.
    args, output, _, _ = init_args(tmp_path)
    assert invoke(monkeypatch, args) == 0
    seen = []

    class FakeRunner:
        def __init__(self, config, factory, **kwargs):
            seen.append((config, factory))

        def run(self):
            seen.append("run")

    monkeypatch.setattr("veadk.evolve.runtime.EvolveRunner", FakeRunner)
    assert (
        invoke(monkeypatch, ["run", "--integration", str(output / "integration.json")])
        == 0
    )
    assert seen[0][0].workspace_path == output / "agent-workspace"
    assert seen[1] == "run"
    assert (
        invoke(
            monkeypatch,
            [
                "run",
                "--adapter",
                f"{__package__}.helpers:adapter_factory",
                "--config",
                str(tmp_path / "given-config.json"),
            ],
        )
        == 0
    )
    from .helpers import adapter_factory

    assert seen[2][1] is adapter_factory
    assert seen[3] == "run"


def test_generated_veadk_wrapper_builds_and_executes_frozen_skill_in_real_spawn(
    tmp_path, monkeypatch
):
    args, output, project, _ = init_args(tmp_path)
    (project / "support_demo/agent.py").write_text("""
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from veadk import Agent
class LocalModel(BaseLlm):
    async def generate_content_async(self, llm_request, stream=False):
        responses = [part.function_response for content in llm_request.contents for part in content.parts
                     if part.function_response]
        if not responses:
            part = types.Part(function_call=types.FunctionCall(
                id='load_candidate', name='load_skill', args={'skill_name': 'candidate'}))
        else:
            assert responses[-1].name == 'load_skill'
            assert 'frozen-candidate-skill' in str(responses[-1].response), 'Must load frozen snapshot'
            assert 'support-triage' not in str(responses[-1].response), 'Must not load original Skill'
            part = types.Part(text='frozen-candidate-skill')
        yield LlmResponse(content=types.Content(role='model', parts=[part]))
async def create_agent():
    return Agent(name='integration_fixture', model=LocalModel(model='fixture'),
                 model_name='fixture', model_provider='openai', model_api_base='https://fixture.invalid/v1',
                 model_api_key='not-a-secret', instruction='Reply to customer support questions.')
""")
    assert invoke(monkeypatch, args) == 0
    probe = tmp_path / "probe_build.py"
    probe.write_text("""
import asyncio, sys, time
from pathlib import Path
from veadk.evolve import BuildContext, CaseContext, CaseInput, CaseRef, EvolveTargetRef
from veadk.evolve.integration import load_integration
from veadk.evolve.adapters.host import AdapterHost
from veadk.evolve.workspace import Workspace
async def check():
    config, factory = load_integration(sys.argv[1])
    frozen = Path(sys.argv[1]).parent / 'frozen'
    with Workspace(frozen, workspace_id='w', agent_id='a') as workspace:
        skill = frozen / 'skills/candidate'
        skill.mkdir()
        (skill / 'SKILL.md').write_text('---\\nname: candidate\\ndescription: frozen skill\\n---\\nfrozen-candidate-skill')
        assets = workspace.initialize()
        ctx = BuildContext(workspace=frozen, assets=assets, target_asset=assets[0], adapter_config={},
            run_id='r', binding_id='b', binding_epoch=1, target_ref=EvolveTargetRef('a','SKILL',assets[0].asset_id,'rev'),
            activation_id='act', build_generation=1, deadline=time.monotonic()+30)
        case_ref = CaseRef('case', {'datasetId':'d','versionId':'v'}, 'item')
        case_dir = frozen / '.rsi/case'
        case_dir.mkdir()
        context = CaseContext(**{k:getattr(ctx,k) for k in ctx.__dataclass_fields__},
            execution_id='execution',agent_task_id='task',attempt_id='attempt',phase_record_id=None,
            case_ref=case_ref,case_dir=case_dir,require_trajectory=True)
        host = AdapterHost(factory)
        try:
            await host.open()
            metadata = await host.call('build', ctx)
            assert len(metadata.values['agentCodeDigest']) == 64
            assert len(metadata.values['adapter']['codeDigest']) == 64
            result = await host.call('run', CaseInput(case_ref, {'input':'hello'}), context)
            assert result.output == 'frozen-candidate-skill'
            trajectory, _ = await host.call('collect', context, result)
            assert trajectory is not None and trajectory.path.is_file()
            assert (await host.call('close_agent')) == {'instancePresence':'ABSENT'}
        finally:
            await host.close(grace=3)
if __name__ == '__main__':
    asyncio.run(check())
""")
    for name in ["ENABLE_APMPLUS", "ENABLE_COZELOOP", "ENABLE_TLS"]:
        monkeypatch.setenv(name, "false")
    monkeypatch.setenv("OBSERVABILITY_OPENTELEMETRY_TRACE_CONTENT", "true")
    result = subprocess.run(
        [sys.executable, str(probe), str(output / "integration.json")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr

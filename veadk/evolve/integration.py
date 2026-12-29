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

"""Generate a separate Runner project; never import or modify business code at init time."""

import importlib
import inspect
import os
import re
import runpy
import shlex
import shutil
import sys
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path

from ._io import (
    atomic_write,
    checked_file,
    json_bytes,
    nonempty,
    safe_path,
    strict_json,
)
from ._support import require_runtime
from ._version import SDK_VERSION
from .code_identity import RecoveryIdentity, code_files
from .config import GatewayConfig, RunnerConfig, UploadLocation
from .errors import ConfigurationError, ProtocolError
from .gateway import EvolveClient
from .models import AdapterExecutionMetadata

MAX_PACKAGE_BYTES = 64 * 1024**2


def _entrypoint(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", value
    ):
        raise ConfigurationError("factory must be module:top_level_factory")
    return value.split(":")


def _factory_source(framework, entrypoint):
    module, name = _entrypoint(entrypoint)
    original = f"from {module} import {name} as original_factory\n"
    if framework == "CUSTOM":
        return (
            '"""Review this factory before starting; CUSTOM must return an AgentAdapter."""\n\n'
            + original
            + '\n\ndef create_adapter():\n    """Build the existing custom Adapter."""\n'
            "    return original_factory()\n"
        )
    return (
        '"""Review Skill injection here before starting; the original project is unchanged."""\n\n'
        "import inspect\nfrom pathlib import Path\n\n"
        "from google.adk.skills import load_skill_from_dir\n"
        "from google.adk.tools.skill_toolset import SkillToolset\n"
        + original
        + "\n\nasync def create_agent(*, skill_dirs):\n"
        '    """Build a fresh Agent with the Skill directories from the current frozen snapshot."""\n'
        "    agent = original_factory()\n"
        "    if inspect.isawaitable(agent):\n        agent = await agent\n"
        "    skills = [load_skill_from_dir(Path(path)) for path in skill_dirs]\n"
        "    other_tools = [\n"
        "        tool for tool in (agent.tools or [])\n"
        "        if not isinstance(tool, SkillToolset)\n"
        "    ]\n"
        "    agent.tools = other_tools + [SkillToolset(skills=skills)]\n"
        "    return agent\n"
    )


async def fetch_runner_config(
    connection: GatewayConfig,
    agent_id: str,
    *,
    credentials_provider=None,
    client=None,
):
    nonempty(agent_id, "agent_id")
    gateway = (
        client
        if client is not None
        else EvolveClient(connection, credentials_provider=credentials_provider)
    )
    try:
        response = await gateway.call("GetLocalEvalAgent", agentId=agent_id)
        agent = response.get("agent")
        if not isinstance(agent, dict) or agent.get("agentId") != agent_id:
            raise ProtocolError("LocalAgentIdentityMismatch")
        return RunnerConfig(
            **asdict(connection),
            agent_id=agent_id,
            framework=agent.get("framework"),
            upload_location=UploadLocation.from_dict(agent.get("uploadLocation")),
        )
    finally:
        if client is None:
            await gateway.close()


def validate_destination(output, project_root):
    project = Path(project_root).expanduser().resolve(strict=True)
    destination = Path(output).expanduser().resolve()
    if not project.is_dir():
        raise ConfigurationError("project-root must be an existing directory")
    if destination == project or project in destination.parents:
        raise ConfigurationError("output must be outside the original Agent project")
    if destination.exists() or Path(output).expanduser().is_symlink():
        raise ConfigurationError("output already exists; choose a new directory")
    return destination, project


def _skill_files(skills):
    result = {}
    names = set()
    total = 0
    for source in skills:
        source = Path(source).expanduser().absolute()
        if (
            source.is_symlink()
            or not source.is_dir()
            or not (source / "SKILL.md").is_file()
        ):
            raise ConfigurationError(
                "--skill must be a package directory containing SKILL.md"
            )
        if source.name in names or source.name.startswith("."):
            raise ConfigurationError(
                "Skill package names must be distinct and non-hidden"
            )
        names.add(source.name)
        for directory, dirs, files in os.walk(source, followlinks=False):
            for name in dirs + files:
                path = Path(directory) / name
                if (
                    path.is_symlink()
                    or name.startswith(".")
                    or name in {"__pycache__", "credentials.json"}
                ):
                    raise ConfigurationError(
                        "Skill packages must not contain symlinks or private/runtime files"
                    )
            for name in sorted(files):
                path = Path(directory) / name
                relative = path.relative_to(source).as_posix()
                key = safe_path(
                    "agent-workspace/skills/" + source.name + "/" + relative
                )
                data = checked_file(path, limit=8 * 1024**2, root=source)
                total += len(data)
                if total > MAX_PACKAGE_BYTES or len(result) >= 4096:
                    raise ConfigurationError("Skill package limit exceeded")
                result[key] = data
    return result


def initialize(
    config: RunnerConfig,
    *,
    project_root,
    factory,
    output,
    skills=(),
    input_field="input",
    recovery_code_paths=(),
):
    """Publish an independent integration directory without importing the Agent."""
    destination, project = validate_destination(output, project_root)
    _entrypoint(factory)
    nonempty(input_field, "input_field")
    if recovery_code_paths:
        if config.framework != "VEADK":
            raise ConfigurationError("RecoveryCodePathsRequireVeadkIntegration")
        code_files(project, recovery_code_paths)
    payload = _skill_files(skills)
    values = asdict(config)
    values["upload_location"] = config.upload_location.to_dict()
    values["workspace_path"] = "./agent-workspace"
    values = {
        re.sub(r"_([a-z])", lambda match: match[1].upper(), key): value
        for key, value in values.items()
    }
    spec = {
        "schemaVersion": 2,
        "projectRoot": str(project),
        "factory": factory,
        "factoryFile": "rsi_factory.py",
        "inputField": input_field,
        "runnerConfig": "runner-config.json",
    }
    if recovery_code_paths:
        spec["recoveryCodePaths"] = sorted(set(recovery_code_paths))
    payload.update(
        {
            "runner-config.json": json_bytes(values),
            "integration.json": json_bytes(spec),
            "rsi_factory.py": _factory_source(config.framework, factory).encode(),
            "run.py": (
                "from pathlib import Path\nfrom veadk.evolve.integration import run_integration\n\n"
                "if __name__ == '__main__':\n"
                "    run_integration(Path(__file__).with_name('integration.json'))\n"
            ).encode(),
            "start.sh": (
                '#!/bin/sh\nset -eu\ncd -- "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"\n'
                "if [ -f ./env.sh ]; then . ./env.sh; fi\n"
                f"default_python={shlex.quote(sys.executable)}\n"
                "if [ -x ./.venv/bin/python ]; then default_python=./.venv/bin/python; fi\n"
                'exec "${EVOLVE_PYTHON:-$default_python}" ./run.py\n'
            ).encode(),
            "env.example.sh": (
                "# Optional: copy to env.sh (chmod 600) or export in your terminal.\n"
                "# Use the Python environment containing both the SDK and original Agent dependencies.\n"
                "# export EVOLVE_PYTHON=/path/to/original-agent/.venv/bin/python\n"
                "# export EVOLVE_PROJECT_ROOT=/path/to/original-agent\n"
                "# export VOLCENGINE_ACCESS_KEY=...\n# export VOLCENGINE_SECRET_KEY=...\n"
                "# export VOLCENGINE_SESSION_TOKEN=...\n"
                "# Or set VOLCENGINE_CREDENTIALS_FILE to a local rotating file.\n"
                "# For BytePlus: use BYTEPLUS_ACCESS_KEY, BYTEPLUS_SECRET_KEY and optional\n"
                "# BYTEPLUS_SESSION_TOKEN, or set BYTEPLUS_CREDENTIALS_FILE to a rotating file.\n"
                "# Opt in only if approved for trace evidence: OBSERVABILITY_OPENTELEMETRY_TRACE_CONTENT=true\n"
                "# Model configuration follows your original Agent; no keys are generated here.\n"
            ).encode(),
            ".gitignore": b"env.sh\n.venv/\n__pycache__/\nagent-workspace/.rsi/\n",
            "README.md": (
                "# VeADK Evolve integration\n\n"
                "1. Install `veadk-python[evolve]` and the Agent dependencies in the same Python 3.12 environment.\n"
                "2. Review `rsi_factory.py`. The VeADK factory creates a fresh Agent and injects frozen Skills "
                "into its root tool list; customize nested agents there. CUSTOM factories return an Adapter.\n"
                "3. Provide tenant credentials and the Agent's model configuration at runtime. "
                "See `env.example.sh`; never share a populated `env.sh`.\n"
                "4. Run `veadk evolve run --integration integration.json` or `sh ./start.sh`. "
                "The script uses `EVOLVE_PYTHON`, a local `.venv`, or the interpreter used for initialization.\n"
                "5. Wait for platform readiness and source sync before creating an optimization task.\n\n"
                "Only explicitly selected Skills are copied. Edit the source copy in `agent-workspace` "
                "for future runs; this does not edit the original Agent project. "
                "Use `EVOLVE_PROJECT_ROOT` to relocate the business project. "
                "Retain `.rsi` for recovery and change code or dependencies only between runs. "
                "Trace content capture requires explicit opt-in and approval for upload.\n"
            ).encode(),
        }
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise ConfigurationError("output already exists") from exc
    try:
        for name, data in payload.items():
            atomic_write(destination / name, data, overwrite=False)
        (destination / "start.sh").chmod(0o700)
    except BaseException:
        shutil.rmtree(destination)
        raise
    return destination


def load_integration(path):
    """Resolve generated paths relative to the package, independent of the caller's cwd."""
    path = Path(path).expanduser().resolve(strict=True)
    spec = strict_json(checked_file(path, limit=64 * 1024))
    fields = {"schemaVersion", "projectRoot", "factory", "inputField", "runnerConfig"}
    if (
        not isinstance(spec, dict)
        or type(spec.get("schemaVersion")) is not int
        or spec["schemaVersion"] not in (1, 2)
    ):
        raise ConfigurationError("Invalid integration.json")
    required = fields | ({"factoryFile"} if spec["schemaVersion"] == 2 else set())
    if not required <= spec.keys() or spec.keys() - required - {"recoveryCodePaths"}:
        raise ConfigurationError("Invalid integration.json")
    factory_path = None
    if spec["schemaVersion"] == 2:
        if spec["factoryFile"] != "rsi_factory.py":
            raise ConfigurationError("factoryFile must be rsi_factory.py")
        factory_path = path.parent / spec["factoryFile"]
        checked_file(factory_path, limit=64 * 1024, root=path.parent)
    _entrypoint(spec["factory"])
    nonempty(spec["inputField"], "inputField")
    if spec["runnerConfig"] != "runner-config.json":
        raise ConfigurationError("runnerConfig must be runner-config.json")
    project = (
        Path(os.environ.get("EVOLVE_PROJECT_ROOT", spec["projectRoot"]))
        .expanduser()
        .resolve(strict=True)
    )
    if not project.is_dir():
        raise ConfigurationError("projectRoot must be an existing directory")
    cfg_path = path.parent / spec["runnerConfig"]
    values = strict_json(checked_file(cfg_path, limit=64 * 1024))
    if not isinstance(values, dict):
        raise ConfigurationError("Invalid Runner config")
    workspace = Path(values.get("workspacePath", "./agent-workspace")).expanduser()
    config = RunnerConfig.from_file(
        cfg_path,
        apply_env=False,
        workspace_path=workspace
        if workspace.is_absolute()
        else path.parent / workspace,
    )
    if "recoveryCodePaths" in spec:
        if config.framework != "VEADK":
            raise ConfigurationError("RecoveryCodePathsRequireVeadkIntegration")
        code_files(project, spec["recoveryCodePaths"])
    factory = partial(
        _create_adapter,
        project_root=str(project),
        entrypoint=spec["factory"],
        framework=config.framework,
        input_field=spec["inputField"],
        factory_path=str(factory_path) if factory_path else None,
        recovery_code_paths=spec.get("recoveryCodePaths"),
        workspace_path=str(config.workspace_path),
    )
    return config, factory


def run_integration(path, *, credentials_provider=None):
    from .runtime import EvolveRunner

    require_runtime()
    config, factory = load_integration(path)
    EvolveRunner(config, factory, credentials_provider=credentials_provider).run()


def _create_adapter(
    *,
    project_root,
    entrypoint,
    framework,
    input_field,
    factory_path=None,
    recovery_code_paths=None,
    workspace_path=None,
):
    # Executed inside AdapterHost's spawned process. Do not depend on parent sys.path or cwd.
    project = Path(project_root)
    roots = [project / "src", project] if (project / "src").is_dir() else [project]
    sys.path[:0] = [str(root) for root in roots]
    sys.dont_write_bytecode = True
    os.chdir(project)
    module, name = _entrypoint(entrypoint)
    identity = (
        RecoveryIdentity(
            project,
            recovery_code_paths,
            entrypoint,
            wrapper_path=factory_path,
            workspace_path=workspace_path,
        )
        if framework == "VEADK"
        else None
    )
    if identity and any(
        ".".join(module.split(".")[:i]) in sys.modules
        for i in range(1, len(module.split(".")) + 1)
    ):
        raise ConfigurationError("RecoveryFactoryAlreadyImported")
    if identity:
        identity.install_import_guard()
    if factory_path is None:
        # Schema 1 packages keep their original skill_dirs-aware factory contract.
        factory = getattr(importlib.import_module(module), name)
    else:
        # Load this package's editable wrapper, regardless of same-named business modules.
        name = "create_adapter" if framework == "CUSTOM" else "create_agent"
        factory = (
            identity.load_wrapper_factory(name)
            if identity
            else runpy.run_path(factory_path).get(name)
        )
    if not callable(factory):
        raise ConfigurationError("Agent factory must be callable")
    if identity and Path(inspect.getsourcefile(factory) or "").resolve() != (
        Path(factory_path) if factory_path else identity.factory_path
    ):
        raise ConfigurationError("RecoveryFactorySourceMismatch")
    if framework == "CUSTOM":
        return factory()
    from .adapters.veadk import VeadkAdapter

    async def agent_factory(ctx):
        if identity:
            identity.verify(ctx.workspace)
        skills = [
            ctx.workspace / item.relative_path
            for item in ctx.assets
            if item.type == "SKILL"
        ]
        result = factory(skill_dirs=skills)
        result = await result if inspect.isawaitable(result) else result
        # Post-build verification runs in metadata_factory, inside VeadkAdapter's
        # managed Runner cleanup boundary, after ownership of the new Agent is established.
        return result

    def metadata_factory(ctx, agent):
        if identity:
            identity.verify(ctx.workspace if ctx is not None else None)
        return AdapterExecutionMetadata.from_dict(
            {
                "adapter": {
                    "name": "sdk-veadk-integration",
                    "version": SDK_VERSION,
                    **({"codeDigest": identity.adapter_digest} if identity else {}),
                },
                **({"agentCodeDigest": identity.agent_digest} if identity else {}),
                "framework": {"name": "veadk", "version": version("veadk-python")},
                "dependencies": identity.dependencies
                if identity
                else [
                    {"name": name, "version": version(name)}
                    for name in ("google-adk", "opentelemetry-sdk")
                ],
                "isolation": {
                    "caseSession": "one veADK session per attempt",
                    "mutableMemory": "session-local",
                    "externalState": "owned by the original Agent",
                },
                "limitations": [
                    "Python project code is automatically discovered; external state remains owned by the Agent"
                    if recovery_code_paths is None
                    else "Recovery code scope is explicitly declared; external state remains owned by the Agent"
                ]
                if identity
                else [
                    "Generic integration cannot fingerprint all business code and external state"
                ],
            }
        )

    def input_mapper(case):
        value = case.data.get(input_field)
        if not isinstance(value, str):
            raise ConfigurationError("Configured inputField must contain a string")
        return value

    return VeadkAdapter(
        agent_factory=agent_factory,
        input_mapper=input_mapper,
        metadata_factory=metadata_factory,
    )

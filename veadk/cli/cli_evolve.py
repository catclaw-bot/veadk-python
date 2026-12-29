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

import asyncio
import importlib
import json
import re
import sys
from functools import wraps
from pathlib import Path

import click


def _command(function):
    """Check support on execution, not when Click loads help or other commands."""

    @wraps(function)
    def invoke(*args, **kwargs):
        if sys.version_info[:2] != (3, 12) or sys.platform not in {"darwin", "linux"}:
            raise click.ClickException("Evolve requires Python 3.12 on macOS or Linux.")
        from veadk.evolve.errors import EvolveError

        try:
            return function(*args, **kwargs)
        except EvolveError as exc:
            raise click.ClickException(str(exc)) from exc
        except FileNotFoundError as exc:
            raise click.ClickException(
                "A required local file or directory does not exist."
            ) from exc
        except PermissionError as exc:
            raise click.ClickException(
                "Permission denied for a local file or directory."
            ) from exc

    return invoke


@click.group()
def evolve():
    """Connect a local Agent to AgentKit Skill optimization."""


@evolve.command("init")
@click.option(
    "--project-root", type=click.Path(path_type=Path, file_okay=False), required=True
)
@click.option(
    "--factory", required=True, help="Agent or CUSTOM Adapter factory: module:factory."
)
@click.option(
    "--output",
    type=click.Path(path_type=Path, file_okay=False),
    default="./rsi-integration",
    show_default=True,
)
@click.option(
    "--skill", type=click.Path(path_type=Path, file_okay=False), multiple=True
)
@click.option("--recovery-code-path", multiple=True)
@click.option(
    "--input-field",
    default="input",
    show_default=True,
    help="Fallback column for legacy tasks.",
)
@click.option(
    "--config",
    type=click.Path(path_type=Path, dir_okay=False),
    help="Offline RunnerConfig file.",
)
@click.option("--workspace-id")
@click.option("--agent-id")
@click.option("--endpoint", help="Trusted AgentKit HTTPS origin.")
@click.option("--region", help="AgentKit signing region.")
@click.option("--service", help="AgentKit signing service.")
@_command
def init(
    project_root,
    factory,
    output,
    skill,
    recovery_code_path,
    input_field,
    config,
    workspace_id,
    agent_id,
    endpoint,
    region,
    service,
):
    """Generate an independent integration directory without importing the Agent."""
    from veadk.evolve.config import GatewayConfig, RunnerConfig
    from veadk.evolve.integration import (
        fetch_runner_config,
        initialize,
        validate_destination,
    )

    if config is not None:
        if any(
            value is not None
            for value in (workspace_id, agent_id, endpoint, region, service)
        ):
            raise click.UsageError("--config cannot be combined with online options.")
    elif not workspace_id or not agent_id:
        raise click.UsageError(
            "Specify --workspace-id and --agent-id, or use --config."
        )

    validate_destination(output, project_root)
    if config is not None:
        runner_config = RunnerConfig.from_file(config, apply_env=False)
    else:
        overrides = {
            key: value
            for key, value in {
                "endpoint": endpoint,
                "region": region,
                "gateway_service": service,
            }.items()
            if value is not None
        }
        runner_config = asyncio.run(
            fetch_runner_config(
                GatewayConfig(workspace_id=workspace_id, **overrides), agent_id
            )
        )
    generated = initialize(
        runner_config,
        project_root=project_root,
        factory=factory,
        output=output,
        skills=skill,
        input_field=input_field,
        recovery_code_paths=recovery_code_path,
    )
    click.echo(json.dumps({"integration": str(generated), "connected": False}))


@evolve.command("run")
@click.option("--integration", type=click.Path(path_type=Path, dir_okay=False))
@click.option("--adapter", help="Custom Adapter factory: module:factory.")
@click.option("--config", type=click.Path(path_type=Path, dir_okay=False))
@_command
def run(integration, adapter, config):
    """Run and monitor the local Agent until interrupted."""
    if (integration is None) == (adapter is None) or (
        integration is not None and config is not None
    ):
        raise click.UsageError(
            "Use --integration, or --adapter with optional --config."
        )

    from veadk.evolve._support import require_runtime
    from veadk.evolve.config import RunnerConfig
    from veadk.evolve.integration import run_integration
    from veadk.evolve.runtime import EvolveRunner

    require_runtime()
    if integration is not None:
        run_integration(integration)
        return
    if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", adapter):
        raise click.UsageError("--adapter must be module:factory.")
    runner_config = (
        RunnerConfig.from_file(config)
        if config is not None
        else RunnerConfig.from_env()
    )
    module, name = adapter.split(":")
    try:
        factory = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        raise click.ClickException(
            "Cannot import the specified Adapter factory."
        ) from None
    if not callable(factory):
        raise click.ClickException("The specified Adapter factory is not callable.")
    EvolveRunner(runner_config, factory).run()


@evolve.command("workspace-init")
@click.option("--workspace-id", required=True)
@click.option("--agent-id", required=True)
@click.option(
    "--path",
    type=click.Path(path_type=Path, file_okay=False),
    default="./agent-workspace",
    show_default=True,
)
@_command
def workspace_init(workspace_id, agent_id, path):
    """Initialize and inspect a workspace without connecting to the platform."""
    from veadk.evolve.workspace import Workspace

    with Workspace(path, workspace_id=workspace_id, agent_id=agent_id) as workspace:
        click.echo(
            json.dumps(
                {
                    "workspace": str(workspace.root),
                    "assets": len(workspace.scan()["assets"]),
                    "connected": False,
                }
            )
        )


@evolve.command("convert")
@click.argument("source", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option(
    "--output", type=click.Path(path_type=Path, dir_okay=False), required=True
)
@click.option("--agent-name", required=True)
@click.option("--agent-version", required=True)
@click.option(
    "--input-format",
    type=click.Choice(
        (
            "auto",
            "otlp-json",
            "python-otel-json",
            "python-otel-jsonl",
            "python-otel-json-sequence",
            "veadk-dump",
        )
    ),
    default="auto",
)
@click.option(
    "--profile",
    type=click.Choice(("auto", "otel-genai-v1", "veadk-v1", "openinference-v1")),
    default="auto",
)
@click.option("--trace-id")
@click.option("--root-span-id")
@_command
def convert(
    source,
    output,
    agent_name,
    agent_version,
    input_format,
    profile,
    trace_id,
    root_span_id,
):
    """Convert a sealed local OpenTelemetry JSON file to ATIF."""
    from veadk.evolve.trajectory import AtifAgent, convert_otel_file

    result = convert_otel_file(
        source,
        output_path=output,
        agent=AtifAgent(agent_name, agent_version),
        input_format=input_format,
        profile=profile,
        trace_id=trace_id,
        root_span_id=root_span_id,
    )
    click.echo(
        json.dumps(
            {
                "quality": result.quality.value,
                "schema_valid": result.schema_valid,
                "source_completeness": result.source_completeness,
                "diagnostics": [item.code for item in result.diagnostics],
            }
        )
    )
    if not result.schema_valid:
        raise click.exceptions.Exit(2)

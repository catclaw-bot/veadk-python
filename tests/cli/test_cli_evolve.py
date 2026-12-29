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

import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from veadk.cli.cli import veadk

requires_evolve = pytest.mark.skipif(
    sys.version_info[:2] != (3, 12) or sys.platform not in {"darwin", "linux"},
    reason="Evolve requires Python 3.12 on macOS/Linux",
)


def test_evolve_help_exposes_the_four_commands():
    result = CliRunner().invoke(veadk, ["evolve", "--help"])
    assert result.exit_code == 0, result.output
    for command in ("init", "run", "workspace-init", "convert"):
        assert command in result.output


@requires_evolve
def test_evolve_offline_init_does_not_execute_factory_or_write_credentials(
    tmp_path, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    source = project / "agent.py"
    source.write_text("raise AssertionError('init must not import business code')\n")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "workspaceId": "workspace",
                "agentId": "agent",
                "framework": "VEADK",
                "uploadLocation": {
                    "tosAccountId": "tenant",
                    "region": "cn-beijing",
                    "bucket": "agentkit-platform-fixture",
                    "keyPrefix": "fixture",
                },
            }
        )
    )
    monkeypatch.setenv("VOLCENGINE_CREDENTIALS_FILE", str(tmp_path / "missing"))
    output = tmp_path / "integration"
    command = [
        "evolve",
        "init",
        "--config",
        str(config),
        "--project-root",
        str(project),
        "--factory",
        "agent:create_agent",
        "--output",
        str(output),
    ]
    result = CliRunner().invoke(veadk, command)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["connected"] is False
    assert "veadk.evolve.integration" in (output / "run.py").read_text()
    assert (
        "OBSERVABILITY_OPENTELEMETRY_TRACE_CONTENT=true"
        not in (output / "start.sh").read_text()
    )
    assert not (output / "agent-workspace/.rsi").exists()
    assert CliRunner().invoke(veadk, command).exit_code != 0


@requires_evolve
def test_workspace_and_conversion_never_require_cloud_credentials(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("VOLCENGINE_CREDENTIALS_FILE", str(tmp_path / "missing"))
    cli = CliRunner()
    workspace = tmp_path / "workspace"
    result = cli.invoke(
        veadk,
        [
            "evolve",
            "workspace-init",
            "--workspace-id",
            "w",
            "--agent-id",
            "a",
            "--path",
            str(workspace),
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["connected"] is False
    assert (workspace / "manifest.yaml").is_file()
    source = Path(__file__).resolve().parents[1] / "evolve/fixtures/traces/otlp.json"
    output = tmp_path / "trace.atif.json"
    result = cli.invoke(
        veadk,
        [
            "evolve",
            "convert",
            str(source),
            "--output",
            str(output),
            "--agent-name",
            "a",
            "--agent-version",
            "v1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["schema_valid"] is True
    assert output.is_file()


def test_evolve_help_is_available_without_supported_python(monkeypatch):
    from veadk.cli import cli_evolve

    monkeypatch.setattr(
        cli_evolve,
        "sys",
        type("Unsupported", (), {"version_info": (3, 10), "platform": "linux"}),
    )
    cli = CliRunner()
    assert cli.invoke(veadk, ["evolve", "run", "--help"]).exit_code == 0
    result = cli.invoke(veadk, ["evolve", "run", "--integration", "integration.json"])
    assert result.exit_code == 1
    assert "Evolve requires Python 3.12 on macOS or Linux." in result.output

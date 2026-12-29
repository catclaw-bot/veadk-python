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

import pytest

from veadk.evolve import RunnerConfig, UploadLocation
from veadk.evolve.errors import ConfigurationError, FactConflict, LocalStateCorrupt
from veadk.evolve.persistence import LocalStateStore


def location():
    return UploadLocation(
        "account", "cn-shanghai", "agentkit-platform-test", "workspace/agent"
    )


def test_defaults_are_shared_and_tos_region_is_independent(monkeypatch):
    for name, value in {
        "WORKSPACE_ID": "w",
        "AGENT_ID": "a",
        "TOS_ACCOUNT_ID": "account",
        "TOS_REGION": "cn-shanghai",
        "TOS_BUCKET": "agentkit-platform-test",
        "TOS_KEY_PREFIX": "workspace/agent",
    }.items():
        monkeypatch.setenv("TEST_EVOLVE_" + name, value)
    direct = RunnerConfig(workspace_id="w", agent_id="a", upload_location=location())
    env = RunnerConfig.from_env(env_prefix="TEST_EVOLVE_")
    assert direct == env
    assert env.endpoint == "https://agentkit.cn-beijing.volcengineapi.com"
    assert (env.region, env.gateway_service, env.api_version) == (
        "cn-beijing",
        "agentkit",
        "2026-10-30",
    )
    assert env.upload_location.region == "cn-shanghai"
    monkeypatch.setenv("TEST_EVOLVE_ENDPOINT", "")
    with pytest.raises(ConfigurationError):
        RunnerConfig.from_env(env_prefix="TEST_EVOLVE_")


def test_file_env_and_explicit_precedence(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "workspaceId": "w",
                "agentId": "a",
                "uploadLocation": location().to_dict(),
                "region": "cn-shanghai",
            }
        )
    )
    monkeypatch.setenv("EVOLVE_REGION", "cn-guangzhou")
    assert RunnerConfig.from_file(path).region == "cn-guangzhou"
    assert RunnerConfig.from_file(path, region="cn-beijing").region == "cn-beijing"
    assert RunnerConfig.from_file(path, apply_env=False).region == "cn-shanghai"
    path.write_text('{"unknown":1}')
    with pytest.raises(ConfigurationError):
        RunnerConfig.from_file(path)


def test_report_identity_survives_reopen_and_conflicts_do_not_overwrite(tmp_path):
    store = LocalStateStore(tmp_path)
    fact = {
        "reportId": "r",
        "attemptId": "attempt",
        "state": "SUCCEEDED",
        "originSessionId": "old",
    }
    store.save_report(fact)
    store = LocalStateStore(tmp_path)
    assert store.pending_reports()[0]["fact"] == fact
    with pytest.raises(FactConflict):
        store.save_report(fact | {"originSessionId": "new"})
    store.acknowledge("r")
    assert LocalStateStore(tmp_path).pending_reports() == []


def test_only_incomplete_journal_tail_can_be_repaired(tmp_path):
    store = LocalStateStore(tmp_path)
    store.commit({"run": {"state": "ACTIVE"}})
    good = store.path.read_bytes()
    with store.path.open("ab") as stream:
        stream.write(b'{"sequence":2')
    assert LocalStateStore(tmp_path).get("run") == {"state": "ACTIVE"}
    assert store.path.read_bytes() == good
    store.path.write_bytes(good.replace(b"ACTIVE", b"CLOSED"))
    with pytest.raises(LocalStateCorrupt):
        LocalStateStore(tmp_path)


def test_legacy_journal_preserves_outbox_and_original_identity(tmp_path):
    from veadk.evolve._io import digest, json_bytes

    # The standalone SDK stored report facts before writing a stateFormat marker.
    fact = {
        "reportId": "old-report",
        "attemptId": "old-attempt",
        "state": "SUCCEEDED",
        "originSessionId": "old-session",
    }
    record = {
        "sequence": 1,
        "changes": {"report/old-report": {"fact": fact, "acked": False}},
    }
    original = json_bytes(record | {"checksum": digest(json_bytes(record))}) + b"\n"
    path = tmp_path / "journal.jsonl"
    path.write_bytes(original)

    state = LocalStateStore(tmp_path)
    assert state.pending_reports()[0]["fact"] == fact
    assert state.get("stateFormat") == {"version": 2, "migratedFrom": 1}
    assert path.read_bytes().startswith(original)


def test_gateway_budget_file_env_and_upper_bound(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "workspaceId": "w",
                "agentId": "a",
                "uploadLocation": location().to_dict(),
                "gatewayRequestLimitBytes": 4096,
            }
        )
    )
    assert RunnerConfig.from_file(path).gateway_request_limit_bytes == 4096
    monkeypatch.setenv("EVOLVE_GATEWAY_REQUEST_LIMIT_BYTES", "2048")
    assert RunnerConfig.from_file(path).gateway_request_limit_bytes == 2048
    for value in ["0", "7340033", "false", ""]:
        monkeypatch.setenv("EVOLVE_GATEWAY_REQUEST_LIMIT_BYTES", value)
        with pytest.raises(ConfigurationError):
            RunnerConfig.from_file(path)

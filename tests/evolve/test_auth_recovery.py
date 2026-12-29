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
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from veadk.evolve import EvolveRunner
from veadk.evolve.credentials import environment_credentials
from veadk.evolve.errors import ConfigurationError, CredentialsUnavailable, GatewayError
from veadk.evolve.persistence import LocalStateStore

from .helpers import MemoryObjects, adapter_factory
from .test_runtime import config


def test_byteplus_gateway_and_tos_share_byteplus_credentials(tmp_path, monkeypatch):
    from dataclasses import replace

    monkeypatch.delenv("AGENTKIT_CLOUD_PROVIDER", raising=False)
    monkeypatch.delenv("CLOUD_PROVIDER", raising=False)
    monkeypatch.delenv("BYTEPLUS_CREDENTIALS_FILE", raising=False)
    monkeypatch.setenv("BYTEPLUS_ACCESS_KEY", "fixture-bp-ak")
    monkeypatch.setenv("BYTEPLUS_SECRET_KEY", "fixture-bp-sk")
    monkeypatch.setenv("BYTEPLUS_SESSION_TOKEN", "fixture-bp-sts")
    monkeypatch.setenv("VOLCENGINE_ACCESS_KEY", "fixture-ve-ak")
    monkeypatch.setenv("VOLCENGINE_SECRET_KEY", "fixture-ve-sk")
    cfg = replace(
        config(tmp_path),
        endpoint="https://agentkit.ap-southeast-1.byteplusapi.com",
        region="ap-southeast-1",
    )
    runner = EvolveRunner(cfg, adapter_factory)
    assert runner.gateway._credentials is runner.objects._credentials
    assert runner.objects.location.region == "cn-beijing"
    assert runner.gateway._credentials() == (
        "fixture-bp-ak",
        "fixture-bp-sk",
        "fixture-bp-sts",
    )
    _, headers, _ = runner.gateway.signed_request("GetLocalEvalAgent", {"AgentId": "a"})
    assert headers["X-Security-Token"] == "fixture-bp-sts"
    monkeypatch.delenv("BYTEPLUS_SECRET_KEY")
    with pytest.raises(CredentialsUnavailable, match="BYTEPLUS"):
        runner.gateway._credentials()


def test_gateway_provider_mismatch_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUD_PROVIDER", "byteplus")
    monkeypatch.delenv("AGENTKIT_CLOUD_PROVIDER", raising=False)
    with pytest.raises(ConfigurationError, match="Gateway endpoint"):
        EvolveRunner(config(tmp_path), adapter_factory)


def test_conflicting_cloud_selectors_do_not_use_aliased_credentials(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("AGENTKIT_CLOUD_PROVIDER", "volcengine")
    monkeypatch.setenv("CLOUD_PROVIDER", "byteplus")
    with pytest.raises(ConfigurationError, match="Conflicting"):
        EvolveRunner(config(tmp_path), adapter_factory)


def test_explicit_byteplus_file_wins_and_does_not_fall_back(tmp_path, monkeypatch):
    path = tmp_path / "rotating.json"
    monkeypatch.setenv("BYTEPLUS_CREDENTIALS_FILE", str(path))
    monkeypatch.setenv("VOLCENGINE_CREDENTIALS_FILE", str(tmp_path / "other.json"))
    monkeypatch.setenv("BYTEPLUS_ACCESS_KEY", "fixture-env-ak")
    monkeypatch.setenv("BYTEPLUS_SECRET_KEY", "fixture-env-sk")
    path.write_text(
        json.dumps({"accessKey": "fixture-file-ak", "secretKey": "fixture-file-sk"})
    )
    assert environment_credentials("byteplus") == (
        "fixture-file-ak",
        "fixture-file-sk",
        "",
    )
    path.unlink()
    with pytest.raises(CredentialsUnavailable, match="CredentialsUnavailable"):
        environment_credentials("byteplus")


def test_credentials_file_is_reread_after_atomic_rotation(tmp_path, monkeypatch):
    path = tmp_path / "credentials.json"
    monkeypatch.setenv("VOLCENGINE_CREDENTIALS_FILE", str(path))
    monkeypatch.setenv("VOLCENGINE_ACCESS_KEY", "stale-ak")
    monkeypatch.setenv("VOLCENGINE_SECRET_KEY", "stale-sk")
    path.write_text(
        json.dumps(
            {"accessKey": "first-ak", "secretKey": "first-sk", "sessionToken": "first"}
        )
    )
    assert environment_credentials() == ("first-ak", "first-sk", "first")
    replacement = path.with_suffix(".new")
    replacement.write_text(
        json.dumps(
            {"accessKey": "next-ak", "secretKey": "next-sk", "sessionToken": "next"}
        )
    )
    replacement.replace(path)
    assert environment_credentials() == ("next-ak", "next-sk", "next")
    path.write_text('{"accessKey":"sensitive-body"}')
    with pytest.raises(ConfigurationError) as error:
        environment_credentials()
    assert "sensitive-body" not in str(error.value)


def test_expired_credentials_file_fails_without_using_stale_environment(
    tmp_path, monkeypatch
):
    path = tmp_path / "credentials.json"
    monkeypatch.setenv("VOLCENGINE_CREDENTIALS_FILE", str(path))
    monkeypatch.setenv("VOLCENGINE_ACCESS_KEY", "stale-ak")
    monkeypatch.setenv("VOLCENGINE_SECRET_KEY", "stale-sk")
    path.write_text(
        json.dumps(
            {
                "accessKey": "ak",
                "secretKey": "sk",
                "sessionToken": "token",
                "expiresAt": "2020-01-01T00:00:00Z",
            }
        )
    )
    with pytest.raises(ConfigurationError, match="CredentialsExpired"):
        environment_credentials()


@pytest.mark.asyncio
async def test_auth_failure_pauses_claims_and_heartbeat_recovery_preserves_reports(
    tmp_path, caplog
):
    cfg = config(tmp_path)
    healthy = asyncio.Event()
    blocked = asyncio.Event()
    requests = []

    class Gateway:
        async def call(self, action, **fields):
            requests.append((action, fields))
            if not healthy.is_set():
                blocked.set()
                raise GatewayError(
                    "InvalidSecretToken", request_id="request-auth", status_code=403
                )
            runner._shutdown.set()
            return {"sessionId": "session-1"}

    runner = EvolveRunner(
        cfg,
        adapter_factory,
        _gateway=Gateway(),
        _objects=MemoryObjects(cfg.upload_location),
    )
    runner.store = LocalStateStore(tmp_path / "state")
    runner.store.commit({"session": {"sessionId": "session-1", "heartbeatSequence": 0}})
    fact = {
        "reportId": "report-1",
        "attemptId": "attempt-1",
        "state": "SUCCEEDED",
        "originSessionId": "session-1",
    }
    runner.store.save_report(fact)
    runner._session_id = "session-1"
    runner.executor = SimpleNamespace(operations={})
    runner._select_observation_owner = AsyncMock()
    runner._observation = lambda: None
    runner._claim = AsyncMock(return_value=[])
    runner._last_heartbeat = time.monotonic()
    runner._storage_available = lambda: True
    runner._reconcile = AsyncMock()
    caplog.set_level(logging.INFO, logger="veadk.evolve")
    runner._heartbeat_wake.set()
    heartbeat = asyncio.create_task(runner._heartbeat_loop())
    await asyncio.wait_for(blocked.wait(), 1)
    control = asyncio.create_task(runner._control_loop())
    execution = asyncio.create_task(runner._execution_loop())
    # Let the control loop reach its interval wait, without advancing the heartbeat interval.
    await asyncio.sleep(0)
    assert not runner._claim.called, "auth-blocked Runner kept claiming control work"
    healthy.set()
    runner._heartbeat_wake.set()
    await asyncio.wait_for(heartbeat, 1)
    await asyncio.wait_for(control, 1)
    await asyncio.wait_for(execution, 1)
    assert not runner._reconcile.called
    assert runner.store.pending_reports()[0]["fact"] == fact
    assert len(requests) == 2
    failed = next(
        r for r in caplog.records if getattr(r, "event", None) == "sdk_call_failed"
    )
    assert failed.request_id == "request-auth" and failed.session_id == "session-1"
    assert failed.action == "HeartbeatEvalTargetAgent"
    assert any(
        getattr(r, "event", None) == "sdk_authentication_recovered"
        for r in caplog.records
    )
    caplog.clear()
    runner._diagnostic("heartbeat", GatewayError("InvalidSecretToken"))
    assert any(getattr(r, "event", None) == "sdk_call_failed" for r in caplog.records)


def test_runner_shares_refreshing_provider_with_gateway_and_storage(tmp_path):
    def provider():
        return "ak", "sk", "token"

    runner = EvolveRunner(
        config(tmp_path), adapter_factory, credentials_provider=provider
    )
    assert runner.gateway._credentials is provider
    assert runner.objects._credentials is provider


@pytest.mark.asyncio
async def test_credentials_recover_after_session_expiry_without_replaying_work(
    tmp_path,
):
    import os

    from veadk.evolve import AdapterCapabilities

    from .helpers import FakeGateway

    cfg = config(tmp_path)
    gateway = FakeGateway(cfg)
    gateway.session = "session-2"
    gateway.registered_session = "session-1"
    gateway.expired = True
    original = gateway.call
    healthy, rejected = asyncio.Event(), asyncio.Event()
    sessions = []

    async def call(action, **fields):
        if action == "HeartbeatEvalTargetAgent":
            sessions.append(fields["sessionId"])
            if not healthy.is_set():
                rejected.set()
                raise GatewayError("InvalidSecretToken")
            if fields["sessionId"] == "session-1":
                raise GatewayError("SessionExpired")
            runner._shutdown.set()
        return await original(action, **fields)

    gateway.call = call
    runner = EvolveRunner(
        cfg,
        adapter_factory,
        _gateway=gateway,
        _objects=MemoryObjects(cfg.upload_location),
    )
    runner.store = LocalStateStore(tmp_path / "state")
    runner.store.commit(
        {"session": {"sessionId": "session-1", "heartbeatSequence": 184}}
    )
    fact = {
        "reportId": "original-report",
        "attemptId": "original-attempt",
        "originSessionId": "session-1",
        "state": "SUCCEEDED",
    }
    runner.store.save_report(fact)
    runner._session_id = "session-1"
    runner.capabilities = AdapterCapabilities()
    runner.host = SimpleNamespace(
        process=SimpleNamespace(pid=os.getpid(), is_alive=lambda: True)
    )
    runner.executor = SimpleNamespace(operations={}, state_lock=asyncio.Lock())
    runner._select_observation_owner = AsyncMock()
    runner._observation = lambda: None
    runner._heartbeat_wake.set()
    operation = asyncio.create_task(runner._heartbeat_loop())
    await asyncio.wait_for(rejected.wait(), 1)
    healthy.set()
    runner._heartbeat_wake.set()
    await asyncio.wait_for(operation, 1)
    assert sessions == ["session-1", "session-1", "session-2"]
    assert runner.store.get("session")["sessionId"] == "session-2"
    assert runner.store.pending_reports()[0]["fact"] == fact
    assert not runner._authentication_blocked


def test_generated_start_accepts_credentials_file_without_environment_keys(
    tmp_path, monkeypatch
):
    import os
    import subprocess

    from .test_integration import init_args, invoke

    args, output, _, _ = init_args(tmp_path)
    assert invoke(monkeypatch, args) == 0
    probe, marker = tmp_path / "python-probe", tmp_path / "started"
    probe.write_text('#!/bin/sh\nprintf "%s" "$1" > "$SCRIPT_PROBE"\n')
    probe.chmod(0o700)
    result = subprocess.run(
        ["sh", str(output / "start.sh")],
        env={
            "PATH": os.environ["PATH"],
            "VOLCENGINE_CREDENTIALS_FILE": str(tmp_path / "credentials.json"),
            "EVOLVE_PYTHON": str(probe),
            "SCRIPT_PROBE": str(marker),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert marker.read_text() == "./run.py"


@pytest.mark.asyncio
async def test_gateway_auth_error_carries_exact_action_without_response_body(tmp_path):
    import httpx

    from veadk.evolve.gateway import EvolveClient

    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            403,
            json={
                "ResponseMetadata": {
                    "RequestId": "request-auth",
                    "Error": {
                        "Code": "InvalidSecretToken",
                        "Message": "sensitive-response",
                    },
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = EvolveClient(
            config(tmp_path),
            http_client=http,
            credentials_provider=lambda: ("ak", "sk", "token"),
        )
        with pytest.raises(GatewayError) as error:
            await client.call("GetLocalEvalAgent", agentId="a")
    assert error.value.action == "GetLocalEvalAgent"
    assert error.value.request_id == "request-auth"
    assert error.value.outcome == "rejected" and len(requests) == 1
    assert "sensitive-response" not in str(error.value)

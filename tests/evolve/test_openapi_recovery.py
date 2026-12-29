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

"""Replay actual old journal records through current signed HTTP serialization."""

import asyncio
import copy
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from veadk.evolve.errors import ProtocolError, TransportError
from veadk.evolve.executor import LocalExecutor
from veadk.evolve.persistence import LocalStateStore
from veadk.evolve.workspace import Workspace

from .helpers import MemoryObjects
from .test_protocol_alignment import FIXTURE, MODEL, client_for, envelope
from .test_recovery_edges import bare_runner
from .test_runtime import config


async def immediate(_):
    pass


@pytest.mark.parametrize(
    "invalid",
    [None, "session", "assets", "entries", "artifact", "agent", "summary", "missing"],
)
@pytest.mark.asyncio
async def test_sync_confirmation_uses_complete_local_agent_view_and_keeps_pending_on_mismatch(
    tmp_path, invalid
):
    cfg = config(tmp_path)
    captured = []
    fields = {
        "agentId": "a",
        "sessionId": "session-1",
        "ClientToken": "sync-original",
        "assets": [],
        "entries": [
            {"path": "manifest.yaml", "kind": "FILE", "tosKey": "w/a/manifest"}
        ],
    }
    pending = {
        "fields": fields,
        "index": {"assets": [], "digest": "source", "sessionId": "session-1"},
        "generation": 0,
        "sendState": "UNKNOWN",
    }

    def respond(request):
        action = request.url.params["Action"]
        body = json.loads(request.content)
        captured.append((action, body))
        if action == "SyncEvalTargetAgentWorkspace":
            return httpx.Response(200, json=envelope({"AgentId": "a"}))
        assert action == "GetLocalEvalAgent"
        assert body == {"WorkspaceId": "w", "AgentId": "a", "IncludeWorkspace": True}
        result = copy.deepcopy(FIXTURE["agent"])
        workspace = {
            "AgentId": "a",
            "PlatformWorkspaceId": "w",
            "ReportedSessionId": "other-session"
            if invalid == "session"
            else "session-1",
            "Assets": [
                {
                    "AssetId": "unexpected",
                    "Name": "unexpected",
                    "Type": "Skill",
                    "RelativePath": "skills/unexpected",
                    "Optimizable": True,
                }
            ]
            if invalid == "assets"
            else [],
            "Entries": []
            if invalid == "entries"
            else [
                {
                    "Path": "manifest.yaml",
                    "Kind": "File",
                    "TosKey": "w/a/manifest",
                    **(
                        {}
                        if invalid == "artifact"
                        else {"ArtifactId": "artifact-manifest"}
                    ),
                }
            ],
            "FileCount": 1,
            "AssetCount": 0,
            "Available": True,
            "SyncPending": False,
            "SyncMessage": "",
            "SyncedAt": "2026-12-11T00:00:00Z",
        }
        result["Agent"]["Workspace"] = workspace
        if invalid == "summary":
            workspace.pop("Entries")
        if invalid == "missing":
            result["Agent"].pop("Workspace")
        if invalid == "agent":
            result["Agent"]["AgentId"] = "another-agent"
        return httpx.Response(200, json=envelope(result))

    gateway = client_for(cfg, respond)
    runner, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
    workspace = Workspace(cfg.workspace_path, workspace_id="w", agent_id="a").open()
    runner.workspace = workspace
    runner._session_id = "session-1"
    runner.store.commit({"pendingSync": pending})
    try:
        if invalid is not None:
            with pytest.raises(ProtocolError):
                await runner._sync_once()
            assert runner.store.get("pendingSync") == pending
            assert runner.store.get("workspaceSyncIndex") is None
        else:
            await runner._sync_once()
            assert runner.store.get("pendingSync") is None
            assert runner.store.get("workspaceSyncIndex") == pending["index"]
        assert [action for action, _ in captured] == [
            "SyncEvalTargetAgentWorkspace",
            "GetLocalEvalAgent",
        ]
        assert captured[0][1]["ClientToken"] == "sync-original"
    finally:
        await gateway._client.aclose()
        workspace.close()


def agent_with_session():
    agent = copy.deepcopy(FIXTURE["agent"])
    agent["Agent"]["CurrentSession"] = {
        "SessionId": "session-1",
        "Status": "Active",
        "RunnerName": "old-runner",
        "SdkVersion": "0.1.0",
        "LastHeartbeatAt": "2026-12-07T00:00:00Z",
        "ExpiresAt": "2099-01-01T00:00:00Z",
    }
    return agent


@pytest.mark.parametrize("failure", ["timeout", "oversize"])
@pytest.mark.asyncio
async def test_old_unknown_claim_survives_failure_and_restart_with_same_task_identity(
    tmp_path, monkeypatch, failure
):
    cfg = config(tmp_path)
    fields = {
        "agentId": "a",
        "sessionId": "session-1",
        "queueMode": "EXECUTION",
        "maxTasks": 1,
        "ClientToken": "original-poll",
    }
    record = {"createdAt": time.time(), "fields": fields}
    store = LocalStateStore(tmp_path / "state")
    store.commit({"claim/EXECUTION": record})
    original_prefix = store.path.read_bytes()
    captured = []
    succeed = False

    def respond(request):
        captured.append(request)
        if not succeed:
            if failure == "oversize":
                return httpx.Response(200, content=b"x" * (8 * 1024**2 + 1))
            raise httpx.ReadTimeout("response lost after claim", request=request)
        return httpx.Response(200, json=envelope(FIXTURE["tasks"]["Rollout"]["claim"]))

    monkeypatch.setattr("veadk.evolve.gateway.asyncio.sleep", immediate)
    gateway = client_for(cfg, respond)
    runner, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
    runner._session_id = "session-1"
    try:
        with pytest.raises(ProtocolError if failure == "oversize" else TransportError):
            await runner._claim("EXECUTION")
        assert runner.store.get("claim/EXECUTION") == record
        assert runner.store.path.read_bytes() == original_prefix
        assert runner.store.records("task/") == {}
    finally:
        await gateway._client.aclose()
    succeed = True
    resumed_gateway = client_for(cfg, respond)
    resumed, _ = bare_runner(tmp_path, cfg=cfg, gateway=resumed_gateway)
    resumed._session_id = "session-1"
    try:
        tasks = await resumed._claim("EXECUTION")
        task = tasks[0]["task"]
        assert task["attempt"]["attemptId"] == "attempt-Rollout"
        assert task["agentTaskId"] == "task-Rollout"
        assert resumed.store.get("claim/EXECUTION") is None
        assert len(resumed.store.records("task/")) == 1
        assert len({request.content for request in captured}) == 1
        assert json.loads(captured[-1].content) == {
            "WorkspaceId": "w",
            "AgentId": "a",
            "SessionId": "session-1",
            "QueueMode": "Execution",
            "MaxTasks": 1,
            "ClientToken": "original-poll",
        }
        assert all(
            dict(request.url.params)
            == {"Action": "ClaimEvalTargetAgentTask", "Version": "2026-10-30"}
            for request in captured
        )
        assert resumed.store.path.read_bytes().startswith(original_prefix)
    finally:
        await resumed_gateway._client.aclose()


@pytest.mark.asyncio
async def test_old_registration_keeps_token_sdk_version_and_heartbeat_sequence(
    tmp_path,
):
    cfg = config(tmp_path)
    fields = {
        "agentId": "a",
        "runnerName": "old-runner",
        "sdkVersion": "0.1.0",
        "framework": "CUSTOM",
        "capabilities": {
            "supportsWorkspaceBuild": True,
            "supportsSkillUpdate": True,
            "supportsCaseIsolation": True,
            "supportsCancel": False,
            "maxConcurrency": 1,
        },
        "ClientToken": "original-register",
    }
    intent = {"createdAt": time.time(), "state": "UNKNOWN", "fields": fields}
    store = LocalStateStore(tmp_path / "state")
    store.commit(
        {
            "registration": intent,
            "session": {"sessionId": "session-1", "heartbeatSequence": 19},
        }
    )
    requests = []

    def respond(request):
        requests.append((request.url.params["Action"], json.loads(request.content)))
        result = (
            agent_with_session()
            if request.url.params["Action"] == "GetLocalEvalAgent"
            else {"SessionId": "session-1"}
        )
        return httpx.Response(200, json=envelope(result))

    gateway = client_for(cfg, respond)
    resumed, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
    try:
        await resumed._connect()
        registration = next(
            body for action, body in requests if action == "RegisterLocalAgentRunner"
        )
        assert (
            registration["ClientToken"] == "original-register"
            and registration["SdkVersion"] == "0.1.0"
        )
        assert registration["Framework"] == "Custom"
        assert resumed.store.get("registration")["fields"] == fields
        assert resumed.store.get("session") == {
            "sessionId": "session-1",
            "heartbeatSequence": 19,
        }
        assert resumed._session_id == "session-1"
    finally:
        await gateway._client.aclose()


@pytest.mark.asyncio
async def test_unknown_old_close_is_replayed_before_creating_new_registration(tmp_path):
    cfg = config(tmp_path)
    close = {
        "agentId": "a",
        "sessionId": "old-session",
        "reason": "Shutdown",
        "ClientToken": "old-close",
    }
    store = LocalStateStore(tmp_path / "state")
    store.commit({"sessionClose": {"state": "UNKNOWN", "fields": close}})
    requests = []

    def respond(request):
        action = request.url.params["Action"]
        requests.append((action, json.loads(request.content)))
        value = (
            {"SessionId": "old-session"}
            if action == "CloseRunnerSession"
            else FIXTURE["agent"]
            if action == "GetLocalEvalAgent"
            else {"SessionId": "new-session"}
        )
        return httpx.Response(200, json=envelope(value))

    gateway = client_for(cfg, respond)
    resumed, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
    try:
        await resumed._connect()
        assert requests[0] == (
            "CloseRunnerSession",
            {
                "WorkspaceId": "w",
                "AgentId": "a",
                "SessionId": "old-session",
                "Reason": "Shutdown",
                "ClientToken": "old-close",
            },
        )
        assert resumed.store.get("sessionClose") == {
            "state": "CONFIRMED",
            "fields": close,
        }
        assert resumed._session_id == "new-session"
    finally:
        await gateway._client.aclose()


@pytest.mark.asyncio
async def test_pending_old_workspace_sync_replays_original_tree_and_token(
    tmp_path, monkeypatch
):
    cfg = config(tmp_path)
    fields = {
        "agentId": "a",
        "sessionId": "session-1",
        "ClientToken": "original-sync",
        "assets": [
            {
                "assetId": "skill",
                "name": "my-skill",
                "type": "SKILL",
                "relativePath": "skills/my-skill",
                "optimizable": True,
            }
        ],
        "entries": [
            {
                "path": "skills/my-skill/SKILL.md",
                "kind": "FILE",
                "tosKey": "w/a/content",
            }
        ],
    }
    pending = {
        "fields": fields,
        "index": {
            "files": {},
            "assets": fields["assets"],
            "digest": "old",
            "sessionId": "session-1",
        },
        "generation": 1,
        "sendState": "UNKNOWN",
    }
    store = LocalStateStore(tmp_path / "state")
    store.commit({"pendingSync": pending})
    requests = []
    succeed = False

    def respond(request):
        action = request.url.params["Action"]
        if action == "SyncEvalTargetAgentWorkspace":
            requests.append(json.loads(request.content))
            if not succeed:
                raise httpx.ReadTimeout("unknown sync", request=request)
            return httpx.Response(200, json=envelope({"AgentId": "a"}))
        synced = requests[-1]
        result = copy.deepcopy(FIXTURE["agent"])
        result["Agent"]["Workspace"] = {
            "AgentId": "a",
            "PlatformWorkspaceId": "w",
            "Entries": [
                {**item, "ArtifactId": "artifact"} for item in synced["Entries"]
            ],
            "Assets": synced["Assets"],
            "ReportedSessionId": "session-1",
            "Available": True,
            "SyncPending": False,
            "SyncMessage": "",
            "SyncedAt": "2026-12-07T00:00:00Z",
            "FileCount": 1,
            "AssetCount": 1,
        }
        assert action == "GetLocalEvalAgent"
        assert json.loads(request.content)["IncludeWorkspace"] is True
        return httpx.Response(200, json=envelope(result))

    monkeypatch.setattr("veadk.evolve.gateway.asyncio.sleep", immediate)
    workspace = Workspace(cfg.workspace_path, workspace_id="w", agent_id="a").open()
    gateway = client_for(cfg, respond)
    runner, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
    runner.workspace, runner._session_id = workspace, "session-1"
    try:
        with pytest.raises(TransportError):
            await runner._sync_once()
        assert runner.store.get("pendingSync") == pending
        (workspace.root / "memory/new.txt").write_text(
            "new local resource after the pending sync"
        )
    finally:
        await gateway._client.aclose()
    succeed = True
    resumed_gateway = client_for(cfg, respond)
    resumed, _ = bare_runner(tmp_path, cfg=cfg, gateway=resumed_gateway)
    resumed.workspace, resumed._session_id = workspace, "session-1"
    try:
        await resumed._sync_once()
        assert all(body == requests[0] for body in requests)
        assert requests[-1]["ClientToken"] == "original-sync"
        assert requests[-1]["Assets"][0]["Type"] == "Skill"
        assert requests[-1]["Entries"][0]["Kind"] == "File"
        assert resumed.store.get("pendingSync") is None
        assert resumed.store.get("workspaceSyncIndex") == pending["index"]
    finally:
        await resumed_gateway._client.aclose()
        workspace.close()


@pytest.mark.parametrize("legacy_wire_metadata", [False, True])
@pytest.mark.asyncio
async def test_pending_terminal_report_after_restart_preserves_fact_and_does_not_execute(
    tmp_path, monkeypatch, legacy_wire_metadata
):
    cfg = config(tmp_path)
    fact = copy.deepcopy(MODEL["tasks"]["Rollout"]["report"])
    fact.pop("sessionId")
    fact["result"] = fact["result"]["rollout"]
    task = copy.deepcopy(MODEL["tasks"]["Rollout"]["claim"]["tasks"][0]["task"])
    task["payload"] = task["payload"]["rollout"]
    store = LocalStateStore(tmp_path / "state")
    record = {"fact": fact, "acked": False}
    if not legacy_wire_metadata:
        record.update(taskType="Rollout", wireVersion=1)
    store.commit(
        {
            "task/attempt-Rollout": {"task": task, "state": "SUCCEEDED"},
            "report/report-Rollout": record,
        }
    )
    captured = []
    succeed = False

    def respond(request):
        if request.url.params["Action"] == "GetEvalTargetAgentTask":
            return httpx.Response(
                200,
                json=envelope(
                    {"Task": FIXTURE["tasks"]["Rollout"]["claim"]["Tasks"][0]["Task"]}
                ),
            )
        assert request.url.params["Action"] == "ReportEvalTargetAgentTask"
        captured.append(json.loads(request.content))
        if not succeed:
            raise httpx.ReadTimeout("ACK lost", request=request)
        return httpx.Response(200, json=envelope({"ReportId": "report-Rollout"}))

    monkeypatch.setattr("veadk.evolve.gateway.asyncio.sleep", immediate)
    for should_succeed in (False, True):
        succeed = should_succeed
        gateway = client_for(cfg, respond)
        recovered_store = LocalStateStore(tmp_path / "state")
        executor = LocalExecutor(
            cfg,
            recovered_store,
            SimpleNamespace(),
            gateway,
            MemoryObjects(cfg.upload_location),
            lambda: "new-upload-session",
        )
        try:
            if succeed:
                await executor.send_report(fact)
            else:
                with pytest.raises(TransportError):
                    await executor.send_report(fact)
            report = recovered_store.get("report/report-Rollout")
            assert report["fact"] == fact and report["acked"] is succeed
        finally:
            await gateway._client.aclose()
    expected = copy.deepcopy(FIXTURE["tasks"]["Rollout"]["report"])
    expected["SessionId"] = "new-upload-session"
    assert all(body == expected for body in captured)
    assert expected["OriginSessionId"] == "session-1"
    assert expected["Result"]["Rollout"]["Output"] == ""


@pytest.mark.asyncio
async def test_recovered_heartbeat_keeps_sequence_and_maps_observation(tmp_path):
    cfg = config(tmp_path)
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        runner._shutdown.set()
        runner._heartbeat_wake.set()
        return httpx.Response(200, json=envelope({"SessionId": "session-1"}))

    gateway = client_for(cfg, respond)
    runner, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
    runner._session_id = "session-1"
    runner.executor = SimpleNamespace(operations={})
    runner.store.commit(
        {"session": {"sessionId": "session-1", "heartbeatSequence": 19}}
    )
    runner._observation = lambda: {
        "runId": "run",
        "bindingId": "binding",
        "bindingEpoch": 1,
        "observedControlRevision": 1,
        "localRunState": "ACTIVE",
        "unresolvedAttempts": [],
    }
    runner._heartbeat_wake.set()
    try:
        await asyncio.wait_for(runner._heartbeat_loop(), 2)
        assert requests[0]["HeartbeatSequence"] == 20
        assert requests[0]["RunnerObservation"]["LocalRunStatus"] == "Active"
        assert runner.store.get("session")["heartbeatSequence"] == 20
        assert (
            runner.store.get("lastHeartbeat")["runnerObservation"]["localRunState"]
            == "ACTIVE"
        )
    finally:
        await gateway._client.aclose()

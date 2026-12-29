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

"""Current single-version HTTP contract, independently specified by the handoff."""

import asyncio
import copy
import json
from dataclasses import replace

import httpx
import pytest

from veadk.evolve import AdapterCapabilities
from veadk.evolve.errors import ConfigurationError, GatewayError, ProtocolError
from veadk.evolve.protocol import WIRE_VERSION, inbound, outbound

from .test_protocol_alignment import FIXTURE, MODEL, client_for, envelope
from .test_runtime import config


@pytest.mark.asyncio
async def test_claim_keeps_original_action_version_and_uses_current_public_fields(
    tmp_path,
):
    captured = []

    def respond(request):
        captured.append(request)
        return httpx.Response(200, json=envelope({"Tasks": []}))

    gateway = client_for(config(tmp_path), respond)
    try:
        assert await gateway.call(
            "ClaimEvalTargetAgentTask",
            agentId="a",
            sessionId="s",
            queueMode="EXECUTION",
            maxTasks=1,
            ClientToken="original-poll-token",
        ) == {"tasks": []}
        request = captured[0]
        assert request.method == "POST"
        assert dict(request.url.params) == {
            "Action": "ClaimEvalTargetAgentTask",
            "Version": "2026-10-30",
        }
        assert json.loads(request.content) == {
            "WorkspaceId": "w",
            "AgentId": "a",
            "SessionId": "s",
            "QueueMode": "Execution",
            "MaxTasks": 1,
            "ClientToken": "original-poll-token",
        }
    finally:
        await gateway._client.aclose()


@pytest.mark.asyncio
async def test_stop_report_uses_public_status_and_preserves_original_fact_identity(
    tmp_path,
):
    captured = []

    def respond(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=envelope({"ReportId": "original-report"}))

    gateway = client_for(config(tmp_path), respond)
    try:
        assert await gateway.call(
            "ReportEvalTargetAgentTask",
            task_type="StopRun",
            agentId="a",
            sessionId="current",
            originSessionId="original",
            runId="run",
            agentTaskId="task",
            attemptId="attempt",
            reportId="original-report",
            state="SUCCEEDED",
            result={"newExecutionBlocked": True, "settledExecutions": []},
        ) == {"reportId": "original-report"}
        assert captured == [
            {
                "WorkspaceId": "w",
                "AgentId": "a",
                "SessionId": "current",
                "OriginSessionId": "original",
                "RunId": "run",
                "AgentTaskId": "task",
                "AttemptId": "attempt",
                "ReportId": "original-report",
                "Status": "Succeeded",
                "Result": {
                    "StopRun": {"NewExecutionBlocked": True, "SettledExecutions": []}
                },
            }
        ]
    finally:
        await gateway._client.aclose()


@pytest.mark.asyncio
async def test_public_error_details_expose_only_defined_fields_and_reasons(tmp_path):
    gateway = client_for(
        config(tmp_path),
        lambda _: httpx.Response(
            400,
            json={
                "ResponseMetadata": {
                    "RequestId": "safe-id",
                    "Error": {
                        "Code": "InvalidParameter.Malformed",
                        "Message": "private-server-message",
                        "Details": [
                            {"Field": "AgentId", "Reason": "Required"},
                            {"Field": "private-user-key", "Reason": "UnknownField"},
                        ],
                        "Data": {"private": "secret"},
                    },
                },
            },
        ),
    )
    try:
        with pytest.raises(GatewayError) as caught:
            await gateway.call("GetLocalEvalAgent", agentId="a")
        assert str(caught.value) == "InvalidParameter.Malformed"
        assert [
            (detail.field, detail.reason)
            for detail in getattr(caught.value, "details", ())
        ] == [("AgentId", "Required")]
    finally:
        await gateway._client.aclose()


def test_config_rejects_a_second_unimplemented_api_version(tmp_path):
    with pytest.raises(ConfigurationError):
        replace(config(tmp_path), api_version="2026-12-07")


@pytest.mark.asyncio
async def test_all_runner_actions_use_the_single_current_public_contract(tmp_path):
    requests = {
        "GetLocalEvalAgent": {"agentId": "a", "includeWorkspace": False},
        "GetLocalEvalAgentIntegrationGuide": {"agentId": "a", "guideKey": "custom"},
        "RegisterLocalAgentRunner": {
            "agentId": "a",
            "runnerName": "r",
            "sdkVersion": "0.1.1",
            "framework": "CUSTOM",
            "capabilities": AdapterCapabilities().to_dict(),
            "ClientToken": "registration",
        },
        "HeartbeatEvalTargetAgent": {
            "agentId": "a",
            "sessionId": "s",
            "heartbeatSequence": 9007199254740993,
            "health": {"status": "HEALTHY", "message": ""},
            "workspaceSync": {"pending": False, "message": ""},
            "activeTasks": [],
        },
        "SyncEvalTargetAgentWorkspace": {
            "agentId": "a",
            "sessionId": "s",
            "entries": [],
            "assets": [],
            "ClientToken": "sync",
        },
        "CloseRunnerSession": {
            "agentId": "a",
            "sessionId": "s",
            "reason": "",
            "ClientToken": "close",
        },
        "ClaimEvalTargetAgentTask": {
            "agentId": "a",
            "sessionId": "s",
            "queueMode": "CONTROL",
            "maxTasks": 1,
            "ClientToken": "claim",
        },
        "ReportEvalTargetAgentTask": {
            "task_type": "StopRun",
            "agentId": "a",
            "sessionId": "s",
            "originSessionId": "original",
            "runId": "run",
            "agentTaskId": "task",
            "attemptId": "attempt",
            "reportId": "report-1",
            "state": "SUCCEEDED",
            "result": {"newExecutionBlocked": True, "settledExecutions": []},
        },
        "GetEvalTargetAgentTask": {"agentTaskId": "task-PrepareRun"},
        "GetRunTaskSnapshot": {
            "runId": "run",
            "includeRunnerState": False,
            "pageNumber": 1,
            "pageSize": 20,
        },
    }
    responses = {
        **FIXTURE["receipts"],
        "GetLocalEvalAgent": FIXTURE["agent"],
        "GetLocalEvalAgentIntegrationGuide": FIXTURE["guide"],
        "GetEvalTargetAgentTask": FIXTURE["getTask"],
        "GetRunTaskSnapshot": FIXTURE["snapshot"],
        "ClaimEvalTargetAgentTask": {"Tasks": []},
    }
    captured = {}

    def respond(request):
        action = request.url.params["Action"]
        captured[action] = json.loads(request.content)
        assert request.url.params["Version"] == "2026-10-30"
        assert (
            request.method == "POST"
            and request.headers["Content-Type"] == "application/json"
        )
        return httpx.Response(200, json=envelope(responses[action]))

    gateway = client_for(config(tmp_path), respond)
    try:
        results = {
            action: await gateway.call(action, **fields)
            for action, fields in requests.items()
        }
        assert len(captured) == 10
        assert results["GetLocalEvalAgent"]["agent"]["framework"] == "CUSTOM"
        assert "executionMode" not in results["GetLocalEvalAgent"]["agent"]
        assert results["GetRunTaskSnapshot"]["total"] == 6
        assert (
            results["GetLocalEvalAgentIntegrationGuide"]["guide"]["apiVersion"]
            == "2026-10-30"
        )
        assert (
            captured["HeartbeatEvalTargetAgent"]["HeartbeatSequence"]
            == 9007199254740993
        )
        assert captured["ClaimEvalTargetAgentTask"]["MaxTasks"] == 1
        assert all(
            "Top" not in value and "task_type" not in value
            for value in captured.values()
        )
    finally:
        await gateway._client.aclose()


def test_opaque_content_and_installed_framework_name_are_not_recased_or_aliased():
    raw = {
        "Status": "RUNNING",
        "framework": "CUSTOM",
        "AdapterConfig": {"null": None, "n": 9007199254740993},
        "array": [0, False, ""],
    }
    response = copy.deepcopy(FIXTURE["tasks"]["PrepareRun"]["claim"])
    response["Tasks"][0]["Task"]["Payload"]["PrepareRun"]["AdapterConfig"] = (
        copy.deepcopy(raw)
    )
    local = inbound("ClaimEvalTargetAgentTask", response)
    data = local["tasks"][0]["task"]["payload"]["adapterConfig"]
    assert data == raw
    data["AdapterConfig"]["n"] = 0
    assert response["Tasks"][0]["Task"]["Payload"]["PrepareRun"]["AdapterConfig"] == raw
    report = copy.deepcopy(MODEL["tasks"]["PrepareRun"]["report"])
    report["result"] = report["result"]["prepareRun"]
    before = copy.deepcopy(report)
    public = outbound("ReportEvalTargetAgentTask", report, task_type="PrepareRun")
    assert (
        public["Result"]["PrepareRun"]["ExecutionMetadata"]["Framework"]["Name"]
        == "CUSTOM"
    )
    assert report == before and WIRE_VERSION == 1
    guide = inbound("GetLocalEvalAgentIntegrationGuide", FIXTURE["guide"])["guide"]
    assert guide["codeExamples"] == FIXTURE["guide"]["Guide"]["CodeExamples"]


@pytest.mark.parametrize(
    "fields",
    [
        {"agentId": "a", "Top": {}},
        {"agentId": "a", "guideKey": None},
        {"agentId": "a", "unknown": "private"},
        {"agentId": "a", "WorkspaceId": "other"},
        {"AgentId": "a"},
    ],
)
@pytest.mark.asyncio
async def test_internal_unknown_null_and_wrong_scope_fields_fail_before_network(
    tmp_path, fields
):
    captured = []
    gateway = client_for(config(tmp_path), lambda request: captured.append(request))
    try:
        with pytest.raises(ProtocolError):
            await gateway.call("GetLocalEvalAgentIntegrationGuide", **fields)
        assert captured == []
    finally:
        await gateway._client.aclose()


@pytest.mark.parametrize(
    "action", ["ClaimEvalTargetAgentTasks", "ClaimEvalTargetAgentTasks20261207"]
)
@pytest.mark.asyncio
async def test_alternative_action_names_are_rejected_before_network(tmp_path, action):
    captured = []
    gateway = client_for(config(tmp_path), lambda request: captured.append(request))
    try:
        with pytest.raises(ProtocolError, match="UnsupportedGatewayAction"):
            await gateway.call(
                action, agentId="a", sessionId="s", queueMode="EXECUTION"
            )
        assert captured == []
    finally:
        await gateway._client.aclose()


@pytest.mark.parametrize("failure", ["timeout", "503", "cancel"])
@pytest.mark.asyncio
async def test_retry_and_cancellation_keep_same_route_body_and_token(
    tmp_path, monkeypatch, failure
):
    captured = []

    def respond(request):
        captured.append(request)
        if failure == "cancel":
            raise asyncio.CancelledError()
        if len(captured) == 1:
            if failure == "timeout":
                raise httpx.ReadTimeout("private timeout", request=request)
            return httpx.Response(
                503,
                json={
                    "ResponseMetadata": {
                        "Error": {"Code": "DependencyUnavailable", "Message": "private"}
                    }
                },
            )
        return httpx.Response(200, json=envelope({"Tasks": []}))

    async def immediate(_):
        pass

    monkeypatch.setattr("veadk.evolve.gateway.asyncio.sleep", immediate)
    gateway = client_for(config(tmp_path), respond)
    try:
        call = gateway.call(
            "ClaimEvalTargetAgentTask",
            agentId="a",
            sessionId="s",
            queueMode="EXECUTION",
            maxTasks=1,
            ClientToken="original",
        )
        if failure == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await call
            assert len(captured) == 1
        else:
            assert await call == {"tasks": []}
            assert len(captured) == 2 and captured[0].content == captured[1].content
        assert all(
            dict(request.url.params)
            == {"Action": "ClaimEvalTargetAgentTask", "Version": "2026-10-30"}
            for request in captured
        )
        assert all(
            json.loads(request.content)["ClientToken"] == "original"
            for request in captured
        )
    finally:
        await gateway._client.aclose()


@pytest.mark.parametrize(
    "value,allowed", [(2**63 - 1, True), (2**63, False), (True, False)]
)
def test_current_schema_enforces_exact_i64_sequence_bounds(value, allowed):
    fields = {
        "WorkspaceId": "w",
        "agentId": "a",
        "sessionId": "s",
        "heartbeatSequence": value,
        "health": {"status": "HEALTHY", "message": ""},
        "workspaceSync": {"pending": False, "message": ""},
        "activeTasks": [],
    }
    if allowed:
        assert (
            outbound("HeartbeatEvalTargetAgent", fields)["HeartbeatSequence"] == value
        )
    else:
        with pytest.raises(ProtocolError):
            outbound("HeartbeatEvalTargetAgent", fields)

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

"""Fixtures are serialized by actual RSI generated Go DTOs, not the SDK mapper."""

import copy
import json
from pathlib import Path

import httpx
import pytest

from veadk.evolve import EvolveRunner
from veadk.evolve.errors import GatewayError, ProtocolError
from veadk.evolve.gateway import EvolveClient

from .helpers import FakeGateway, MemoryObjects, adapter_factory, eventually
from .test_runtime import config

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/rsi-wire.generated.json").read_text()
)
MODEL = json.loads(
    (Path(__file__).parent / "fixtures/execution-model.json").read_text()
)
TYPES = list(FIXTURE["tasks"])


def client_for(cfg, responder):
    return EvolveClient(
        cfg,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(responder)),
        credentials_provider=lambda: ("fixture-ak", "fixture-sk", "fixture-sts"),
    )


def envelope(result):
    return {"ResponseMetadata": {"RequestId": "fixture-request"}, "Result": result}


@pytest.mark.parametrize("task_type", TYPES)
@pytest.mark.asyncio
async def test_real_generated_claim_and_report_roundtrip(tmp_path, task_type):
    cfg = config(tmp_path)
    fixture = FIXTURE["tasks"][task_type]
    captured = []

    def respond(request):
        body = json.loads(request.content)
        captured.append(body)
        if request.url.params["Action"] == "ClaimEvalTargetAgentTask":
            return httpx.Response(200, json=envelope(fixture["claim"]))
        return httpx.Response(200, json=envelope({"ReportId": body["ReportId"]}))

    gateway = client_for(cfg, respond)
    try:
        result = await gateway.call(
            "ClaimEvalTargetAgentTask",
            agentId="a",
            sessionId="session-1",
            queueMode="EXECUTION"
            if task_type not in {"StopRun", "CancelRollout"}
            else "CONTROL",
            maxTasks=1,
            ClientToken="stable",
        )
        internal = result["tasks"][0]["task"]
        arm = task_type[0].lower() + task_type[1:]
        assert (
            internal["payload"]
            == MODEL["tasks"][task_type]["claim"]["tasks"][0]["task"]["payload"][arm]
        )
        report = copy.deepcopy(MODEL["tasks"][task_type]["report"])
        report["result"] = report["result"][arm]
        await gateway.call("ReportEvalTargetAgentTask", task_type=task_type, **report)
        assert captured[-1] == fixture["report"]
        assert "task_type" not in captured[-1]
    finally:
        await gateway._client.aclose()


@pytest.mark.parametrize(
    "invalid", [{}, {"PrepareRun": {}, "Rollout": {}}, {"StopRun": {}}]
)
@pytest.mark.asyncio
async def test_wrong_zero_or_multiple_arms_are_rejected_at_gateway(tmp_path, invalid):
    fixture = copy.deepcopy(FIXTURE["tasks"]["PrepareRun"]["claim"])
    fixture["Tasks"][0]["Task"]["Payload"] = invalid
    gateway = client_for(
        config(tmp_path), lambda _: httpx.Response(200, json=envelope(fixture))
    )
    try:
        with pytest.raises(ProtocolError):
            await gateway.call(
                "ClaimEvalTargetAgentTask",
                agentId="a",
                sessionId="session-1",
                queueMode="EXECUTION",
                maxTasks=1,
                ClientToken="stable",
            )
    finally:
        await gateway._client.aclose()


@pytest.mark.asyncio
async def test_snapshot_gettask_guide_and_native_values(tmp_path):
    values = {
        "GetRunTaskSnapshot": FIXTURE["snapshot"],
        "GetEvalTargetAgentTask": FIXTURE["getTask"],
        "GetLocalEvalAgentIntegrationGuide": FIXTURE["guide"],
    }
    gateway = client_for(
        config(tmp_path),
        lambda request: httpx.Response(
            200, json=envelope(values[request.url.params["Action"]])
        ),
    )
    try:
        snapshot = await gateway.call(
            "GetRunTaskSnapshot",
            runId="run",
            includeRunnerState=False,
            pageNumber=1,
            pageSize=20,
        )
        assert snapshot["total"] == 6 and snapshot["pageNumber"] == 1
        rollout = next(t for t in snapshot["items"] if t["taskType"] == "Rollout")
        data = rollout["payload"]["case"]["data"]
        assert data == {
            "question": '你好\n"quoted"',
            "n": 9007199254740993,
            "zero": 0,
            "flag": False,
            "empty": [],
            "obj": {},
            "null": None,
        }
        assert (
            rollout["result"]["output"] == ""
            and rollout["result"]["artifactRefs"] == []
        )
        assert rollout["result"]["activation"]["buildGeneration"] == 9007199254740993
        task = (
            await gateway.call(
                "GetEvalTargetAgentTask",
                agentTaskId=FIXTURE["getTask"]["Task"]["AgentTaskId"],
            )
        )["task"]
        assert (
            task["result"]
            == MODEL["tasks"][task["taskType"]]["report"]["result"][
                task["taskType"][0].lower() + task["taskType"][1:]
            ]
        )
        guide = await gateway.call("GetLocalEvalAgentIntegrationGuide", agentId="a")
        assert guide["guide"]["protocolVersion"] == 1
    finally:
        await gateway._client.aclose()


@pytest.mark.asyncio
async def test_runner_start_does_not_read_guide(tmp_path):
    cfg = config(tmp_path)
    gateway = FakeGateway(cfg)
    original = gateway.call
    calls = []

    async def call(action, **fields):
        calls.append(action)
        if action == "GetLocalEvalAgentIntegrationGuide":
            raise GatewayError("IntegrationGuideUnavailable")
        return await original(action, **fields)

    gateway.call = call
    async with EvolveRunner(
        cfg,
        adapter_factory,
        _gateway=gateway,
        _objects=MemoryObjects(cfg.upload_location),
    ) as runner:
        await eventually(lambda: gateway.workspace is not None)
        assert runner._session_id
        assert "GetLocalEvalAgentIntegrationGuide" not in calls


@pytest.mark.parametrize(
    "mutation", ["missing-field", "null-required", "wrong-scalar", "overflow"]
)
@pytest.mark.asyncio
async def test_required_formal_payload_fields_rejected_before_execution(
    tmp_path, mutation
):
    fixture = copy.deepcopy(FIXTURE["tasks"]["PrepareRun"]["claim"])
    task = fixture["Tasks"][0]["Task"]
    if mutation == "missing-field":
        del task["Payload"]["PrepareRun"]["WorkspaceSnapshot"]
    if mutation == "null-required":
        task["Payload"]["PrepareRun"]["TargetRef"] = None
    if mutation == "wrong-scalar":
        task["Payload"]["PrepareRun"]["AdapterConfig"] = False
    if mutation == "overflow":
        task["Binding"]["BindingEpoch"] = 2**63
    gateway = client_for(
        config(tmp_path), lambda _: httpx.Response(200, json=envelope(fixture))
    )
    try:
        with pytest.raises(ProtocolError):
            await gateway.call(
                "ClaimEvalTargetAgentTask",
                agentId="a",
                sessionId="s",
                queueMode="EXECUTION",
                maxTasks=1,
                ClientToken="fixed",
            )
    finally:
        await gateway._client.aclose()


@pytest.mark.parametrize("state", ["RUNNING", "FAILED", "STOPPED"])
@pytest.mark.asyncio
async def test_non_success_reports_have_no_typed_success_result(tmp_path, state):
    report = copy.deepcopy(MODEL["tasks"]["Rollout"]["report"])
    report.pop("result")
    report["state"] = state
    if state == "FAILED":
        report["error"] = {"code": "AdapterFailed", "message": "safe failure"}
    captured = []

    def respond(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=envelope({"ReportId": report["reportId"]}))

    gateway = client_for(config(tmp_path), respond)
    try:
        await gateway.call("ReportEvalTargetAgentTask", task_type="Rollout", **report)
        expected = copy.deepcopy(FIXTURE["tasks"]["Rollout"]["report"])
        expected.pop("Result")
        expected["Status"] = {
            "RUNNING": "Running",
            "FAILED": "Failed",
            "STOPPED": "Stopped",
        }[state]
        if state == "FAILED":
            expected["Error"] = {"Code": "AdapterFailed", "Message": "safe failure"}
        assert captured == [expected] and "Result" not in captured[0]
    finally:
        await gateway._client.aclose()


@pytest.mark.asyncio
async def test_integration_guide_accepts_current_optional_guide_key(tmp_path):
    captured = []

    def respond(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=envelope(FIXTURE["guide"]))

    gateway = client_for(config(tmp_path), respond)
    try:
        result = await gateway.call(
            "GetLocalEvalAgentIntegrationGuide", agentId="a", guideKey="custom-default"
        )
        assert result["guide"]["protocolVersion"] == 1
        assert captured[0]["GuideKey"] == "custom-default" and "Top" not in captured[0]
    finally:
        await gateway._client.aclose()


@pytest.mark.parametrize(
    "action",
    [
        "RegisterLocalAgentRunner",
        "HeartbeatEvalTargetAgent",
        "CloseRunnerSession",
        "SyncEvalTargetAgentWorkspace",
        "ReportEvalTargetAgentTask",
    ],
)
@pytest.mark.asyncio
async def test_current_named_response_receipts_and_optional_top_omission(
    tmp_path, action
):
    from veadk.evolve import AdapterCapabilities

    requests = {
        "RegisterLocalAgentRunner": {
            "agentId": "a",
            "runnerName": "fixture",
            "sdkVersion": "0.1.0",
            "framework": "CUSTOM",
            "capabilities": AdapterCapabilities().to_dict(),
            "ClientToken": "stable",
        },
        "HeartbeatEvalTargetAgent": {
            "agentId": "a",
            "sessionId": "session-1",
            "heartbeatSequence": 1,
            "health": {"status": "HEALTHY", "message": ""},
            "workspaceSync": {"pending": False, "message": ""},
            "activeTasks": [],
        },
        "CloseRunnerSession": {
            "agentId": "a",
            "sessionId": "session-1",
            "ClientToken": "stable",
        },
        "SyncEvalTargetAgentWorkspace": {
            "agentId": "a",
            "sessionId": "session-1",
            "assets": [],
            "entries": [],
            "ClientToken": "stable",
        },
    }
    report = copy.deepcopy(MODEL["tasks"]["Rollout"]["report"])
    report["reportId"] = "report-1"
    report["result"] = report["result"]["rollout"]
    requests["ReportEvalTargetAgentTask"] = report
    receipt = FIXTURE["receipts"][action]
    captured = []

    def respond(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=envelope(receipt))

    gateway = client_for(config(tmp_path), respond)
    try:
        fields = requests[action]
        result = await gateway.call(
            action,
            **fields,
            **(
                {"task_type": "Rollout"}
                if action == "ReportEvalTargetAgentTask"
                else {}
            ),
        )
        assert result == MODEL["receipts"][action]
        assert "Top" not in captured[0] and captured[0]["WorkspaceId"] == "w"
    finally:
        await gateway._client.aclose()

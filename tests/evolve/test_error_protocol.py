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

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

from veadk.evolve.errors import ProtocolError
from veadk.evolve.protocol import inbound, outbound, validate

from .test_protocol_alignment import FIXTURE, MODEL


def failed_report():
    fields = copy.deepcopy(MODEL["tasks"]["Rollout"]["report"])
    fields.pop("result", None)
    fields["state"] = "FAILED"
    fields["error"] = {
        "code": "AdapterRunError",
        "message": "Local execution could not complete; inspect private state.",
        "details": {
            "exceptionType": "provider.AuthenticationError",
            "message": "invalid credential",
            "traceback": "original child stack",
            "requestId": "provider-request",
            "traceId": "provider-trace",
            "statusCode": 401,
            "truncated": False,
        },
    }
    return fields


def test_nested_error_mapping_report_and_both_queries_keep_detail_and_original_identity():
    fields = failed_report()
    wire = outbound("ReportEvalTargetAgentTask", fields, task_type="Rollout")
    details = wire["Error"]["Details"]
    assert details == {
        "ExceptionType": "provider.AuthenticationError",
        "Message": "invalid credential",
        "Traceback": "original child stack",
        "RequestId": "provider-request",
        "TraceId": "provider-trace",
        "StatusCode": 401,
        "Truncated": False,
    }
    for action in ("GetEvalTargetAgentTask", "GetRunTaskSnapshot"):
        request = {"WorkspaceId": "w", "includeErrorDetails": True}
        request["agentTaskId" if action == "GetEvalTargetAgentTask" else "runId"] = (
            "fixture-id"
        )
        assert outbound(action, request)["IncludeErrorDetails"] is True
        response = copy.deepcopy(
            FIXTURE["getTask"]
            if action == "GetEvalTargetAgentTask"
            else FIXTURE["snapshot"]
        )
        view = (
            response["Task"]
            if action == "GetEvalTargetAgentTask"
            else response["Tasks"][0]
        )
        view.pop("Result", None)
        view["Status"], view["Error"] = "Failed", wire["Error"]
        original_attempt = view["Attempt"]["AttemptId"]
        result = inbound(action, response)
        task = (
            result["task"] if action == "GetEvalTargetAgentTask" else result["items"][0]
        )
        assert task["error"] == fields["error"]
        assert task["attempt"]["attemptId"] == original_attempt


def test_default_summary_is_accepted_by_the_locked_sdk018_error_schema():
    old = json.loads(
        (
            Path(__file__).parent / "fixtures/sdk018-execution-error-schema.json"
        ).read_text()
    )
    validator = Draft202012Validator(old["ExecutionError"])
    wire = outbound("ReportEvalTargetAgentTask", failed_report(), task_type="Rollout")
    summary = {key: value for key, value in wire["Error"].items() if key != "Details"}
    validator.validate(summary)
    with pytest.raises(ValidationError):
        validator.validate(wire["Error"])
    # Historical errors remain readable by the new decoder.
    response = copy.deepcopy(FIXTURE["getTask"])
    response["Task"].pop("Result", None)
    response["Task"]["Status"], response["Task"]["Error"] = "Failed", summary
    assert "details" not in inbound("GetEvalTargetAgentTask", response)["task"]["error"]


@pytest.mark.parametrize("status", [99, 600, True, "401"])
def test_formal_schema_rejects_invalid_provider_status(status):
    wire = outbound("ReportEvalTargetAgentTask", failed_report(), task_type="Rollout")
    wire["Error"]["Details"]["StatusCode"] = status
    with pytest.raises(ProtocolError):
        validate("ReportEvalTargetAgentTask", "request", wire)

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

"""One boundary between generated RSI wire schema and the SDK execution model."""

from importlib.resources import files

from jsonschema import Draft202012Validator

from ._io import json_bytes, strict_json
from .errors import ProtocolError

ARMS = {
    name: name[0].lower() + name[1:]
    for name in (
        "PrepareRun",
        "Rollout",
        "UpdateSkill",
        "CancelRollout",
        "StopRun",
        "FinalizeRun",
    )
}
WIRE_VERSION = 1
_SCHEMA = strict_json(
    files("veadk.evolve").joinpath("contracts/rsi-wire-schema.json").read_bytes()
)
_MAPPING = strict_json(
    files("veadk.evolve").joinpath("contracts/openapi-field-mapping.json").read_bytes()
)["types"]
PUBLIC_FIELD_NAMES = frozenset(
    {field["publicField"] for fields in _MAPPING.values() for field in fields} - {"Top"}
    | {"Request", "Action", "Version", "N"}
)
_VALIDATORS = {}


def validate(action, kind, value):
    key = (action, kind)
    if key not in _VALIDATORS:
        if action not in _SCHEMA["actions"]:
            raise ProtocolError("UnsupportedGatewayAction")
        _VALIDATORS[key] = Draft202012Validator(
            {"$defs": _SCHEMA["$defs"], **_SCHEMA["actions"][action][kind]}
        )
    if next(_VALIDATORS[key].iter_errors(value), None) is not None:
        raise ProtocolError("InvalidProtocol" + kind.title())


def _map_fields(node, value, *, to_public):
    """Traverse formal DTOs only; native user JSON and ordinary strings remain opaque."""
    if value is None:
        return None  # The public schema rejects explicit null outside opaque JSON.
    if "$ref" in node:
        if not isinstance(value, dict):
            raise ProtocolError("InvalidProtocolObject")
        name = node["$ref"].removeprefix("#/$defs/")
        properties = _SCHEMA["$defs"][name]["properties"]
        mapping = {
            field["applicationField"] if to_public else field["publicField"]: field
            for field in _MAPPING[name]
            if field["publicField"] in properties
        }
        if set(value) - set(mapping):
            raise ProtocolError("UnknownProtocolField")
        result = {}
        for key, item in value.items():
            field = mapping[key]
            enums = field["enumValues"]
            if enums and item is not None:
                choices = (
                    enums
                    if to_public
                    else {public: local for local, public in enums.items()}
                )
                if not isinstance(item, str) or item not in choices:
                    raise ProtocolError("InvalidProtocolEnum")
                item = choices[item]
            public = field["publicField"]
            target = public if to_public else field["applicationField"]
            result[target] = _map_fields(properties[public], item, to_public=to_public)
        return result
    if node.get("type") == "array":
        if not isinstance(value, list):
            raise ProtocolError("InvalidProtocolArray")
        return [_map_fields(node["items"], item, to_public=to_public) for item in value]
    return value


def _arm(value, task_type):
    if task_type not in ARMS or not isinstance(value, dict):
        raise ProtocolError("UnknownTaskTypeOrBranch")
    present = [key for key in ARMS.values() if value.get(key) is not None]
    expected = ARMS[task_type]
    if present != [expected] or not isinstance(value[expected], dict):
        raise ProtocolError("TaskBranchMismatch")
    return value[expected]


def _task(value):
    # Parent response schema already checks all required generated DTO fields.
    result = dict(value)
    result["payload"] = _arm(value["payload"], value["taskType"])
    if not result["agentTaskId"] or not result["agentId"] or not result["runId"]:
        raise ProtocolError("MissingTaskIdentity")
    binding = result["binding"]
    if (
        binding["agentId"] != result["agentId"]
        or binding["runId"] != result["runId"]
        or binding["bindingEpoch"] < 1
        or result["controlRevision"] < 1
        or result["executionTimeoutSeconds"] < 1
    ):
        raise ProtocolError("InvalidTaskBindingOrNumbers")
    if value.get("result") is not None:
        if value["state"] != "SUCCEEDED":
            raise ProtocolError("ResultOnNonSuccessTask")
        result["result"] = _arm(value["result"], value["taskType"])
    elif value["state"] == "SUCCEEDED":
        raise ProtocolError("SuccessfulTaskWithoutResult")
    payload = result["payload"]
    if result["taskType"] == "PrepareRun" and not isinstance(
        payload["adapterConfig"], dict
    ):
        raise ProtocolError("AdapterConfigMustBeObject")
    if (
        result["taskType"] in {"PrepareRun", "Rollout"}
        and "targetInputField" in payload
    ):
        field = payload["targetInputField"]
        if not isinstance(field, str) or not field.strip():
            raise ProtocolError("InvalidTargetInputField")
    if result["taskType"] == "Rollout":
        if not isinstance(payload["case"]["data"], dict):
            raise ProtocolError("CaseDataMustBeObject")
    return result


def outbound(action, fields, *, task_type=None):
    if action not in _SCHEMA["actions"]:
        raise ProtocolError("UnsupportedGatewayAction")
    value = strict_json(json_bytes(fields))
    if action == "ReportEvalTargetAgentTask":
        if task_type not in ARMS:
            raise ProtocolError("ReportTaskTypeRequired")
        if value.get("state") == "SUCCEEDED":
            if not isinstance(value.get("result"), dict):
                raise ProtocolError("SuccessfulReportWithoutResult")
            value["result"] = {ARMS[task_type]: value["result"]}
            if value.get("error") is not None:
                raise ProtocolError("ErrorOnSuccessfulReport")
        elif value.get("state") in {"RUNNING", "FAILED", "STOPPED"}:
            if value.get("result") is not None:
                raise ProtocolError("ResultOnNonSuccessReport")
            if value["state"] == "FAILED" and not isinstance(value.get("error"), dict):
                raise ProtocolError("FailedReportWithoutError")
        else:
            raise ProtocolError("InvalidReportState")
    value = _map_fields(_SCHEMA["actions"][action]["request"], value, to_public=True)
    validate(action, "request", value)
    return value


def inbound(action, value):
    value = strict_json(json_bytes(value))
    validate(action, "response", value)
    value = _map_fields(_SCHEMA["actions"][action]["response"], value, to_public=False)
    if action == "ClaimEvalTargetAgentTask":
        tasks = []
        for item in value["tasks"]:
            task = _task(item["task"])
            # Attempt is optional in query DTOs, but allocation requires its identity.
            attempt = task.get("attempt")
            if not attempt or not attempt["attemptId"] or not attempt["sessionId"]:
                raise ProtocolError("ClaimAttemptIdentityMissing")
            tasks.append({**item, "task": task})
        return {**value, "tasks": tasks}
    if action == "GetEvalTargetAgentTask":
        return {**value, "task": _task(value["task"])}
    if action == "GetRunTaskSnapshot":
        return {**value, "items": [_task(item) for item in value["items"]]}
    return value

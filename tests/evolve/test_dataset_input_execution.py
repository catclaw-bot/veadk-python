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

"""Training and validation can use different columns even for the same dataset version."""

import copy

import pytest

from veadk.evolve.adapters.host import AdapterHost
from veadk.evolve.errors import ProtocolError
from veadk.evolve.protocol import inbound

from .input_adapter import selected_input_factory
from .test_protocol_alignment import FIXTURE


@pytest.mark.asyncio
async def test_rollout_input_field_overrides_legacy_run_field_without_contaminating_next_case(
    execution,
):
    _, _, executor, gateway, _, target, initial = execution
    await executor.host.close()
    executor.host = AdapterHost(selected_input_factory)
    await executor.host.open()
    try:
        prepare = gateway.task(
            "PrepareRun",
            {
                "targetRef": target,
                "workspaceSnapshot": initial,
                "adapterConfig": {},
                "targetInputField": "prompt",
            },
        )
        assert (await executor.execute(prepare))["state"] == "SUCCEEDED"
        case = {
            "caseRef": {
                "caseId": "same",
                "dataset": {"datasetId": "same", "versionId": "same"},
                "sourceItemId": "same",
            },
            "data": {
                "prompt": "training request",
                "validation_query": "validation request",
                "question": "must not be sent",
            },
        }
        for field, want in [
            ("prompt", "training request"),
            ("validation_query", "validation request"),
            ("prompt", "training request"),
        ]:
            task = gateway.task(
                "Rollout",
                {"expectedTargetRef": target, "case": case, "targetInputField": field},
            )
            result = await executor.execute(task)
            assert result["state"] == "SUCCEEDED", result
            assert result["result"]["output"] == "old:" + want
        assert (
            executor.store.get("run/" + prepare["runId"])["targetInputField"]
            == "prompt"
        )
    finally:
        await executor.host.close()


@pytest.mark.parametrize("field", ["", " \t ", None, 42])
def test_invalid_rollout_input_field_is_rejected_at_wire_boundary(field):
    wire = copy.deepcopy(FIXTURE["tasks"]["Rollout"]["claim"])
    wire["Tasks"][0]["Task"]["Payload"]["Rollout"]["TargetInputField"] = field
    with pytest.raises(ProtocolError):
        inbound("ClaimEvalTargetAgentTask", wire)

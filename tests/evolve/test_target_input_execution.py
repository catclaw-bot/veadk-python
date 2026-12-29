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

"""A platform-selected column survives disk reload and Skill replacement in a real spawn host."""

import pytest

from veadk.evolve import CaseInput, CaseRef
from veadk.evolve.adapters.host import AdapterHost
from veadk.evolve.errors import ProtocolError
from veadk.evolve.persistence import LocalStateStore

from .helpers import snapshot
from .input_adapter import selected_input_factory


@pytest.mark.asyncio
async def test_selected_input_survives_journal_reload_and_update_skill(execution):
    _, workspace, executor, gateway, objects, target, initial = execution
    await executor.host.close()
    host = AdapterHost(selected_input_factory)
    executor.host = host
    await host.open()
    try:
        task = gateway.task(
            "PrepareRun",
            {
                "targetRef": target,
                "workspaceSnapshot": initial,
                "adapterConfig": {"inputField": "question"},
                "targetInputField": "prompt",
            },
        )
        prepared = await executor.execute(task)
        assert prepared["state"] == "SUCCEEDED", prepared
        executor.store = LocalStateStore(executor.store.directory)
        assert (
            executor.store.get("run/" + task["runId"])["targetInputField"] == "prompt"
        )
        case = {
            "caseRef": {
                "caseId": "case",
                "dataset": {"datasetId": "d", "versionId": "v"},
                "sourceItemId": "i",
            },
            "data": {
                "prompt": "chosen input",
                "question": "must not be sent",
                "reference_answer": "grading only",
            },
        }
        first = await executor.execute(
            gateway.task("Rollout", {"expectedTargetRef": target, "case": case})
        )
        assert (
            first["state"] == "SUCCEEDED"
            and first["result"]["output"] == "old:chosen input"
        ), first
        (workspace.root / "skills/example/SKILL.md").write_text("new:")
        scan = workspace.scan()
        candidate = await snapshot(
            objects, workspace.root, scan["assets"], "candidate-rev"
        )
        next_target = target | {"revisionId": "candidate-rev"}
        update = await executor.execute(
            gateway.task(
                "UpdateSkill",
                {
                    "targetRef": next_target,
                    "workspaceSnapshot": candidate,
                    "expectedActivationId": prepared["result"]["activation"][
                        "activationId"
                    ],
                },
            )
        )
        assert update["state"] == "SUCCEEDED", update
        second = await executor.execute(
            gateway.task("Rollout", {"expectedTargetRef": next_target, "case": case})
        )
        assert (
            second["state"] == "SUCCEEDED"
            and second["result"]["output"] == "new:chosen input"
        ), second
        assert (
            executor.store.get("run/" + task["runId"])["targetInputField"] == "prompt"
        )
        assert case["data"]["reference_answer"] == "grading only"
    finally:
        await host.close()


def test_selected_field_is_required_but_preserves_native_json_and_original_data():
    ref = CaseRef("case", {"datasetId": "d", "versionId": "v"}, "i")
    case = CaseInput(
        ref,
        {"payload": {"n": 9007199254740993, "flag": False}, "reference": "label"},
        target_input_field="payload",
    )
    assert case.input["n"] == 9007199254740993 and case.input["flag"] is False
    assert case.data["reference"] == "label"
    with pytest.raises(ProtocolError, match="TargetInputFieldMissing"):
        CaseInput(
            ref,
            {"question": "do not silently substitute"},
            target_input_field="missing",
        )

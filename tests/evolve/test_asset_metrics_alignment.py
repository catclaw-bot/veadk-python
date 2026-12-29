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

"""The asset/metrics handoff changes the wire and source publication contract."""

import copy
import json
import shutil
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

from veadk.evolve.errors import ProtocolError, TransportError
from veadk.evolve.protocol import inbound, outbound
from veadk.evolve.workspace import Workspace

from .helpers import FakeGateway, snapshot
from .test_openapi_recovery import immediate
from .test_protocol_alignment import FIXTURE, MODEL
from .test_recovery_edges import bare_runner
from .test_runtime import case, config


def test_prepare_uses_public_adapter_config_without_recasing_native_json():
    claim = copy.deepcopy(FIXTURE["tasks"]["PrepareRun"]["claim"])
    payload = claim["Tasks"][0]["Task"]["Payload"]["PrepareRun"]
    payload.pop("adapterConfig", None)
    raw = {
        "Raw": '{"Status":"RUNNING"}',
        "Status": "FAILED",
        "n": 9007199254740993,
        "values": [None, [], {}, 0, False, ""],
    }
    payload["AdapterConfig"] = copy.deepcopy(raw)
    local = inbound("ClaimEvalTargetAgentTask", claim)
    assert local["tasks"][0]["task"]["payload"]["adapterConfig"] == raw
    assert payload["AdapterConfig"] == raw


def test_obsolete_adapter_config_wire_spelling_is_rejected():
    claim = copy.deepcopy(FIXTURE["tasks"]["PrepareRun"]["claim"])
    payload = claim["Tasks"][0]["Task"]["Payload"]["PrepareRun"]
    payload.pop("AdapterConfig", None)
    payload["adapterConfig"] = {}
    with pytest.raises(ProtocolError):
        inbound("ClaimEvalTargetAgentTask", claim)


@pytest.mark.parametrize("populated", [False, True])
@pytest.mark.asyncio
async def test_upgrade_republishes_unchanged_source_once_with_a_new_token(
    tmp_path, populated
):
    cfg = config(tmp_path)
    gateway = FakeGateway(cfg)
    runner, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
    objects = runner.objects
    runner.workspace = Workspace(
        cfg.workspace_path, workspace_id="w", agent_id="a"
    ).open()
    runner._session_id = gateway.session
    calls = []
    original = gateway.call

    async def call(action, **fields):
        if action == "SyncEvalTargetAgentWorkspace":
            calls.append(copy.deepcopy(fields))
        return await original(action, **fields)

    gateway.call = call
    try:
        (runner.workspace.root / "prompts/empty-dir").mkdir()
        (runner.workspace.root / "prompts/empty-file").write_bytes(b"")
        if populated:
            skill = runner.workspace.root / "skills/ticket"
            skill.mkdir()
            (skill / "SKILL.md").write_text("original")
        # This index was confirmed before the platform began publishing source versions.
        await runner._sync_once()
        index = runner.store.get("workspaceSyncIndex")
        index.pop("sourceSyncVersion", None)
        runner.store.commit({"workspaceSyncIndex": index})
        prior_token = calls[0]["ClientToken"]
        calls.clear()
        object_count = len(objects.data)
        await runner._sync_once()
        assert len(calls) == 1, (
            "unchanged source still needs a new publication transaction"
        )
        assert calls[0]["ClientToken"] != prior_token
        assert calls[0]["assets"] == index["assets"]
        assert {entry["path"] for entry in calls[0]["entries"]} >= {
            "prompts/empty-dir",
            "prompts/empty-file",
            "manifest.yaml",
        }
        assert len(objects.data) == object_count, (
            "immutable unchanged objects may be reused"
        )
        await runner._sync_once()
        assert len(calls) == 1
        restarted, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
        restarted.workspace, restarted._session_id = runner.workspace, gateway.session
        await restarted._sync_once()
        assert len(calls) == 1, "the upgrade marker must survive process reconstruction"
    finally:
        runner.workspace.close()


@pytest.mark.asyncio
async def test_unknown_old_sync_replays_before_new_contract_publication(
    tmp_path, monkeypatch
):
    cfg = config(tmp_path)
    gateway = FakeGateway(cfg)
    runner, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
    workspace = Workspace(cfg.workspace_path, workspace_id="w", agent_id="a").open()
    runner.workspace, runner._session_id = workspace, gateway.session
    original = gateway.call
    calls = []
    lose = False

    async def call(action, **fields):
        if action == "SyncEvalTargetAgentWorkspace":
            calls.append(copy.deepcopy(fields))
            result = await original(action, **fields)
            if lose:
                raise TransportError("SimulatedLostACK")
            return result
        return await original(action, **fields)

    gateway.call = call
    monkeypatch.setattr("veadk.evolve.gateway.asyncio.sleep", immediate)
    try:
        await runner._sync_once()
        old_index = runner.store.get("workspaceSyncIndex")
        old_index.pop("sourceSyncVersion", None)
        old_fields = {**calls[-1], "ClientToken": "unknown-before-upgrade"}
        runner.store.commit(
            {
                "pendingSync": {
                    "fields": old_fields,
                    "index": old_index,
                    "generation": runner._generation,
                    "sendState": "UNKNOWN",
                }
            }
        )
        (workspace.root / "prompts/new.txt").write_text(
            "changed after the original request"
        )
        lose = True
        with pytest.raises(TransportError):
            await runner._sync_once()
        assert runner.store.get("pendingSync")["fields"] == old_fields
        resumed, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
        resumed.workspace, resumed._session_id = workspace, gateway.session
        lose = False
        await resumed._sync_once()
        assert calls[-1] == calls[-2] == old_fields
        assert resumed._sync_pending, (
            "an old successful replay does not publish source versions"
        )
        await resumed._sync_once()
        assert calls[-1]["ClientToken"] != old_fields["ClientToken"]
        assert "prompts/new.txt" in {entry["path"] for entry in calls[-1]["entries"]}
        assert not resumed._sync_pending
    finally:
        workspace.close()


@pytest.mark.parametrize("task_type", list(FIXTURE["tasks"]))
def test_each_task_rejects_missing_identity_and_preserves_failure_semantics(task_type):
    claim = copy.deepcopy(FIXTURE["tasks"][task_type]["claim"])
    del claim["Tasks"][0]["Task"]["Attempt"]
    with pytest.raises(ProtocolError):
        inbound("ClaimEvalTargetAgentTask", claim)
    fact = copy.deepcopy(MODEL["tasks"][task_type]["report"])
    fact.pop("result")
    fact.update(
        state="FAILED", error={"code": "AdapterRunError", "message": "safe failure"}
    )
    public = outbound("ReportEvalTargetAgentTask", fact, task_type=task_type)
    assert public["Status"] == "Failed" and "Result" not in public
    assert public["Error"] == {"Code": "AdapterRunError", "Message": "safe failure"}
    fact.pop("error")
    with pytest.raises(ProtocolError, match="FailedReportWithoutError"):
        outbound("ReportEvalTargetAgentTask", fact, task_type=task_type)


@pytest.mark.asyncio
async def test_delayed_prepare_and_updates_use_frozen_history_after_source_deletion(
    execution,
):
    _, workspace, executor, gateway, objects, target, first = execution
    (workspace.root / "prompts/context.txt").write_text("frozen dependency")
    scan = workspace.scan()
    frozen = await snapshot(
        objects, workspace.root, scan["assets"], target["revisionId"]
    )
    (workspace.root / "skills/example/SKILL.md").write_text("candidate:")
    candidate = await snapshot(
        objects, workspace.root, scan["assets"], "revision-candidate"
    )
    shutil.rmtree(workspace.root / "skills/example")
    (workspace.root / "prompts/context.txt").write_text(
        "live dependency changed after Execute"
    )
    assert workspace.scan()["assets"] == []
    prepare_task = gateway.task(
        "PrepareRun",
        {
            "targetRef": target,
            "workspaceSnapshot": frozen,
            "adapterConfig": {},
        },
    )
    prepared = await executor.execute(prepare_task)
    assert prepared["state"] == "SUCCEEDED", prepared
    activation = prepared["result"]["activation"]
    assert activation["targetRef"] == target
    assert activation["contentDigest"] == frozen["manifest"]["sha256"]
    runtime = Path(executor.store.get("run/run-1")["workspace"])
    assert (runtime / "prompts/context.txt").read_text() == "frozen dependency"
    candidate_target = {**target, "revisionId": "revision-candidate"}
    update = gateway.task(
        "UpdateSkill",
        {
            "targetRef": candidate_target,
            "workspaceSnapshot": candidate,
            "expectedActivationId": activation["activationId"],
        },
    )
    updated = await executor.execute(update)
    assert updated["state"] == "SUCCEEDED", updated
    rollout = gateway.task(
        "Rollout", {"expectedTargetRef": candidate_target, "case": case()}
    )
    gateway.lose_terminal_ack = True
    fact = await executor.execute(rollout)
    assert fact["result"]["output"] == "candidate:question"
    assert (
        fact["result"]["activation"]["contentDigest"] == candidate["manifest"]["sha256"]
    )
    repeated = await executor.execute(rollout)
    assert repeated["reportId"] == fact["reportId"]
    assert next(runtime.parent.rglob("calls.txt")).read_text() == "called\n"
    gateway.allowed_finalize = "finalize"
    final = await executor.execute(
        gateway.task("FinalizeRun", {}, identifier="finalize")
    )
    assert final["state"] == "SUCCEEDED"
    assert not (workspace.root / "skills/example").exists()
    assert (
        (workspace.root / "prompts/context.txt")
        .read_text()
        .startswith("live dependency")
    )


@pytest.mark.asyncio
async def test_missing_frozen_object_does_not_fall_back_to_live_source(execution):
    _, workspace, executor, gateway, objects, target, first = execution
    del objects.data[first["manifest"]["key"]]
    task = gateway.task(
        "PrepareRun",
        {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
    )
    assert (await executor.execute(task))["state"] == "FAILED"
    assert not executor.store.get("run/run-1", {}).get("activation")
    assert (workspace.root / "skills/example/SKILL.md").read_text() == "old:"


def test_task_example_matches_current_asset_and_two_dataset_contract():
    root = Path(__file__).parent / "fixtures"
    config = json.loads((root / "task-config.example.json").read_text())
    schema = json.loads((root / "openapi.schema.json").read_text())
    Draft202012Validator(
        {"$defs": schema["$defs"], "$ref": "#/$defs/EvolveTaskConfigInput"}
    ).validate(config)
    assert set(config["Datasets"]) == {"Training", "Validation"}
    assert config["EvolveTarget"]["AssetType"] == "Skill" and "Target" not in config
    auxiliary = config["Evaluators"][1]
    assert auxiliary["Constraint"] == {"Operator": "GreaterOrEqual", "Threshold": 0}
    request = {
        "WorkspaceId": "w",
        "TaskId": "task",
        "ExpectedTaskVersion": 1,
        "Config": config,
    }
    with pytest.raises(ValidationError) as caught:
        Draft202012Validator(
            {
                "$defs": schema["$defs"],
                **schema["actions"]["UpdateEvolveTask"]["request"],
            }
        ).validate(request)
    assert caught.value.validator == "additionalProperties"

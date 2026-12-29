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
from pathlib import Path

import pytest
import pytest_asyncio

from veadk.evolve import EvolveRunner, RunnerConfig, UploadLocation
from veadk.evolve.adapters.host import AdapterHost
from veadk.evolve.errors import AdapterRunError, GatewayError
from veadk.evolve.executor import LocalExecutor
from veadk.evolve.persistence import LocalStateStore
from veadk.evolve.workspace import Workspace

from .helpers import FakeGateway, MemoryObjects, adapter_factory, eventually, snapshot


def config(tmp_path):
    return RunnerConfig(
        workspace_id="w",
        agent_id="a",
        upload_location=UploadLocation(
            "account", "cn-beijing", "agentkit-platform-test", "w/a"
        ),
        workspace_path=tmp_path / "workspace",
        heartbeat_interval_seconds=0.1,
        session_timeout_seconds=10,
        workspace_sync_debounce_seconds=0.05,
        workspace_rescan_interval_seconds=0.3,
        execution_poll_interval_seconds=0.05,
        control_poll_interval_seconds=0.05,
        shutdown_grace_seconds=0.2,
    )


@pytest_asyncio.fixture
async def execution(tmp_path):
    cfg = config(tmp_path)
    workspace = Workspace(cfg.workspace_path, workspace_id="w", agent_id="a").open()
    skill = workspace.root / "skills/example"
    skill.mkdir()
    (skill / "SKILL.md").write_text("old:")
    # Candidate fixtures preserve the frozen source label while changing only Skill bytes.
    # Automatic source publication is covered independently in test_workspace.
    import yaml

    workspace.scan()
    manifest = workspace.root / "manifest.yaml"
    value = yaml.safe_load(manifest.read_text())
    value["assets"][0]["assetVersion"] = "fixture-source-v1"
    manifest.write_text(yaml.safe_dump(value))
    scan = workspace.scan()
    objects = MemoryObjects(cfg.upload_location)
    first = await snapshot(objects, workspace.root, scan["assets"], "revision-1")
    gateway = FakeGateway(cfg)
    store = LocalStateStore(workspace.root / ".rsi")
    host = AdapterHost(adapter_factory)
    await host.open()
    executor = LocalExecutor(
        cfg, store, host, gateway, objects, lambda: gateway.session
    )
    target = {
        "agentId": "a",
        "targetType": "SKILL",
        "targetId": scan["assets"][0]["assetId"],
        "revisionId": "revision-1",
    }
    try:
        yield cfg, workspace, executor, gateway, objects, target, first
    finally:
        await host.close()
        workspace.close()


def case(question="question", **data):
    return {
        "caseRef": {
            "caseId": "case-1",
            "dataset": {"datasetId": "dataset", "versionId": "release"},
            "sourceItemId": "item",
        },
        "data": {"question": question, **data},
    }


async def prepare(execution, adapter_config=None):
    cfg, workspace, executor, gateway, objects, target, first = execution
    task = gateway.task(
        "PrepareRun",
        {
            "targetRef": target,
            "workspaceSnapshot": first,
            "adapterConfig": adapter_config or {},
        },
    )
    fact = await executor.execute(task)
    assert fact["state"] == "SUCCEEDED", fact
    return fact


@pytest.mark.asyncio
async def test_late_close_from_old_binding_preserves_current_instance(execution):
    _, _, executor, gateway, _, target, _ = execution
    await prepare(execution)
    with pytest.raises(AdapterRunError):
        await executor.host.call(
            "close_agent",
            {
                "runId": "old-run",
                "bindingId": "old-binding",
                "bindingEpoch": 1,
                "activationId": "old-activation",
            },
        )
    fact = await executor.execute(
        gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    )
    assert fact["state"] == "SUCCEEDED", fact
    assert fact["result"]["output"] == "old:question"


@pytest.mark.asyncio
async def test_multiple_historical_journals_select_only_fresh_bound_owner(execution):
    cfg, _, executor, gateway, _, _, _ = execution
    await prepare(execution)
    active = executor.store.get("run/run-1")
    historical = active | {
        "runId": "old-run",
        "binding": active["binding"]
        | {
            "runId": "old-run",
            "bindingId": "old-binding",
            "bindingEpoch": 1,
        },
    }
    await executor.save_run("old-run", historical)
    runner = EvolveRunner(cfg, adapter_factory, _gateway=gateway)
    runner.store, runner.executor, runner._session_id = (
        executor.store,
        executor,
        gateway.session,
    )
    assert runner._observation() is None
    await runner._select_observation_owner()
    assert runner._observation()["runId"] == "run-1"
    assert executor.store.get("run/old-run") == historical
    original_call = gateway.call

    async def missing_history(action, **fields):
        if action == "GetRunTaskSnapshot" and fields.get("runId") == "old-run":
            raise GatewayError("ResourceNotFound")
        return await original_call(action, **fields)

    gateway.call = missing_history
    await runner._select_observation_owner()
    assert runner._observation()["runId"] == "run-1"
    assert executor.store.get("run/old-run") == historical


@pytest.mark.asyncio
async def test_prepare_rollout_update_and_finalize_keep_source_and_instance_versions(
    execution,
):
    cfg, workspace, executor, gateway, objects, target, first = execution
    prepared = await prepare(execution)
    rollout = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    fact = await executor.execute(rollout)
    assert fact["result"]["output"] == "old:question"
    (workspace.root / "skills/example/SKILL.md").write_text("new:")
    scan = workspace.scan()
    second = await snapshot(objects, workspace.root, scan["assets"], "revision-2")
    next_target = target | {"revisionId": "revision-2"}
    update = gateway.task(
        "UpdateSkill",
        {
            "targetRef": next_target,
            "workspaceSnapshot": second,
            "expectedActivationId": prepared["result"]["activation"]["activationId"],
        },
    )
    updated = await executor.execute(update)
    assert updated["state"] == "SUCCEEDED", updated
    assert updated["result"]["activation"]["buildGeneration"] == 2
    later = gateway.task("Rollout", {"expectedTargetRef": next_target, "case": case()})
    assert (await executor.execute(later))["result"]["output"] == "new:question"
    assert (workspace.root / "skills/example/SKILL.md").read_text() == "new:"
    gateway.allowed_finalize = "finalize"
    final = gateway.task("FinalizeRun", {}, identifier="finalize")
    assert (await executor.execute(final))["result"] == {"localRunState": "FINALIZED"}
    assert not Path(executor.store.get("run/run-1")["workspace"]).exists()
    assert (workspace.root / "skills/example/SKILL.md").exists()


@pytest.mark.asyncio
async def test_lost_terminal_ack_retries_fact_without_repeating_agent(execution):
    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)
    rollout = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    gateway.lose_terminal_ack = True
    fact = await executor.execute(rollout)
    assert fact["state"] == "SUCCEEDED"
    assert len(executor.store.pending_reports()) == 1
    repeated = await executor.execute(rollout)
    assert repeated["reportId"] == fact["reportId"]
    assert executor.store.pending_reports() == []
    assert (
        next((cfg.workspace_path / ".rsi/runs").rglob("calls.txt")).read_text()
        == "called\n"
    )


@pytest.mark.asyncio
async def test_stop_waits_for_actual_call_and_cancel_has_separate_fact(execution):
    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)
    rollout = gateway.task(
        "Rollout", {"expectedTargetRef": target, "case": case(waitCancel=True)}
    )
    operation = asyncio.create_task(executor.execute(rollout))
    await eventually(
        lambda: bool(list((cfg.workspace_path / ".rsi/runs").rglob("calls.txt")))
    )
    cancel = gateway.task(
        "CancelRollout",
        {
            "targetAgentTaskId": rollout["agentTaskId"],
            "targetAttemptId": rollout["attempt"]["attemptId"],
        },
    )
    cancelled = await executor.execute(cancel)
    finished = await operation
    assert cancelled["result"]["targetExecution"]["reportId"] == finished["reportId"]
    assert cancelled["reportId"] != finished["reportId"]
    gateway.revision = 2
    gateway.blocked = True
    stop = gateway.task("StopRun", {})
    assert (await executor.execute(stop))["result"]["newExecutionBlocked"] is True
    blocked = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    assert (await executor.execute(blocked))["state"] == "STOPPED"


@pytest.mark.asyncio
async def test_new_control_fence_during_build_prevents_activation(execution):
    cfg, workspace, executor, gateway, objects, target, first = execution
    task = gateway.task(
        "PrepareRun",
        {
            "targetRef": target,
            "workspaceSnapshot": first,
            "adapterConfig": {"buildDelay": 0.3},
        },
    )
    operation = asyncio.create_task(executor.execute(task))
    await eventually(
        lambda: executor.store.get("run/run-1", {}).get("buildingActivationId")
    )
    gateway.revision = 2
    gateway.blocked = True
    fact = await operation
    assert fact["state"] == "STOPPED"
    assert not executor.store.get("run/run-1").get("activation")


@pytest.mark.asyncio
async def test_empty_runner_initializes_then_syncs_added_skill_without_restart(
    tmp_path,
):
    cfg = config(tmp_path)
    gateway = FakeGateway(cfg)
    objects = MemoryObjects(cfg.upload_location)
    async with EvolveRunner(
        cfg, adapter_factory, _gateway=gateway, _objects=objects
    ) as runner:
        await eventually(
            lambda: gateway.workspace is not None and not runner._sync_pending
        )
        assert gateway.workspace["assets"] == []
        assert (cfg.workspace_path / "manifest.yaml").exists()
        skill = cfg.workspace_path / "skills/after-start"
        skill.mkdir()
        (skill / "SKILL.md").write_text("late:")
        await eventually(
            lambda: gateway.workspace
            and len(gateway.workspace["assets"]) == 1
            and not runner._sync_pending
        )
        assert gateway.workspace["assets"][0]["relativePath"] == "skills/after-start"
        assert len(gateway.heartbeats) >= 2
        assert [item["heartbeatSequence"] for item in gateway.heartbeats] == sorted(
            {item["heartbeatSequence"] for item in gateway.heartbeats}
        )


@pytest.mark.asyncio
async def test_blocking_adapter_does_not_block_runner_heartbeats(tmp_path):
    cfg = config(tmp_path)
    gateway = FakeGateway(cfg)
    objects = MemoryObjects(cfg.upload_location)
    async with EvolveRunner(
        cfg, adapter_factory, _gateway=gateway, _objects=objects
    ) as runner:
        skill = cfg.workspace_path / "skills/agent"
        skill.mkdir()
        (skill / "SKILL.md").write_text("prefix:")
        await eventually(
            lambda: gateway.workspace
            and gateway.workspace["assets"]
            and not runner._sync_pending
        )
        scan = runner.workspace.scan()
        first = await snapshot(objects, cfg.workspace_path, scan["assets"], "r1")
        target = {
            "agentId": "a",
            "targetType": "SKILL",
            "targetId": scan["assets"][0]["assetId"],
            "revisionId": "r1",
        }
        task = gateway.task(
            "PrepareRun",
            {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
        )
        gateway.queues["EXECUTION"].append({"task": task, "renewAfterSeconds": 1})
        await eventually(
            lambda: gateway.tasks[task["agentTaskId"]].get("state") == "SUCCEEDED"
        )
        task = gateway.task(
            "Rollout", {"expectedTargetRef": target, "case": case(block=0.7)}
        )
        before = len(gateway.heartbeats)
        gateway.queues["EXECUTION"].append({"task": task, "renewAfterSeconds": 1})
        await eventually(
            lambda: gateway.tasks[task["agentTaskId"]].get("state") == "SUCCEEDED"
        )
        assert len(gateway.heartbeats) - before >= 3


@pytest.mark.asyncio
async def test_runner_stop_finishes_after_active_rollout_without_stopping_execution_loop(
    tmp_path,
):
    cfg = config(tmp_path)
    gateway = FakeGateway(cfg)
    objects = MemoryObjects(cfg.upload_location)
    async with EvolveRunner(
        cfg, adapter_factory, _gateway=gateway, _objects=objects
    ) as runner:
        skill = cfg.workspace_path / "skills/agent"
        skill.mkdir()
        (skill / "SKILL.md").write_text("prefix:")
        await eventually(
            lambda: gateway.workspace
            and gateway.workspace["assets"]
            and not runner._sync_pending
        )
        scan = runner.workspace.scan()
        first = await snapshot(objects, cfg.workspace_path, scan["assets"], "r1")
        target = {
            "agentId": "a",
            "targetType": "SKILL",
            "targetId": scan["assets"][0]["assetId"],
            "revisionId": "r1",
        }
        prepared = gateway.task(
            "PrepareRun",
            {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
        )
        gateway.queues["EXECUTION"].append({"task": prepared, "renewAfterSeconds": 1})
        await eventually(
            lambda: gateway.tasks[prepared["agentTaskId"]].get("state") == "SUCCEEDED"
        )
        rollout = gateway.task(
            "Rollout", {"expectedTargetRef": target, "case": case(waitCancel=True)}
        )
        gateway.queues["EXECUTION"].append({"task": rollout, "renewAfterSeconds": 1})
        await eventually(
            lambda: bool(list((cfg.workspace_path / ".rsi/runs").rglob("calls.txt")))
        )
        gateway.revision = 2
        gateway.blocked = True
        stop = gateway.task("StopRun", {})
        gateway.queues["CONTROL"].append({"task": stop, "renewAfterSeconds": 1})
        await eventually(
            lambda: gateway.tasks[rollout["agentTaskId"]].get("confirmedReportId")
        )
        await eventually(
            lambda: gateway.tasks[stop["agentTaskId"]].get("state") == "SUCCEEDED"
        )
        summary = gateway.tasks[stop["agentTaskId"]]["result"]["settledExecutions"]
        assert summary == [
            {
                "agentTaskId": rollout["agentTaskId"],
                "attemptId": rollout["attempt"]["attemptId"],
                "state": "SUCCEEDED",
                "reportId": gateway.tasks[rollout["agentTaskId"]]["confirmedReportId"],
            }
        ]
        assert not next(
            task for task in runner._background if task.get_name() == "evolve-execution"
        ).done()
        assert (
            next((cfg.workspace_path / ".rsi/runs").rglob("calls.txt")).read_text()
            == "called\n"
        )


@pytest.mark.asyncio
async def test_required_trajectory_failure_keeps_actual_output_and_never_reexecutes(
    execution,
):
    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)
    task = gateway.task(
        "Rollout",
        {"expectedTargetRef": target, "case": case(), "requireTrajectory": True},
    )
    fact = await executor.execute(task)
    assert fact["state"] == "FAILED"
    output = next((cfg.workspace_path / ".rsi/runs").rglob("execution-output.json"))
    assert "old:question" in output.read_text()
    repeated = await executor.execute(task)
    assert repeated["reportId"] == fact["reportId"]
    assert (
        next((cfg.workspace_path / ".rsi/runs").rglob("calls.txt")).read_text()
        == "called\n"
    )


@pytest.mark.asyncio
async def test_candidate_cannot_modify_prompt_outside_target(execution):
    cfg, workspace, executor, gateway, objects, target, first = execution
    prepared = await prepare(execution)
    (workspace.root / "prompts/forbidden.md").write_text("changed outside target")
    scan = workspace.scan()
    bad = await snapshot(objects, workspace.root, scan["assets"], "bad")
    task = gateway.task(
        "UpdateSkill",
        {
            "targetRef": target | {"revisionId": "bad"},
            "workspaceSnapshot": bad,
            "expectedActivationId": prepared["result"]["activation"]["activationId"],
        },
    )
    fact = await executor.execute(task)
    assert fact["state"] == "FAILED"
    runtime = Path(executor.store.get("run/run-1")["workspace"])
    assert not (runtime / "prompts/forbidden.md").exists()


@pytest.mark.asyncio
async def test_old_terminal_report_uses_new_uploader_without_changing_original_fact(
    execution,
):
    cfg, workspace, executor, gateway, objects, target, first = execution
    gateway.lose_terminal_ack = True
    original = await prepare(execution)
    gateway.session = "session-2"
    await executor.flush_reports()
    stored = executor.store.get("report/" + original["reportId"])
    assert stored["acked"] is True
    assert stored["fact"]["originSessionId"] == "session-1"
    assert stored["fact"] == original


@pytest.mark.asyncio
async def test_deadline_waits_for_blocking_call_to_really_finish(execution):
    import time

    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)
    task = gateway.task(
        "Rollout", {"expectedTargetRef": target, "case": case(block=1.2)}, timeout=1
    )
    start = time.monotonic()
    fact = await executor.execute(task)
    assert time.monotonic() - start >= 1.15
    assert fact["state"] == "FAILED"
    assert fact["error"]["code"] == "ExecutionTimeout"


@pytest.mark.asyncio
async def test_lost_claim_response_reuses_original_token_and_calls_once(tmp_path):
    from veadk.evolve.errors import TransportError

    cfg = config(tmp_path)
    gateway = FakeGateway(cfg)
    objects = MemoryObjects(cfg.upload_location)
    original_call = gateway.call
    tokens = []
    dropped = False

    async def call(action, **fields):
        nonlocal dropped
        result = await original_call(action, **fields)
        if (
            action == "ClaimEvalTargetAgentTask"
            and fields["queueMode"] == "EXECUTION"
            and result["tasks"]
        ):
            tokens.append(fields["ClientToken"])
            if not dropped:
                dropped = True
                raise TransportError("LostClaimResponse")
        return result

    gateway.call = call
    async with EvolveRunner(
        cfg, adapter_factory, _gateway=gateway, _objects=objects
    ) as runner:
        skill = cfg.workspace_path / "skills/agent"
        skill.mkdir()
        (skill / "SKILL.md").write_text("prefix:")
        scan = runner.workspace.scan()
        first = await snapshot(objects, cfg.workspace_path, scan["assets"], "r1")
        target = {
            "agentId": "a",
            "targetType": "SKILL",
            "targetId": scan["assets"][0]["assetId"],
            "revisionId": "r1",
        }
        task = gateway.task(
            "PrepareRun",
            {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
        )
        gateway.queues["EXECUTION"].append({"task": task, "renewAfterSeconds": 1})
        await eventually(
            lambda: gateway.tasks[task["agentTaskId"]].get("state") == "SUCCEEDED"
        )
        assert len(tokens) == 2 and tokens[0] == tokens[1]


@pytest.mark.asyncio
async def test_stop_waits_for_unknown_claim_response_before_settling_its_batch(
    execution,
):
    from veadk.evolve._io import digest, json_bytes

    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)
    rollout = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    await executor.commit(
        {"claim/EXECUTION": {"fields": {"ClientToken": "unknown-claim"}}}
    )
    gateway.revision = 2
    gateway.blocked = True
    stop = gateway.task("StopRun", {})
    stopping = asyncio.create_task(executor.execute(stop))
    await asyncio.sleep(0.15)
    assert not stopping.done(), (
        "StopRun cannot finish while an earlier Claim response is unknown"
    )
    await executor.commit(
        {
            "claim/EXECUTION": None,
            "task/" + rollout["attempt"]["attemptId"]: {
                "task": rollout,
                "fingerprint": digest(json_bytes(rollout)),
                "state": "PENDING",
            },
        }
    )
    settled = await asyncio.wait_for(stopping, 5)
    assert settled["state"] == "SUCCEEDED"
    assert len(settled["result"]["settledExecutions"]) == 1
    assert settled["result"]["settledExecutions"][0]["state"] == "STOPPED"
    assert not list((cfg.workspace_path / ".rsi/runs").rglob("calls.txt"))


@pytest.mark.asyncio
async def test_host_crash_keeps_attempt_unknown_and_never_reenters_agent(execution):
    from veadk.evolve.errors import ExecutionUnverified

    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)
    task = gateway.task(
        "Rollout", {"expectedTargetRef": target, "case": case(waitCancel=True)}
    )
    pending = asyncio.create_task(executor.execute(task))
    await eventually(
        lambda: bool(list((cfg.workspace_path / ".rsi/runs").rglob("calls.txt")))
    )
    executor.host.process.kill()
    with pytest.raises(ExecutionUnverified):
        await asyncio.wait_for(pending, 5)
    attempt = executor.store.get("task/" + task["attempt"]["attemptId"])
    assert attempt["state"] == "RUNNING"
    assert executor.store.get("run/run-1")["ordinaryExecutionBlocked"] is True
    with pytest.raises(ExecutionUnverified):
        await executor.execute(task)
    assert (
        next((cfg.workspace_path / ".rsi/runs").rglob("calls.txt")).read_text()
        == "called\n"
    )


@pytest.mark.asyncio
async def test_session_change_during_build_cannot_publish_an_old_attempt_as_current(
    execution,
):
    cfg, workspace, executor, gateway, objects, target, first = execution
    task = gateway.task(
        "PrepareRun",
        {
            "targetRef": target,
            "workspaceSnapshot": first,
            "adapterConfig": {"buildDelay": 0.3},
        },
    )
    operation = asyncio.create_task(executor.execute(task))
    await eventually(
        lambda: executor.store.get("run/run-1", {}).get("buildingActivationId")
    )
    gateway.session = "session-2"
    fact = await operation
    assert fact["state"] == "STOPPED"
    assert not executor.store.get("run/run-1").get("activation")
    assert fact["originSessionId"] == "session-1"


@pytest.mark.asyncio
async def test_reconnecting_runner_invalidates_existing_activation(tmp_path):
    cfg = config(tmp_path)
    gateway = FakeGateway(cfg)
    objects = MemoryObjects(cfg.upload_location)
    async with EvolveRunner(
        cfg, adapter_factory, _gateway=gateway, _objects=objects
    ) as runner:
        skill = cfg.workspace_path / "skills/example"
        skill.mkdir()
        (skill / "SKILL.md").write_text("prefix:")
        scan = runner.workspace.scan()
        first = await snapshot(objects, cfg.workspace_path, scan["assets"], "r1")
        target = {
            "agentId": "a",
            "targetType": "SKILL",
            "targetId": scan["assets"][0]["assetId"],
            "revisionId": "r1",
        }
        task = gateway.task(
            "PrepareRun",
            {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
        )
        original = await runner.executor.execute(task)
        assert original["state"] == "SUCCEEDED"
        old = runner.store.get("run/run-1")["activation"]
        gateway.session = "session-2"
        gateway.expired = True
        await runner._connect(expired_session="session-1")
        run = runner.store.get("run/run-1")
        assert run["activation"] is None
        assert run["lostActivation"] == old
        assert run["reconciliationRequired"] is True
        assert run["ordinaryExecutionBlocked"] is True
        assert (
            runner.store.get("report/" + original["reportId"])["fact"][
                "originSessionId"
            ]
            == "session-1"
        )


@pytest.mark.asyncio
async def test_stopped_run_with_failed_restart_restore_finalizes_and_reuses_same_agent(
    execution,
):
    cfg, workspace, executor, gateway, objects, target, first = execution
    prepared = await prepare(execution, {"missingCodeDigests": True})
    original = executor.store.get("run/run-1")
    assert "agentCodeDigest" not in original["executionMetadata"]
    source = (workspace.root / "skills/example/SKILL.md").read_bytes()
    # Reconnect after the original Adapter host has actually closed, preserving journal facts.
    await executor.host.close()
    gateway.session = "session-2"
    gateway.revision = 2
    gateway.blocked = True
    gateway.reconcile = True
    host = AdapterHost(adapter_factory)
    await host.open()
    restarted = LocalExecutor(
        cfg, executor.store, host, gateway, objects, lambda: gateway.session
    )
    try:
        stop = gateway.task("StopRun", {}, identifier="stop-after-restart")
        assert (await restarted.execute(stop))["state"] == "SUCCEEDED"
        restore = gateway.task(
            "UpdateSkill",
            {
                "targetRef": target,
                "workspaceSnapshot": first,
                "expectedActivationId": prepared["result"]["activation"][
                    "activationId"
                ],
            },
            identifier="legacy-restore",
        )
        gateway.allowed_recovery = [restore["agentTaskId"]]
        stopped = await restarted.execute(restore)
        assert stopped["state"] == "STOPPED"
        assert stopped["error"]["code"] == "ExecutionBlocked"
        gateway.allowed_finalize = "finalize-stopped"
        final = gateway.task("FinalizeRun", {}, identifier="finalize-stopped")
        finished = await restarted.execute(final)
        assert finished["state"] == "SUCCEEDED", finished
        assert finished["result"] == {"localRunState": "FINALIZED"}
        assert not Path(original["workspace"]).exists()
        assert (workspace.root / "skills/example/SKILL.md").read_bytes() == source
        assert (
            executor.store.get("task/" + restore["attempt"]["attemptId"])["reportId"]
            == stopped["reportId"]
        )
        # The cloud has released the old binding and authorized a fresh one for the same Agent.
        gateway.binding = gateway.binding | {
            "runId": "run-2",
            "bindingId": "binding-2",
            "bindingEpoch": 2,
        }
        gateway.blocked = gateway.reconcile = False
        gateway.revision = 1
        gateway.allowed_recovery = []
        gateway.allowed_finalize = None
        task = gateway.task(
            "PrepareRun",
            {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
            identifier="next-prepare",
        )
        task["runId"] = "run-2"
        gateway.tasks[task["agentTaskId"]] = task.copy()
        next_run = await restarted.execute(task)
        assert next_run["state"] == "SUCCEEDED", next_run
        assert executor.store.get("run/run-2")["state"] == "ACTIVE"
        assert executor.store.get("run/run-1")["state"] == "FINALIZED"
    finally:
        await host.close()


@pytest.mark.parametrize(
    "condition",
    [
        "closed",
        "unverified",
        "failed",
        "other-session",
        "newer-build",
        "other-activation",
        "changed-snapshot",
        "missing-host",
        "unverified-close",
    ],
)
@pytest.mark.asyncio
async def test_finalize_uses_only_confirmed_current_closed_restore(
    execution, condition
):
    cfg, _, executor, gateway, objects, target, first = execution
    runner = EvolveRunner(cfg, adapter_factory, _gateway=gateway, _objects=objects)
    runner.store, runner.executor, runner.host = executor.store, executor, executor.host
    runner._session_id = gateway.session
    runner._observation_run_id = "run-1"
    await prepare(execution)
    gateway.revision = 2
    gateway.blocked = True
    assert (
        await executor.execute(
            gateway.task("StopRun", {}, identifier="stop-before-restore")
        )
    )["state"] == "SUCCEEDED"
    await runner._reconcile_instances()
    restore = gateway.task(
        "UpdateSkill",
        {"targetRef": target, "workspaceSnapshot": first, "expectedActivationId": None},
        identifier="confirmed-restore",
    )
    restore["purpose"] = "RECOVERY"
    gateway.tasks[restore["agentTaskId"]]["purpose"] = "RECOVERY"
    gateway.allowed_recovery = [restore["agentTaskId"]]
    restored = await executor.execute(restore)
    assert restored["state"] == "SUCCEEDED", str(restored)
    await runner._reconcile_instances()
    journal = executor.store.get("run/run-1")
    generation = journal["buildGeneration"]
    assert journal["activation"] is None
    assert journal["instanceObservation"]["instancePresence"] == "ABSENT"
    assert journal["lastConfirmedActivation"] == restored["result"]["activation"]
    if condition == "unverified":
        journal["instanceObservation"]["instancePresence"] = "UNVERIFIED"
    elif condition == "failed":
        journal["instanceObservation"]["lifecycleState"] = "FAILED"
    elif condition == "other-session":
        journal["activationSessionId"] = "prior-session"
    elif condition == "newer-build":
        journal["buildGeneration"] += 1
        journal["buildingActivationId"] = "unconfirmed-build"
    elif condition == "other-activation":
        journal["instanceObservation"]["activationId"] = "different-instance"
    elif condition == "changed-snapshot":
        journal["snapshot"]["manifest"]["sha256"] = "0" * 64
    elif condition == "missing-host":
        journal["instanceHost"] = None
    elif condition == "unverified-close":
        journal["priorHostPresence"] = "UNVERIFIED"
    await executor.save_run("run-1", journal)
    gateway.allowed_recovery = []
    gateway.allowed_finalize = "finalize-closed-restore"
    final = gateway.task(
        "FinalizeRun",
        {"requiredRestoredTargetRef": target, "restoreTaskId": restore["agentTaskId"]},
        identifier="finalize-closed-restore",
    )
    fact = await executor.execute(final)
    if condition == "closed":
        assert fact["state"] == "SUCCEEDED", fact
        assert fact["result"] == {
            "localRunState": "FINALIZED",
            "restoredTargetRef": target,
            "restoreTaskId": restore["agentTaskId"],
        }
        assert executor.store.get("run/run-1")["buildGeneration"] == generation
        assert not Path(journal["workspace"]).exists()
    else:
        assert fact["state"] != "SUCCEEDED", fact
        assert Path(journal["workspace"]).exists()

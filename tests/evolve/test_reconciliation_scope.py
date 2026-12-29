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

"""Crash boundaries retain original identities without blocking released history."""

import asyncio
import copy
import json
import logging

import pytest

from veadk.evolve import EvolveRunner
from veadk.evolve._io import digest, json_bytes
from veadk.evolve.errors import ExecutionUnverified, GatewayError
from veadk.evolve.models import EvidenceSource
from veadk.evolve.persistence import LocalStateStore

from .helpers import adapter_factory
from .test_runtime import case, prepare


def runner_for(execution):
    cfg, _, executor, gateway, _, _, _ = execution
    runner = EvolveRunner(cfg, adapter_factory, _gateway=gateway)
    runner.store, runner.host, runner.executor = executor.store, executor.host, executor
    runner._session_id = gateway.session
    return runner


async def interrupted_prepare(execution):
    _, _, executor, gateway, _, target, first = execution
    task = gateway.task(
        "PrepareRun",
        {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
    )
    original = executor._prepare

    async def crash(task, deadline):
        raise asyncio.CancelledError

    executor._prepare = crash
    try:
        with pytest.raises(asyncio.CancelledError):
            await executor.execute(task)
    finally:
        executor._prepare = original
    return task


def release_snapshot(gateway, binding):
    original = gateway.call

    async def call(action, **fields):
        response = await original(action, **fields)
        if action == "GetRunTaskSnapshot" and fields["runId"] == binding["runId"]:
            response["runnerState"].update(
                binding=binding, bindingState="RELEASED", ordinaryExecutionBlocked=True
            )
        return response

    gateway.call = call


@pytest.mark.asyncio
async def test_prepare_ownership_is_durable_before_running_report(execution):
    task = await interrupted_prepare(execution)
    executor = execution[2]
    recovered = LocalStateStore(executor.store.directory)
    assert recovered.get("task/" + task["attempt"]["attemptId"])["state"] == "RUNNING"
    run = recovered.get("run/" + task["runId"])
    assert run.get("binding") == task["binding"], (
        "RUNNING must never precede durable binding identity"
    )
    assert run["runId"] == task["runId"]


@pytest.mark.parametrize("old_run_record", ["missing", "control-only"])
@pytest.mark.asyncio
async def test_legacy_task_identity_retires_released_history_and_allows_new_prepare(
    execution, old_run_record
):
    _, _, executor, gateway, _, target, first = execution
    task = await interrupted_prepare(execution)
    await executor.commit(
        {"run/run-1": None if old_run_record == "missing" else {"controlRevision": 1}}
    )
    executor.store = LocalStateStore(executor.store.directory)
    gateway.session = "replacement"
    release_snapshot(gateway, task["binding"])
    runner = runner_for(execution)
    original_task = executor.store.get("task/" + task["attempt"]["attemptId"])
    await runner._select_observation_owner()
    assert executor.store.get("run/run-1", {}).get("state") == "DETACHED"
    await runner._reconcile()
    assert executor.store.get("task/" + task["attempt"]["attemptId"]) == original_task
    gateway.binding = {
        **gateway.binding,
        "bindingId": "binding-2",
        "runId": "run-2",
        "bindingEpoch": 2,
    }
    new = gateway.task(
        "PrepareRun",
        {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
    )
    new["runId"] = "run-2"
    gateway.tasks[new["agentTaskId"]] = copy.deepcopy(new)
    gateway.queues["EXECUTION"].append({"task": new})
    claims = await runner._claim("EXECUTION")
    assert len(claims) == 1
    assert (await executor.execute(claims[0]["task"]))["state"] == "SUCCEEDED"
    runner.store = executor.store = LocalStateStore(executor.store.directory)
    await runner._reconcile()
    assert executor.store.get("run/run-1")["state"] == "DETACHED"
    assert executor.store.get("task/" + task["attempt"]["attemptId"]) == original_task


@pytest.mark.asyncio
async def test_unreleased_original_attempt_remains_blocked_and_logs_its_own_identity(
    execution, caplog
):
    task = await interrupted_prepare(execution)
    runner = runner_for(execution)
    with pytest.raises(ExecutionUnverified) as caught:
        await runner._reconcile()
    with caplog.at_level(logging.WARNING, logger="veadk.evolve"):
        runner._diagnostic("execution", caught.value)
    event = caplog.records[-1]
    assert event.reason_code == "PreviousAttemptNeedsReconciliation"
    assert event.run_id == task["runId"] and event.task_id == task["agentTaskId"]
    assert event.attempt_id == task["attempt"]["attemptId"]
    assert event.origin_session_id == task["attempt"]["sessionId"]
    runner._diagnostic("execution", ExecutionUnverified("secret=value"))
    assert "secret=value" not in caplog.text


async def completed_without_report(execution):
    _, _, executor, gateway, _, target, _ = execution
    await prepare(execution)
    task = gateway.task(
        "Rollout",
        {"expectedTargetRef": target, "case": case(), "requireTrajectory": True},
    )
    original = executor._finish
    host_call = executor.host.call

    async def collect(method, *args):
        if method == "collect":
            raw = json.dumps(
                {
                    "schema_version": "ATIF-v1.7",
                    "agent": {"name": "fixture", "version": "1"},
                    "steps": [
                        {"step_id": 1, "source": "agent", "message": args[1].output}
                    ],
                }
            ).encode()
            return EvidenceSource.from_bytes(
                raw, name="trajectory.json", media_type="application/json"
            ), []
        return await host_call(method, *args)

    executor.host.call = collect

    async def crash(task, state, *args, **kwargs):
        if task["taskType"] == "Rollout" and state == "SUCCEEDED":
            raise asyncio.CancelledError
        return await original(task, state, *args, **kwargs)

    executor._finish = crash
    try:
        with pytest.raises(asyncio.CancelledError):
            await executor.execute(task)
    finally:
        executor._finish = original
        executor.host.call = host_call
    return task


@pytest.mark.asyncio
async def test_completed_rollout_reopens_and_reports_original_fact_without_inference(
    execution,
):
    _, workspace, executor, gateway, _, _, _ = execution
    task = await completed_without_report(execution)
    checkpoint = executor.store.get("completion/" + task["attempt"]["attemptId"])
    assert checkpoint is not None, (
        "complete output/evidence must survive the terminal-report crash window"
    )
    fact = checkpoint["fact"]
    assert fact["result"]["trajectoryRef"]
    executor.store = LocalStateStore(executor.store.directory)
    gateway.session = "replacement"
    release_snapshot(gateway, task["binding"])
    runner = runner_for(execution)
    await runner._select_observation_owner()
    gateway.lose_terminal_ack = True
    await runner._reconcile_history()
    await executor.flush_reports()
    assert gateway.reports[fact["reportId"]] == fact
    assert (
        executor.store.get("task/" + task["attempt"]["attemptId"])["state"]
        == "SUCCEEDED"
    )
    assert (
        next((workspace.root / ".rsi/runs").rglob("calls.txt")).read_text()
        == "called\n"
    )
    runner.store = executor.store = LocalStateStore(executor.store.directory)
    await runner._reconcile_history()
    assert executor.store.get("report/" + fact["reportId"])["fact"] == fact


@pytest.mark.asyncio
async def test_conflicting_legacy_bindings_never_retire_a_run(execution):
    task = await interrupted_prepare(execution)
    executor = execution[2]
    await executor.commit({"run/run-1": {"controlRevision": 1}})
    other = copy.deepcopy(task)
    other["agentTaskId"] = "foreign-task"
    other["attempt"]["attemptId"] = "foreign-attempt"
    other["binding"]["bindingId"] = "foreign-binding"
    await executor.commit(
        {
            "task/foreign-attempt": {
                "task": other,
                "state": "RUNNING",
                "fingerprint": digest(json_bytes(other)),
            }
        }
    )
    release_snapshot(execution[3], task["binding"])
    with pytest.raises(ExecutionUnverified, match="ConflictingRunBindingIdentity"):
        await runner_for(execution)._select_observation_owner()
    assert executor.store.get("run/run-1").get("state") != "DETACHED"


@pytest.mark.asyncio
async def test_one_unavailable_historical_report_does_not_starve_other_reports(
    execution,
):
    _, _, executor, gateway, _, target, _ = execution
    await prepare(execution)
    first = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    gateway.lose_terminal_ack = True
    old_fact = await executor.execute(first)
    second = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    gateway.lose_terminal_ack = True
    new_fact = await executor.execute(second)
    original = gateway.call

    async def unavailable(action, **fields):
        if (
            action == "ReportEvalTargetAgentTask"
            and fields["reportId"] == old_fact["reportId"]
        ):
            raise GatewayError("ResourceNotFound")
        return await original(action, **fields)

    gateway.call = unavailable
    with pytest.raises(GatewayError):
        await executor.flush_reports()
    assert not executor.store.get("report/" + old_fact["reportId"])["acked"]
    assert executor.store.get("report/" + new_fact["reportId"])["acked"]


@pytest.mark.parametrize("change", ["checksum", "attempt", "missing-evidence"])
@pytest.mark.asyncio
async def test_incomplete_or_foreign_completion_never_creates_a_terminal_fact(
    execution, change
):
    _, _, executor, gateway, _, _, _ = execution
    task = await completed_without_report(execution)
    key = "completion/" + task["attempt"]["attemptId"]
    checkpoint = executor.store.get(key)
    if change == "checksum":
        checkpoint["fact"]["result"]["output"] = "altered"
    else:
        if change == "attempt":
            checkpoint["fact"]["attemptId"] = "other-attempt"
        else:
            checkpoint["fact"]["result"].pop("trajectoryRef")
        checkpoint["sha256"] = digest(
            json_bytes(
                {
                    "taskFingerprint": checkpoint["taskFingerprint"],
                    "fact": checkpoint["fact"],
                }
            )
        )
    await executor.commit({key: checkpoint})
    with pytest.raises(ExecutionUnverified, match="CompletedRolloutCheckpointInvalid"):
        await executor.recover_completed_rollout(task)
    assert (
        executor.store.get("task/" + task["attempt"]["attemptId"])["state"] == "RUNNING"
    )
    assert not any(
        fact["state"] == "SUCCEEDED" and fact["agentTaskId"] == task["agentTaskId"]
        for fact in gateway.reports.values()
    )


@pytest.mark.asyncio
async def test_completion_conflicting_with_cloud_terminal_is_preserved_for_audit(
    execution, caplog
):
    _, _, executor, gateway, _, _, _ = execution
    task = await completed_without_report(execution)
    original = executor.store.get("completion/" + task["attempt"]["attemptId"])
    remote = gateway.tasks[task["agentTaskId"]]
    remote.update(
        state="FAILED",
        confirmedReportId="another-fact",
        error={"code": "ActualFailure"},
    )
    release_snapshot(gateway, task["binding"])
    runner = runner_for(execution)
    await runner._select_observation_owner()
    with caplog.at_level(logging.WARNING, logger="veadk.evolve"):
        await runner._reconcile_history()
    assert caplog.records[-1].reason_code == "CompletedRolloutFactConflict"
    assert executor.store.get("completion/" + task["attempt"]["attemptId"]) == original
    assert (
        executor.store.get("task/" + task["attempt"]["attemptId"])["state"] == "RUNNING"
    )


@pytest.mark.asyncio
async def test_background_history_loop_recovers_completion_despite_other_unknown_history(
    execution,
):
    _, _, executor, gateway, _, _, _ = execution
    unknown = gateway.task("PrepareRun", {}, identifier="unknown-history")
    unknown["runId"] = unknown["binding"]["runId"] = "run-unknown"
    unknown["binding"]["bindingId"] = "binding-unknown"
    await executor.commit(
        {
            "run/run-unknown": {
                "runId": "run-unknown",
                "binding": unknown["binding"],
                "state": "DETACHED",
            },
            "task/" + unknown["attempt"]["attemptId"]: {
                "task": unknown,
                "state": "RUNNING",
            },
        }
    )
    task = await completed_without_report(execution)
    completed = executor.store.get("completion/" + task["attempt"]["attemptId"])["fact"]
    release_snapshot(gateway, task["binding"])
    runner = runner_for(execution)
    await runner._select_observation_owner()
    original = gateway.call

    async def calls(action, **fields):
        if (
            action == "GetEvalTargetAgentTask"
            and fields["agentTaskId"] == unknown["agentTaskId"]
        ):
            raise GatewayError("ResourceNotFound")
        response = await original(action, **fields)
        if (
            action == "ReportEvalTargetAgentTask"
            and fields["reportId"] == completed["reportId"]
        ):
            runner._shutdown.set()
        return response

    gateway.call = calls
    await asyncio.wait_for(runner._history_loop(), 3)
    assert executor.store.get("report/" + completed["reportId"])["acked"]
    assert (
        executor.store.get("task/" + unknown["attempt"]["attemptId"])["state"]
        == "RUNNING"
    )


@pytest.mark.asyncio
async def test_history_audit_is_bounded_and_reaches_later_records(execution):
    _, _, executor, gateway, _, _, _ = execution
    tasks = []
    for index in range(20):
        task = gateway.task("StopRun", {}, identifier="history-" + str(index))
        tasks.append(task)
        await executor.commit(
            {"task/" + task["attempt"]["attemptId"]: {"task": task, "state": "RUNNING"}}
        )
    await executor.save_run(
        "run-1", {"runId": "run-1", "binding": gateway.binding, "state": "DETACHED"}
    )
    runner = runner_for(execution)
    original, observed = gateway.call, []

    async def calls(action, **fields):
        if action == "GetEvalTargetAgentTask":
            observed.append(fields["agentTaskId"])
        return await original(action, **fields)

    gateway.call = calls
    await runner._reconcile_history()
    assert 0 < len(observed) <= 16
    await runner._reconcile_history()
    assert set(observed) == {task["agentTaskId"] for task in tasks}
    assert len(observed) == len(set(observed)), (
        "retry interval should defer already-audited unresolved tasks"
    )


@pytest.mark.asyncio
async def test_runner_registers_history_as_an_independent_managed_loop(tmp_path):
    from .helpers import FakeGateway, MemoryObjects
    from .test_runtime import config

    cfg = config(tmp_path)
    runner = EvolveRunner(
        cfg,
        adapter_factory,
        _gateway=FakeGateway(cfg),
        _objects=MemoryObjects(cfg.upload_location),
    )
    await runner.open()
    try:
        assert "evolve-history" in {task.get_name() for task in runner._background}
    finally:
        await runner.close()


@pytest.mark.asyncio
async def test_slow_history_does_not_delay_report_flush(execution):
    runner = runner_for(execution)
    entered, release, reported = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow_history():
        entered.set()
        await release.wait()

    async def reports():
        reported.set()
        runner._shutdown.set()

    runner._reconcile_history = slow_history
    runner.executor.flush_reports = reports
    history = asyncio.create_task(runner._history_loop())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.wait_for(runner._report_loop(), 2)
        assert reported.is_set() and not history.done()
    finally:
        release.set()
        await asyncio.wait_for(history, 2)


@pytest.mark.asyncio
async def test_finalized_local_instance_with_unconfirmed_finalize_receipt_does_not_block_reuse(
    execution,
):
    _, _, executor, gateway, _, target, first = execution
    await prepare(execution)
    gateway.allowed_finalize = "finalize-before-crash"
    task = gateway.task("FinalizeRun", {}, identifier=gateway.allowed_finalize)
    original = executor._finish

    async def crash(task, state, *args, **kwargs):
        if task["taskType"] == "FinalizeRun" and state == "SUCCEEDED":
            raise asyncio.CancelledError
        return await original(task, state, *args, **kwargs)

    executor._finish = crash
    try:
        with pytest.raises(asyncio.CancelledError):
            await executor.execute(task)
    finally:
        executor._finish = original
    assert executor.store.get("run/run-1")["state"] == "FINALIZED"
    assert (
        executor.store.get("task/" + task["attempt"]["attemptId"])["state"] == "RUNNING"
    )
    release_snapshot(gateway, task["binding"])
    runner = runner_for(execution)
    await runner._select_observation_owner()
    assert executor.store.get("run/run-1")["state"] == "DETACHED"
    await runner._reconcile()
    gateway.binding = {
        **gateway.binding,
        "bindingId": "binding-2",
        "runId": "run-2",
        "bindingEpoch": 2,
    }
    new = gateway.task(
        "PrepareRun",
        {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
    )
    new["runId"] = "run-2"
    gateway.tasks[new["agentTaskId"]] = copy.deepcopy(new)
    assert (await executor.execute(new))["state"] == "SUCCEEDED"

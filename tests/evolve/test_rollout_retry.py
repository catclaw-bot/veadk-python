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

from datetime import datetime, timedelta, timezone

import pytest

from veadk.evolve.errors import AdapterRunError

from .test_runtime import case, prepare


@pytest.mark.asyncio
async def test_safe_failed_case_waits_for_a_new_control_plane_task(execution):
    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)
    run = executor.store.get("run/run-1")
    run["executionMetadata"]["rolloutReplaySafety"] = {
        "mode": "READ_ONLY",
        "contractId": "test-v1",
    }
    await executor.save_run("run-1", {"executionMetadata": run["executionMetadata"]})
    original = executor.host.call
    calls = []

    async def fail_once(method, *args):
        if method == "run":
            calls.append(args[1].execution_id)
            if len(calls) == 1:
                error = AdapterRunError("temporary")
                error.rollout_failure_info = dict(
                    stage="INFERENCE",
                    category="RATE_LIMITED",
                    executionSettled=True,
                    safeToReplay=True,
                    instanceReusable=True,
                )
                raise error
        return await original(method, *args)

    executor.host.call = fail_once
    task = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    task["caseExecutionId"] = "case-exec-1"
    gateway.tasks[task["agentTaskId"]]["caseExecutionId"] = "case-exec-1"
    fact = await executor.execute(task)
    assert fact["state"] == "FAILED"
    assert executor.store.get("run/run-1").get("localExecutionFailed") is not True
    assert len(calls) == 1
    repeated = await executor.execute(task)
    assert repeated["reportId"] == fact["reportId"]
    assert len(calls) == 1
    retry = gateway.task("Rollout", task["payload"])
    retry["caseExecutionId"] = "case-exec-1"
    retry["retryContext"] = dict(
        caseExecutionId="case-exec-1",
        rootAgentTaskId=task["agentTaskId"],
        retryNumber=1,
        previousResultRef={
            k: fact[k] for k in ("agentTaskId", "attemptId", "reportId")
        },
        retryDeadlineAt=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
    )
    assert (await executor.execute(retry))["state"] == "SUCCEEDED"
    assert len(calls) == 2 and calls[0] != calls[1]


@pytest.mark.asyncio
async def test_evidence_failure_on_a_chain_never_repeats_inference(execution):
    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)
    run = executor.store.get("run/run-1")
    run["executionMetadata"]["rolloutReplaySafety"] = {
        "mode": "READ_ONLY",
        "contractId": "v1",
    }
    await executor.save_run("run-1", {"executionMetadata": run["executionMetadata"]})
    task = gateway.task(
        "Rollout",
        {"expectedTargetRef": target, "case": case(), "requireTrajectory": True},
    )
    task["caseExecutionId"] = "chain-evidence"
    fact = await executor.execute(task)
    assert fact["state"] == "FAILED"
    assert "failureInfo" not in fact["error"]
    assert executor.store.get("run/run-1")["localExecutionFailed"] is True
    assert (await executor.execute(task))["reportId"] == fact["reportId"]
    assert (
        next((cfg.workspace_path / ".rsi/runs").rglob("calls.txt")).read_text()
        == "called\n"
    )


@pytest.mark.asyncio
async def test_unconfirmed_predecessor_blocks_new_user_call(execution):
    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)
    run = executor.store.get("run/run-1")
    run["executionMetadata"]["rolloutReplaySafety"] = {
        "mode": "READ_ONLY",
        "contractId": "v1",
    }
    await executor.save_run("run-1", {"executionMetadata": run["executionMetadata"]})
    old = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    retry = gateway.task("Rollout", old["payload"])
    retry["caseExecutionId"] = "chain-unknown"
    retry["retryContext"] = dict(
        caseExecutionId="chain-unknown",
        rootAgentTaskId=old["agentTaskId"],
        retryNumber=1,
        previousResultRef={
            "agentTaskId": old["agentTaskId"],
            "attemptId": old["attempt"]["attemptId"],
            "reportId": "unconfirmed",
        },
        retryDeadlineAt=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
    )
    fact = await executor.execute(retry)
    assert fact["state"] == "STOPPED"
    assert not list((cfg.workspace_path / ".rsi/runs").rglob("calls.txt"))


def test_failure_semantics_are_a_closed_bounded_object():
    from veadk.evolve.retry import (
        failure_retryable,
        normalize_failure_info,
        replay_contract_valid,
    )

    safe = dict(
        stage="INFERENCE",
        category="RATE_LIMITED",
        executionSettled=True,
        safeToReplay=True,
        instanceReusable=True,
    )
    assert failure_retryable(safe)
    for key, value in (
        ("category", "provider-text"),
        ("stage", "UPLOAD"),
        ("safeToReplay", False),
        ("executionSettled", False),
        ("instanceReusable", False),
        ("retryAfterSeconds", 3601),
        ("retryAfterSeconds", True),
        ("category", []),
    ):
        assert not failure_retryable(safe | {key: value})
    assert normalize_failure_info(safe | {"category": "EXECUTION_UNKNOWN"}) is None
    assert not replay_contract_valid({"mode": [], "contractId": "x"})


# A real spawned AdapterHost must preserve semantics independently of traceback diagnostics.
from dataclasses import replace  # noqa: E402

from veadk.evolve import AdapterExecutionMetadata, BuildResult  # noqa: E402
from veadk.evolve.adapters.host import AdapterHost  # noqa: E402

from .helpers import TestAdapter as _TestAdapter  # noqa: E402


class RetryAdapter(_TestAdapter):
    def capabilities(self):
        return replace(super().capabilities(), supports_rollout_retry=True)

    def rollout_replay_safety(self, ctx):
        return {"mode": "READ_ONLY", "contractId": "spawn-test-v1"}

    async def build(self, ctx):
        value = await super().build(ctx)
        # Metadata is extended by AdapterHost, without requiring existing factories to be rewritten.
        return BuildResult(
            value.agent, AdapterExecutionMetadata.from_dict(dict(value.metadata.values))
        )

    async def run(self, agent, case, ctx):
        (ctx.case_dir / "logical-id.txt").write_text(ctx.logical_case_execution_id)
        raise RuntimeError("controlled transient inference failure")

    def classify_rollout_failure(self, error, ctx):
        return dict(
            stage="INFERENCE",
            category="TRANSIENT_DEPENDENCY",
            executionSettled=True,
            safeToReplay=True,
            instanceReusable=True,
        )


def retry_adapter_factory():
    return RetryAdapter()


@pytest.mark.asyncio
async def test_real_spawn_keeps_replay_contract_and_failure_semantics(execution):
    cfg, workspace, executor, gateway, objects, target, first = execution
    host = AdapterHost(retry_adapter_factory)
    try:
        assert (await host.open()).supports_rollout_retry
        executor.host = host
        await prepare(execution)
        assert (
            executor.store.get("run/run-1")["executionMetadata"]["rolloutReplaySafety"][
                "contractId"
            ]
            == "spawn-test-v1"
        )
        task = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
        task["caseExecutionId"] = "real-spawn-case"
        fact = await executor.execute(task)
        assert fact["state"] == "FAILED"
        assert fact["error"]["failureInfo"]["category"] == "TRANSIENT_DEPENDENCY"
        assert executor.store.get("run/run-1").get("localExecutionFailed") is not True
        assert (
            next((cfg.workspace_path / ".rsi/runs").rglob("logical-id.txt")).read_text()
            == "real-spawn-case"
        )
    finally:
        await host.close()


@pytest.mark.asyncio
async def test_unsettled_execution_keeps_original_running_identity(execution):
    import pytest

    from veadk.evolve.errors import ExecutionUnverified

    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)
    original = executor.host.call

    async def unknown(method, *args):
        if method == "run":
            error = AdapterRunError("unknown")
            error.rollout_failure_info = dict(
                stage="INFERENCE",
                category="EXECUTION_UNKNOWN",
                executionSettled=False,
                safeToReplay=False,
                instanceReusable=False,
            )
            raise error
        return await original(method, *args)

    executor.host.call = unknown
    task = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    with pytest.raises(ExecutionUnverified):
        await executor.execute(task)
    assert (
        executor.store.get("task/" + task["attempt"]["attemptId"])["state"] == "RUNNING"
    )
    assert gateway.tasks[task["agentTaskId"]]["state"] == "RUNNING"
    assert not gateway.tasks[task["agentTaskId"]].get("confirmedReportId")
    assert executor.store.get("run/run-1")["reconciliationRequired"] is True


@pytest.mark.asyncio
async def test_detached_run_cannot_invoke_a_previously_authorized_successor(execution):
    cfg, workspace, executor, gateway, objects, target, first = execution
    await prepare(execution)
    run = executor.store.get("run/run-1")
    run["executionMetadata"]["rolloutReplaySafety"] = {
        "mode": "READ_ONLY",
        "contractId": "test-v1",
    }
    await executor.save_run("run-1", {"executionMetadata": run["executionMetadata"]})
    original = executor.host.call
    calls = []

    async def fail(method, *args):
        if method == "run":
            calls.append(args[1].execution_id)
            error = AdapterRunError("temporary")
            error.rollout_failure_info = dict(
                stage="INFERENCE",
                category="RATE_LIMITED",
                executionSettled=True,
                safeToReplay=True,
                instanceReusable=True,
            )
            raise error
        return await original(method, *args)

    executor.host.call = fail
    task = gateway.task("Rollout", {"expectedTargetRef": target, "case": case()})
    task["caseExecutionId"] = "case-exec-1"
    gateway.tasks[task["agentTaskId"]]["caseExecutionId"] = "case-exec-1"
    fact = await executor.execute(task)
    assert fact["state"] == "FAILED" and len(calls) == 1
    retry = gateway.task("Rollout", task["payload"])
    retry["caseExecutionId"] = "case-exec-1"
    retry["retryContext"] = dict(
        caseExecutionId="case-exec-1",
        rootAgentTaskId=task["agentTaskId"],
        retryNumber=1,
        previousResultRef={
            k: fact[k] for k in ("agentTaskId", "attemptId", "reportId")
        },
        retryDeadlineAt=(datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
    )
    await executor.save_run(
        "run-1", {"state": "DETACHED", "ordinaryExecutionBlocked": True}
    )
    assert (await executor.execute(retry))["state"] == "STOPPED"
    assert len(calls) == 1
    assert executor.store.get("run/run-1")["state"] == "DETACHED"

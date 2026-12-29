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

"""Single execution lane, independent control lane, and durable task facts."""

from __future__ import annotations

import asyncio
import os
import shutil
import time
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from ._io import atomic_write, checked_file, digest, json_bytes, safe_key
from .diagnostics import execution_error, private_values, sensitive_values
from .errors import (
    AdapterRunError,
    ExecutionBlocked,
    ExecutionTimeout,
    ExecutionUnverified,
    GatewayError,
    ProtocolError,
    RetryWindowExpired,
    TransportError,
)
from .evidence import EvidencePipeline
from .host_identity import host_presence
from .models import (
    AdapterExecutionMetadata,
    AssetDescriptor,
    BuildContext,
    CaseContext,
    CaseInput,
    EvolveTargetRef,
)
from .protocol import outbound
from .snapshots import SnapshotLoader, check_skill_update

TERMINAL = {"SUCCEEDED", "FAILED", "STOPPED"}
ORDINARY = {"PrepareRun", "Rollout", "UpdateSkill"}
CONTROL = {"StopRun", "CancelRollout"}


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_task(task, agent_id):
    required = {
        "agentTaskId",
        "runId",
        "agentId",
        "binding",
        "taskType",
        "purpose",
        "controlRevision",
        "payload",
        "attempt",
        "executionTimeoutSeconds",
    }
    if (
        not isinstance(task, dict)
        or not required <= set(task)
        or task["agentId"] != agent_id
    ):
        raise ProtocolError("InvalidClaimedTask")
    if task["taskType"] not in ORDINARY | CONTROL | {"FinalizeRun"}:
        raise ProtocolError("UnknownTaskType")
    binding = task["binding"]
    if (
        set(binding) != {"agentId", "runId", "bindingId", "bindingEpoch"}
        or binding["agentId"] != agent_id
        or binding["runId"] != task["runId"]
    ):
        raise ProtocolError("InvalidTaskBinding")
    for value in (
        binding["bindingEpoch"],
        task["controlRevision"],
        task["executionTimeoutSeconds"],
    ):
        if type(value) is not int or value < 1:
            raise ProtocolError("InvalidTaskExecutionNumbers")
    if not isinstance(task["payload"], dict) or not isinstance(task["attempt"], dict):
        raise ProtocolError("InvalidTaskPayloadOrAttempt")
    if not all(
        isinstance(task["attempt"].get(key), str) and task["attempt"][key]
        for key in ("attemptId", "sessionId")
    ):
        raise ProtocolError("InvalidAttemptIdentity")


def validate_runtime_tree(root, manifest):
    root = Path(root)
    expected = {entry["path"]: entry for entry in manifest["entries"]}
    actual = set()
    for directory, dirs, names in os.walk(root, followlinks=False):
        for name in dirs + names:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            actual.add(relative)
            entry = expected.get(relative)
            if entry is None or path.is_symlink():
                raise ExecutionBlocked("RuntimeResourceSetChanged")
            if entry["kind"] == "DIRECTORY":
                if not path.is_dir():
                    raise ExecutionBlocked("RuntimeDirectoryChanged")
            elif (
                digest(checked_file(path, limit=32 * 1024**2, root=root))
                != entry["content"]["sha256"]
            ):
                raise ExecutionBlocked("RuntimeResourceDigestChanged")
    if actual != set(expected):
        raise ExecutionBlocked("RuntimeResourceMissing")


class LocalExecutor:
    def __init__(self, config, store, host, gateway, objects, session):
        self.config, self.store, self.host = config, store, host
        self.gateway, self.objects, self.session = gateway, objects, session
        self.loader = SnapshotLoader(objects, config.upload_location)
        self.evidence = EvidencePipeline(objects)
        self.state_lock = asyncio.Lock()
        self.execution_lock = asyncio.Lock()
        self.operations = {}
        self.observed_versions = {}
        self.shutting_down = False
        self.pending_activations = {}
        self.attempt_locks = {}

    async def commit(self, changes):
        await asyncio.to_thread(self.store.commit, changes)

    async def save_run(self, run_id, changes):
        async with self.state_lock:
            run = self.store.get("run/" + run_id, {}) or {}
            run.update(changes)
            await self.commit({"run/" + run_id: run})
            return run

    async def authorize(self, task, *, publishing=False):
        query_started = time.monotonic()
        snapshot = await self.gateway.call(
            "GetRunTaskSnapshot",
            runId=task["runId"],
            includeRunnerState=True,
            sessionId=self.session(),
        )
        state = snapshot.get("runnerState")
        if (
            not isinstance(state, dict)
            or state.get("binding") != task["binding"]
            or state.get("sessionId") != self.session()
            or task["attempt"]["sessionId"] != self.session()
        ):
            raise ExecutionBlocked("BindingOrSessionMismatch")
        revision = state.get("controlRevision")
        if (
            type(revision) is not int
            or revision < 1
            or type(state.get("ordinaryExecutionBlocked")) is not bool
            or type(state.get("reconciliationRequired")) is not bool
        ):
            raise ProtocolError("InvalidRunnerControlSnapshot")
        self.observed_versions[task["runId"]] = max(
            self.observed_versions.get(task["runId"], 0), revision
        )
        async with self.state_lock:
            run = self.store.get("run/" + task["runId"], {}) or {}
            if run.get("state") == "DETACHED":
                raise ExecutionBlocked("RunDetached")
            if run.get("binding") is not None and run["binding"] != task["binding"]:
                raise ExecutionBlocked("LocalBindingIdentityMismatch")
            if revision < max(
                run.get("controlRevision", 0), self.observed_versions[task["runId"]]
            ):
                raise ExecutionBlocked("StaleControlSnapshot")
            run.update(
                runId=task["runId"],
                binding=task["binding"],
                controlRevision=revision,
                ordinaryExecutionBlocked=state["ordinaryExecutionBlocked"],
                reconciliationRequired=state["reconciliationRequired"],
                allowedRecoveryTaskIds=state.get("allowedRecoveryTaskIds", []),
                allowedFinalizeTaskId=state.get("allowedFinalizeTaskId"),
            )
            await self.commit({"run/" + task["runId"]: run})
        if state.get("bindingState") != "BOUND":
            raise ExecutionBlocked("BindingReleased")
        if task["taskType"] in CONTROL:
            return snapshot
        if task["controlRevision"] != revision:
            raise ExecutionBlocked("ControlRevisionMismatch")
        if task["taskType"] == "FinalizeRun":
            if task["agentTaskId"] != state.get("allowedFinalizeTaskId"):
                raise ExecutionBlocked("FinalizeNotAuthorized")
        elif (
            state["ordinaryExecutionBlocked"]
            or state["reconciliationRequired"]
            or run.get("stopFence")
            or run.get("localExecutionFailed")
        ):
            if task["taskType"] != "UpdateSkill" or task[
                "agentTaskId"
            ] not in state.get("allowedRecoveryTaskIds", []):
                raise ExecutionBlocked("OrdinaryExecutionBlocked")
        if self.shutting_down:
            raise ExecutionBlocked("RunnerShuttingDown")
        if task.get("retryContext") is not None:
            await self._authorize_retry(task, snapshot, query_started)
        return snapshot

    def _recoverable_rollout(self, task, error):
        from .retry import failure_retryable, replay_contract_valid

        run = self.store.get("run/" + task["runId"], {}) or {}
        return (
            task["taskType"] == "Rollout"
            and bool(task.get("caseExecutionId"))
            and getattr(error, "rollout_inference_failure", False)
            and failure_retryable(getattr(error, "rollout_failure_info", None))
            and replay_contract_valid(
                run.get("executionMetadata", {}).get("rolloutReplaySafety")
            )
        )

    async def _authorize_retry(self, task, snapshot, query_started):
        from .retry import failure_retryable, replay_contract_valid

        context = task["retryContext"]
        ref = context.get("previousResultRef", {})
        if (
            task["taskType"] != "Rollout"
            or context.get("caseExecutionId") != task.get("caseExecutionId")
            or not task.get("caseExecutionId")
            or type(context.get("retryNumber")) is not int
            or not 1 <= context["retryNumber"] <= 3
            or set(ref) != {"agentTaskId", "attemptId", "reportId"}
        ):
            raise ExecutionBlocked("InvalidRetryIdentity")
        run = self.store.get("run/" + task["runId"], {}) or {}
        if not replay_contract_valid(
            run.get("executionMetadata", {}).get("rolloutReplaySafety")
        ):
            raise ExecutionBlocked("MissingReplayContract")
        previous = (
            await self.gateway.call(
                "GetEvalTargetAgentTask", agentTaskId=ref["agentTaskId"]
            )
        )["task"]
        attempt = previous.get("attempt", {})
        if (
            previous.get("state") != "FAILED"
            or previous.get("confirmedReportId") != ref["reportId"]
            or attempt.get("attemptId") != ref["attemptId"]
            or any(
                previous.get(key) != task.get(key)
                for key in (
                    "runId",
                    "agentId",
                    "binding",
                    "phaseRecordId",
                    "caseExecutionId",
                    "payload",
                    "controlRevision",
                )
            )
            or not failure_retryable((previous.get("error") or {}).get("failureInfo"))
        ):
            raise ExecutionBlocked("UnconfirmedRetryPredecessor")
        n = context["retryNumber"]
        old = previous.get("retryContext")
        if (
            n == 1 and context.get("rootAgentTaskId") != previous.get("agentTaskId")
        ) or (
            n > 1
            and (
                not old
                or old.get("retryNumber") != n - 1
                or old.get("rootAgentTaskId") != context.get("rootAgentTaskId")
                or old.get("retryDeadlineAt") != context.get("retryDeadlineAt")
            )
        ):
            raise ExecutionBlocked("RetryChainMismatch")
        try:
            expires = datetime.fromisoformat(
                context["retryDeadlineAt"].replace("Z", "+00:00")
            )
            observed = datetime.fromisoformat(
                snapshot["runnerState"]["observedAt"].replace("Z", "+00:00")
            )
            remaining = (expires - observed).total_seconds()
        except (KeyError, TypeError, ValueError) as error:
            raise ExecutionBlocked("RetryWindowUnverified") from error
        if remaining <= time.monotonic() - query_started:
            raise RetryWindowExpired("RetryWindowExpired")

    async def send_report(self, fact):
        if fact["state"] == "RUNNING" and fact["originSessionId"] != self.session():
            raise ExecutionUnverified("CannotTransferRunningLease")
        task = self.store.get("task/" + fact["attemptId"], {}).get("task", {})
        if (
            task.get("agentId") != fact["agentId"]
            or task.get("runId") != fact["runId"]
            or task.get("agentTaskId") != fact["agentTaskId"]
            or task.get("attempt", {}).get("attemptId") != fact["attemptId"]
            or task.get("attempt", {}).get("sessionId") != fact["originSessionId"]
            or fact["WorkspaceId"] != self.config.workspace_id
        ):
            raise ExecutionUnverified("ReportOriginalTaskUnavailable")
        report_key = "report/" + fact["reportId"]
        record = self.store.get(report_key, {})
        if record.get("taskType", task["taskType"]) != task["taskType"]:
            raise ExecutionUnverified("ReportTaskTypeConflict")
        if record.get("wireVersion") is None:
            if fact["state"] not in TERMINAL:
                raise ExecutionUnverified("LegacyRunningReportNeedsReconciliation")
            remote = (
                await self.gateway.call(
                    "GetEvalTargetAgentTask", agentTaskId=fact["agentTaskId"]
                )
            )["task"]
            if (
                any(
                    remote.get(key) != task.get(key)
                    for key in ("agentId", "runId", "agentTaskId", "taskType")
                )
                or remote.get("attempt", {}).get("attemptId") != fact["attemptId"]
                or remote.get("attempt", {}).get("sessionId") != fact["originSessionId"]
            ):
                raise ExecutionUnverified("LegacyReportAttemptNotObservable")
            if remote.get("state") in TERMINAL:
                if (
                    remote.get("confirmedReportId") == fact["reportId"]
                    and remote.get("state") == fact["state"]
                    and remote.get("result") == fact.get("result")
                    and remote.get("error") == fact.get("error")
                ):
                    await asyncio.to_thread(self.store.acknowledge, fact["reportId"])
                    return
                raise ExecutionUnverified("LegacyReportFactNeedsReconciliation")
            if remote.get("state") not in {"PENDING", "RUNNING"}:
                raise ExecutionUnverified("LegacyReportStateNotObservable")
            record.update(taskType=task["taskType"], wireVersion=1)
            await self.commit({report_key: record})
        if record.get("wireVersion") != 1:
            raise ExecutionUnverified("UnsupportedReportWireVersion")
        response = await self.gateway.call(
            "ReportEvalTargetAgentTask",
            task_type=task["taskType"],
            **fact,
            sessionId=self.session(),
        )
        if response.get("reportId") != fact["reportId"]:
            raise ProtocolError("ReportAcknowledgementMismatch")
        await asyncio.to_thread(self.store.acknowledge, fact["reportId"])

    async def flush_reports(self):
        failure = None
        for record in self.store.pending_reports():
            fact = record["fact"]
            if fact["state"] == "RUNNING" and fact["originSessionId"] != self.session():
                continue
            try:
                await self.send_report(fact)
            except GatewayError as error:
                if fact["state"] == "RUNNING" and error.code in {
                    "TaskConflict",
                    "ReportConflict",
                }:
                    # A terminal ACK can retire obsolete lease reports, without inventing their ACKs.
                    task = self.store.get("task/" + fact["attemptId"])
                    if task and task.get("state") in TERMINAL:
                        final = self.store.get("report/" + task["reportId"])
                        if final and final["acked"]:
                            await self.commit(
                                {
                                    "report/" + fact["reportId"]: record
                                    | {"acked": True, "superseded": True}
                                }
                            )
                            continue
                failure = failure or error
            except Exception as error:
                failure = failure or error
        if failure is not None:
            raise failure

    def _fact(self, task, state, started=None, result=None, error=None):
        fact = {
            "WorkspaceId": self.config.workspace_id,
            "agentId": self.config.agent_id,
            "runId": task["runId"],
            "agentTaskId": task["agentTaskId"],
            "attemptId": task["attempt"]["attemptId"],
            "originSessionId": task["attempt"]["sessionId"],
            "reportId": "report_" + uuid.uuid4().hex,
            "state": state,
        }
        if started is not None:
            fact["startedAt"] = started
        if state in TERMINAL:
            fact["endedAt"] = utc_now()
        if result is not None:
            fact["result"] = result
        if error is not None:
            fact["error"] = error
        return fact

    async def _finish(self, task, state, started=None, result=None, error=None):
        fact = self._fact(task, state, started, result, error)
        if task["taskType"] == "Rollout" and state == "SUCCEEDED":
            completed = self.completed_rollout(task)
            if completed is not None:
                if (
                    completed["result"] != result
                    or completed.get("startedAt") != started
                ):
                    raise ExecutionUnverified("CompletedRolloutFactConflict", task=task)
                fact = completed
        record = self.store.get("task/" + task["attempt"]["attemptId"], {})
        record.update(
            state=state, reportId=fact["reportId"], result=result, error=error
        )
        patch = (
            self.pending_activations.pop(task["attempt"]["attemptId"], None)
            if state == "SUCCEEDED"
            else None
        )
        rejected = False
        async with self.state_lock:
            changes = {}
            if patch:
                rejected = (
                    self.observed_versions.get(task["runId"], 0)
                    > task["controlRevision"]
                    or task["attempt"]["sessionId"] != self.session()
                    or (self.store.get("run/" + task["runId"], {}) or {}).get("state")
                    == "DETACHED"
                )
                if not rejected:
                    run = self.store.get("run/" + task["runId"])
                    run.update(patch)
                    changes["run/" + task["runId"]] = run
            if not rejected:
                await asyncio.to_thread(
                    self.store.save_report,
                    fact,
                    task=record,
                    additional_changes=changes,
                )
        if rejected:
            await self._close_instance(task)
            raise ExecutionBlocked("NewControlFenceBeforeActivationCommit")
        try:
            await self.send_report(fact)
        except (TransportError, GatewayError):
            pass  # Durable PendingReport remains; successful execution is never repeated.
        return fact

    def completed_rollout(self, task):
        """Read only an exact, complete, original fact; never infer success from loose files."""
        checkpoint = self.store.get("completion/" + task["attempt"]["attemptId"])
        if checkpoint is None:
            return None
        try:
            if (
                not isinstance(checkpoint, dict)
                or type(checkpoint.get("version")) is not int
            ):
                raise ValueError("format")
            content = {
                "taskFingerprint": checkpoint["taskFingerprint"],
                "fact": checkpoint["fact"],
            }
            fact = content["fact"]
            record = self.store.get("task/" + task["attempt"]["attemptId"], {})
            if (
                not isinstance(fact, dict)
                or checkpoint.get("version") != 1
                or checkpoint.get("sha256") != digest(json_bytes(content))
                or task["taskType"] != "Rollout"
                or content["taskFingerprint"] != digest(json_bytes(task))
                or record.get("fingerprint") != content["taskFingerprint"]
                or record.get("startedAt") != fact.get("startedAt")
                or any(
                    fact.get(key) != value
                    for key, value in {
                        "WorkspaceId": self.config.workspace_id,
                        "agentId": task["agentId"],
                        "runId": task["runId"],
                        "agentTaskId": task["agentTaskId"],
                        "attemptId": task["attempt"]["attemptId"],
                        "originSessionId": task["attempt"]["sessionId"],
                        "state": "SUCCEEDED",
                    }.items()
                )
            ):
                raise ValueError("identity")
            outbound(
                "ReportEvalTargetAgentTask",
                fact | {"sessionId": self.session()},
                task_type="Rollout",
            )
            result, payload = fact["result"], task["payload"]
            if (
                result["caseId"] != payload["case"]["caseRef"]["caseId"]
                or result["activation"]["targetRef"] != payload["expectedTargetRef"]
                or payload.get("requireTrajectory", False)
                and not result.get("trajectoryRef")
            ):
                raise ValueError("incomplete result")
        except (KeyError, TypeError, ValueError, ProtocolError) as error:
            raise ExecutionUnverified(
                "CompletedRolloutCheckpointInvalid", task=task
            ) from error
        return fact

    async def recover_completed_rollout(self, task):
        fact = self.completed_rollout(task)
        if fact is None:
            return False
        await self._finish(
            task, "SUCCEEDED", fact.get("startedAt"), result=fact["result"]
        )
        return True

    async def _renew(self, task, started, interval):
        while True:
            await asyncio.sleep(interval)
            fact = self._fact(task, "RUNNING", started)
            await asyncio.to_thread(self.store.save_report, fact)
            try:
                await self.send_report(fact)
            except (TransportError, GatewayError):
                await self.save_run(
                    task["runId"],
                    {"reconciliationRequired": True, "ordinaryExecutionBlocked": True},
                )

    async def execute(self, task, *, renew_after=10):
        _validate_task(task, self.config.agent_id)
        attempt_id = task["attempt"]["attemptId"]
        lock = self.attempt_locks.setdefault(attempt_id, asyncio.Lock())
        async with lock:
            return await self._execute(task, renew_after=renew_after)

    async def _execute(self, task, *, renew_after=10):
        _validate_task(task, self.config.agent_id)
        attempt_id = task["attempt"]["attemptId"]
        fingerprint = digest(json_bytes(task))
        old = self.store.get("task/" + attempt_id)
        if old:
            if old["fingerprint"] != fingerprint:
                raise ExecutionBlocked("AttemptPayloadConflict")
            if old["state"] in TERMINAL:
                await self.flush_reports()
                report = self.store.get("report/" + old["reportId"])
                if report is None:
                    raise ExecutionUnverified("OriginalFactNotAvailableLocally")
                return report["fact"]
            if old["state"] == "RUNNING":
                raise ExecutionUnverified("AttemptExecutionAlreadyStarted")
        if task["attempt"]["sessionId"] != self.session():
            raise ExecutionUnverified("ClaimBelongsToAnotherSession")
        if old is None:
            await self.commit(
                {
                    "task/" + attempt_id: {
                        "task": task,
                        "fingerprint": fingerprint,
                        "state": "PENDING",
                    }
                }
            )
        current = asyncio.current_task()
        self.operations[attempt_id] = (task, current)
        if task["taskType"] == "StopRun":
            self.observed_versions[task["runId"]] = max(
                self.observed_versions.get(task["runId"], 0), task["controlRevision"]
            )
            await self.save_run(
                task["runId"],
                {
                    "stopFence": task["controlRevision"],
                    "ordinaryExecutionBlocked": True,
                    "controlRevision": self.observed_versions[task["runId"]],
                },
            )
        started = None
        try:
            if task["taskType"] not in CONTROL:
                async with self.execution_lock:
                    await self.authorize(task)
                    return await self._execute_started(task, renew_after)
            await self.authorize(task)
            return await self._execute_started(task, renew_after)
        except ExecutionUnverified:
            await self.save_run(
                task["runId"],
                {"reconciliationRequired": True, "ordinaryExecutionBlocked": True},
            )
            raise
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            record = self.store.get("task/" + attempt_id, {})
            started = record.get("startedAt")
            if record.get("state") in TERMINAL:
                raise
            state = "STOPPED" if isinstance(error, ExecutionBlocked) else "FAILED"
            if task["taskType"] in ORDINARY and not self._recoverable_rollout(
                task, error
            ):
                await self.save_run(
                    task["runId"],
                    {"localExecutionFailed": True, "ordinaryExecutionBlocked": True},
                )
            return await self._finish(
                task,
                state,
                started,
                error=execution_error(
                    error,
                    secrets=sensitive_values(
                        (self.store.get("run/" + task["runId"], {}) or {}).get(
                            "adapterConfig"
                        )
                    )
                    | private_values(task["payload"].get("case", {}).get("data")),
                ),
            )
        finally:
            self.pending_activations.pop(attempt_id, None)
            self.operations.pop(attempt_id, None)

    async def _execute_started(self, task, renew_after):
        started = utc_now()
        fact = self._fact(task, "RUNNING", started)
        record = self.store.get("task/" + task["attempt"]["attemptId"])
        record.update(state="RUNNING", startedAt=started)
        await asyncio.to_thread(self.store.save_report, fact, task=record)
        deadline = time.monotonic() + task["executionTimeoutSeconds"]
        while True:
            try:
                await self.send_report(fact)
                break
            except TransportError:
                if time.monotonic() >= deadline:
                    raise ExecutionTimeout("StartReportDeadline")
                await asyncio.sleep(0.5)
        renewal = asyncio.create_task(self._renew(task, started, max(0.1, renew_after)))
        try:
            method = {
                "PrepareRun": self._prepare,
                "Rollout": self._rollout,
                "UpdateSkill": self._update,
                "CancelRollout": self._cancel,
                "StopRun": self._stop,
                "FinalizeRun": self._finalize,
            }[task["taskType"]]
            if task.get("retryContext") is not None:
                await self.authorize(task)
            result = await method(task, deadline)
            return await self._finish(task, "SUCCEEDED", started, result=result)
        finally:
            renewal.cancel()
            await asyncio.gather(renewal, return_exceptions=True)

    def _context(self, run, target, activation_id, generation, deadline):
        assets = tuple(
            AssetDescriptor.from_dict(item) for item in run["manifest"]["assets"]
        )
        target_asset = next(
            (item for item in assets if item.asset_id == target.target_id), None
        )
        if target_asset is None or not target_asset.optimizable:
            raise ExecutionBlocked("TargetAssetUnavailable")
        return BuildContext(
            workspace=Path(run["workspace"]),
            assets=assets,
            target_asset=target_asset,
            adapter_config=run["adapterConfig"],
            target_input_field=run.get("targetInputField"),
            run_id=run["runId"],
            binding_id=run["binding"]["bindingId"],
            binding_epoch=run["binding"]["bindingEpoch"],
            target_ref=target,
            activation_id=activation_id,
            build_generation=generation,
            deadline=deadline,
        )

    async def _bounded_host(self, method, args, deadline, execution_id):
        operation = asyncio.create_task(self.host.call(method, *args))
        expired = False
        try:
            try:
                result = await asyncio.wait_for(
                    asyncio.shield(operation), max(0, deadline - time.monotonic())
                )
            except TimeoutError:
                expired = True
                # Cancellation is a request. Wait for the actual invocation to settle.
                cancellation = asyncio.create_task(
                    self.host.call("cancel", execution_id)
                )
                cancellation.add_done_callback(
                    lambda future: future.exception()
                    if not future.cancelled()
                    else None
                )
                result = await operation
            if expired or time.monotonic() > deadline:
                raise ExecutionTimeout("ActualExecutionDeadline")
            return result
        except asyncio.CancelledError:
            # Drop the local IPC waiter; actual execution remains unknown until reconciled.
            operation.cancel()
            operation.add_done_callback(
                lambda future: future.exception() if not future.cancelled() else None
            )
            raise

    async def _close_instance(self, task, deadline=None, *, lifecycle="CLOSED"):
        """Require a scoped host receipt or verified original-host exit before recording absence."""
        run = self.store.get("run/" + task["runId"], {}) or {}
        observation = run.get("instanceObservation")
        if observation is None and run.get("activation"):
            observation = run["activation"] | {"lifecycleState": "READY"}
        if observation:
            await self.save_run(
                task["runId"],
                {
                    "instanceObservation": observation
                    | {"instancePresence": "UNVERIFIED"},
                    "priorHostPresence": "UNVERIFIED",
                },
            )
        known = (
            run.get("activation")
            or run.get("lastConfirmedActivation")
            or run.get("lostActivation")
            or {}
        )
        binding = run.get("binding", {})
        owner = {
            "runId": task["runId"],
            "bindingId": binding.get("bindingId"),
            "bindingEpoch": binding.get("bindingEpoch"),
            "activationId": run.get("buildingActivationId")
            or known.get("activationId"),
        }
        actual_host = run.get("instanceHost")
        current_host = getattr(self.host, "identity", None)
        owns_instance = bool(
            actual_host
            and current_host
            and actual_host.get("hostId") == current_host.get("hostId")
            and self.host.process is not None
            and self.host.process.is_alive()
        )
        already_absent = observation and observation.get("instancePresence") == "ABSENT"
        never_built = (
            run.get("buildStarted") is False
            and run.get("buildGeneration") == 0
            and not known
            and not observation
            and not run.get("buildingActivationId")
        )
        if not owns_instance and not already_absent and not never_built:
            if await asyncio.to_thread(host_presence, actual_host) != "ABSENT":
                raise ExecutionUnverified("PreviousInstanceOwnershipUnknown")
        receipt = (
            {"instancePresence": "ABSENT"}
            if not owns_instance and not never_built
            else (
                await self.host.call("close_agent", owner)
                if deadline is None
                else await self._bounded_host(
                    "close_agent", (owner,), deadline, "build"
                )
            )
        )
        if receipt != {"instancePresence": "ABSENT"}:
            raise ExecutionUnverified("InstanceCloseNotConfirmed")
        run = self.store.get("run/" + task["runId"], {}) or {}
        known = (
            run.get("activation")
            or run.get("lastConfirmedActivation")
            or run.get("lostActivation")
        )
        changes = {"activation": None, "buildingActivationId": None}
        if actual_host:
            changes["instanceHost"] = actual_host | {"closed": True}
        if known:
            changes.update(
                lastConfirmedActivation=known,
                lostActivation=known,
                priorHostPresence="ABSENT",
            )
        if observation:
            changes["instanceObservation"] = observation | {
                "lifecycleState": lifecycle,
                "instancePresence": "ABSENT",
            }
        await self.save_run(task["runId"], changes)

    async def _build(self, task, run, target, deadline):
        if target.agent_id != self.config.agent_id:
            raise ExecutionBlocked("TargetAgentMismatch")
        generation = run.get("buildGeneration", 0) + 1
        activation_id = "activation_" + uuid.uuid4().hex
        activation = {
            "targetRef": target.to_dict(),
            "activationId": activation_id,
            "contentDigest": run["snapshot"]["manifest"]["sha256"],
            "buildGeneration": generation,
        }
        await self.save_run(
            task["runId"],
            {
                "buildGeneration": generation,
                "instanceHost": getattr(self.host, "identity", None),
                "buildStarted": True,
                "activation": None,
                "buildingActivationId": activation_id,
                "priorHostPresence": "UNVERIFIED",
                "instanceObservation": activation
                | {"lifecycleState": "BUILDING", "instancePresence": "UNVERIFIED"},
            },
        )
        try:
            context = self._context(run, target, activation_id, generation, deadline)
            metadata = await self._bounded_host("build", (context,), deadline, "build")
            if not isinstance(metadata, AdapterExecutionMetadata):
                raise ProtocolError("InvalidBuildMetadata")
            actual = metadata.to_dict()
            initial = run.get("executionMetadata")
            if initial and initial != actual:
                raise ExecutionBlocked("ExecutionConditionsChanged")
            await asyncio.to_thread(
                validate_runtime_tree, context.workspace, run["manifest"]
            )
            await self.authorize(task, publishing=True)
            async with self.state_lock:
                if (
                    self.observed_versions.get(task["runId"], 0)
                    > task["controlRevision"]
                ):
                    raise ExecutionBlocked("NewControlFenceBeforeActivation")
                self.pending_activations[task["attempt"]["attemptId"]] = {
                    "activation": activation,
                    "lastConfirmedActivation": activation,
                    "instanceObservation": activation
                    | {"lifecycleState": "READY", "instancePresence": "PRESENT"},
                    "state": "ACTIVE",
                    "executionMetadata": initial or actual,
                    "initializedSessionId": run.get(
                        "initializedSessionId", self.session()
                    ),
                    "activationSessionId": self.session(),
                    "buildingActivationId": None,
                    "localExecutionFailed": False,
                }
        except (asyncio.CancelledError, ExecutionUnverified):
            # An interrupted IPC wait can leave build running; never turn that into ABSENT.
            raise
        except Exception:
            try:
                await self._close_instance(task, deadline, lifecycle="FAILED")
            except (AdapterRunError, ExecutionTimeout, ExecutionUnverified):
                # Persisted UNVERIFIED keeps cleanup fenced; retain the original task failure.
                pass
            raise
        return activation, actual

    async def _prepare(self, task, deadline):
        payload = task["payload"]
        target = EvolveTargetRef.from_dict(payload["targetRef"])
        if target.revision_id != payload["workspaceSnapshot"]["revisionId"]:
            raise ExecutionBlocked("PrepareRevisionMismatch")
        existing = self.store.get("run/" + task["runId"], {}) or {}
        if existing.get("initialTargetRef"):
            raise ExecutionBlocked("RunAlreadyPrepared")
        folder = self.config.workspace_path / ".rsi/runs" / safe_key(task["runId"])
        workspace = folder / "workspace"
        # Commit ownership before downloads/validation can fail. The monotonic
        # buildStarted flag is committed before any possible Adapter allocation.
        run = {
            "runId": task["runId"],
            "binding": task["binding"],
            "state": "PREPARING",
            "workspace": str(workspace),
            "snapshot": payload["workspaceSnapshot"],
            "initialTargetRef": target.to_dict(),
            "adapterConfig": payload.get("adapterConfig", {}),
            "targetInputField": payload.get("targetInputField"),
            "preparationSessionId": self.session(),
            "buildGeneration": 0,
            "buildStarted": None,
        }
        await self.save_run(task["runId"], run)
        if workspace.exists():
            raise ExecutionUnverified("ExistingRuntimeWorkspace")
        await self.save_run(task["runId"], {"buildStarted": False})
        staging, manifest, assets = await self.loader.load(
            payload["workspaceSnapshot"], workspace
        )
        if workspace.exists():
            await self.save_run(task["runId"], {"buildStarted": None})
            shutil.rmtree(staging)
            raise ExecutionUnverified("ExistingRuntimeWorkspace")
        run = await self.save_run(
            task["runId"], {"manifest": manifest, "initialManifest": manifest}
        )
        staging.rename(workspace)
        activation, metadata = await self._build(task, run, target, deadline)
        return {"activation": activation, "executionMetadata": metadata}

    async def _rollout(self, task, deadline):
        run = self.store.get("run/" + task["runId"], {}) or {}
        activation = run.get("activation")
        expected = task["payload"]["expectedTargetRef"]
        if (
            not activation
            or activation["targetRef"] != expected
            or run.get("activationSessionId") != self.session()
        ):
            raise ExecutionBlocked("ExpectedActivationUnavailable")
        await asyncio.to_thread(
            validate_runtime_tree, Path(run["workspace"]), run["manifest"]
        )
        context = self._context(
            run,
            EvolveTargetRef.from_dict(expected),
            activation["activationId"],
            activation["buildGeneration"],
            deadline,
        )
        # The frozen split selection belongs to this Rollout, not to the shared Agent build.
        if "targetInputField" in task["payload"]:
            context = replace(
                context, target_input_field=task["payload"]["targetInputField"]
            )
        case = CaseInput.from_dict(
            task["payload"]["case"], target_input_field=context.target_input_field
        )
        case_dir = (
            Path(run["workspace"]).parent
            / "artifacts"
            / safe_key(task["attempt"]["attemptId"])
        )
        case_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        fields = {key: getattr(context, key) for key in context.__dataclass_fields__}
        context = CaseContext(
            **fields,
            execution_id=task["attempt"]["attemptId"],
            agent_task_id=task["agentTaskId"],
            attempt_id=task["attempt"]["attemptId"],
            phase_record_id=task.get("phaseRecordId"),
            case_ref=case.case_ref,
            logical_case_execution_id=task.get("caseExecutionId"),
            case_dir=case_dir,
            require_trajectory=task["payload"].get("requireTrajectory", False),
        )
        try:
            result = await self._bounded_host(
                "run", (case, context), deadline, context.execution_id
            )
        except (AdapterRunError, ExecutionTimeout) as error:
            # Evidence/collect/upload exceptions never pass through this block.
            from .retry import normalize_failure_info, replay_contract_valid

            info = normalize_failure_info(getattr(error, "rollout_failure_info", None))
            if info is not None and (
                not info["executionSettled"] or info["category"] == "EXECUTION_UNKNOWN"
            ):
                raise ExecutionUnverified("OriginalInferenceUnconfirmed") from error
            if not task.get("caseExecutionId") or not replay_contract_valid(
                run.get("executionMetadata", {}).get("rolloutReplaySafety")
            ):
                error.rollout_failure_info = None
            error.rollout_inference_failure = True
            raise
        if len(result.output.encode()) > 1024**2:
            raise ProtocolError("OutputByteLimit")
        atomic_write(
            case_dir / "execution-output.json",
            json_bytes({"output": result.output}),
            overwrite=False,
        )
        trajectory, artifacts = await self._bounded_host(
            "collect", (context, result), deadline, context.execution_id
        )
        trajectory_ref, artifact_refs = await self.evidence.collect(
            context, trajectory, artifacts
        )
        if time.monotonic() > deadline:
            raise ExecutionTimeout("EvidenceDeadline")
        output = {
            "caseId": case.case_ref.case_id,
            "output": result.output,
            "activation": activation,
            "artifactRefs": artifact_refs,
        }
        if trajectory_ref is not None:
            output["trajectoryRef"] = trajectory_ref
        # All evidence has been frozen, validated and uploaded. Preserve one exact
        # fact before yielding to terminal reporting; no Adapter re-entry is needed.
        record = self.store.get("task/" + task["attempt"]["attemptId"])
        fact = self._fact(task, "SUCCEEDED", record.get("startedAt"), result=output)
        outbound(
            "ReportEvalTargetAgentTask",
            fact | {"sessionId": self.session()},
            task_type="Rollout",
        )
        content = {"taskFingerprint": digest(json_bytes(task)), "fact": fact}
        await self.commit(
            {
                "completion/" + task["attempt"]["attemptId"]: {
                    "version": 1,
                    **content,
                    "sha256": digest(json_bytes(content)),
                }
            }
        )
        return output

    def _closed_activation(self, run):
        """Return only the exact current-session build with verified host closure."""
        closed = run.get("lastConfirmedActivation")
        snapshot = run.get("snapshot") or {}
        if (
            closed
            and not run.get("activation")
            and run.get("activationSessionId") == self.session()
            and not run.get("buildingActivationId")
            and run.get("buildGeneration") == closed.get("buildGeneration")
            and run.get("priorHostPresence") == "ABSENT"
            and (run.get("instanceHost") or {}).get("closed") is True
            and run.get("instanceObservation")
            == closed | {"instancePresence": "ABSENT", "lifecycleState": "CLOSED"}
            and snapshot.get("revisionId")
            == closed.get("targetRef", {}).get("revisionId")
            and snapshot.get("manifest", {}).get("sha256")
            == closed.get("contentDigest")
        ):
            return closed
        return None

    async def _update(self, task, deadline):
        run = self.store.get("run/" + task["runId"], {}) or {}
        if not run.get("initialTargetRef") or run.get("state") == "FINALIZED":
            raise ExecutionBlocked("RunNotPrepared")
        target = EvolveTargetRef.from_dict(task["payload"]["targetRef"])
        initial = EvolveTargetRef.from_dict(run["initialTargetRef"])
        if (target.agent_id, target.target_type, target.target_id) != (
            initial.agent_id,
            initial.target_type,
            initial.target_id,
        ):
            raise ExecutionBlocked("UpdateTargetChanged")
        if target.revision_id != task["payload"]["workspaceSnapshot"]["revisionId"]:
            raise ExecutionBlocked("UpdateRevisionMismatch")
        activation = run.get("activation")
        if (
            activation
            and task["payload"].get("expectedActivationId")
            != activation["activationId"]
        ):
            raise ExecutionBlocked("ExpectedActivationMismatch")
        if not activation and task["payload"].get("expectedActivationId"):
            closed = self._closed_activation(run)
            if (
                task.get("purpose") != "RECOVERY"
                or task["agentTaskId"] not in run.get("allowedRecoveryTaskIds", [])
                or closed is None
                or closed["activationId"] != task["payload"]["expectedActivationId"]
            ):
                raise ExecutionBlocked("UnexpectedPriorActivation")
            # The old instance is absent, but the frozen predecessor identity is
            # still valid. Check its workspace before any replacement or build.
            validate_runtime_tree(run["workspace"], run["manifest"])
            activation = closed
        original_meta = run.get("executionMetadata", {})
        original_session = run.get("initializedSessionId") or run.get(
            "preparationSessionId"
        )
        if original_session != self.session() and (
            not original_meta.get("agentCodeDigest")
            or not original_meta.get("adapter", {}).get("codeDigest")
        ):
            raise ExecutionBlocked("MissingRestartRecoveryDigest")
        workspace = Path(run["workspace"])
        staging, manifest, assets = await self.loader.load(
            task["payload"]["workspaceSnapshot"], workspace
        )
        try:
            asset = next(item for item in assets if item.asset_id == target.target_id)
            check_skill_update(run["initialManifest"], manifest, asset)
            await self.save_run(
                task["runId"], {"switch": {"staging": str(staging), "state": "CLOSING"}}
            )
            await self._close_instance(task, deadline)
            await self.save_run(
                task["runId"],
                {
                    "activation": None,
                    "switch": {"staging": str(staging), "state": "REPLACING"},
                },
            )
            backup = workspace.parent / ("closed-" + uuid.uuid4().hex)
            if workspace.exists():
                workspace.rename(backup)
            staging.rename(workspace)
            run.update(manifest=manifest, snapshot=task["payload"]["workspaceSnapshot"])
            await self.save_run(
                task["runId"],
                {"manifest": manifest, "snapshot": run["snapshot"], "switch": None},
            )
            shutil.rmtree(backup, ignore_errors=True)
            new_activation, metadata = await self._build(task, run, target, deadline)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        result = {"activation": new_activation}
        if activation:
            result["previousActivationId"] = activation["activationId"]
        return result

    async def _settle(self, task, target_task_id, target_attempt_id):
        known = self.store.get("task/" + target_attempt_id)
        if known and (
            known["task"]["agentTaskId"] != target_task_id
            or known["task"]["runId"] != task["runId"]
            or (
                task["taskType"] == "CancelRollout"
                and known["task"]["taskType"] != "Rollout"
            )
        ):
            raise ExecutionBlocked("CancelTargetMismatch")
        active = self.operations.get(target_attempt_id)
        if active:
            original, operation = active
            if (
                original["agentTaskId"] != target_task_id
                or original["runId"] != task["runId"]
            ):
                raise ExecutionBlocked("CancelTargetMismatch")
            # A blocked synchronous framework may not consume IPC; the control loop must keep receiving.
            cancellation = asyncio.create_task(
                self.host.call("cancel", target_attempt_id)
            )
            cancellation.add_done_callback(
                lambda future: future.exception() if not future.cancelled() else None
            )
            await asyncio.shield(operation)
        lock = self.attempt_locks.setdefault(target_attempt_id, asyncio.Lock())
        async with lock:
            pending = self.store.get("task/" + target_attempt_id)
            if pending and pending.get("state") == "PENDING":
                await self._finish(pending["task"], "STOPPED")
        record = self.store.get("task/" + target_attempt_id)
        if record and record.get("state") in TERMINAL:
            return {
                "agentTaskId": target_task_id,
                "attemptId": target_attempt_id,
                "state": record["state"],
                "reportId": record["reportId"],
            }
        queried = (
            await self.gateway.call(
                "GetEvalTargetAgentTask", agentTaskId=target_task_id
            )
        ).get("task", {})
        if (
            queried.get("runId") != task["runId"]
            or queried.get("attempt", {}).get("attemptId") != target_attempt_id
            or queried.get("state") not in TERMINAL
            or not queried.get("confirmedReportId")
        ):
            raise ExecutionUnverified("TargetExecutionNotConfirmed")
        return {
            "agentTaskId": target_task_id,
            "attemptId": target_attempt_id,
            "state": queried["state"],
            "reportId": queried["confirmedReportId"],
        }

    async def _cancel(self, task, deadline):
        payload = task["payload"]
        return {
            "targetExecution": await self._settle(
                task, payload["targetAgentTaskId"], payload["targetAttemptId"]
            )
        }

    async def _stop(self, task, deadline):
        while self.store.get("claim/EXECUTION") is not None:
            if time.monotonic() >= deadline:
                raise ExecutionUnverified("ClaimBarrierUnconfirmed")
            await asyncio.sleep(0.02)
        records = [
            record
            for record in self.store.records("task/").values()
            if record["task"]["runId"] == task["runId"]
            and record["task"]["taskType"] in ORDINARY
            and record.get("state") not in TERMINAL
        ]
        settled = []
        for record in records:
            original = record["task"]
            settled.append(
                await self._settle(
                    task, original["agentTaskId"], original["attempt"]["attemptId"]
                )
            )
        return {"newExecutionBlocked": True, "settledExecutions": settled}

    async def _finalize(self, task, deadline):
        run = self.store.get("run/" + task["runId"], {}) or {}
        payload = task["payload"]
        result = {"localRunState": "FINALIZED"}
        restored = payload.get("requiredRestoredTargetRef")
        if restored:
            reference = payload.get("restoreTaskId")
            remote = (
                await self.gateway.call("GetEvalTargetAgentTask", agentTaskId=reference)
            ).get("task", {})
            activation = run.get("activation")
            if not activation:
                # A verified Stop can close the restored instance before Finalize.
                activation = self._closed_activation(run)
            if (
                remote.get("runId") != task["runId"]
                or remote.get("taskType") != "UpdateSkill"
                or remote.get("state") != "SUCCEEDED"
                or not activation
                or run.get("activationSessionId") != self.session()
                or activation["targetRef"] != restored
            ):
                raise ExecutionBlocked("RestoreEvidenceMissing")
            if remote.get("result", {}).get("activation") != activation:
                raise ExecutionBlocked("RestoreActivationMismatch")
            result.update(restoredTargetRef=restored, restoreTaskId=reference)
        for record in self.store.records("task/").values():
            if (
                record["task"]["runId"] == task["runId"]
                and record["task"]["taskType"] in ORDINARY
                and record["state"] not in TERMINAL
            ):
                raise ExecutionUnverified("FinalizeHasUnsettledExecution")
        if run.get("state") != "FINALIZED":
            await self.save_run(task["runId"], {"state": "FINALIZING"})
            await self._close_instance(task, deadline)
            if run.get("workspace"):
                workspace = Path(run["workspace"])
                if workspace.exists():
                    shutil.rmtree(workspace, ignore_errors=False)
            await self.save_run(
                task["runId"], {"state": "FINALIZED", "activation": None}
            )
        return result

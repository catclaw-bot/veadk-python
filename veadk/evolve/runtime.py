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

"""Runner lifecycle, independent loops, source synchronization and restart reconciliation."""

from __future__ import annotations

import asyncio
import logging
import shutil
import signal
import time
import uuid
from dataclasses import replace
from pathlib import Path

from ._io import checked_file, json_bytes
from ._support import require_runtime
from ._version import SDK_VERSION
from .adapters.host import AdapterHost
from .config import UploadLocation
from .errors import ConfigurationError, ExecutionUnverified, GatewayError, ProtocolError
from .executor import CONTROL, TERMINAL, LocalExecutor, _validate_task
from .credentials import gateway_credentials
from .gateway import EvolveClient
from .host_identity import host_presence
from .models import AssetDescriptor
from .persistence import LocalStateStore
from .protocol import outbound
from .storage import TosObjectStore
from .workspace import Workspace

_LOG = logging.getLogger(__name__)

# Local acknowledgement of the source-publication semantics, independent of wire v1.
# An older successful token replay cannot publish the platform's new asset versions.
SOURCE_SYNC_VERSION = 3

# Permanent authorization denials are distinct from invalid/expired credentials.
AUTHENTICATION_ERRORS = frozenset(
    {
        "InvalidSecretToken",
        "InvalidAccessKey",
        "InvalidAccessKeyId",
        "SignatureDoesNotMatch",
        "CredentialsUnavailable",
        "CredentialsExpired",
    }
)
COMPONENT_ACTIONS = {
    "heartbeat": "HeartbeatEvalTargetAgent",
    "reconnect": "RegisterLocalAgentRunner",
    "control-claim": "ClaimEvalTargetAgentTask",
    "report": "ReportEvalTargetAgentTask",
    "sync": "SyncEvalTargetAgentWorkspace",
    "shutdown": "CloseRunnerSession",
}


class EvolveRunner:
    def __init__(
        self,
        config,
        adapter_factory,
        *,
        credentials_provider=None,
        _gateway=None,
        _objects=None,
    ):
        self.config, self.adapter_factory = config, adapter_factory
        if credentials_provider is None and (_gateway is None or _objects is None):
            credentials_provider = gateway_credentials(config.endpoint)
        self.gateway = _gateway or EvolveClient(
            config, credentials_provider=credentials_provider
        )
        self.objects = _objects or TosObjectStore(
            config.upload_location, credentials_provider=credentials_provider
        )
        self.workspace = None
        self.store = None
        self.host = AdapterHost(adapter_factory)
        self.executor = None
        self._session_id = None
        self._session_lock = asyncio.Lock()
        self._shutdown = asyncio.Event()
        self._stop_requested = asyncio.Event()
        self._heartbeat_wake = asyncio.Event()
        self._dirty = asyncio.Event()
        self._generation = 1
        self._sync_pending = True
        self._sync_message = "InitialSyncPending"
        self._health = {"status": "UNKNOWN", "message": ""}
        self._background = []
        self._controls = set()
        self._opened = False
        self._closed = False
        self._close_task = None
        self._last_heartbeat = 0.0
        self._last_error = {}
        self._last_error_signature = {}
        self._observation_run_id = None
        self._observation_lock = asyncio.Lock()
        self._history_cursor = (
            ""  # Last audited durable Task key, reset only on process restart.
        )
        self._history_retry_at = {}  # Monotonic retry times for unsettled historical Task keys.
        self._authentication_blocked = False

    def _diagnostic(self, component, error):
        code = getattr(error, "code", type(error).__name__)
        if code in AUTHENTICATION_ERRORS:
            self._authentication_blocked = True
        signature = (
            code,
            getattr(error, "reason_code", None),
            getattr(error, "run_id", None),
            getattr(error, "task_id", None),
            getattr(error, "attempt_id", None),
        )
        if self._last_error_signature.get(component) != signature:
            context = {
                "event": "sdk_call_failed",
                "component": component,
                "error_code": code,
                "action": getattr(error, "action", None)
                or COMPONENT_ACTIONS.get(component, ""),
                "agent_id": self.config.agent_id,
                "session_id": self._session_id,
                "run_id": getattr(error, "run_id", None) or self._observation_run_id,
                "reason_code": getattr(error, "reason_code", None),
                "task_id": getattr(error, "task_id", None),
                "attempt_id": getattr(error, "attempt_id", None),
                "origin_session_id": getattr(error, "origin_session_id", None),
                "request_id": getattr(error, "request_id", None),
                "status_code": getattr(error, "status_code", None),
                "heartbeat_sequence": self.store.get("session", {}).get(
                    "heartbeatSequence"
                )
                if self.store
                else None,
                "last_heartbeat_age_seconds": round(
                    time.monotonic() - self._last_heartbeat, 3
                )
                if self._last_heartbeat
                else None,
                "authentication_blocked": self._authentication_blocked,
            }
            _LOG.warning(
                "%s: %s action=%s agent_id=%s session_id=%s request_id=%s status_code=%s heartbeat_sequence=%s last_heartbeat_age_seconds=%s reason_code=%s run_id=%s task_id=%s attempt_id=%s origin_session_id=%s",
                component,
                code,
                context["action"],
                context["agent_id"],
                context["session_id"],
                context["request_id"],
                context["status_code"],
                context["heartbeat_sequence"],
                context["last_heartbeat_age_seconds"],
                context["reason_code"],
                context["run_id"],
                context["task_id"],
                context["attempt_id"],
                context["origin_session_id"],
                extra=context,
            )
            self._last_error[component] = code
            self._last_error_signature[component] = signature

    def _recovered(self, component):
        previous = self._last_error.pop(component, None)
        self._last_error_signature.pop(component, None)
        if component == "heartbeat" and self._authentication_blocked:
            self._authentication_blocked = False
            self._last_error = {
                k: v
                for k, v in self._last_error.items()
                if v not in AUTHENTICATION_ERRORS
            }
            self._last_error_signature = {
                k: v
                for k, v in self._last_error_signature.items()
                if k in self._last_error
            }
            self._dirty.set()
            _LOG.info(
                "Runner authentication recovered agent_id=%s session_id=%s",
                self.config.agent_id,
                self._session_id,
                extra={
                    "event": "sdk_authentication_recovered",
                    "agent_id": self.config.agent_id,
                    "session_id": self._session_id,
                },
            )
        elif previous:
            _LOG.info(
                "%s recovered agent_id=%s session_id=%s",
                component,
                self.config.agent_id,
                self._session_id,
                extra={
                    "event": "sdk_call_recovered",
                    "component": component,
                    "agent_id": self.config.agent_id,
                    "session_id": self._session_id,
                },
            )

    async def _commit(self, changes):
        await asyncio.to_thread(self.store.commit, changes)

    def _sync_request_size(self, fields):
        return len(
            json_bytes(
                outbound(
                    "SyncEvalTargetAgentWorkspace",
                    {"WorkspaceId": self.config.workspace_id, **fields},
                )
            )
        )

    async def open(self):
        if self._closed:
            raise ConfigurationError("A closed Runner cannot be reopened")
        if self._opened:
            return
        require_runtime()
        try:
            agent = (
                await self.gateway.call(
                    "GetLocalEvalAgent", agentId=self.config.agent_id
                )
            )["agent"]
            if (
                agent.get("agentId") != self.config.agent_id
                or agent.get("framework") != self.config.framework
            ):
                raise ConfigurationError("RegisteredAgentConfigurationMismatch")
            if (
                UploadLocation.from_dict(agent["uploadLocation"])
                != self.config.upload_location
            ):
                raise ConfigurationError("RegisteredUploadLocationMismatch")
            self.workspace = Workspace(
                self.config.workspace_path,
                workspace_id=self.config.workspace_id,
                agent_id=self.config.agent_id,
            )
            await asyncio.to_thread(self.workspace.open, initialize=False)
            self.config = replace(self.config, workspace_path=self.workspace.root)
            self.store = LocalStateStore(self.workspace.root / ".rsi")
            self.capabilities = await self.host.open()
            self.executor = LocalExecutor(
                self.config,
                self.store,
                self.host,
                self.gateway,
                self.objects,
                lambda: self._session_id,
            )
            await self._connect()
            await self._invalidate_old_activations()
            self._background = [
                asyncio.create_task(self._heartbeat_loop(), name="evolve-heartbeat")
            ]
            self._opened = True
            try:
                await asyncio.to_thread(self.workspace.initialize)
                self._health = {"status": "HEALTHY", "message": ""}
            except Exception as error:
                self._health = {
                    "status": "UNHEALTHY",
                    "message": getattr(error, "code", type(error).__name__),
                }
                self._diagnostic("workspace", error)
            self._heartbeat_wake.set()
            self._dirty.set()
            self._background.extend(
                [
                    asyncio.create_task(self._watch_loop(), name="evolve-watcher"),
                    asyncio.create_task(self._sync_loop(), name="evolve-sync"),
                    asyncio.create_task(
                        self._execution_loop(), name="evolve-execution"
                    ),
                    asyncio.create_task(self._control_loop(), name="evolve-control"),
                    asyncio.create_task(self._report_loop(), name="evolve-report"),
                    asyncio.create_task(self._history_loop(), name="evolve-history"),
                ]
            )
        except BaseException:
            await self.close()
            raise

    @staticmethod
    def _session_active(view):
        if not isinstance(view, dict) or view.get("state") != "ACTIVE":
            return False
        expires = view.get("expiresAt")
        if expires is not None:
            from datetime import datetime

            try:
                return (
                    datetime.fromisoformat(expires.replace("Z", "+00:00")).timestamp()
                    > time.time()
                )
            except (ValueError, TypeError, AttributeError):
                raise ProtocolError("InvalidSessionExpiry") from None
        return True

    async def _connect(self, *, expired_session=None):
        async with self._session_lock:
            closing = self.store.get("sessionClose")
            if closing and closing.get("state") == "UNKNOWN":
                fields = closing.get("fields", {})
                if fields.get("agentId") != self.config.agent_id:
                    raise ExecutionUnverified("CloseIntentIdentityMismatch")
                result = await self.gateway.call("CloseRunnerSession", **fields)
                if result.get("sessionId") != fields.get("sessionId"):
                    raise ProtocolError("CloseSessionAcknowledgementMismatch")
                await self._commit({"sessionClose": {**closing, "state": "CONFIRMED"}})
            intent = self.store.get("registration")
            # v0.1 did not record the age or confirmation of registration requests.
            if intent and "fields" not in intent:
                intent = {"state": "UNKNOWN", "createdAt": 0, "fields": intent}
            for _ in range(2):
                age = (
                    time.time() - intent.get("createdAt", 0) if intent else float("inf")
                )
                reusable = bool(
                    intent
                    and 0 <= age < 24 * 3600
                    and intent.get("state") in {"UNKNOWN", "CONFIRMED"}
                )
                if (
                    intent
                    and expired_session is not None
                    and intent.get("sessionId") == expired_session
                ):
                    reusable = False
                if reusable:
                    fields = intent["fields"]
                    if fields.get("agentId") != self.config.agent_id:
                        raise ExecutionUnverified("RegistrationIdentityMismatch")
                else:
                    agent = (
                        await self.gateway.call(
                            "GetLocalEvalAgent", agentId=self.config.agent_id
                        )
                    )["agent"]
                    if self._session_active(agent.get("currentSession")):
                        raise ExecutionUnverified(
                            "RegistrationNeedsActiveSessionReconciliation"
                        )
                    fields = {
                        "agentId": self.config.agent_id,
                        "runnerName": self.config.runner_name,
                        "sdkVersion": SDK_VERSION,
                        "framework": self.config.framework,
                        "capabilities": self.capabilities.to_dict(),
                        "ClientToken": uuid.uuid4().hex,
                    }
                    intent = {
                        "state": "UNKNOWN",
                        "createdAt": time.time(),
                        "fields": fields,
                    }
                    await self._commit({"registration": intent})
                response = await self.gateway.call("RegisterLocalAgentRunner", **fields)
                session = response.get("sessionId")
                if not isinstance(session, str) or not session:
                    raise ProtocolError("MissingRunnerSession")
                if reusable:
                    agent = (
                        await self.gateway.call(
                            "GetLocalEvalAgent", agentId=self.config.agent_id
                        )
                    )["agent"]
                    current = agent.get("currentSession")
                    if (
                        not self._session_active(current)
                        or current.get("sessionId") != session
                    ):
                        intent = {**intent, "state": "EXPIRED", "sessionId": session}
                        await self._commit({"registration": intent})
                        continue
                async with self.executor.state_lock:
                    previous = self._session_id
                    saved = self.store.get("session", {})
                    sequence = (
                        saved.get("heartbeatSequence", 0)
                        if saved.get("sessionId") == session
                        else 0
                    )
                    await self._commit(
                        {
                            "session": {
                                "sessionId": session,
                                "heartbeatSequence": sequence,
                            },
                            "registration": {
                                **intent,
                                "state": "CONFIRMED",
                                "sessionId": session,
                            },
                        }
                    )
                    self._session_id = session
                    self._last_heartbeat = 0
                    self._sync_pending = True
                    self._generation += 1
                    if previous is not None and previous != session:
                        await self._invalidate_old_activations()
                self._heartbeat_wake.set()
                self._dirty.set()
                return
            raise ExecutionUnverified("RegistrationReplayReturnedInactiveSession")

    async def _invalidate_old_activations(self):
        for key, run in self.store.records("run/").items():
            if run.get("state") in {"FINALIZED", "DETACHED"}:
                continue
            observation = run.get("instanceObservation")
            presence = await asyncio.to_thread(host_presence, run.get("instanceHost"))
            if run.get("activation") or observation:
                known = (
                    run.get("activation")
                    or run.get("lastConfirmedActivation")
                    or run.get("lostActivation")
                )
                run.update(
                    lostActivation=known,
                    lastConfirmedActivation=known,
                    activation=None,
                    priorHostPresence=presence,
                    reconciliationRequired=True,
                    ordinaryExecutionBlocked=True,
                )
                if observation:
                    # A durable close receipt remains valid. Otherwise inspect the prior host,
                    # never the newly spawned host, before claiming local instance absence.
                    observed_presence = (
                        "ABSENT"
                        if observation["instancePresence"] == "ABSENT"
                        else presence
                    )
                    run["instanceObservation"] = observation | {
                        "instancePresence": observed_presence,
                        "lifecycleState": "CLOSED"
                        if observed_presence == "ABSENT"
                        else observation["lifecycleState"],
                    }
                await self._commit({key: run})
        await self._commit({"adapterHost": getattr(self.host, "identity", None)})

    def _observation(self):
        runs = [
            run
            for run in self.store.records("run/").values()
            if run.get("state") not in {"FINALIZED", "DETACHED"} and run.get("binding")
        ]
        if len(runs) > 1:
            runs = [run for run in runs if run["runId"] == self._observation_run_id]
        if len(runs) != 1:
            return None
        run = runs[0]
        attempts = []
        for record in self.store.records("task/").values():
            task = record["task"]
            if task["runId"] != run["runId"]:
                continue
            report = self.store.get("report/" + record.get("reportId", ""))
            if record["state"] in TERMINAL and (not report or report["acked"]):
                continue
            attempt_id = task["attempt"]["attemptId"]
            item = {
                "agentTaskId": task["agentTaskId"],
                "attemptId": attempt_id,
                "originSessionId": task["attempt"]["sessionId"],
                "state": record["state"],
                "runtimePresence": "PRESENT"
                if attempt_id in self.executor.operations
                else "UNVERIFIED",
            }
            if record.get("reportId"):
                item["terminalReportId"] = record["reportId"]
            attempts.append(item)
        if len(attempts) > 100:
            return None
        observation = {
            "runId": run["runId"],
            "bindingId": run["binding"]["bindingId"],
            "bindingEpoch": run["binding"]["bindingEpoch"],
            "observedControlRevision": run.get("controlRevision", 1),
            "unresolvedAttempts": attempts,
        }
        if run.get("state"):
            observation["localRunState"] = run["state"]
        if (
            run.get("buildStarted") is False
            and not run.get("instanceObservation")
            and not run.get("activation")
            and not run.get("lostActivation")
            and not run.get("buildingActivationId")
            and run.get("buildGeneration") == 0
        ):
            observation["buildNeverStarted"] = True
        instance = run.get("instanceObservation")
        activation = run.get("activation") or run.get("lostActivation")
        if instance:
            known = run.get("lastConfirmedActivation") or run.get("lostActivation")
            if instance["instancePresence"] == "ABSENT" and known:
                observation["activation"] = known | {
                    "lifecycleState": "CLOSED",
                    "instancePresence": "ABSENT",
                }
            else:
                observation["activation"] = dict(instance)
                if instance["instancePresence"] == "PRESENT" and (
                    self.host.process is None or not self.host.process.is_alive()
                ):
                    observation["activation"]["instancePresence"] = "UNVERIFIED"
        elif activation:
            instance_presence = (
                "PRESENT"
                if run.get("activation")
                and self.host.process is not None
                and self.host.process.is_alive()
                else run.get("priorHostPresence", "UNVERIFIED")
            )
            if run.get("buildingActivationId"):
                instance_presence = "UNVERIFIED"
            observation["activation"] = activation | {
                "lifecycleState": "CLOSED"
                if instance_presence == "ABSENT"
                else "READY",
                "instancePresence": instance_presence,
            }
        if run.get("executionMetadata"):
            observation["executionMetadata"] = run["executionMetadata"]
        return observation

    async def _select_observation_owner(self):
        async with self._observation_lock:
            await self._refresh_observation_owner()

    def _reconciliation_scopes(self):
        """Legacy task journals remain authoritative for original ownership, never for release."""
        runs = {}
        for key, run in self.store.records("run/").items():
            if run.get("state") in {"FINALIZED", "DETACHED"}:
                continue
            run_id = key[len("run/") :]
            if run.get("runId", run_id) != run_id:
                raise ExecutionUnverified("InvalidReconciliationIdentity")
            runs[run_id] = run | {"runId": run_id}
        for record in self.store.records("task/").values():
            if record.get("state") in TERMINAL:
                continue
            task = record["task"]
            retired = self.store.get("run/" + task["runId"], {}) or {}
            if retired.get("state") == "DETACHED":
                continue
            try:
                _validate_task(task, self.config.agent_id)
            except (KeyError, TypeError, ProtocolError) as error:
                raise ExecutionUnverified(
                    "InvalidReconciliationIdentity", task=task
                ) from error
            # Local instance finalization does not prove the original report was
            # accepted; unresolved tasks still require an authoritative release.
            run = runs.setdefault(task["runId"], retired | {"runId": task["runId"]})
            if run.get("binding") is not None and run["binding"] != task["binding"]:
                raise ExecutionUnverified("ConflictingRunBindingIdentity", task=task)
            run["binding"] = task["binding"]
        return [run for run in runs.values() if run.get("binding")]

    async def _refresh_observation_owner(self):
        """Retain every journal; only a fresh matching cloud binding selects an observation."""
        self._observation_run_id = None
        runs = self._reconciliation_scopes()
        owners = []
        released = []
        for run in runs:
            try:
                snapshot = await self.gateway.call(
                    "GetRunTaskSnapshot",
                    runId=run["runId"],
                    includeRunnerState=True,
                    sessionId=self._session_id,
                )
            except GatewayError as error:
                if error.code in {
                    "ResourceNotFound",
                    "RunNotFound",
                    "EvolveRunNotFound",
                }:
                    # Missing history is not absence proof; a different fresh BOUND receipt
                    # can still select the observation without deleting this journal.
                    continue
                raise
            state = snapshot.get("runnerState", {})
            matching = (
                state.get("binding") == run["binding"]
                and state.get("sessionId") == self._session_id
            )
            if (
                matching
                and state.get("bindingState") == "RELEASED"
                and state.get("ordinaryExecutionBlocked") is True
            ):
                released.append((run, state))
            if (
                state.get("binding") == run["binding"]
                and state.get("sessionId") == self._session_id
                and state.get("bindingState") == "BOUND"
            ):
                owners.append(run["runId"])
                await self.executor.save_run(
                    run["runId"], {"runId": run["runId"], "binding": run["binding"]}
                )
        if len(owners) == 1:
            self._observation_run_id = owners[0]
        for run, state in released:
            current_host = getattr(self.host, "identity", None) or {}
            original_host = run.get("instanceHost") or {}
            foreign_operation = any(
                task["runId"] != run["runId"]
                for task, _ in self.executor.operations.values()
            )
            # Reset only our own idle/current host. A later BOUND Run or its
            # execution must never be closed by a historical release notice.
            if (
                not owners
                and not foreign_operation
                and original_host.get("hostId") == current_host.get("hostId")
                and current_host.get("hostId")
            ):
                await self.host.close(grace=self.config.shutdown_grace_seconds)
                await self.host.open()
                await self._commit({"adapterHost": self.host.identity})
            await self.executor.save_run(
                run["runId"],
                {
                    "runId": run["runId"],
                    "binding": run["binding"],
                    "state": "DETACHED",
                    "ordinaryExecutionBlocked": True,
                    "controlRevision": state.get(
                        "controlRevision", run.get("controlRevision", 1)
                    ),
                },
            )

    async def _heartbeat_loop(self):
        while not self._shutdown.is_set():
            try:
                await self._heartbeat_wake.wait()
                self._heartbeat_wake.clear()
                session = self._session_id
                state = self.store.get("session")
                if state["sessionId"] != session:
                    continue
                sequence = state["heartbeatSequence"] + 1
                fields = {
                    "agentId": self.config.agent_id,
                    "sessionId": session,
                    "heartbeatSequence": sequence,
                    "health": self._health
                    if self.host.process is not None and self.host.process.is_alive()
                    else {"status": "UNHEALTHY", "message": "AdapterHostExited"},
                    "workspaceSync": {
                        "pending": self._sync_pending,
                        "message": self._sync_message,
                    },
                    "activeTasks": [
                        {
                            "agentTaskId": item[0]["agentTaskId"],
                            "attemptId": item[0]["attempt"]["attemptId"],
                            "runId": item[0]["runId"],
                            "state": "RUNNING",
                        }
                        for item in self.executor.operations.values()
                    ],
                }
                await self._select_observation_owner()
                observation = self._observation()
                if observation:
                    fields["runnerObservation"] = observation
                await self._commit(
                    {
                        "session": {
                            "sessionId": session,
                            "heartbeatSequence": sequence,
                        },
                        "lastHeartbeat": fields,
                    }
                )
                response = await self.gateway.call("HeartbeatEvalTargetAgent", **fields)
                if response.get("sessionId") != session:
                    raise ProtocolError("HeartbeatSessionMismatch")
                if session == self._session_id:
                    self._last_heartbeat = time.monotonic()
                    self._recovered("heartbeat")
            except GatewayError as error:
                if error.code == "SessionExpired":
                    try:
                        await self._connect(expired_session=session)
                    except Exception as reconnect_error:
                        self._diagnostic("reconnect", reconnect_error)
                else:
                    self._diagnostic("heartbeat", error)
            except Exception as error:
                self._diagnostic("heartbeat", error)
            try:
                await asyncio.wait_for(
                    self._heartbeat_wake.wait(), self.config.heartbeat_interval_seconds
                )
            except TimeoutError:
                self._heartbeat_wake.set()

    async def _watch_loop(self):
        def watch_filter(change, path):
            try:
                parts = Path(path).relative_to(self.workspace.root).parts
                return (
                    bool(parts)
                    and parts[0] != ".rsi"
                    and not parts[0].startswith(".evolve-")
                )
            except ValueError:
                return False

        try:
            from watchfiles import awatch

            async for changes in awatch(
                self.workspace.root,
                watch_filter=watch_filter,
                stop_event=self._shutdown,
            ):
                self._generation += 1
                self._sync_pending, self._sync_message = True, "SourceChanged"
                self._dirty.set()
                self._heartbeat_wake.set()
        except Exception as error:
            self._diagnostic("watcher", error)
            # Periodic full-content scans continue to cover missed notifications.

    def _confirmed_source_assets(self, assets):
        """Project public platform identities back to the original sync descriptors.

        Platform IDs are opaque server-assigned identities, including historical
        hashes and new short IDs. Confirm their unique source associations and
        let the caller compare every source descriptor with the pending request.
        Old servers omit sourceAssetId. Preserve their source-only response during
        rolling upgrades; never rewrite the local manifest or a pending request.
        """
        if not isinstance(assets, list):
            return None
        confirmed = []
        platform_ids, source_ids = set(), set()
        for item in assets:
            if not isinstance(item, dict):
                raise ProtocolError("SyncedAssetIdentityMismatch")
            descriptor = dict(item)
            platform_id = descriptor.get("assetId")
            source = descriptor.pop("sourceAssetId", platform_id)
            if (
                not isinstance(platform_id, str)
                or not platform_id
                or not isinstance(source, str)
                or not source
                or platform_id in platform_ids
                or source in source_ids
            ):
                raise ProtocolError("SyncedAssetIdentityMismatch")
            platform_ids.add(platform_id)
            source_ids.add(source)
            descriptor["assetId"] = source
            confirmed.append(descriptor)
        return confirmed

    async def _sync_once(self):
        if not await asyncio.to_thread(self._storage_available):
            raise ExecutionUnverified("LocalStorageBackpressure")
        generation = self._generation
        session = self._session_id
        index = self.store.get("workspaceSyncIndex", {})
        confirmed_assets = tuple(
            AssetDescriptor.from_dict(item) for item in index.get("assets", [])
        )
        pending = self.store.get("pendingSync")
        if pending and pending["fields"]["sessionId"] != session:
            pending = None
        if pending is None:
            scan = await asyncio.to_thread(self.workspace.scan, confirmed_assets)
            if (
                scan["digest"] == index.get("digest")
                and index.get("sessionId") == session
                and index.get("sourceSyncVersion") == SOURCE_SYNC_VERSION
            ):
                if generation == self._generation:
                    self._sync_pending, self._sync_message = False, ""
                    self._health = {"status": "HEALTHY", "message": ""}
                    self._heartbeat_wake.set()
                return
            self._sync_pending, self._sync_message = True, "UploadingSource"
            self._heartbeat_wake.set()
            entries, uploaded = [], {}
            for entry in scan["entries"]:
                item = dict(entry)
                if item["kind"] == "FILE":
                    frozen = scan["files"][item["path"]]
                    prior = index.get("files", {}).get(item["path"])
                    if prior and prior["sha256"] == frozen["sha256"]:
                        key = prior["tosKey"]
                    else:
                        raw = await asyncio.to_thread(
                            checked_file, Path(frozen["spool"]), limit=32 * 1024**2
                        )
                        reference = await self.objects.put(raw)
                        if reference["sha256"] != frozen["sha256"]:
                            raise ProtocolError("UploadedSourceDigestMismatch")
                        key = reference["key"]
                    item["tosKey"] = key
                    uploaded[item["path"]] = {"sha256": frozen["sha256"], "tosKey": key}
                entries.append(item)
            fields = {
                "agentId": self.config.agent_id,
                "sessionId": session,
                "ClientToken": uuid.uuid4().hex,
                "entries": entries,
                "assets": scan["assets"],
            }
            if (
                self._sync_request_size(fields)
                > self.config.gateway_request_limit_bytes
            ):
                raise ProtocolError("SyncRequestLimit")
            pending = {
                "fields": fields,
                "index": {
                    "files": uploaded,
                    "assets": scan["assets"],
                    "digest": scan["digest"],
                    "sessionId": session,
                    "sourceSyncVersion": SOURCE_SYNC_VERSION,
                },
                "generation": generation,
                "sendState": "UNSENT",
            }
            await self._commit({"pendingSync": pending})
        try:
            # Recheck recovered intents against the deployment's current complete-body budget.
            if (
                self._sync_request_size(pending["fields"])
                > self.config.gateway_request_limit_bytes
            ):
                if pending.get("sendState") != "UNSENT":
                    raise ExecutionUnverified(
                        "RecoveredSyncOverBudgetNeedsReconciliation"
                    )
                await self._commit(
                    {
                        "pendingSync": None,
                        "lastSyncRejection": {
                            "code": "SyncRequestLimit",
                            "ClientToken": pending["fields"]["ClientToken"],
                        },
                    }
                )
                raise ProtocolError("SyncRequestLimit")
            if pending.get("sendState") != "UNKNOWN":
                pending = {**pending, "sendState": "UNKNOWN"}
                await self._commit({"pendingSync": pending})
            response = await self.gateway.call(
                "SyncEvalTargetAgentWorkspace", **pending["fields"]
            )
        except GatewayError as error:
            if error.code == "RequestTooLarge" and error.outcome == "rejected":
                await self._commit(
                    {
                        "pendingSync": None,
                        "lastSyncRejection": {
                            "code": error.code,
                            "ClientToken": pending["fields"]["ClientToken"],
                        },
                    }
                )
                self._dirty.set()
            raise
        if response.get("agentId") != self.config.agent_id:
            raise ProtocolError("SyncAgentMismatch")
        result = await self.gateway.call(
            "GetLocalEvalAgent", agentId=self.config.agent_id, includeWorkspace=True
        )
        agent = result.get("agent")
        if not isinstance(agent, dict) or agent.get("agentId") != self.config.agent_id:
            raise ProtocolError("SyncAgentMismatch")
        remote = agent.get("workspace")
        if (
            not isinstance(remote, dict)
            or not isinstance(remote.get("entries"), list)
            or remote.get("reportedSessionId") != session
            or self._confirmed_source_assets(remote.get("assets"))
            != pending["fields"]["assets"]
        ):
            raise ProtocolError("SyncedWorkspaceNotConfirmed")
        actual = {
            (item["path"], item["kind"], item.get("tosKey"))
            for item in remote.get("entries", [])
        }
        expected = {
            (item["path"], item["kind"], item.get("tosKey"))
            for item in pending["fields"]["entries"]
        }
        if actual != expected or any(
            not item.get("artifactId")
            for item in remote["entries"]
            if item["kind"] == "FILE"
        ):
            raise ProtocolError("SyncedArtifactAssociationMissing")
        await self._commit(
            {"workspaceSyncIndex": pending["index"], "pendingSync": None}
        )
        self._health = {"status": "HEALTHY", "message": ""}
        if (
            pending["generation"] == self._generation
            and session == self._session_id
            and pending["index"].get("sourceSyncVersion") == SOURCE_SYNC_VERSION
        ):
            self._sync_pending, self._sync_message = False, ""
        else:
            self._sync_pending, self._sync_message = True, "SourcePublicationPending"
            self._dirty.set()
        self._heartbeat_wake.set()

    def _storage_available(self):
        if shutil.disk_usage(self.workspace.root).free < 64 * 1024**2:
            return False
        return (
            sum(
                path.stat().st_size
                for path in (self.workspace.root / ".rsi").rglob("*")
                if path.is_file()
            )
            < 1024**3
        )

    async def _sync_loop(self):
        while not self._shutdown.is_set():
            try:
                await asyncio.wait_for(
                    self._dirty.wait(), self.config.workspace_rescan_interval_seconds
                )
            except TimeoutError:
                pass
            self._dirty.clear()
            await asyncio.sleep(self.config.workspace_sync_debounce_seconds)
            if self._authentication_blocked:
                continue
            try:
                await self._sync_once()
                self._recovered("sync")
            except Exception as error:
                self._sync_pending = True
                self._sync_message = getattr(error, "code", type(error).__name__)
                self._diagnostic("sync", error)
                self._heartbeat_wake.set()
                self._dirty.set()

    async def _reconcile_record(self, key, record):
        task = record["task"]
        try:
            remote = (
                await self.gateway.call(
                    "GetEvalTargetAgentTask", agentTaskId=task["agentTaskId"]
                )
            ).get("task", {})
        except GatewayError as error:
            context = ExecutionUnverified("OriginalTaskQueryUnavailable", task=task)
            for name in (
                "reason_code",
                "run_id",
                "task_id",
                "attempt_id",
                "origin_session_id",
            ):
                setattr(error, name, getattr(context, name))
            raise
        if any(
            remote.get(field) != task.get(field)
            for field in (
                "agentTaskId",
                "agentId",
                "runId",
                "binding",
                "taskType",
                "payload",
                "controlRevision",
                "phaseRecordId",
                "caseExecutionId",
                "retryContext",
            )
        ) or any(
            remote.get("attempt", {}).get(field) != task["attempt"].get(field)
            for field in ("attemptId", "sessionId")
        ):
            raise ExecutionUnverified("OriginalTaskIdentityMismatch", task=task)
        completed = self.executor.completed_rollout(task)
        if remote.get("state") in TERMINAL and remote.get("confirmedReportId"):
            if completed is not None and (
                remote["confirmedReportId"] != completed["reportId"]
                or remote["state"] != completed["state"]
                or remote.get("result") != completed.get("result")
                or remote.get("error") is not None
            ):
                raise ExecutionUnverified("CompletedRolloutFactConflict", task=task)
            record.update(
                state=remote["state"],
                reportId=remote["confirmedReportId"],
                result=remote.get("result"),
                error=remote.get("error"),
                cloudConfirmed=True,
            )
            await self._commit({key: record})
        elif not await self.executor.recover_completed_rollout(task):
            raise ExecutionUnverified("PreviousAttemptNeedsReconciliation", task=task)

    async def _reconcile(self):
        for key, record in self.store.records("task/").items():
            task = record["task"]
            if (self.store.get("run/" + task["runId"], {}) or {}).get(
                "state"
            ) == "DETACHED":
                continue  # Independent history audit must not prevent the next reservation.
            if (
                record["state"] in TERMINAL
                or task["attempt"]["attemptId"] in self.executor.operations
            ):
                continue
            if (
                task["attempt"]["sessionId"] == self._session_id
                and record["state"] == "PENDING"
            ):
                continue
            await self._reconcile_record(key, record)
        await self._reconcile_instances()

    async def _reconcile_history(self):
        """Audit at most 16 historical records per pass without blocking ordinary Claim."""
        failure = None
        eligible = {}
        for key, record in self.store.records("task/").items():
            task = record["task"]
            if (
                (self.store.get("run/" + task["runId"], {}) or {}).get("state")
                != "DETACHED"
                or record["state"] in TERMINAL
                or task["attempt"]["attemptId"] in self.executor.operations
            ):
                continue
            eligible[key] = record
        keys = sorted(eligible)
        ordered = [key for key in keys if key > self._history_cursor] + [
            key for key in keys if key <= self._history_cursor
        ]
        checked = 0
        now = time.monotonic()
        for key in ordered[:16]:
            self._history_cursor = key
            if now < self._history_retry_at.get(key, 0):
                continue
            checked += 1
            self._history_retry_at[key] = now + max(
                2, self.config.execution_poll_interval_seconds
            )
            try:
                await self._reconcile_record(key, eligible[key])
            except Exception as error:
                failure = failure or error
        self._history_retry_at = {
            key: due for key, due in self._history_retry_at.items() if key in eligible
        }
        if failure is not None:
            self._diagnostic("history-reconciliation", failure)
        elif checked:
            self._recovered("history-reconciliation")

    async def _reconcile_instances(self):
        runs = [
            run
            for run in self.store.records("run/").values()
            if run.get("state") not in {"FINALIZED", "DETACHED"}
        ]
        if len(runs) > 1:
            runs = [run for run in runs if run.get("runId") == self._observation_run_id]
        for run in runs:
            observation = run.get("instanceObservation") or {}
            if (
                run.get("state") == "FINALIZED"
                or observation.get("instancePresence") == "ABSENT"
            ):
                continue
            # A confirmed Stop is the authority to close. Session replacement alone is not.
            records = list(self.store.records("task/").values())
            stops = [
                r
                for r in records
                if r["task"]["runId"] == run.get("runId")
                and r["task"]["taskType"] == "StopRun"
                and r.get("state") == "SUCCEEDED"
                and r["task"]["controlRevision"] == run.get("controlRevision")
            ]
            if not stops or any(
                r.get("state") not in TERMINAL
                for r in records
                if r["task"]["runId"] == run.get("runId")
            ):
                continue
            stop = stops[-1]
            remote = (
                await self.gateway.call(
                    "GetEvalTargetAgentTask", agentTaskId=stop["task"]["agentTaskId"]
                )
            )["task"]
            if remote.get("state") != "SUCCEEDED" or remote.get(
                "confirmedReportId"
            ) != stop.get("reportId"):
                continue
            snapshot = await self.gateway.call(
                "GetRunTaskSnapshot",
                runId=run["runId"],
                includeRunnerState=True,
                sessionId=self._session_id,
            )
            state = snapshot.get("runnerState") or {}
            counts = snapshot.get("counts") or {}
            if counts.get("pending") != 0 or counts.get("running") != 0:
                continue
            if (
                state.get("binding") != run.get("binding")
                or state.get("bindingState") != "BOUND"
                or state.get("sessionId") != self._session_id
                or not state.get("ordinaryExecutionBlocked")
                or state.get("controlRevision") != run.get("controlRevision")
            ):
                continue
            async with self.executor.execution_lock:
                if any(
                    task["runId"] == run["runId"]
                    for task, _ in self.executor.operations.values()
                ):
                    continue
                try:
                    await self.executor._close_instance(
                        stop["task"],
                        time.monotonic() + self.config.shutdown_grace_seconds,
                    )
                except Exception as error:
                    # Keep the original immutable Stop receipt and retry only the close proof.
                    self._diagnostic("instance-reconciliation", error)
                else:
                    self._recovered("instance-reconciliation")
                    self._heartbeat_wake.set()

    async def _claim(self, queue):
        key = "claim/" + queue
        request = self.store.get(key)
        if request and request["fields"]["sessionId"] != self._session_id:
            # Old session allocations are reconciled by task identity, never reassigned here.
            if queue != "CONTROL":
                await self._reconcile()
            request = None
        if request and time.time() - request["createdAt"] >= 24 * 3600:
            raise ExecutionUnverified("ClaimReplayWindowExpired")
        if request is None:
            request = {
                "createdAt": time.time(),
                "fields": {
                    "agentId": self.config.agent_id,
                    "sessionId": self._session_id,
                    "queueMode": queue,
                    "maxTasks": 1,
                    "ClientToken": uuid.uuid4().hex,
                },
            }
            await self._commit({key: request})
        result = await self.gateway.call(
            "ClaimEvalTargetAgentTask", **request["fields"]
        )
        tasks = result.get("tasks")
        if not isinstance(tasks, list) or len(tasks) > 1:
            raise ProtocolError("InvalidClaimBatch")
        from ._io import digest
        from .executor import _validate_task

        changes = {key: None}
        for claimed in tasks:
            task = claimed["task"]
            _validate_task(task, self.config.agent_id)
            if (task["taskType"] in CONTROL) != (queue == "CONTROL") or task["attempt"][
                "sessionId"
            ] != self._session_id:
                raise ProtocolError("ClaimQueueOrSessionMismatch")
            task_key = "task/" + task["attempt"]["attemptId"]
            existing = self.store.get(task_key)
            fingerprint = digest(json_bytes(task))
            if existing and existing["fingerprint"] != fingerprint:
                raise ProtocolError("AttemptPayloadConflict")
            if not existing:
                changes[task_key] = {
                    "task": task,
                    "state": "PENDING",
                    "fingerprint": fingerprint,
                }
        await self._commit(changes)
        return tasks

    async def _execution_loop(self):
        while not self._shutdown.is_set():
            try:
                if (
                    not self._stop_requested.is_set()
                    and not self._authentication_blocked
                    and self._last_heartbeat
                    and time.monotonic() - self._last_heartbeat
                    < self.config.session_timeout_seconds
                    and await asyncio.to_thread(self._storage_available)
                ):
                    stopping = any(
                        task["taskType"] == "StopRun"
                        for task, operation in self.executor.operations.values()
                    )
                    if stopping and self.store.get("claim/EXECUTION") is None:
                        await asyncio.sleep(self.config.execution_poll_interval_seconds)
                        continue
                    await self._select_observation_owner()
                    await self._reconcile()
                    queued = [
                        record
                        for record in self.store.records("task/").values()
                        if record["state"] == "PENDING"
                        and self.store.get("run/" + record["task"]["runId"], {}).get(
                            "state"
                        )
                        != "DETACHED"
                        and record["task"]["taskType"] not in CONTROL
                        and record["task"]["attempt"]["sessionId"] == self._session_id
                    ]
                    if queued:
                        # StopRun waits for one invocation, not this persistent
                        # polling loop. Keep the same boundary for replayed Claims.
                        await asyncio.create_task(
                            self.executor.execute(queued[0]["task"])
                        )
                    else:
                        claims = await self._claim("EXECUTION")
                        for claimed in claims:
                            await asyncio.create_task(
                                self.executor.execute(
                                    claimed["task"],
                                    renew_after=claimed.get("renewAfterSeconds", 10),
                                )
                            )
                    self._recovered("execution")
            except Exception as error:
                self._diagnostic("execution", error)
            await asyncio.sleep(self.config.execution_poll_interval_seconds)

    async def _control_loop(self):
        while not self._shutdown.is_set():
            try:
                if not self._authentication_blocked and len(self._controls) < 100:
                    for claimed in await self._claim("CONTROL"):
                        operation = asyncio.create_task(
                            self.executor.execute(
                                claimed["task"],
                                renew_after=claimed.get("renewAfterSeconds", 10),
                            )
                        )
                        self._controls.add(operation)

                        def done(task):
                            self._controls.discard(task)
                            if not task.cancelled() and task.exception():
                                self._diagnostic("control", task.exception())

                        operation.add_done_callback(done)
                    self._recovered("control-claim")
            except Exception as error:
                self._diagnostic("control-claim", error)
            await asyncio.sleep(self.config.control_poll_interval_seconds)

    async def _report_loop(self):
        while not self._shutdown.is_set():
            if not self._authentication_blocked:
                try:
                    await self.executor.flush_reports()
                    self._recovered("report")
                except Exception as error:
                    self._diagnostic("report", error)
            await asyncio.sleep(0.5)

    async def _history_loop(self):
        while not self._shutdown.is_set():
            if not self._authentication_blocked:
                try:
                    await self._reconcile_history()
                except Exception as error:
                    self._diagnostic("history-reconciliation", error)
            await asyncio.sleep(max(0.5, self.config.execution_poll_interval_seconds))

    def request_shutdown(self):
        self._stop_requested.set()
        self._heartbeat_wake.set()
        self._dirty.set()

    async def serve(self):
        if not self._opened:
            raise ConfigurationError("Call open before serve")
        await self._stop_requested.wait()

    async def close(self):
        if self._closed:
            return
        if self._close_task is None:
            deadline = time.monotonic() + self.config.shutdown_grace_seconds
            self._close_task = asyncio.create_task(self._close_until(deadline))
        await asyncio.shield(self._close_task)

    async def _close_until(self, deadline):
        def remaining():
            return max(0, deadline - time.monotonic())

        async def step(operation):
            if not remaining():
                if hasattr(operation, "close"):
                    operation.close()
                else:
                    operation.cancel()
                raise TimeoutError
            return await asyncio.wait_for(operation, remaining())

        self.request_shutdown()
        try:
            if self.executor:
                self.executor.shutting_down = True
                for attempt_id, (task, operation) in list(
                    self.executor.operations.items()
                ):
                    if task["taskType"] not in CONTROL:
                        cancellation = asyncio.create_task(
                            self.host.call("cancel", attempt_id)
                        )
                        cancellation.add_done_callback(
                            lambda future: future.exception()
                            if not future.cancelled()
                            else None
                        )
                active = [
                    operation
                    for _, operation in self.executor.operations.values()
                    if operation is not asyncio.current_task()
                ]
                if active:
                    # Reserve cleanup time; the active call is not declared stopped by this wait.
                    await asyncio.wait(
                        active,
                        timeout=max(
                            0,
                            remaining()
                            - min(0.2, self.config.shutdown_grace_seconds / 4),
                        ),
                    )
            self._shutdown.set()
            for task in [*self._background, *self._controls]:
                task.cancel()
            if self._background or self._controls:
                await step(
                    asyncio.gather(
                        *self._background, *self._controls, return_exceptions=True
                    )
                )
            await step(self.host.close(grace=remaining()))
            if hasattr(self.objects, "aclose"):
                await step(self.objects.aclose(deadline=deadline))
            if self.store:
                await step(self._commit({"adapterHost": {"closed": True, "pid": None}}))
            if self.executor and self._session_id:
                # Leave time for closing HTTP transports after the network deadline.
                network_budget = max(
                    0, remaining() - min(0.02, self.config.shutdown_grace_seconds / 10)
                )
                if network_budget:
                    await asyncio.wait_for(
                        self.executor.flush_reports(), network_budget
                    )
                if remaining() <= 0.001:
                    raise TimeoutError
                intent = self.store.get("sessionClose") if self.store else None
                if (
                    not intent
                    or intent.get("fields", {}).get("sessionId") != self._session_id
                ):
                    intent = {
                        "state": "UNKNOWN",
                        "createdAt": time.time(),
                        "fields": {
                            "agentId": self.config.agent_id,
                            "sessionId": self._session_id,
                            "ClientToken": uuid.uuid4().hex,
                            "reason": "RunnerShutdown",
                        },
                    }
                    if self.store:
                        await step(self._commit({"sessionClose": intent}))
                result = await step(
                    self.gateway.call("CloseRunnerSession", **intent["fields"])
                )
                if result.get("sessionId") != self._session_id:
                    raise ProtocolError("CloseSessionAcknowledgementMismatch")
                if self.store:
                    registration = self.store.get("registration", {})
                    await step(
                        self._commit(
                            {
                                "sessionClose": {**intent, "state": "CONFIRMED"},
                                "registration": {**registration, "state": "CLOSED"},
                            }
                        )
                    )
        except Exception as error:
            self._diagnostic("shutdown", error)
        finally:
            self._shutdown.set()
            for task in [*self._background, *self._controls]:
                task.cancel()
            if hasattr(self.host, "abort"):
                self.host.abort()
            if hasattr(self.objects, "abort"):
                self.objects.abort()
            if hasattr(self.gateway, "close"):
                try:
                    # A minimal scheduling turn is only for local transport cleanup, never new IO.
                    await asyncio.wait_for(
                        self.gateway.close(), max(0.001, remaining())
                    )
                except (Exception, asyncio.CancelledError):
                    pass
            if self.workspace:
                self.workspace.close()
            self._opened = False
            self._closed = True

    async def __aenter__(self):
        await self.open()
        return self

    async def __aexit__(self, *_):
        await self.close()

    def run(self):
        async def main():
            loop = asyncio.get_running_loop()
            for signum in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(signum, self.request_shutdown)
            try:
                await self.open()
                print(f"Evolve workspace: {self.workspace.root}", flush=True)
                print(
                    "Runner connected; add Skills and wait for platform readiness.",
                    flush=True,
                )
                await self.serve()
            finally:
                await self.close()
                for signum in (signal.SIGINT, signal.SIGTERM):
                    loop.remove_signal_handler(signum)

        asyncio.run(main())

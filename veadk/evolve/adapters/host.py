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

"""Spawn host with independent IPC reception; framework objects stay in the child."""

import asyncio
import multiprocessing
import pickle
import threading
import time
import uuid
from dataclasses import replace
from functools import partial

from ..diagnostics import execution_error, private_values, sensitive_values
from ..errors import (
    AdapterBuildError,
    AdapterRunError,
    ConfigurationError,
    ExecutionBlocked,
    ExecutionUnverified,
)
from ..host_identity import host_record
from ..models import (
    AdapterCapabilities,
    AdapterResult,
    BuildResult,
    CancelDisposition,
    CaseInput,
)


def _child(connection, factory):
    async def serve():
        adapter = None
        agent = None
        owner = None
        secrets = set()
        executions = {}
        tasks = set()
        send_lock = threading.Lock()

        async def dispatch(message):
            nonlocal adapter, agent, owner, secrets
            request_id, method, args = message
            input_values = set()
            classified_failure_info = None
            try:
                if adapter is None:
                    adapter = factory()
                for argument in args:
                    secrets |= sensitive_values(
                        getattr(argument, "adapter_config", None)
                    )
                    if isinstance(argument, CaseInput):
                        input_values |= private_values(argument.data)
                if method == "probe":
                    result = adapter.capabilities()
                    if not isinstance(result, AdapterCapabilities):
                        raise ConfigurationError("InvalidCapabilities")
                elif method == "build":
                    if agent is not None or owner is not None:
                        raise AdapterBuildError("AgentAlreadyBuilt")
                    ctx = replace(args[0], cancel_event=asyncio.Event())
                    owner = _ownership(ctx)
                    executions["build"] = ctx.cancel_event
                    try:
                        built = await adapter.build(ctx)
                        if not isinstance(built, BuildResult) or built.agent is None:
                            raise AdapterBuildError("InvalidBuildResult")
                        agent = built.agent
                        result = built.metadata
                        safety_hook = getattr(adapter, "rollout_replay_safety", None)
                        safety = safety_hook(ctx) if safety_hook else None
                        if safety is not None:
                            from ..models import AdapterExecutionMetadata

                            result = AdapterExecutionMetadata.from_dict(
                                dict(result.values) | {"rolloutReplaySafety": safety}
                            )
                    finally:
                        executions.pop("build", None)
                        if agent is None:
                            owner = None
                elif method == "run":
                    case, context = args
                    ctx = replace(context, cancel_event=asyncio.Event())
                    if owner != _ownership(ctx):
                        raise ExecutionBlocked("HostOwnershipMismatch")
                    if agent is None:
                        raise AdapterRunError("NoAgentInstance")
                    executions[ctx.execution_id] = ctx.cancel_event
                    try:
                        try:
                            result = await adapter.run(agent, case, ctx)
                        except Exception as error:
                            from ..retry import normalize_failure_info

                            hook = getattr(adapter, "classify_rollout_failure", None)
                            try:
                                info = (
                                    normalize_failure_info(hook(error, ctx))
                                    if hook
                                    else None
                                )
                            except Exception:
                                info = None
                            # Semantic classification never replaces the original failure.
                            if info is not None:
                                classified_failure_info = info
                            raise
                        if not isinstance(result, AdapterResult):
                            raise AdapterRunError("InvalidAdapterResult")
                        if len(result.output.encode("utf-8")) > 1024**2:
                            raise AdapterRunError("OutputSizeLimit")
                    finally:
                        executions.pop(ctx.execution_id, None)
                elif method == "collect":
                    context, execution_result = args
                    ctx = replace(context, cancel_event=asyncio.Event())
                    if owner != _ownership(ctx):
                        raise ExecutionBlocked("HostOwnershipMismatch")
                    result = (
                        await adapter.collect_trajectory(ctx, execution_result),
                        await adapter.collect_artifacts(ctx, execution_result),
                    )
                elif method == "cancel":
                    execution_id = args[0]
                    if execution_id in executions:
                        executions[execution_id].set()
                        result = await adapter.cancel(agent, execution_id)
                    else:
                        result = CancelDisposition.ALREADY_FINISHED
                elif method == "close_agent":
                    # Scoped Run cleanup cannot close an instance installed by another activation.
                    # The unscoped form is reserved for whole-host process shutdown.
                    if args and owner is not None and owner != _ownership(args[0]):
                        raise ExecutionBlocked("HostOwnershipMismatch")
                    if "build" in executions:
                        raise ExecutionUnverified("BuildStillRunning")
                    if agent is not None:
                        await adapter.close(agent)
                        agent = None
                    owner = None
                    result = {"instancePresence": "ABSENT"}
                else:
                    raise ConfigurationError("UnknownHostMethod")
                with send_lock:
                    connection.send((request_id, True, result))
            except BaseException as error:
                # Capture sanitized ordinary JSON at the original failure site, without locals or objects.
                failure = execution_error(error, secrets=secrets | input_values)
                if classified_failure_info is not None:
                    failure["failureInfo"] = classified_failure_info
                with send_lock:
                    connection.send((request_id, False, failure))

        try:
            while True:
                message = await asyncio.to_thread(connection.recv)
                if message is None:
                    break
                task = asyncio.create_task(dispatch(message))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
        except (EOFError, OSError):
            pass
        finally:
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if agent is not None:
                await adapter.close(agent)
            connection.close()

    try:
        asyncio.run(serve())
    except BaseException:
        connection.close()


def _ownership(context):
    """Identity of the actual managed instance, independent of parent-side Run state."""
    if isinstance(context, dict):
        return tuple(
            context.get(key)
            for key in ("runId", "bindingId", "bindingEpoch", "activationId")
        )
    return (
        context.run_id,
        context.binding_id,
        context.binding_epoch,
        context.activation_id,
    )


class AdapterHost:
    def __init__(self, factory):
        target = factory
        while isinstance(target, partial):
            target = target.func
        if not callable(factory) or "<locals>" in getattr(
            target, "__qualname__", "<locals>"
        ):
            raise ConfigurationError(
                "Adapter factory must be an importable top-level callable"
            )
        try:
            pickle.dumps(factory)
        except (TypeError, AttributeError, pickle.PicklingError) as exc:
            raise ConfigurationError(
                "Adapter factory must be serializable for spawn"
            ) from exc
        self.factory = factory
        self.identity = None  # Actual spawned host identity; absent before open.
        self._host_id = (
            None  # Assigned separately for each actual spawned host lifetime.
        )
        self.process = None
        self.connection = None
        self._reader = None
        self._pending = {}
        self._send_lock = threading.Lock()

    async def open(self):
        if self.process is not None:
            return await self.call("probe")
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(
            target=_child, args=(child, self.factory), name="evolve-adapter-host"
        )
        process.start()
        child.close()
        self.process, self.connection = process, parent
        self._host_id = uuid.uuid4().hex
        self.identity = await asyncio.to_thread(host_record, process.pid, self._host_id)
        self._reader = asyncio.create_task(self._receive())
        try:
            return await asyncio.wait_for(self.call("probe"), timeout=30)
        except BaseException:
            await self.close()
            raise

    async def _receive(self):
        try:
            while True:
                request_id, success, value = await asyncio.to_thread(
                    self.connection.recv
                )
                future = self._pending.get(request_id)
                if future is not None and not future.done():
                    if success:
                        future.set_result(value)
                    else:
                        if isinstance(value, dict):
                            future.set_exception(
                                AdapterRunError(
                                    "AdapterRunError",
                                    execution_details=value.get("details"),
                                    diagnostics_captured=True,
                                    rollout_failure_info=value.get("failureInfo"),
                                )
                            )
                        else:
                            # Legacy host string receipts remain readable during a local upgrade.
                            future.set_exception(
                                AdapterRunError(str(value), diagnostics_captured=True)
                            )
        except (EOFError, OSError, TypeError):
            for future in list(self._pending.values()):
                if not future.done():
                    future.set_exception(ExecutionUnverified("AdapterHostExited"))

    async def call(self, method, *args):
        if self.process is None or not self.process.is_alive():
            raise ExecutionUnverified("AdapterHostUnavailable")
        args = tuple(
            replace(arg, cancel_event=None) if hasattr(arg, "cancel_event") else arg
            for arg in args
        )
        request_id = uuid.uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future

        def send():
            with self._send_lock:
                self.connection.send((request_id, method, args))

        try:
            await asyncio.to_thread(send)
            return await asyncio.shield(future)
        finally:
            self._pending.pop(request_id, None)

    def abort(self):
        process = self.process
        if process is not None and process.is_alive():
            process.kill()
        if self.connection is not None:
            self.connection.close()
        if process is not None:
            process.join(timeout=0)
        self.process = None
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(ExecutionUnverified("AdapterHostExited"))
        if self._reader is not None:
            self._reader.cancel()

    async def close(self, *, grace=1, deadline=None):
        process = self.process
        if process is None:
            return
        deadline = time.monotonic() + max(0, grace) if deadline is None else deadline
        try:
            if process.is_alive() and deadline > time.monotonic():
                try:
                    await asyncio.wait_for(
                        self.call("close_agent"), deadline - time.monotonic()
                    )
                    if deadline > time.monotonic():
                        await asyncio.wait_for(
                            asyncio.to_thread(self.connection.send, None),
                            deadline - time.monotonic(),
                        )
                except (Exception, asyncio.CancelledError):
                    pass
                await asyncio.to_thread(
                    process.join, max(0, deadline - time.monotonic())
                )
        finally:
            self.abort()
            if self._reader is not None and self._reader.done():
                await asyncio.gather(self._reader, return_exceptions=True)

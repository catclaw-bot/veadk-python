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

"""A changed Session must converge old managed instances without releasing unknown owners."""

import pytest

from veadk.evolve import EvolveRunner
from veadk.evolve.adapters.host import AdapterHost
from veadk.evolve.errors import ExecutionUnverified
from veadk.evolve.executor import LocalExecutor

from .helpers import adapter_factory
from .test_runtime import prepare


@pytest.mark.asyncio
async def test_same_host_session_change_closes_only_after_confirmed_stop(execution):
    cfg, _, executor, gateway, _, _, _ = execution
    original = await prepare(execution)
    runner = EvolveRunner(cfg, adapter_factory, _gateway=gateway)
    runner.store, runner.host, runner.executor = executor.store, executor.host, executor
    runner._session_id = gateway.session
    # The original IPC host remains alive; only the cloud Session changes.
    gateway.session = "replacement"
    gateway.revision = 2
    gateway.blocked = gateway.reconcile = True
    runner._session_id = gateway.session
    await runner._invalidate_old_activations()
    await runner._reconcile()
    assert (
        executor.store.get("run/run-1")["instanceObservation"]["instancePresence"]
        != "ABSENT"
    )
    stop = gateway.task("StopRun", {}, identifier="confirmed-stop")
    assert (await executor.execute(stop))["state"] == "SUCCEEDED"
    await runner._reconcile()
    run = executor.store.get("run/run-1")
    assert run["instanceObservation"]["instancePresence"] == "ABSENT"
    assert run["instanceObservation"]["lifecycleState"] == "CLOSED"
    assert (
        executor.store.get("report/" + original["reportId"])["fact"]["originSessionId"]
        == "session-1"
    )
    gateway.allowed_finalize = "finalize"
    assert (
        await executor.execute(gateway.task("FinalizeRun", {}, identifier="finalize"))
    )["state"] == "SUCCEEDED"


@pytest.mark.asyncio
async def test_replacement_host_cannot_prove_absence_by_closing_empty_host(execution):
    cfg, _, executor, gateway, objects, _, _ = execution
    await prepare(execution)
    original_host = executor.host
    replacement = AdapterHost(adapter_factory)
    await replacement.open()
    gateway.session = "replacement"
    gateway.revision = 2
    gateway.blocked = gateway.reconcile = True
    gateway.allowed_finalize = "unsafe-finalize"
    changed = LocalExecutor(
        cfg, executor.store, replacement, gateway, objects, lambda: gateway.session
    )
    try:
        with pytest.raises(
            ExecutionUnverified, match="PreviousInstanceOwnershipUnknown"
        ):
            await changed.execute(
                gateway.task("FinalizeRun", {}, identifier="unsafe-finalize")
            )
        assert original_host.process.is_alive()
        assert (
            executor.store.get("run/run-1")["instanceObservation"]["instancePresence"]
            != "ABSENT"
        )
    finally:
        await replacement.close()


@pytest.mark.asyncio
async def test_old_owner_survives_reconnects_and_converges_after_actual_exit(execution):
    import asyncio

    cfg, _, executor, gateway, objects, _, _ = execution
    await prepare(execution)
    owner = executor.store.get("run/run-1")["instanceHost"]
    original_process = executor.host.process
    replacement = AdapterHost(adapter_factory)
    await replacement.open()
    changed = LocalExecutor(
        cfg, executor.store, replacement, gateway, objects, lambda: gateway.session
    )
    runner = EvolveRunner(cfg, adapter_factory, _gateway=gateway)
    runner.store, runner.host, runner.executor = executor.store, replacement, changed
    gateway.session = runner._session_id = "replacement"
    gateway.revision = 2
    gateway.blocked = gateway.reconcile = True
    try:
        await runner._invalidate_old_activations()
        await runner._invalidate_old_activations()
        assert executor.store.get("run/run-1")["instanceHost"] == owner
        assert (await changed.execute(gateway.task("StopRun", {}, identifier="stop")))[
            "state"
        ] == "SUCCEEDED"
        await runner._reconcile()
        assert (
            executor.store.get("run/run-1")["instanceObservation"]["instancePresence"]
            == "UNVERIFIED"
        )
        await executor.host.close()
        await asyncio.to_thread(original_process.join, 1)
        await runner._reconcile()
        assert (
            executor.store.get("run/run-1")["instanceObservation"]["instancePresence"]
            == "ABSENT"
        )
        gateway.allowed_finalize = "finalize"
        final = gateway.task("FinalizeRun", {}, identifier="finalize")
        assert (await changed.execute(final))["state"] == "SUCCEEDED"
    finally:
        await replacement.close()


@pytest.mark.asyncio
async def test_close_response_loss_retries_proof_without_replaying_stop(execution):
    from veadk.evolve.errors import TransportError

    cfg, _, executor, gateway, _, _, _ = execution
    await prepare(execution)
    runner = EvolveRunner(cfg, adapter_factory, _gateway=gateway)
    runner.store, runner.host, runner.executor = executor.store, executor.host, executor
    gateway.session = runner._session_id = "replacement"
    gateway.revision = 2
    gateway.blocked = gateway.reconcile = True
    await runner._invalidate_old_activations()
    stop = await executor.execute(gateway.task("StopRun", {}, identifier="stop"))
    before = executor.store.get("report/" + stop["reportId"])
    call = executor.host.call
    lost = False

    async def lose_ack(method, *args):
        nonlocal lost
        result = await call(method, *args)
        if method == "close_agent" and not lost:
            lost = True
            raise TransportError("LostCloseAck")
        return result

    executor.host.call = lose_ack
    await runner._reconcile()
    assert (
        executor.store.get("run/run-1")["instanceObservation"]["instancePresence"]
        == "UNVERIFIED"
    )
    await runner._reconcile()
    assert (
        executor.store.get("run/run-1")["instanceObservation"]["instancePresence"]
        == "ABSENT"
    )
    assert executor.store.get("report/" + stop["reportId"]) == before
    assert len([t for t in gateway.tasks.values() if t["taskType"] == "StopRun"]) == 1


@pytest.mark.asyncio
async def test_current_host_exit_after_stop_converges_and_reports_unhealthy(execution):
    import asyncio

    cfg, _, executor, gateway, _, _, _ = execution
    await prepare(execution)
    runner = EvolveRunner(cfg, adapter_factory, _gateway=gateway)
    runner.store, runner.host, runner.executor = executor.store, executor.host, executor
    runner._session_id = gateway.session
    runner._health = {"status": "HEALTHY", "message": ""}
    gateway.revision = 2
    gateway.blocked = gateway.reconcile = True
    assert (await executor.execute(gateway.task("StopRun", {}, identifier="stop")))[
        "state"
    ] == "SUCCEEDED"
    process = executor.host.process
    executor.host.abort()
    await asyncio.to_thread(process.join, 1)
    await runner._reconcile()
    assert (
        executor.store.get("run/run-1")["instanceObservation"]["instancePresence"]
        == "ABSENT"
    )
    runner.store.commit(
        {"session": {"sessionId": gateway.session, "heartbeatSequence": 0}}
    )
    call = gateway.call

    async def once(action, **fields):
        result = await call(action, **fields)
        if action == "HeartbeatEvalTargetAgent":
            runner._shutdown.set()
        return result

    gateway.call = once
    runner._heartbeat_wake.set()
    await runner._heartbeat_loop()
    assert gateway.heartbeats[-1]["health"]["status"] == "UNHEALTHY"

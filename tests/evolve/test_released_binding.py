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

"""A released reservation retires its local context without claiming remote cleanup."""

import pytest

import copy

from veadk.evolve import EvolveRunner

from .helpers import adapter_factory
from .test_runtime import prepare


@pytest.mark.asyncio
async def test_single_released_binding_stops_observation_and_reuses_own_host(execution):
    cfg, _, executor, gateway, _, target, first = execution
    await prepare(execution)
    process = executor.host.process
    original = executor.store.get("run/run-1")
    runner = EvolveRunner(cfg, adapter_factory, _gateway=gateway)
    runner.store, runner.host, runner.executor = executor.store, executor.host, executor
    runner._session_id = gateway.session
    call = gateway.call

    async def released(action, **fields):
        result = await call(action, **fields)
        if action == "GetRunTaskSnapshot" and fields["runId"] == "run-1":
            result["runnerState"].update(
                bindingState="RELEASED", ordinaryExecutionBlocked=True
            )
        return result

    gateway.call = released
    await runner._select_observation_owner()
    assert runner._observation() is None
    retired = executor.store.get("run/run-1")
    assert retired["state"] == "DETACHED"
    assert retired["binding"] == original["binding"]
    assert not process.is_alive()
    assert executor.host.process.is_alive()
    assert executor.host.process.pid != process.pid
    current = executor.host.process
    await runner._select_observation_owner()
    assert executor.host.process is current
    gateway.binding = {
        **gateway.binding,
        "bindingId": "binding-2",
        "runId": "run-2",
        "bindingEpoch": 2,
    }
    task = gateway.task(
        "PrepareRun",
        {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
        identifier="prepare-second",
    )
    task["runId"] = "run-2"
    gateway.tasks[task["agentTaskId"]] = copy.deepcopy(task)
    assert (await executor.execute(task))["state"] == "SUCCEEDED"
    await runner._select_observation_owner()
    assert runner._observation()["runId"] == "run-2"


@pytest.mark.asyncio
async def test_bound_binding_keeps_its_instance_and_observation(execution):
    cfg, _, executor, gateway, _, _, _ = execution
    await prepare(execution)
    process = executor.host.process
    runner = EvolveRunner(cfg, adapter_factory, _gateway=gateway)
    runner.store, runner.host, runner.executor = executor.store, executor.host, executor
    runner._session_id = gateway.session
    await runner._select_observation_owner()
    assert runner._observation()["runId"] == "run-1"
    assert executor.host.process is process and process.is_alive()

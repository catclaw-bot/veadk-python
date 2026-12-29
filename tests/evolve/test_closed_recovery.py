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

"""A frozen recovery may follow a verified close, without weakening ordinary updates."""

from dataclasses import replace

import pytest

from veadk.evolve import EvolveRunner

from .helpers import adapter_factory
from .test_runtime import prepare


@pytest.mark.parametrize(
    "condition",
    [
        "closed",
        "ordinary",
        "unverified",
        "other-session",
        "newer-build",
        "changed-snapshot",
        "changed-tree",
        "wrong-activation",
        "missing-host",
        "unverified-close",
    ],
)
@pytest.mark.asyncio
async def test_frozen_recovery_requires_exact_closed_prior_activation(
    execution, condition
):
    cfg, _, executor, gateway, objects, target, first = execution
    prepared = await prepare(execution)
    prior = prepared["result"]["activation"]
    runner = EvolveRunner(
        replace(cfg, shutdown_grace_seconds=5),
        adapter_factory,
        _gateway=gateway,
        _objects=objects,
    )
    runner.store, runner.executor, runner.host = executor.store, executor, executor.host
    runner._session_id = gateway.session
    runner._observation_run_id = "run-1"
    gateway.revision, gateway.blocked = 2, True
    stop = gateway.task("StopRun", {}, identifier="stop")
    assert (await executor.execute(stop))["state"] == "SUCCEEDED"
    await runner._reconcile_instances()
    run = executor.store.get("run/run-1")
    assert run["activation"] is None
    generation = run["buildGeneration"]
    if condition == "unverified":
        run["instanceObservation"]["instancePresence"] = "UNVERIFIED"
    elif condition == "other-session":
        run["activationSessionId"] = "old-session"
    elif condition == "newer-build":
        run["buildGeneration"] += 1
    elif condition == "changed-snapshot":
        run["snapshot"]["manifest"]["sha256"] = "0" * 64
    elif condition == "changed-tree":
        from pathlib import Path

        (Path(run["workspace"]) / "skills/example/SKILL.md").write_text("changed")
    elif condition == "wrong-activation":
        run["instanceObservation"]["activationId"] = "other"
    elif condition == "missing-host":
        run["instanceHost"] = None
    elif condition == "unverified-close":
        run["priorHostPresence"] = "UNVERIFIED"
    await executor.save_run("run-1", run)
    task = gateway.task(
        "UpdateSkill",
        {
            "targetRef": target,
            "workspaceSnapshot": first,
            "expectedActivationId": prior["activationId"],
        },
        identifier="recovery",
    )
    task["purpose"] = "TRAIN" if condition == "ordinary" else "RECOVERY"
    gateway.tasks[task["agentTaskId"]]["purpose"] = task["purpose"]
    gateway.allowed_recovery = [task["agentTaskId"]]
    fact = await executor.execute(task)
    if condition == "closed":
        assert fact["state"] == "SUCCEEDED", fact
        assert fact["result"]["previousActivationId"] == prior["activationId"]
        assert fact["result"]["activation"]["buildGeneration"] == generation + 1
    else:
        assert fact["state"] == "STOPPED", fact
        assert (
            executor.store.get("run/run-1")["buildGeneration"] == run["buildGeneration"]
        )

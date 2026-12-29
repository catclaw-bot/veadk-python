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

"""P1-01: actual spawned Adapter, durable state and transmitted heartbeat facts."""

import asyncio
import json
from pathlib import Path

import pytest
import pytest_asyncio

from veadk.evolve import AdapterExecutionMetadata, BuildResult, EvolveRunner
from veadk.evolve.adapters.host import AdapterHost
from veadk.evolve.errors import AdapterRunError, ExecutionUnverified
from veadk.evolve.executor import LocalExecutor
from veadk.evolve.persistence import LocalStateStore
from veadk.evolve.protocol import outbound
from veadk.evolve.workspace import Workspace

from .helpers import FakeGateway, MemoryObjects, TestAdapter, eventually, snapshot
from .test_runtime import config


class FailingBuildAdapter(TestAdapter):
    async def build(self, ctx):
        text = (ctx.workspace / ctx.target_asset.relative_path / "SKILL.md").read_text()
        events = ctx.workspace.parent / "adapter-events.jsonl"
        attempted = events.exists() and any(
            "build" in json.loads(line) for line in events.read_text().splitlines()
        )
        with events.open("a") as stream:
            stream.write(json.dumps({"build": ctx.activation_id}) + "\n")
        if text.startswith("building:"):
            (ctx.workspace.parent / "building").touch()
            while not (ctx.workspace.parent / "release").exists():
                await asyncio.sleep(0.01)
        if text.startswith(("build-fails:", "building:")):
            raise RuntimeError("injected build failure")
        if text.startswith("first-fails:") and not attempted:
            raise RuntimeError("transient initial build failure")
        built = await super().build(ctx)
        built.agent.update(
            events=str(events),
            activationId=ctx.activation_id,
            closeFails=ctx.adapter_config.get("closeFails", False),
        )
        metadata = built.metadata
        if text.startswith("invalid-tree:"):
            (ctx.workspace / ctx.target_asset.relative_path / "SKILL.md").write_text(
                "mutated"
            )
        if text.startswith("metadata-fails:"):
            data = {
                key: value
                for key, value in metadata.to_dict().items()
                if key
                not in {"schemaVersion", "sdkVersion", "pythonVersion", "platform"}
            }
            data["framework"]["version"] = "changed"
            metadata = AdapterExecutionMetadata.from_dict(data)
        return BuildResult(built.agent, metadata)

    async def close(self, agent):
        await super().close(agent)
        with Path(agent["events"]).open("a") as stream:
            stream.write(json.dumps({"closed": agent["activationId"]}) + "\n")
        if agent["closeFails"]:
            raise RuntimeError("close result is unconfirmed")


def failing_factory():
    return FailingBuildAdapter()


@pytest_asyncio.fixture
async def subject(tmp_path):
    cfg = config(tmp_path)
    workspace = Workspace(cfg.workspace_path, workspace_id="w", agent_id="a").open()
    skill = workspace.root / "skills/example"
    skill.mkdir()
    (skill / "SKILL.md").write_text("old:")
    objects = MemoryObjects(cfg.upload_location)
    gateway = FakeGateway(cfg)
    runner = EvolveRunner(cfg, failing_factory, _gateway=gateway, _objects=objects)
    runner.workspace = workspace
    runner.store = LocalStateStore(workspace.root / ".rsi")
    runner.host = AdapterHost(failing_factory)
    await runner.host.open()
    runner._session_id = gateway.session
    runner.store.commit(
        {"session": {"sessionId": gateway.session, "heartbeatSequence": 0}}
    )
    runner.executor = LocalExecutor(
        cfg, runner.store, runner.host, gateway, objects, lambda: runner._session_id
    )
    # Optimizer candidates retain the frozen source business label.
    import yaml

    workspace.scan()
    manifest = workspace.root / "manifest.yaml"
    value = yaml.safe_load(manifest.read_text())
    value["assets"][0]["assetVersion"] = "fixture-source-v1"
    manifest.write_text(yaml.safe_dump(value))
    scan = workspace.scan()
    first = await snapshot(objects, workspace.root, scan["assets"], "revision-1")
    target = {
        "agentId": "a",
        "targetType": "SKILL",
        "targetId": scan["assets"][0]["assetId"],
        "revisionId": "revision-1",
    }
    try:
        yield runner, gateway, objects, workspace, target, first
    finally:
        runner._shutdown.set()
        runner._heartbeat_wake.set()
        await runner.host.close(grace=0.1)
        workspace.close()


async def prepare(subject, adapter_config=None):
    runner, gateway, _, _, target, first = subject
    task = gateway.task(
        "PrepareRun",
        {
            "targetRef": target,
            "workspaceSnapshot": first,
            "adapterConfig": adapter_config or {},
        },
    )
    return await runner.executor.execute(task)


async def update(subject, text):
    runner, gateway, objects, workspace, target, _ = subject
    (workspace.root / "skills/example/SKILL.md").write_text(text)
    scan = workspace.scan()
    second = await snapshot(objects, workspace.root, scan["assets"], "revision-2")
    old = runner.store.get("run/run-1")["activation"]
    return gateway.task(
        "UpdateSkill",
        {
            "targetRef": target | {"revisionId": "revision-2"},
            "workspaceSnapshot": second,
            "expectedActivationId": old["activationId"],
        },
    )


async def heartbeat(runner, gateway):
    count = len(gateway.heartbeats)
    runner._heartbeat_wake.set()
    operation = asyncio.create_task(runner._heartbeat_loop())
    try:
        await eventually(lambda: len(gateway.heartbeats) > count)
        sent = gateway.heartbeats[-1]
        outbound("HeartbeatEvalTargetAgent", {"WorkspaceId": "w", **sent})
        return sent["runnerObservation"]
    finally:
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)


@pytest.mark.parametrize(
    "failure", ["build-fails:", "invalid-tree:", "metadata-fails:"]
)
@pytest.mark.asyncio
async def test_closed_activation_survives_failed_rebuild_and_allows_restore_finalize(
    subject, failure
):
    runner, gateway, _, _, target, first = subject
    original = await prepare(subject)
    old = original["result"]["activation"]
    task = await update(subject, failure)
    failed = await runner.executor.execute(task)
    assert failed["state"] in {"FAILED", "STOPPED"}
    assert gateway.tasks[task["agentTaskId"]]["confirmedReportId"] == failed["reportId"]
    observation = await heartbeat(runner, gateway)
    assert observation["unresolvedAttempts"] == []
    assert observation["activation"] == old | {
        "lifecycleState": "CLOSED",
        "instancePresence": "ABSENT",
    }
    # The proof must survive loading durable state, not just an in-memory exception path.
    runner.store = LocalStateStore(runner.workspace.root / ".rsi")
    runner.executor.store = runner.store
    assert runner._observation()["activation"] == observation["activation"]
    events = (
        Path(runner.store.get("run/run-1")["workspace"]).parent / "adapter-events.jsonl"
    )
    closed = [
        json.loads(line)["closed"]
        for line in events.read_text().splitlines()
        if "closed" in json.loads(line)
    ]
    assert old["activationId"] in closed
    assert len(closed) == (1 if failure == "build-fails:" else 2)
    # Model the control plane's explicit recovery permit; SDK cannot authorize itself.
    gateway.blocked = gateway.reconcile = True
    gateway.revision += 1
    gateway.allowed_recovery = ["restore"]
    restore = gateway.task(
        "UpdateSkill",
        {"targetRef": target, "workspaceSnapshot": first},
        identifier="restore",
    )
    restored = await runner.executor.execute(restore)
    assert restored["state"] == "SUCCEEDED", restored
    assert restored["result"]["activation"]["targetRef"] == target
    assert restored["result"]["activation"]["buildGeneration"] == 3
    assert (await heartbeat(runner, gateway))["activation"] == restored["result"][
        "activation"
    ] | {
        "lifecycleState": "READY",
        "instancePresence": "PRESENT",
    }
    gateway.allowed_finalize = "finalize"
    final = gateway.task(
        "FinalizeRun",
        {"requiredRestoredTargetRef": target, "restoreTaskId": "restore"},
        identifier="finalize",
    )
    fact = await runner.executor.execute(final)
    assert (
        fact["state"] == "SUCCEEDED" and fact["result"]["restoredTargetRef"] == target
    )
    assert gateway.tasks["finalize"]["confirmedReportId"] == fact["reportId"]
    assert not Path(runner.store.get("run/run-1")["workspace"]).exists()
    assert runner._observation() is None


@pytest.mark.asyncio
async def test_first_failed_build_reports_its_own_absent_resource_identity(subject):
    runner, gateway, objects, workspace, target, _ = subject
    (workspace.root / "skills/example/SKILL.md").write_text("build-fails:")
    scan = workspace.scan()
    first = await snapshot(objects, workspace.root, scan["assets"], "revision-1")
    task = gateway.task(
        "PrepareRun",
        {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
    )
    failed = await runner.executor.execute(task)
    assert failed["state"] == "FAILED"
    observation = await heartbeat(runner, gateway)
    activation = observation["activation"]
    assert activation["targetRef"] == target and activation["buildGeneration"] == 1
    assert activation["contentDigest"] == first["manifest"]["sha256"]
    assert activation["activationId"] and activation["instancePresence"] == "ABSENT"
    assert (
        activation["lifecycleState"] == "FAILED"
        and observation["unresolvedAttempts"] == []
    )
    assert not runner.store.get("run/run-1").get("activation")


@pytest.mark.asyncio
async def test_close_error_keeps_absence_unverified_and_never_starts_new_build(subject):
    runner, gateway, _, _, _, _ = subject
    original = await prepare(subject, {"closeFails": True})
    old = original["result"]["activation"]
    failed = await runner.executor.execute(await update(subject, "new:"))
    assert failed["state"] == "FAILED"
    activation = (await heartbeat(runner, gateway))["activation"]
    assert (
        activation["activationId"] == old["activationId"]
        and activation["instancePresence"] == "UNVERIFIED"
    )
    events = (
        Path(runner.store.get("run/run-1")["workspace"]).parent / "adapter-events.jsonl"
    )
    assert (
        sum("build" in json.loads(line) for line in events.read_text().splitlines())
        == 1
    )


@pytest.mark.asyncio
async def test_inflight_build_cannot_be_hidden_by_old_absence_or_close_ack(subject):
    runner, _, _, _, _, _ = subject
    old = (await prepare(subject))["result"]["activation"]
    task = await update(subject, "building:")
    operation = asyncio.create_task(runner.executor.execute(task))
    folder = Path(runner.store.get("run/run-1")["workspace"]).parent
    try:
        await eventually(lambda: (folder / "building").exists())
        observed = runner._observation()["activation"]
        assert observed["activationId"] != old["activationId"]
        assert (
            observed["lifecycleState"] == "BUILDING"
            and observed["instancePresence"] == "UNVERIFIED"
        )
        with pytest.raises(AdapterRunError):
            await runner.host.call("close_agent")
        assert runner._observation()["activation"]["instancePresence"] == "UNVERIFIED"
    finally:
        (folder / "release").touch()
        await operation
    assert runner._observation()["activation"] == old | {
        "lifecycleState": "CLOSED",
        "instancePresence": "ABSENT",
    }


@pytest.mark.parametrize("reply", ["lost", "missing"])
@pytest.mark.asyncio
async def test_lost_close_reply_keeps_fence_even_when_child_did_close(subject, reply):
    runner, _, _, _, _, _ = subject
    old = (await prepare(subject))["result"]["activation"]
    task = await update(subject, "new:")
    original = runner.host.call

    async def lost(method, *args):
        reply = await original(method, *args)
        if method == "close_agent":
            if close_reply == "lost":
                raise ExecutionUnverified("lost close ACK")
            return None
        return reply

    close_reply = reply
    runner.host.call = lost
    with pytest.raises(ExecutionUnverified):
        await runner.executor.execute(task)
    observed = runner._observation()["activation"]
    assert (
        observed["activationId"] == old["activationId"]
        and observed["instancePresence"] == "UNVERIFIED"
    )


@pytest.mark.asyncio
async def test_restart_preserves_confirmed_absence_without_assuming_live_old_host_is_dead(
    subject,
):
    runner, _, _, _, _, _ = subject
    old = (await prepare(subject))["result"]["activation"]
    await runner.executor.execute(await update(subject, "build-fails:"))
    runner.store.commit(
        {"adapterHost": {"pid": runner.host.process.pid, "closed": False}}
    )
    runner.store = LocalStateStore(runner.workspace.root / ".rsi")
    runner.executor.store = runner.store
    await runner._invalidate_old_activations()
    assert runner.host.process.is_alive()
    assert runner._observation()["activation"] == old | {
        "lifecycleState": "CLOSED",
        "instancePresence": "ABSENT",
    }
    run = runner.store.get("run/run-1")
    assert run["reconciliationRequired"] and run["ordinaryExecutionBlocked"]


@pytest.mark.parametrize("new_session", [False, True])
@pytest.mark.asyncio
async def test_first_build_failure_cleanup_restore_is_limited_to_original_session(
    subject, new_session
):
    runner, gateway, objects, workspace, target, _ = subject
    (workspace.root / "skills/example/SKILL.md").write_text("first-fails:")
    scan = workspace.scan()
    first = await snapshot(objects, workspace.root, scan["assets"], "revision-1")
    failed = await runner.executor.execute(
        gateway.task(
            "PrepareRun",
            {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
        )
    )
    assert failed["state"] == "FAILED"
    if new_session:
        runner._session_id = gateway.session = "session-2"
    gateway.blocked = gateway.reconcile = True
    gateway.revision += 1
    gateway.allowed_recovery = ["restore"]
    restored = await runner.executor.execute(
        gateway.task(
            "UpdateSkill",
            {"targetRef": target, "workspaceSnapshot": first},
            identifier="restore",
        )
    )
    if new_session:
        assert restored["state"] == "STOPPED"
        assert restored["error"]["code"] == "ExecutionBlocked"
        assert runner._observation()["activation"]["instancePresence"] == "ABSENT"
        return
    assert restored["state"] == "SUCCEEDED", restored
    gateway.allowed_finalize = "finalize"
    final = await runner.executor.execute(
        gateway.task(
            "FinalizeRun",
            {"requiredRestoredTargetRef": target, "restoreTaskId": "restore"},
            identifier="finalize",
        )
    )
    assert final["state"] == "SUCCEEDED"


@pytest.mark.asyncio
async def test_legacy_inflight_build_never_reuses_old_absence(subject):
    runner, _, _, _, _, _ = subject
    old = (await prepare(subject))["result"]["activation"]
    await runner.executor.execute(await update(subject, "build-fails:"))
    run = runner.store.get("run/run-1")
    run.pop("instanceObservation")
    run.update(
        lostActivation=old,
        priorHostPresence="ABSENT",
        buildingActivationId="legacy-unconfirmed-build",
    )
    runner.store.commit({"run/run-1": run})
    assert runner._observation()["activation"]["instancePresence"] == "UNVERIFIED"


@pytest.mark.asyncio
async def test_failed_early_finalize_reconnect_can_supply_recovery_identity(subject):
    runner, gateway, objects, workspace, target, first = subject
    del objects.data[first["manifest"]["key"]]
    prepare = gateway.task(
        "PrepareRun",
        {"targetRef": target, "workspaceSnapshot": first, "adapterConfig": {}},
    )
    failed = await runner.executor.execute(prepare)
    assert failed["state"] == "FAILED", failed
    assert (await heartbeat(runner, gateway))["buildNeverStarted"] is True
    gateway.blocked = True
    gateway.revision += 1
    stopped = await runner.executor.execute(
        gateway.task("StopRun", {"reason": "BUILD_FAILED"})
    )
    assert stopped["state"] == "SUCCEEDED", stopped
    original_call = runner.host.call
    failed_close = False

    async def one_failed_close(method, *args):
        nonlocal failed_close
        if method == "close_agent" and not failed_close:
            failed_close = True
            raise OSError("transient IPC failure")
        return await original_call(method, *args)

    runner.host.call = one_failed_close
    gateway.allowed_finalize = "finalize-early"
    final = await runner.executor.execute(
        gateway.task("FinalizeRun", {}, identifier="finalize-early")
    )
    assert final["state"] == "FAILED", final
    # Restore connectivity and register a new effective Session after actual host close.
    await original_call("close_agent")
    gateway.session = "session-reconnected"
    runner._session_id = gateway.session
    runner.store.commit(
        {"session": {"sessionId": gateway.session, "heartbeatSequence": 0}}
    )
    await runner._invalidate_old_activations()
    run = runner.store.get("run/run-1")
    assert run.get("binding") == prepare["binding"], run
    observation = await heartbeat(runner, gateway)
    assert observation is not None, (
        "server Recover requires an observation which this original journal cannot emit"
    )

    assert observation["buildNeverStarted"] is True
    assert "activation" not in observation


@pytest.mark.asyncio
async def test_never_built_evidence_is_monotonic_and_not_inferred_for_old_journals(
    subject,
):
    runner, gateway, _, _, _, _ = subject
    prepared = await prepare(subject)
    assert prepared["state"] == "SUCCEEDED", prepared
    assert runner.store.get("run/run-1")["buildStarted"] is True
    assert "buildNeverStarted" not in await heartbeat(runner, gateway)
    run = runner.store.get("run/run-1")
    # A historical/unknown journal without this explicit pre-build fact cannot
    # acquire the new capability merely because it currently has no activation.
    run.pop("buildStarted")
    run["activation"] = None
    run.pop("instanceObservation")
    runner.store.commit({"run/run-1": run})
    assert "buildNeverStarted" not in runner._observation()


@pytest.mark.asyncio
async def test_reconnected_normal_cleanup_rebuilds_before_finalizing(subject):
    runner, gateway, _, _, target, first = subject
    prepared = await prepare(subject)
    assert prepared["state"] == "SUCCEEDED", prepared
    gateway.blocked = True
    gateway.revision += 1
    gateway.allowed_recovery = ["restore-old"]
    restored = await runner.executor.execute(
        gateway.task(
            "UpdateSkill",
            {
                "targetRef": target,
                "workspaceSnapshot": first,
                "expectedActivationId": prepared["result"]["activation"][
                    "activationId"
                ],
            },
            identifier="restore-old",
        )
    )
    assert restored["state"] == "SUCCEEDED", restored
    # Keep the actual scoped close receipt with its Run owner, rather than a global host flag.
    await runner.executor._close_instance(gateway.tasks["restore-old"])
    assert runner.store.get("run/run-1")["instanceHost"]["closed"] is True
    gateway.session = "session-reconnected"
    runner._session_id = gateway.session
    await runner._invalidate_old_activations()
    assert runner._observation()["activation"]["instancePresence"] == "ABSENT"
    gateway.allowed_finalize = "stale-finalize"
    stale = await runner.executor.execute(
        gateway.task(
            "FinalizeRun",
            {
                "requiredRestoredTargetRef": target,
                "restoreTaskId": "restore-old",
            },
            identifier="stale-finalize",
        )
    )
    assert stale["state"] == "STOPPED", stale
    gateway.revision += 1
    gateway.allowed_recovery = ["restore-new"]
    current = await runner.executor.execute(
        gateway.task(
            "UpdateSkill",
            {
                "targetRef": target,
                "workspaceSnapshot": first,
            },
            identifier="restore-new",
        )
    )
    assert current["state"] == "SUCCEEDED", current
    assert (
        current["result"]["activation"]["activationId"]
        != restored["result"]["activation"]["activationId"]
    )
    gateway.allowed_finalize = "finalize-new"
    final = await runner.executor.execute(
        gateway.task(
            "FinalizeRun",
            {
                "requiredRestoredTargetRef": target,
                "restoreTaskId": "restore-new",
            },
            identifier="finalize-new",
        )
    )
    assert final["state"] == "SUCCEEDED", final


@pytest.mark.asyncio
async def test_orphan_runtime_workspace_cannot_claim_never_built(subject):
    from veadk.evolve._io import safe_key

    runner, _, _, workspace, _, _ = subject
    orphan = workspace.root / ".rsi/runs" / safe_key("run-1") / "workspace"
    orphan.mkdir(parents=True)
    with pytest.raises(ExecutionUnverified, match="ExistingRuntimeWorkspace"):
        await prepare(subject)
    assert "buildNeverStarted" not in runner._observation()


@pytest.mark.asyncio
async def test_preparation_identity_survives_runtime_metadata_io_failure(
    subject, monkeypatch
):
    from veadk.evolve._io import safe_key

    runner, gateway, _, workspace, _, _ = subject
    runtime = workspace.root / ".rsi/runs" / safe_key("run-1") / "workspace"
    original_exists = Path.exists

    def unreadable(path):
        if path == runtime:
            raise OSError("runtime metadata unavailable")
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", unreadable)
    failed = await prepare(subject)
    assert failed["state"] == "FAILED", failed
    assert runner.store.get("run/run-1").get("binding") == gateway.binding
    observation = runner._observation()
    assert observation is not None
    assert "buildNeverStarted" not in observation

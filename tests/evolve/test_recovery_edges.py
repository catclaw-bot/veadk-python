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

"""Recovery tests preserve original identities and unknown outcomes."""

import asyncio
import copy
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from veadk.evolve import AdapterCapabilities, EvolveRunner
from veadk.evolve.errors import ExecutionUnverified, LocalStateCorrupt, TransportError
from veadk.evolve.executor import LocalExecutor
from veadk.evolve.persistence import LocalStateStore
from veadk.evolve.workspace import Workspace

from .helpers import FakeGateway, MemoryObjects, adapter_factory
from .test_runtime import config, prepare


def bare_runner(tmp_path, cfg=None, gateway=None):
    cfg = cfg or config(tmp_path)
    gateway = gateway or FakeGateway(cfg)
    runner = EvolveRunner(
        cfg,
        adapter_factory,
        _gateway=gateway,
        _objects=MemoryObjects(cfg.upload_location),
    )
    runner.store = LocalStateStore(tmp_path / "state")
    runner.capabilities = AdapterCapabilities()
    runner.executor = SimpleNamespace(state_lock=asyncio.Lock())
    return runner, gateway


@pytest.mark.asyncio
async def test_confirmed_registration_replays_and_resumes_heartbeat_sequence(tmp_path):
    runner, gateway = bare_runner(tmp_path)
    await runner._connect()
    intent = runner.store.get("registration")
    runner.store.commit(
        {"session": {"sessionId": "session-1", "heartbeatSequence": 19}}
    )
    restarted, _ = bare_runner(tmp_path, gateway=gateway)
    await restarted._connect()
    assert restarted.store.get("registration") == intent
    assert restarted.store.get("session")["heartbeatSequence"] == 19
    assert len(gateway.registration_receipts) == 1


@pytest.mark.asyncio
async def test_cached_expired_session_receipt_creates_new_registration(tmp_path):
    runner, gateway = bare_runner(tmp_path)
    await runner._connect()
    old = runner.store.get("registration")
    gateway.expired = True
    gateway.session = "session-2"
    restarted, _ = bare_runner(tmp_path, gateway=gateway)
    await restarted._connect()
    new = restarted.store.get("registration")
    assert new["fields"]["ClientToken"] != old["fields"]["ClientToken"]
    assert (
        restarted._session_id == "session-2" and len(gateway.registration_receipts) == 2
    )


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.asyncio
async def test_aged_unknown_registration_cannot_take_over_active_session(
    tmp_path, legacy
):
    runner, gateway = bare_runner(tmp_path)
    await runner._connect()
    old = runner.store.get("registration")
    record = (
        old["fields"]
        if legacy
        else {**old, "state": "UNKNOWN", "createdAt": time.time() - 86401}
    )
    runner.store.commit({"registration": record})
    restarted, _ = bare_runner(tmp_path, gateway=gateway)
    with pytest.raises(ExecutionUnverified, match="ActiveSessionReconciliation"):
        await restarted._connect()
    assert (
        restarted.store.get("registration") == record
        and len(gateway.registration_receipts) == 1
    )
    gateway.expired = True
    gateway.session = "session-2"
    await restarted._connect()
    assert restarted._session_id == "session-2"


@pytest.mark.asyncio
async def test_unknown_close_replays_original_token_before_new_registration(tmp_path):
    runner, gateway = bare_runner(tmp_path)
    await runner._connect()
    fields = {
        "agentId": "a",
        "sessionId": "session-1",
        "reason": "SHUTDOWN",
        "ClientToken": "original-close",
    }
    runner.store.commit({"sessionClose": {"state": "UNKNOWN", "fields": fields}})
    gateway.closed = True
    gateway.session = "session-2"
    original = gateway.call
    requests = []

    async def call(action, **args):
        requests.append((action, args))
        return await original(action, **args)

    gateway.call = call
    restarted, _ = bare_runner(tmp_path, gateway=gateway)
    await restarted._connect()
    assert requests[0] == ("CloseRunnerSession", fields)
    assert (
        restarted.store.get("sessionClose")["state"] == "CONFIRMED"
        and restarted._session_id == "session-2"
    )


@pytest.mark.parametrize(
    "remote_state",
    [
        "RUNNING",
        "SUCCEEDED",
        "conflict",
        "wrong-attempt",
        "wrong-owner",
        "unknown-state",
    ],
)
@pytest.mark.asyncio
async def test_legacy_report_requires_original_remote_attempt_and_unchanged_facts(
    tmp_path, remote_state
):
    cfg = config(tmp_path)
    store = LocalStateStore(tmp_path / "state")
    gateway = FakeGateway(cfg)
    task = gateway.task("Rollout", {}, identifier="legacy")
    attempt = task["attempt"]["attemptId"]
    fact = {
        "WorkspaceId": "w",
        "agentId": "a",
        "runId": "run-1",
        "agentTaskId": "legacy",
        "attemptId": attempt,
        "originSessionId": "session-1",
        "reportId": "original-report",
        "state": "SUCCEEDED",
        "result": {"output": ""},
    }
    store.commit(
        {
            "task/" + attempt: {"task": task},
            "report/original-report": {"fact": fact, "acked": False},
        }
    )
    remote = gateway.tasks["legacy"]
    remote["state"] = "RUNNING"
    if remote_state in {"SUCCEEDED", "conflict"}:
        remote.update(
            state="SUCCEEDED",
            confirmedReportId="original-report"
            if remote_state == "SUCCEEDED"
            else "different",
            result=fact["result"],
        )
    if remote_state == "wrong-attempt":
        remote["attempt"]["attemptId"] = "different"
    if remote_state == "wrong-owner":
        remote["agentId"] = "different"
    if remote_state == "unknown-state":
        remote["state"] = "FUTURE_STATE"
    executor = LocalExecutor(
        cfg,
        store,
        SimpleNamespace(),
        gateway,
        MemoryObjects(cfg.upload_location),
        lambda: "session-1",
    )
    before = copy.deepcopy(store.get("report/original-report"))
    if remote_state in {"RUNNING", "SUCCEEDED"}:
        await executor.send_report(fact)
        assert store.get("report/original-report")["acked"]
        assert bool(gateway.reports) == (remote_state == "RUNNING")
    else:
        with pytest.raises(ExecutionUnverified):
            await executor.send_report(fact)
        assert store.get("report/original-report") == before and not gateway.reports
    assert store.get("report/original-report")["fact"] == fact


@pytest.mark.asyncio
async def test_unknown_sync_keeps_exact_intent_when_source_changes_or_budget_shrinks(
    tmp_path,
):
    runner, gateway = bare_runner(tmp_path)
    workspace = Workspace(
        runner.config.workspace_path, workspace_id="w", agent_id="a"
    ).open()
    runner.workspace = workspace
    runner._session_id = "session-1"
    original = gateway.call
    requests = []

    async def call(action, **fields):
        if action == "SyncEvalTargetAgentWorkspace":
            requests.append(fields)
            raise TransportError("unknown")
        return await original(action, **fields)

    gateway.call = call
    try:
        with pytest.raises(TransportError):
            await runner._sync_once()
        saved = runner.store.get("pendingSync")
        assert saved["sendState"] == "UNKNOWN"
        (workspace.root / "memory/new.txt").write_text("new")
        runner._generation += 1
        with pytest.raises(TransportError):
            await runner._sync_once()
        assert requests[0] == requests[1] and runner.store.get("pendingSync") == saved
        runner.config = replace(runner.config, gateway_request_limit_bytes=1)
        with pytest.raises(ExecutionUnverified, match="NeedsReconciliation"):
            await runner._sync_once()
        assert runner.store.get("pendingSync") == saved and len(requests) == 2
    finally:
        workspace.close()


def test_future_state_format_is_rejected_without_rewriting_journal(tmp_path):
    store = LocalStateStore(tmp_path)
    store.commit({"stateFormat": {"version": 99}})
    before = store.path.read_bytes()
    with pytest.raises(LocalStateCorrupt, match="UnsupportedLocalStateFormat"):
        LocalStateStore(tmp_path)
    assert store.path.read_bytes() == before


def hung_object_worker(connection):
    marker = connection.recv()[0]
    Path(marker).write_text("entered")
    time.sleep(600)


def test_whole_process_exit_cancels_real_spawned_object_io(tmp_path):
    # The subprocess exits through asyncio.run, including default executor cleanup.
    script = tmp_path / "shutdown.py"
    script.write_text("""import asyncio,sys,time
from pathlib import Path
from types import SimpleNamespace
from veadk.evolve import EvolveRunner
from veadk.evolve.storage_worker import ObjectWorker
from evolve.test_recovery_edges import hung_object_worker,bare_runner
async def main():
 root=Path(sys.argv[1]);runner,_=bare_runner(root)
 worker=ObjectWorker(target=hung_object_worker,timeout=600)
 class Objects:
  async def aclose(self,**kw):await worker.close(**kw)
  def abort(self):worker.abort()
 runner.objects=Objects()
 runner.executor=SimpleNamespace(operations={},shutting_down=False,flush_reports=lambda:asyncio.sleep(0))
 runner._background=[asyncio.create_task(worker.call(str(root/'entered'))) ]
 for _ in range(500):
  if (root/'entered').exists():break
  await asyncio.sleep(.01)
 else:raise AssertionError('spawn worker did not start')
 child=worker.process;start=time.monotonic();await runner.close()
 assert time.monotonic()-start<.5
 await asyncio.to_thread(child.join,.2)
 assert not child.is_alive()
 assert not runner.store.pending_reports()
if __name__=='__main__':asyncio.run(main())
""")
    import os

    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1])}
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=10,
        env=environment,
    )
    assert result.returncode == 0, result.stderr


def test_sigterm_runner_exits_with_spawned_host_and_blocked_tos(tmp_path):
    import os

    script = tmp_path / "sigterm_runner.py"
    marker = tmp_path / "entered-signal"
    script.write_text("""import sys
from pathlib import Path
from veadk.evolve import EvolveRunner
from veadk.evolve.storage_worker import ObjectWorker
from evolve.test_recovery_edges import hung_object_worker
from evolve.test_runtime import config
from evolve.helpers import FakeGateway,adapter_factory
class Objects:
 def __init__(self):self.worker=ObjectWorker(target=hung_object_worker,timeout=600)
 async def put(self,*args,**kw):return await self.worker.call(sys.argv[2])
 async def aclose(self,**kw):await self.worker.close(**kw)
 def abort(self):self.worker.abort()
if __name__=='__main__':
 cfg=config(Path(sys.argv[1]));EvolveRunner(cfg,adapter_factory,_gateway=FakeGateway(cfg),_objects=Objects()).run()
""")
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1])}
    process = subprocess.Popen(
        [sys.executable, str(script), str(tmp_path), str(marker)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
    )
    try:
        end = time.monotonic() + 8
        while not marker.exists() and process.poll() is None and time.monotonic() < end:
            time.sleep(0.02)
        assert marker.exists(), "Runner did not enter object I/O"
        start = time.monotonic()
        process.terminate()
        _, errors = process.communicate(timeout=3)
        assert process.returncode == 0, errors
        assert time.monotonic() - start < 1.2
        store = LocalStateStore(tmp_path / "workspace/.rsi")
        # An interrupted upload remains unknown; shutdown did not ACK it as synchronized.
        assert store.get("workspaceSyncIndex") is None
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=3)


@pytest.mark.asyncio
async def test_host_shutdown_releases_pending_ipc_without_inventing_a_fact(execution):
    _, _, executor, _, _, _, _ = execution
    operation = asyncio.create_task(prepare(execution, {"buildDelay": 300}))
    try:
        for _ in range(200):
            if (
                executor.host._pending
                and executor.store.records("task/")
                and any(
                    item["state"] == "RUNNING"
                    for item in executor.store.records("task/").values()
                )
            ):
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("build did not begin")
        await executor.host.close(grace=0.03)
        with pytest.raises(ExecutionUnverified):
            await asyncio.wait_for(asyncio.shield(operation), 0.2)
        assert not any(
            item["fact"]["state"] == "SUCCEEDED"
            for item in executor.store.records("report/").values()
        )
    finally:
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)

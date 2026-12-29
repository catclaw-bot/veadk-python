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

import asyncio
import time
from types import SimpleNamespace

import pytest

from veadk.evolve import AdapterCapabilities, EvolveRunner
from veadk.evolve.errors import GatewayError, TransportError
from veadk.evolve.persistence import LocalStateStore

from .helpers import FakeGateway, MemoryObjects, adapter_factory
from .test_runtime import config


@pytest.mark.asyncio
async def test_lost_registration_ack_replays_same_intent_after_restart(tmp_path):
    cfg = config(tmp_path)
    gateway = FakeGateway(cfg)
    original = gateway.call
    requests = []
    lost = False

    async def call(action, **fields):
        nonlocal lost
        result = await original(action, **fields)
        if action == "RegisterLocalAgentRunner":
            requests.append(fields)
            if not lost:
                lost = True
                raise TransportError("lost")
        return result

    gateway.call = call
    for attempt in range(2):
        runner = EvolveRunner(
            cfg,
            adapter_factory,
            _gateway=gateway,
            _objects=MemoryObjects(cfg.upload_location),
        )
        runner.store = LocalStateStore(tmp_path / "state")
        runner.capabilities = AdapterCapabilities(True, True, True, False, 1)
        runner.executor = SimpleNamespace(state_lock=asyncio.Lock())
        if attempt == 0:
            with pytest.raises(TransportError):
                await runner._connect()
        else:
            await runner._connect()
            assert runner.store.get("registration")["state"] == "CONFIRMED"
            assert runner.store.get("session")["sessionId"] == "session-1"
    assert len(requests) == 2 and requests[0] == requests[1]


@pytest.mark.asyncio
async def test_shutdown_deadline_includes_report_flush_and_session_close(tmp_path):
    from dataclasses import replace

    cfg = replace(config(tmp_path), shutdown_grace_seconds=0.04)
    calls = []

    class Host:
        async def close(self, **kwargs):
            pass

    class Gateway:
        async def call(self, *args, **kwargs):
            calls.append(args[0])
            await asyncio.sleep(5)

        async def close(self):
            pass

    async def stalled_flush():
        await asyncio.sleep(5)

    runner = EvolveRunner(cfg, adapter_factory, _gateway=Gateway())
    runner.host = Host()
    runner.executor = SimpleNamespace(
        operations={}, shutting_down=False, flush_reports=stalled_flush
    )
    runner._session_id = "s"
    start = time.monotonic()
    await asyncio.wait_for(runner.close(), 0.3)
    assert time.monotonic() - start < 0.2 and runner._closed
    assert not calls


@pytest.mark.asyncio
async def test_explicit_sync_rejection_can_rescan_changed_source(tmp_path):
    cfg = config(tmp_path)
    gateway = FakeGateway(cfg)
    original = gateway.call
    rejected = False

    async def call(action, **fields):
        nonlocal rejected
        if action == "SyncEvalTargetAgentWorkspace" and not rejected:
            rejected = True
            raise GatewayError("RequestTooLarge")
        return await original(action, **fields)

    gateway.call = call
    from veadk.evolve.workspace import Workspace

    workspace = Workspace(cfg.workspace_path, workspace_id="w", agent_id="a").open()
    runner = EvolveRunner(
        cfg,
        adapter_factory,
        _gateway=gateway,
        _objects=MemoryObjects(cfg.upload_location),
    )
    runner.workspace = workspace
    runner.store = LocalStateStore(workspace.root / ".rsi")
    runner._session_id = "session-1"
    try:
        with pytest.raises(GatewayError):
            await runner._sync_once()
        assert runner.store.get("pendingSync") is None
        skill = workspace.root / "skills/new"
        skill.mkdir()
        (skill / "SKILL.md").write_text("new:")
        runner._generation += 1
        await runner._sync_once()
        assert len(gateway.workspace["assets"]) == 1
    finally:
        workspace.close()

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

import copy
import json
import shutil

import pytest
import pytest_asyncio
import yaml

from veadk.evolve.adapters.host import AdapterHost
from veadk.evolve.errors import WorkspaceError
from veadk.evolve.executor import LocalExecutor
from veadk.evolve.models import AssetDescriptor
from veadk.evolve.persistence import LocalStateStore
from veadk.evolve.snapshots import SnapshotLoader, check_skill_update
from veadk.evolve.workspace import Workspace

from .helpers import FakeGateway, MemoryObjects, adapter_factory, snapshot
from .test_runtime import config


@pytest_asyncio.fixture
async def frozen(tmp_path):
    cfg = config(tmp_path)
    with Workspace(cfg.workspace_path, workspace_id="w", agent_id="a") as workspace:
        # ID order intentionally differs from the source manifest's path order,
        # matching RSI's canonical asset snapshot and the SDK source scanner.
        assets = [
            {
                "assetId": "asset-z",
                "name": "after-sales-care",
                "type": "SKILL",
                "relativePath": "skills/after-sales-care",
                "optimizable": True,
                "assetVersion": "source-v1",
            },
            {
                "assetId": "asset-a",
                "name": "customer-reply",
                "type": "SKILL",
                "relativePath": "skills/customer-reply",
                "optimizable": False,
            },
        ]
        for asset in assets:
            folder = workspace.root / asset["relativePath"]
            folder.mkdir()
            (folder / "SKILL.md").write_text("original:")
        (workspace.root / "manifest.yaml").write_text(
            yaml.safe_dump({"schemaVersion": 1, "assets": assets}, sort_keys=False)
        )
        objects = MemoryObjects(cfg.upload_location)
        reference = await snapshot(objects, workspace.root, assets, "revision-1")
        manifest = json.loads(objects.data[reference["manifest"]["key"]])
        yield cfg, workspace, objects, reference, manifest


async def altered_snapshot(objects, reference, manifest):
    from veadk.evolve._io import json_bytes

    return reference | {"manifest": await objects.put(json_bytes(manifest))}


@pytest.mark.asyncio
async def test_snapshot_accepts_asset_permutation_without_rewriting_bytes(
    frozen, tmp_path
):
    cfg, workspace, objects, reference, manifest = frozen
    reordered = copy.deepcopy(manifest)
    reordered["assets"].reverse()
    before = copy.deepcopy(reordered)
    reference = await altered_snapshot(objects, reference, reordered)
    staging, loaded, assets = await SnapshotLoader(objects, cfg.upload_location).load(
        reference, tmp_path / "runtime"
    )
    try:
        assert loaded == before  # Preserve original snapshot metadata and identity.
        assert [a.name for a in assets] == ["after-sales-care", "customer-reply"]
        assert (staging / "manifest.yaml").read_bytes() == (
            workspace.root / "manifest.yaml"
        ).read_bytes()
    finally:
        shutil.rmtree(staging)


def test_candidate_accepts_asset_permutation_but_keeps_non_target_fence():
    assets = [
        {
            "assetId": "z",
            "name": "selected",
            "type": "SKILL",
            "relativePath": "skills/selected",
            "optimizable": True,
        },
        {
            "assetId": "a",
            "name": "other",
            "type": "SKILL",
            "relativePath": "skills/other",
            "optimizable": False,
        },
    ]
    initial = {
        "assets": assets,
        "entries": [
            {
                "path": "prompts/system.md",
                "kind": "FILE",
                "content": {"sha256": "unchanged"},
            }
        ],
    }
    candidate = copy.deepcopy(initial)
    candidate["assets"].reverse()
    before = copy.deepcopy(candidate)
    target = AssetDescriptor.from_dict(assets[0])
    check_skill_update(initial, candidate, target)
    assert candidate == before
    candidate["entries"][0]["content"]["sha256"] = "changed"
    with pytest.raises(WorkspaceError, match="CandidateChangedNonTargetResource"):
        check_skill_update(initial, candidate, target)


@pytest.mark.parametrize(
    "change",
    [
        "assetId",
        "name",
        "type",
        "relativePath",
        "optimizable",
        "assetVersion",
        "missing",
        "extra",
        "duplicate",
        "non-list",
        "unknown-field",
        "numeric-bool",
        "null-version",
        "removed-version",
        "padded-version",
    ],
)
@pytest.mark.asyncio
async def test_order_independence_preserves_full_descriptor_checks(
    frozen, tmp_path, change
):
    cfg, _, objects, reference, initial = frozen
    candidate = copy.deepcopy(initial)
    if change == "missing":
        candidate["assets"].pop()
    elif change == "extra":
        candidate["assets"].append(
            candidate["assets"][1]
            | {"assetId": "extra", "relativePath": "skills/extra"}
        )
    elif change == "duplicate":
        candidate["assets"].append(copy.deepcopy(candidate["assets"][0]))
    elif change == "non-list":
        candidate["assets"] = {}
    elif change == "numeric-bool":
        candidate["assets"][0]["optimizable"] = 1
    elif change == "null-version":
        candidate["assets"][0]["assetVersion"] = None
    elif change == "removed-version":
        candidate["assets"][0].pop("assetVersion")
    elif change == "padded-version":
        candidate["assets"][0]["assetVersion"] = " source-v1 "
    elif change == "unknown-field":
        candidate["assets"][0]["unknown"] = "value"
    else:
        candidate["assets"][0][change] = False if change == "optimizable" else "changed"
    ref = await altered_snapshot(objects, reference, candidate)
    with pytest.raises(WorkspaceError, match="SnapshotAssetsMismatch"):
        await SnapshotLoader(objects, cfg.upload_location).load(
            ref, tmp_path / "runtime"
        )
    with pytest.raises(WorkspaceError, match="CandidateAssetSetChanged"):
        check_skill_update(
            initial, candidate, AssetDescriptor.from_dict(initial["assets"][0])
        )


def test_candidate_rejects_identical_duplicate_ids_in_both_inputs():
    asset = {
        "assetId": "duplicate",
        "name": "skill",
        "type": "SKILL",
        "relativePath": "skills/skill",
        "optimizable": True,
    }
    initial = {"assets": [asset, copy.deepcopy(asset)], "entries": []}
    with pytest.raises(WorkspaceError, match="CandidateAssetSetChanged"):
        check_skill_update(
            initial, copy.deepcopy(initial), AssetDescriptor.from_dict(asset)
        )


@pytest.mark.asyncio
async def test_prepare_and_update_use_two_asset_snapshots_with_different_orders(frozen):
    cfg, workspace, objects, reference, manifest = frozen
    initial = copy.deepcopy(manifest)
    initial["assets"].reverse()
    initial_ref = await altered_snapshot(objects, reference, initial)
    gateway = FakeGateway(cfg)
    host = AdapterHost(adapter_factory)
    await host.open()
    store = LocalStateStore(workspace.root / ".rsi")
    executor = LocalExecutor(
        cfg, store, host, gateway, objects, lambda: gateway.session
    )
    target = {
        "agentId": "a",
        "targetType": "SKILL",
        "targetId": "asset-z",
        "revisionId": "revision-1",
    }
    try:
        prepare = gateway.task(
            "PrepareRun",
            {
                "targetRef": target,
                "workspaceSnapshot": initial_ref,
                "adapterConfig": {},
            },
        )
        prepared = await executor.execute(prepare)
        assert prepared["state"] == "SUCCEEDED", prepared
        assert store.get("run/run-1")["initialManifest"] == initial
        (workspace.root / "skills/after-sales-care/SKILL.md").write_text("improved:")
        next_ref = await snapshot(
            objects, workspace.root, manifest["assets"], "revision-2"
        )
        update = gateway.task(
            "UpdateSkill",
            {
                "targetRef": target | {"revisionId": "revision-2"},
                "workspaceSnapshot": next_ref,
                "expectedActivationId": prepared["result"]["activation"][
                    "activationId"
                ],
            },
        )
        updated = await executor.execute(update)
        assert updated["state"] == "SUCCEEDED", updated
        assert updated["result"]["activation"]["buildGeneration"] == 2
        run = store.get("run/run-1")
        assert run["initialManifest"] == initial
        assert run["manifest"]["assets"] == manifest["assets"]
    finally:
        await host.close()

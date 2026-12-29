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

"""Public asset IDs must not replace stable local identities during sync recovery."""

import copy
import hashlib

import pytest

from veadk.evolve.errors import ProtocolError
from veadk.evolve.workspace import Workspace

from .helpers import FakeGateway
from .test_recovery_edges import bare_runner
from .test_runtime import config


class PlatformAssetGateway(FakeGateway):
    mode = "platform"

    def __init__(self, config):
        super().__init__(config)
        self.sync_requests = []

    async def call(self, action, **fields):
        if action == "SyncEvalTargetAgentWorkspace":
            self.sync_requests.append(copy.deepcopy(fields))
        result = await super().call(action, **fields)
        if action == "GetLocalEvalAgent" and fields.get("includeWorkspace"):
            result = copy.deepcopy(result)
            for index, item in enumerate(result["agent"]["workspace"]["assets"]):
                if self.mode != "legacy":
                    source = item["assetId"]
                    item["sourceAssetId"] = source
                    item["assetId"] = (
                        "asset-"
                        + hashlib.sha256(
                            (self.config.agent_id + "\0" + source).encode()
                        ).hexdigest()
                    )
                    if self.mode == "short":
                        item["assetId"] = f"asset-{index:020d}"
                    if self.mode == "opaque":
                        item["assetId"] = f"server-assigned-{index}"
                    if self.mode == "empty-platform":
                        item["assetId"] = ""
                    if self.mode == "invalid-platform":
                        item["assetId"] = 42
                    if self.mode == "duplicate-platform":
                        item["assetId"] = "asset-00000000000000000000"
                    if self.mode == "duplicate-source":
                        item["sourceAssetId"] = result["agent"]["workspace"]["assets"][
                            0
                        ]["sourceAssetId"]
                    if self.mode == "wrong-source":
                        item["sourceAssetId"] = "another-source"
                    if self.mode == "wrong-version":
                        item["assetVersion"] = "different-version"
            if self.mode == "wrong-agent":
                result["agent"]["agentId"] = "another-agent"
            if self.mode == "wrong-session":
                result["agent"]["workspace"]["reportedSessionId"] = "another-session"
            if self.mode == "wrong-entry":
                result["agent"]["workspace"]["entries"][0]["tosKey"] = "another-key"
            if self.mode == "missing-artifact":
                for entry in result["agent"]["workspace"]["entries"]:
                    entry.pop("artifactId", None)
        return result


@pytest.mark.parametrize(
    "mode",
    [
        "platform",
        "short",
        "opaque",
        "legacy",
        "empty-platform",
        "invalid-platform",
        "duplicate-platform",
        "duplicate-source",
        "wrong-source",
        "wrong-version",
        "wrong-agent",
        "wrong-session",
        "wrong-entry",
        "missing-artifact",
    ],
)
@pytest.mark.asyncio
async def test_public_asset_ids_preserve_local_manifest_and_pending_sync_identity(
    tmp_path, mode
):
    cfg = config(tmp_path)
    gateway = PlatformAssetGateway(cfg)
    gateway.mode = mode
    runner, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
    workspace = Workspace(cfg.workspace_path, workspace_id="w", agent_id="a").open()
    runner.workspace = workspace
    runner._session_id = gateway.session
    skill = workspace.root / "skills/support"
    skill.mkdir()
    (skill / "SKILL.md").write_text("Support instructions")
    other_skill = workspace.root / "skills/other"
    other_skill.mkdir()
    (other_skill / "SKILL.md").write_text("Other instructions")
    scan = workspace.scan()
    manifest = (workspace.root / "manifest.yaml").read_bytes()
    source = scan["assets"][0]["assetId"]
    try:
        if mode not in {"platform", "short", "opaque", "legacy"}:
            with pytest.raises(ProtocolError):
                await runner._sync_once()
            pending = runner.store.get("pendingSync")
            assert pending["fields"]["assets"][0]["assetId"] == source
            token = pending["fields"]["ClientToken"]
            assert runner.store.get("workspaceSyncIndex") is None
            assert (workspace.root / "manifest.yaml").read_bytes() == manifest
            gateway.mode = "short"
            await runner._sync_once()
            # The correction confirms the original request, without replacing its token.
            assert runner.store.get("pendingSync") is None
            assert gateway.sync_requests[-1]["ClientToken"] == token
            assert gateway.sync_requests[-1] == gateway.sync_requests[-2]
        else:
            await runner._sync_once()
        index = runner.store.get("workspaceSyncIndex")
        assert index["assets"] == scan["assets"]
        assert (workspace.root / "manifest.yaml").read_bytes() == manifest
        assert index["assets"][0]["assetId"] == source
    finally:
        workspace.close()


@pytest.mark.parametrize(
    "platform_id",
    [
        "asset-" + hashlib.sha256(b"a\0source-skill").hexdigest(),
        "asset-0123456789abcdefghij",
        "opaque-platform-id",
    ],
)
@pytest.mark.asyncio
async def test_signed_http_confirmation_projects_platform_id_back_to_original_request(
    tmp_path, platform_id
):
    import json

    import httpx

    from .test_protocol_alignment import FIXTURE, client_for, envelope

    cfg = config(tmp_path)
    source = "source-skill"
    descriptor = {
        "assetId": source,
        "name": "skill",
        "type": "SKILL",
        "relativePath": "skills/s",
        "optimizable": True,
        "assetVersion": "1.0",
    }
    fields = {
        "agentId": "a",
        "sessionId": "session-1",
        "ClientToken": "original-unknown-sync",
        "assets": [descriptor],
        "entries": [
            {"path": "manifest.yaml", "kind": "FILE", "tosKey": "w/a/manifest"}
        ],
    }
    index = {
        "assets": [descriptor],
        "digest": "original-source",
        "sessionId": "session-1",
    }
    pending = {
        "fields": fields,
        "index": index,
        "generation": 0,
        "sendState": "UNKNOWN",
    }
    captured = []

    def respond(request):
        action = request.url.params["Action"]
        body = json.loads(request.content)
        captured.append((action, body))
        if action == "SyncEvalTargetAgentWorkspace":
            assert body["ClientToken"] == "original-unknown-sync"
            assert body["Assets"][0]["AssetId"] == source
            return httpx.Response(200, json=envelope({"AgentId": "a"}))
        assert action == "GetLocalEvalAgent"
        result = copy.deepcopy(FIXTURE["agent"])
        result["Agent"]["Workspace"] = {
            "AgentId": "a",
            "PlatformWorkspaceId": "w",
            "ReportedSessionId": "session-1",
            "FileCount": 1,
            "AssetCount": 1,
            "Available": True,
            "SyncPending": False,
            "SyncMessage": "",
            "SyncedAt": "2026-12-11T00:00:00Z",
            "Assets": [
                {
                    "AssetId": platform_id,
                    "SourceAssetId": source,
                    "Name": "skill",
                    "Type": "Skill",
                    "RelativePath": "skills/s",
                    "Optimizable": True,
                    "AssetVersion": "1.0",
                }
            ],
            "Entries": [
                {
                    "Path": "manifest.yaml",
                    "Kind": "File",
                    "TosKey": "w/a/manifest",
                    "ArtifactId": "artifact-manifest",
                }
            ],
        }
        return httpx.Response(200, json=envelope(result))

    gateway = client_for(cfg, respond)
    runner, _ = bare_runner(tmp_path, cfg=cfg, gateway=gateway)
    workspace = Workspace(cfg.workspace_path, workspace_id="w", agent_id="a").open()
    runner.workspace = workspace
    runner._session_id = "session-1"
    runner.store.commit({"pendingSync": pending})
    try:
        await runner._sync_once()
        assert runner.store.get("pendingSync") is None
        assert runner.store.get("workspaceSyncIndex") == index
        assert [action for action, _ in captured] == [
            "SyncEvalTargetAgentWorkspace",
            "GetLocalEvalAgent",
        ]
    finally:
        await gateway._client.aclose()
        workspace.close()

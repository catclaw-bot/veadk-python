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

import pytest
import yaml

from veadk.evolve.errors import WorkspaceError
from veadk.evolve.models import AssetDescriptor
from veadk.evolve.workspace import MODULES, Workspace


def test_automatic_asset_version_matches_shared_server_vectors():
    import json
    from pathlib import Path

    from veadk.evolve.workspace import automatic_asset_version

    vectors = json.loads(
        (Path(__file__).parent / "fixtures/asset-version-vectors.json").read_text()
    )
    for vector in vectors["cases"]:
        entries, files = [], {}
        for path, kind, sha in vector["records"]:
            absolute = "skills/demo" + ("/" + path if path else "")
            entries.append({"path": absolute, "kind": kind})
            if kind == "FILE":
                files[absolute] = {"sha256": sha}
        assert (
            automatic_asset_version(entries, files, "skills/demo")
            == "sha256:" + vector["sha256"][:12]
        )


def test_auto_source_label_does_not_relax_candidate_resource_fence(tmp_path):
    import copy

    from veadk.evolve.snapshots import check_skill_update

    with Workspace(tmp_path, workspace_id="w", agent_id="a") as workspace:
        package = tmp_path / "skills/demo"
        package.mkdir()
        (package / "SKILL.md").write_text("original")
        source = workspace.scan()
        asset = AssetDescriptor.from_dict(source["assets"][0])
        original = {"assets": source["assets"], "entries": source["entries"]}
        candidate = copy.deepcopy(original)
        check_skill_update(original, candidate, asset)
        candidate["assets"][0]["assetVersion"] = "changed"
        with pytest.raises(WorkspaceError, match="CandidateAssetSetChanged"):
            check_skill_update(original, candidate, asset)


def test_concurrent_manifest_edit_is_not_overwritten(tmp_path, monkeypatch):
    with Workspace(tmp_path, workspace_id="w", agent_id="a") as workspace:
        package = tmp_path / "skills/demo"
        package.mkdir()
        skill = package / "SKILL.md"
        skill.write_text("first")
        workspace.scan()
        manifest = tmp_path / "manifest.yaml"
        value = yaml.safe_load(manifest.read_text())
        value["assets"][0]["assetVersion"] = "user-release"
        manual = yaml.safe_dump(value)
        original = workspace._live_asset_digest

        def edit_during_hash(relative, *, version=False):
            result = original(relative, version=version)
            if version:
                manifest.write_text(manual)
            return result

        skill.write_text("second")
        monkeypatch.setattr(workspace, "_live_asset_digest", edit_during_hash)
        with pytest.raises(WorkspaceError, match="ManifestChangedDuringScan"):
            workspace.scan()
        assert manifest.read_text() == manual


def test_asset_change_between_hash_and_frozen_scan_is_retried(tmp_path, monkeypatch):
    with Workspace(tmp_path, workspace_id="w", agent_id="a") as workspace:
        package = tmp_path / "skills/demo"
        package.mkdir()
        skill = package / "SKILL.md"
        skill.write_text("first")
        original = workspace._live_asset_digest

        def change_after_hash(relative, *, version=False):
            result = original(relative, version=version)
            if version:
                skill.write_text("second")
            return result

        monkeypatch.setattr(workspace, "_live_asset_digest", change_after_hash)
        with pytest.raises(WorkspaceError, match="AssetChangedDuringScan"):
            workspace.scan()
        monkeypatch.setattr(workspace, "_live_asset_digest", original)
        assert workspace.scan()["assets"][0]["assetVersion"].startswith("sha256:")


def test_asset_versions_auto_refresh_and_manual_version_is_preserved(tmp_path):
    with Workspace(tmp_path, workspace_id="w", agent_id="a") as workspace:
        package = tmp_path / "skills/demo"
        package.mkdir()
        skill = package / "SKILL.md"
        skill.write_text("first")
        first = workspace.scan()["assets"][0]
        assert first.get("assetVersion", "").startswith("sha256:"), first
        assert len(first["assetVersion"]) == 19
        assert workspace.scan()["assets"][0] == first
        skill.write_text("second")
        second = workspace.scan()["assets"][0]
        assert second["assetId"] == first["assetId"]
        assert second["assetVersion"] != first["assetVersion"]
        manifest = tmp_path / "manifest.yaml"
        value = yaml.safe_load(manifest.read_text())
        value["assets"][0]["assetVersion"] = "1.2.0"
        manifest.write_text(yaml.safe_dump(value))
        skill.write_text("third")
        assert workspace.scan()["assets"][0]["assetVersion"] == "1.2.0"
        del value["assets"][0]["assetVersion"]
        manifest.write_text(yaml.safe_dump(value))
        assert workspace.scan()["assets"][0]["assetVersion"].startswith("sha256:")


def test_versioned_manifest_model_is_strict_and_legacy_compatible():
    value = {
        "assetId": "s",
        "name": "demo",
        "type": "SKILL",
        "relativePath": "skills/demo",
        "optimizable": True,
    }
    assert AssetDescriptor.from_dict(value).to_dict() == value
    versioned = {**value, "assetVersion": "1.2.0"}
    assert AssetDescriptor.from_dict(versioned).to_dict() == versioned
    from veadk.evolve.errors import ProtocolError

    for invalid in (None, "", " ", 123, "bad\nversion", "sha256:invalid"):
        with pytest.raises(ProtocolError):
            AssetDescriptor.from_dict({**value, "assetVersion": invalid})


def test_first_start_creates_empty_workspace_without_business_files(tmp_path):
    root = tmp_path / "missing" / "agent-workspace"
    with Workspace(root, workspace_id="workspace-1", agent_id="agent-1"):
        assert all((root / name).is_dir() for name in MODULES)
        assert (root / "manifest.yaml").read_text() == "schemaVersion: 1\nassets: []\n"
        assert not list((root / "skills").rglob("SKILL.md"))
        assert not (root / "prompts/system.md").exists()


def test_scan_freezes_bytes_preserves_id_and_user_options(tmp_path):
    with Workspace(tmp_path, workspace_id="w", agent_id="a") as workspace:
        package = tmp_path / "skills/team/ticket"
        package.mkdir(parents=True)
        skill = package / "SKILL.md"
        skill.write_text("first")
        first = workspace.scan()
        asset = first["assets"][0]
        manifest = yaml.safe_load((tmp_path / "manifest.yaml").read_text())
        manifest["assets"][0].update(name="my name", optimizable=False)
        (tmp_path / "manifest.yaml").write_text(yaml.safe_dump(manifest))
        skill.write_text("second")
        second = workspace.scan()
        assert second["assets"][0]["assetId"] == asset["assetId"]
        assert second["assets"][0]["name"] == "my name"
        assert second["assets"][0]["optimizable"] is False
        assert (
            first["files"]["skills/team/ticket/SKILL.md"]["sha256"]
            != second["files"]["skills/team/ticket/SKILL.md"]["sha256"]
        )
        from pathlib import Path

        assert (
            Path(first["files"]["skills/team/ticket/SKILL.md"]["spool"]).read_text()
            == "first"
        )
        assert all(not item["path"].startswith(".rsi") for item in second["entries"])


def test_invalid_manifest_is_preserved_and_lock_identity_are_exclusive(tmp_path):
    with Workspace(tmp_path, workspace_id="w", agent_id="a") as workspace:
        with pytest.raises(BlockingIOError):
            Workspace(tmp_path, workspace_id="w", agent_id="a").open()
        manifest = tmp_path / "manifest.yaml"
        manifest.write_text("assets: []\nassets: []\n")
        with pytest.raises(WorkspaceError):
            workspace.scan()
        assert manifest.read_text() == "assets: []\nassets: []\n"
    with pytest.raises(WorkspaceError, match="IdentityMismatch"):
        Workspace(tmp_path, workspace_id="different", agent_id="a").open()


def test_symlinks_are_rejected(tmp_path):
    with Workspace(tmp_path, workspace_id="w", agent_id="a") as workspace:
        (tmp_path / "skills/link").symlink_to(
            tmp_path / "prompts", target_is_directory=True
        )
        with pytest.raises(WorkspaceError, match="SymbolicLink"):
            workspace.scan()


def test_skill_directory_move_preserves_identity_and_user_options_across_restart(
    tmp_path,
):
    with Workspace(tmp_path, workspace_id="w", agent_id="a") as workspace:
        source = tmp_path / "skills/old"
        source.mkdir()
        (source / "SKILL.md").write_text("same skill")
        (source / "empty").mkdir()
        original = workspace.scan()["assets"][0]
        manifest = yaml.safe_load((tmp_path / "manifest.yaml").read_text())
        manifest["assets"][0].update(name="my display name", optimizable=False)
        (tmp_path / "manifest.yaml").write_text(yaml.safe_dump(manifest))
        workspace.scan()
    source.rename(tmp_path / "skills/renamed")
    with Workspace(tmp_path, workspace_id="w", agent_id="a") as workspace:
        moved = workspace.scan()["assets"][0]
        assert moved == {
            **original,
            "relativePath": "skills/renamed",
            "name": "my display name",
            "optimizable": False,
        }
        assert not any(
            entry["path"].startswith(".rsi") for entry in workspace.scan()["entries"]
        )


def test_ambiguous_moves_require_explicit_manifest_identity_instead_of_guessing(
    tmp_path,
):
    with Workspace(tmp_path, workspace_id="w", agent_id="a") as workspace:
        for name in ("first", "second"):
            root = tmp_path / "skills" / name
            root.mkdir()
            (root / "SKILL.md").write_text("identical")
        original = workspace.scan()["assets"]
        (tmp_path / "skills/first").rename(tmp_path / "skills/new-first")
        (tmp_path / "skills/second").rename(tmp_path / "skills/new-second")
        manifest_path = tmp_path / "manifest.yaml"
        unchanged = manifest_path.read_bytes()
        with pytest.raises(WorkspaceError, match="AssetRelocation"):
            workspace.scan()
        assert manifest_path.read_bytes() == unchanged
        manifest = yaml.safe_load(unchanged)
        for asset in manifest["assets"]:
            asset["relativePath"] = asset["relativePath"].replace(
                "skills/", "skills/new-"
            )
        manifest_path.write_text(yaml.safe_dump(manifest))
        assert [item["assetId"] for item in workspace.scan()["assets"]] == [
            item["assetId"] for item in original
        ]


def test_repeated_moves_before_remote_sync_keep_one_logical_identity(tmp_path):
    with Workspace(tmp_path, workspace_id="w", agent_id="a") as workspace:
        original = tmp_path / "skills/original"
        original.mkdir()
        (original / "SKILL.md").write_text("stable skill")
        asset = workspace.scan()["assets"][0]
        confirmed = (AssetDescriptor.from_dict(asset),)
        original.rename(tmp_path / "skills/intermediate")
        assert workspace.scan(confirmed)["assets"][0]["assetId"] == asset["assetId"]
        (tmp_path / "skills/intermediate").rename(tmp_path / "skills/final")
        moved = workspace.scan(confirmed)["assets"][0]
        assert moved["assetId"] == asset["assetId"]
        assert moved["relativePath"] == "skills/final"

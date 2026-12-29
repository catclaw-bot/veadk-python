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

"""Download and verify full immutable workspaces before exposing them to an Adapter."""

import shutil
import uuid
from pathlib import Path, PurePosixPath

from ._io import atomic_write, digest, safe_path, strict_json
from .errors import EvolveError, WorkspaceError
from .models import AssetDescriptor
from .storage import validate_reference
from .workspace import MODULES, parse_manifest


def _same_assets(left, right):
    """Compare complete validated descriptors by ID, preserving original fields and bytes."""

    def indexed(values):
        if not isinstance(values, list):
            return None
        result = {}
        for value in values:
            try:
                asset = AssetDescriptor.from_dict(value)
            except EvolveError:
                return None
            if asset.asset_id in result:
                return None
            result[asset.asset_id] = value
        return result

    initial, candidate = indexed(left), indexed(right)
    return initial is not None and candidate is not None and initial == candidate


def validate_entries(entries):
    if not isinstance(entries, list) or len(entries) > 10000:
        raise WorkspaceError("SnapshotEntryLimit")
    indexed = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise WorkspaceError("InvalidSnapshotEntry")
        path = safe_path(entry.get("path"))
        if path in indexed or entry.get("kind") not in {"FILE", "DIRECTORY"}:
            raise WorkspaceError("SnapshotPathConflict")
        if path != "manifest.yaml" and path.split("/")[0] not in MODULES:
            raise WorkspaceError("SnapshotRootRejected")
        indexed[path] = entry
    if indexed.get("manifest.yaml", {}).get("kind") != "FILE":
        raise WorkspaceError("SnapshotManifestMissing")
    for module in MODULES:
        if indexed.get(module, {}).get("kind") != "DIRECTORY":
            raise WorkspaceError("SnapshotModuleMissing")
    for path, entry in indexed.items():
        for parent in PurePosixPath(path).parents:
            if (
                str(parent) != "."
                and indexed.get(str(parent), {}).get("kind") != "DIRECTORY"
            ):
                raise WorkspaceError("SnapshotParentMissing")
        if entry["kind"] == "FILE" and "content" not in entry:
            raise WorkspaceError("SnapshotContentMissing")
        if entry["kind"] == "DIRECTORY" and "content" in entry:
            raise WorkspaceError("DirectoryHasContent")
    return indexed


class SnapshotLoader:
    def __init__(self, objects, location):
        self.objects, self.location = objects, location

    async def load(self, reference, destination):
        validate_reference(reference["manifest"], self.location)
        raw = await self.objects.get(reference["manifest"], limit=8 * 1024**2)
        if digest(raw) != reference["manifest"]["sha256"]:
            raise WorkspaceError("SnapshotManifestDigestMismatch")
        manifest = strict_json(raw)
        if not isinstance(manifest, dict) or set(manifest) != {
            "schemaVersion",
            "revisionId",
            "assets",
            "entries",
        }:
            raise WorkspaceError("InvalidSnapshotManifest")
        if (
            type(manifest["schemaVersion"]) is not int
            or manifest["schemaVersion"] != 1
            or manifest["revisionId"] != reference["revisionId"]
        ):
            raise WorkspaceError("SnapshotRevisionMismatch")
        indexed = validate_entries(manifest["entries"])
        for entry in indexed.values():
            if entry["kind"] == "FILE":
                validate_reference(entry["content"], self.location)
        destination = Path(destination)
        staging = destination.parent / ("staging-" + uuid.uuid4().hex)
        staging.mkdir(parents=True, mode=0o700)
        total = 0
        try:
            for name, entry in sorted(indexed.items()):
                path = staging / name
                if entry["kind"] == "DIRECTORY":
                    path.mkdir(parents=True, exist_ok=True, mode=0o700)
                else:
                    data = await self.objects.get(entry["content"], limit=32 * 1024**2)
                    if digest(data) != entry["content"]["sha256"]:
                        raise WorkspaceError("SnapshotFileDigestMismatch")
                    total += len(data)
                    if total > 256 * 1024**2:
                        raise WorkspaceError("SnapshotByteLimit")
                    atomic_write(path, data, overwrite=False)
            assets = parse_manifest((staging / "manifest.yaml").read_bytes())
            if not _same_assets(
                [asset.to_dict() for asset in assets], manifest["assets"]
            ):
                raise WorkspaceError("SnapshotAssetsMismatch")
            for asset in assets:
                if not (staging / asset.relative_path / "SKILL.md").is_file():
                    raise WorkspaceError("SnapshotSkillMissing")
            actual = {
                path.relative_to(staging).as_posix() for path in staging.rglob("*")
            }
            if actual != set(indexed):
                raise WorkspaceError("SnapshotFilesystemPathCollision")
            return staging, manifest, tuple(assets)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise


def check_skill_update(initial, candidate, target_asset):
    if not _same_assets(initial["assets"], candidate["assets"]):
        raise WorkspaceError("CandidateAssetSetChanged")
    prefix = target_asset.relative_path + "/"

    def fixed(manifest):
        return {
            entry["path"]: (entry["kind"], entry.get("content", {}).get("sha256"))
            for entry in manifest["entries"]
            if entry["path"] != target_asset.relative_path
            and not entry["path"].startswith(prefix)
        }

    if fixed(initial) != fixed(candidate):
        raise WorkspaceError("CandidateChangedNonTargetResource")
